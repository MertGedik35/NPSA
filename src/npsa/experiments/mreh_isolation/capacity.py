"""Deterministic WP3 capacity and diagnostic-gradient accounting."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .arms import ArmInstance, ArmName
from .intervention_audit import optimizer_parameter_names


@dataclass(frozen=True)
class ComponentCapacity:
    component: str
    parameter_tensors: int
    stored_elements: int
    trainable_elements: int
    optimizer_elements: int
    forward_exercised_elements: int
    gradient_tensor_count: int
    nonzero_gradient_elements: int


@dataclass(frozen=True)
class ArmCapacityReport:
    arm: ArmName
    total_stored_parameters: int
    trainable_parameters: int
    optimizer_member_parameters: int
    forward_exercised_parameters: int
    gradient_tensor_count: int
    nonzero_gradient_elements: int
    components: tuple[ComponentCapacity, ...]
    called_modules: tuple[tuple[str, int], ...]
    disabled_parameter_names: tuple[str, ...]
    structurally_inactive_parameter_names: tuple[str, ...]
    diagnostic_loss: float
    relation_energy_max_abs: float
    model_forward_calls: int = 1
    optimizer_step_calls: int = 0


def _component(name: str) -> str:
    if name.startswith(("token_embedding.", "position_embedding.")):
        return "embeddings"
    if name.startswith("kia."):
        return "kia"
    if name.startswith("stages.0."):
        return "stage_0"
    if name.startswith("stages.1."):
        return "stage_1"
    if name.startswith("mreh.graph.observation_maps."):
        return "mreh_observation_maps"
    if name.startswith("mreh.graph.edge_predictors."):
        return "mreh_relation_predictors"
    if name.startswith("relational_initial."):
        return "relational_initial"
    if name.startswith("relational_cue."):
        return "relational_cue"
    if name.startswith("relational_output_projection."):
        return "relational_output_projection"
    if name.startswith("vocabulary_head."):
        return "vocabulary_head"
    return "other"


def _default_probe_tokens() -> Tensor:
    return torch.arange(24, dtype=torch.int64).reshape(1, 24)


def _owner_module_name(parameter_name: str) -> str:
    return parameter_name.rsplit(".", 1)[0]


def _register_call_counters(
    model: nn.Module,
) -> tuple[Counter[str], list[torch.utils.hooks.RemovableHandle]]:
    calls: Counter[str] = Counter()
    modules = dict(model.named_modules())
    owner_names = {
        _owner_module_name(name) for name, _ in model.named_parameters()
    }
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_hook(name: str):
        def hook(_module: nn.Module, _inputs, _output) -> None:
            calls[name] += 1

        return hook

    for name in sorted(owner_names):
        handles.append(modules[name].register_forward_hook(make_hook(name)))
    return calls, handles


def _disabled_names(arm: ArmInstance) -> tuple[str, ...]:
    if arm.name is ArmName.GRAPH_OUTPUT_DISABLED:
        return ("relational_output_projection.weight",)
    return ()


def _structurally_inactive_names(arm: ArmInstance) -> tuple[str, ...]:
    if arm.name is not ArmName.RELATION_EDGES_DISABLED:
        return ()
    return tuple(
        name
        for name, _ in arm.model.named_parameters()
        if name.startswith("mreh.graph.edge_predictors.")
    )


def probe_arm_capacity(
    arm: ArmInstance,
    tokens: Tensor | None = None,
) -> ArmCapacityReport:
    """Run one forward/backward correctness probe; never call optimizer.step()."""

    if tokens is None:
        tokens = _default_probe_tokens()
    if tokens.dtype != torch.int64 or tokens.ndim != 2:
        raise ValueError("diagnostic tokens must be an int64 [batch, time] tensor")
    model = arm.model
    model.zero_grad(set_to_none=True)
    calls, handles = _register_call_counters(model)
    try:
        output = model(
            tokens,
            encoder_version=f"wp3-capacity-{arm.name.value}",
            session_ids=tuple(
                f"wp3-capacity-{arm.name.value}-{index}"
                for index in range(tokens.shape[0])
            ),
        )
        loss = output.logits.square().mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("diagnostic loss is non-finite")
        loss.backward()
    finally:
        for handle in handles:
            handle.remove()

    with torch.no_grad():
        cues = {
            name: model.relational_cue[name](output.pre_fusion_hidden)
            for name in model.mreh.graph.observed_node_order
        }
        terms = model.mreh.graph.energy_terms(output.graph_states, cues)
        relation_energy_max = float(terms.relation.abs().max())

    optimizer_names = set(optimizer_parameter_names(arm))
    directly_exercised = {
        "kia.beginning_of_sequence",
        "kia.empty_summary",
    }
    component_rows: dict[str, dict[str, int]] = {}
    total_stored = 0
    total_trainable = 0
    total_optimizer = 0
    total_exercised = 0
    total_gradient_tensors = 0
    total_nonzero_gradients = 0
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        component = _component(name)
        row = component_rows.setdefault(
            component,
            {
                "parameter_tensors": 0,
                "stored_elements": 0,
                "trainable_elements": 0,
                "optimizer_elements": 0,
                "forward_exercised_elements": 0,
                "gradient_tensor_count": 0,
                "nonzero_gradient_elements": 0,
            },
        )
        row["parameter_tensors"] += 1
        row["stored_elements"] += count
        total_stored += count
        if parameter.requires_grad:
            row["trainable_elements"] += count
            total_trainable += count
        if name in optimizer_names:
            row["optimizer_elements"] += count
            total_optimizer += count
        if calls[_owner_module_name(name)] > 0 or name in directly_exercised:
            row["forward_exercised_elements"] += count
            total_exercised += count
        if parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()):
            nonzero = int(torch.count_nonzero(parameter.grad))
            if nonzero:
                row["gradient_tensor_count"] += 1
                row["nonzero_gradient_elements"] += nonzero
                total_gradient_tensors += 1
                total_nonzero_gradients += nonzero

    components = tuple(
        ComponentCapacity(component=name, **component_rows[name])
        for name in sorted(component_rows)
    )
    return ArmCapacityReport(
        arm=arm.name,
        total_stored_parameters=total_stored,
        trainable_parameters=total_trainable,
        optimizer_member_parameters=total_optimizer,
        forward_exercised_parameters=total_exercised,
        gradient_tensor_count=total_gradient_tensors,
        nonzero_gradient_elements=total_nonzero_gradients,
        components=components,
        called_modules=tuple(sorted(calls.items())),
        disabled_parameter_names=_disabled_names(arm),
        structurally_inactive_parameter_names=_structurally_inactive_names(arm),
        diagnostic_loss=float(loss.detach()),
        relation_energy_max_abs=relation_energy_max,
    )
