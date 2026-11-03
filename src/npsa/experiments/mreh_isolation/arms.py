"""Registered WP3 arm construction without training or experiment execution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import inspect
import json
from typing import Any

import torch
from torch import nn

from npsa.model import IntegratedConfig, IntegratedNPSA
from npsa.mreh import DenseMREHGraph, DenseMREHReference, EdgeSpec, NodeSpec

from .schema import REGISTERED_PAIRED_RUN_SEEDS

REGISTERED_PAIRED_SEEDS = REGISTERED_PAIRED_RUN_SEEDS
REGISTERED_OPTIMIZER = {
    "lr": 0.005,
    "betas": (0.9, 0.999),
    "eps": 1.0e-8,
    "weight_decay": 0.0,
    "amsgrad": False,
    "maximize": False,
    "foreach": None,
    "capturable": False,
    "differentiable": False,
    "fused": None,
}
REGISTERED_OPTIONAL_OPTIMIZER = {
    "decoupled_weight_decay": False,
}
REGISTERED_NODES = (
    NodeSpec("root", state_dim=4, cue_dim=3, level=0),
    NodeSpec("part_a", state_dim=3, cue_dim=3, level=1),
    NodeSpec("part_b", state_dim=5, cue_dim=3, level=1),
)
REGISTERED_EDGE_ENDPOINTS = (
    ("root", "part_a"),
    ("root", "part_b"),
    ("part_a", "root"),
    ("part_b", "root"),
)


class ArmName(str, Enum):
    FULL = "A"
    GRAPH_OUTPUT_DISABLED = "B"
    RELATION_EDGES_DISABLED = "C"


@dataclass(frozen=True)
class ModelFingerprint:
    state_sha256: str
    configuration_sha256: str


@dataclass
class ArmInstance:
    name: ArmName
    model: IntegratedNPSA
    optimizer: torch.optim.Adam


@dataclass
class ArmBundle:
    paired_seed: int
    arms: dict[ArmName, ArmInstance]
    pre_intervention: dict[ArmName, ModelFingerprint]
    post_intervention: dict[ArmName, ModelFingerprint]

    def arm(self, name: ArmName) -> ArmInstance:
        return self.arms[name]


def registered_integrated_config() -> IntegratedConfig:
    return IntegratedConfig(
        vocab_size=66,
        max_sequence_length=24,
        model_dim=12,
        fast_dim=8,
        value_dim=8,
        state_dim=8,
        route_dim=6,
        summary_dim=8,
        context_dim=8,
        dendrite_branches=2,
        dendrite_branch_dim=6,
        routing_block_size=8,
        shortlist_width=2,
        top_k=2,
        execution_chunk_size=2,
    )


def _registered_graph(*, dtype: torch.dtype) -> DenseMREHGraph:
    edges = tuple(
        EdgeSpec(source, target, weight=0.5)
        for source, target in REGISTERED_EDGE_ENDPOINTS
    )
    observation_maps = {
        node.name: nn.Linear(node.state_dim, 3, bias=False, dtype=dtype)
        for node in REGISTERED_NODES
    }
    dimensions = {node.name: node.state_dim for node in REGISTERED_NODES}
    predictors = tuple(
        nn.Linear(dimensions[source], dimensions[target], bias=False, dtype=dtype)
        for source, target in REGISTERED_EDGE_ENDPOINTS
    )
    return DenseMREHGraph(
        REGISTERED_NODES,
        edges,
        observation_maps=observation_maps,
        edge_predictors=predictors,
    )


def build_registered_reference(paired_seed: int) -> IntegratedNPSA:
    """Build the unchanged registered full arm from one paired seed."""

    if paired_seed not in REGISTERED_PAIRED_SEEDS:
        raise ValueError("paired_seed is not one of the ten registered seeds")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(paired_seed)
        graph = _registered_graph(dtype=torch.float64)
        mreh = DenseMREHReference(
            graph,
            rounds=2,
            step_size=0.05,
            sparsity=0.0,
            create_graph=True,
        )
        return IntegratedNPSA(
            registered_integrated_config(),
            mreh,
            dtype=torch.float64,
            device="cpu",
        )


def build_registered_optimizer(model: IntegratedNPSA) -> torch.optim.Adam:
    """Create the nominal optimizer without performing an update."""

    options = dict(REGISTERED_OPTIMIZER)
    supported = inspect.signature(torch.optim.Adam).parameters
    options.update(
        {
            key: value
            for key, value in REGISTERED_OPTIONAL_OPTIMIZER.items()
            if key in supported
        }
    )
    return torch.optim.Adam(model.parameters(), **options)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _tensor_payload(tensor: torch.Tensor) -> dict[str, Any]:
    value = tensor.detach().cpu().contiguous()
    raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "value_sha256": hashlib.sha256(raw).hexdigest(),
    }


def model_state_sha256(model: IntegratedNPSA) -> str:
    payload = [
        {"name": name, **_tensor_payload(tensor)}
        for name, tensor in sorted(model.state_dict().items())
    ]
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


_UNSUPPORTED = object()


def _behavior_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return _behavior_value(value.value)
    if isinstance(value, (tuple, list)):
        normalized = [_behavior_value(item) for item in value]
        if any(item is _UNSUPPORTED for item in normalized):
            return _UNSUPPORTED
        return normalized
    return _UNSUPPORTED


def _module_signature(module: nn.Module) -> dict[str, Any]:
    behavior: dict[str, Any] = {}
    for name, value in vars(module).items():
        if name == "training" or name.startswith("_"):
            continue
        normalized = _behavior_value(value)
        if normalized is not _UNSUPPORTED:
            behavior[name] = normalized
    return {
        "type": f"{type(module).__module__}.{type(module).__qualname__}",
        "training": module.training,
        "behavior": behavior,
        "parameters": {
            name: {
                "shape": list(parameter.shape),
                "dtype": str(parameter.dtype),
            }
            for name, parameter in module.named_parameters(recurse=False)
        },
        "buffers": {
            name: {"shape": list(buffer.shape), "dtype": str(buffer.dtype)}
            for name, buffer in module.named_buffers(recurse=False)
        },
    }


def model_configuration_payload(model: IntegratedNPSA) -> dict[str, Any]:
    graph = model.mreh.graph
    return {
        "model_type": f"{type(model).__module__}.{type(model).__qualname__}",
        "instance_forward_override": "forward" in model.__dict__,
        "integrated_config": asdict(model.config),
        "stage_configs": [asdict(stage.config) for stage in model.stages],
        "modules": {
            name: _module_signature(module)
            for name, module in model.named_modules()
        },
        "nodes": [asdict(node) for node in graph.nodes],
        "edges": [asdict(edge) for edge in graph.edges],
        "node_order": list(graph.node_order),
        "observed_node_order": list(graph.observed_node_order),
        "observation_maps": {
            name: _module_signature(graph.observation_maps[name])
            for name in graph.observed_node_order
        },
        "edge_predictors": [
            _module_signature(module) for module in graph.edge_predictors
        ],
        "mreh": {
            "rounds": model.mreh.rounds,
            "step_size": model.mreh.step_size,
            "sparsity": model.mreh.sparsity,
            "create_graph": model.mreh.create_graph,
        },
        "relational_initial": {
            name: _module_signature(module)
            for name, module in model.relational_initial.items()
        },
        "relational_cue": {
            name: _module_signature(module)
            for name, module in model.relational_cue.items()
        },
        "relational_output_projection": _module_signature(
            model.relational_output_projection
        ),
        "requires_grad": {
            name: parameter.requires_grad
            for name, parameter in model.named_parameters()
        },
    }


def model_configuration_sha256(model: IntegratedNPSA) -> str:
    return hashlib.sha256(_canonical_bytes(model_configuration_payload(model))).hexdigest()


def fingerprint_model(model: IntegratedNPSA) -> ModelFingerprint:
    return ModelFingerprint(
        state_sha256=model_state_sha256(model),
        configuration_sha256=model_configuration_sha256(model),
    )


def _apply_graph_output_disabled(model: IntegratedNPSA) -> None:
    with torch.no_grad():
        model.relational_output_projection.weight.zero_()
    model.relational_output_projection.weight.requires_grad_(False)


def _apply_relation_edges_disabled(model: IntegratedNPSA) -> None:
    model.mreh.graph.edges = tuple(
        EdgeSpec(edge.source, edge.target, weight=0.0)
        for edge in model.mreh.graph.edges
    )


def construct_registered_arms(paired_seed: int) -> ArmBundle:
    """Clone one initialization, then apply only B/C registered interventions."""

    reference = build_registered_reference(paired_seed)
    models = {
        ArmName.FULL: deepcopy(reference),
        ArmName.GRAPH_OUTPUT_DISABLED: deepcopy(reference),
        ArmName.RELATION_EDGES_DISABLED: deepcopy(reference),
    }
    pre = {name: fingerprint_model(model) for name, model in models.items()}
    _apply_graph_output_disabled(models[ArmName.GRAPH_OUTPUT_DISABLED])
    _apply_relation_edges_disabled(models[ArmName.RELATION_EDGES_DISABLED])
    arms = {
        name: ArmInstance(name, model, build_registered_optimizer(model))
        for name, model in models.items()
    }
    post = {name: fingerprint_model(arm.model) for name, arm in arms.items()}
    return ArmBundle(
        paired_seed=paired_seed,
        arms=arms,
        pre_intervention=pre,
        post_intervention=post,
    )
