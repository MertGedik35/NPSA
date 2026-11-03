"""Fail-closed structural and optimizer audit for registered WP3 arms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from npsa.model import IntegratedNPSA

from .arms import (
    REGISTERED_EDGE_ENDPOINTS,
    REGISTERED_NODES,
    REGISTERED_OPTIMIZER,
    REGISTERED_OPTIONAL_OPTIMIZER,
    REGISTERED_PAIRED_SEEDS,
    ArmBundle,
    ArmInstance,
    ArmName,
    ModelFingerprint,
    build_registered_reference,
    fingerprint_model,
    model_configuration_payload,
    registered_integrated_config,
)


class InterventionAuditError(ValueError):
    """Raised when an arm differs outside its registered intervention."""


@dataclass(frozen=True)
class InterventionAuditReport:
    paired_seed: int
    pre_intervention_fingerprint: ModelFingerprint
    post_intervention_fingerprints: tuple[tuple[ArmName, ModelFingerprint], ...]
    state_difference_names: tuple[tuple[ArmName, tuple[str, ...]], ...]
    configuration_difference_paths: tuple[tuple[ArmName, tuple[str, ...]], ...]
    optimizer_parameter_names: tuple[str, ...]


def _fail(message: str) -> None:
    raise InterventionAuditError(message)


def _difference_paths(left: Any, right: Any, path: str = "") -> tuple[str, ...]:
    if type(left) is not type(right):
        return (path or "<root>",)
    if isinstance(left, dict):
        if set(left) != set(right):
            return (path or "<root>",)
        result: list[str] = []
        for key in sorted(left):
            child = f"{path}.{key}" if path else str(key)
            result.extend(_difference_paths(left[key], right[key], child))
        return tuple(result)
    if isinstance(left, list):
        if len(left) != len(right):
            return (path or "<root>",)
        result = []
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            result.extend(_difference_paths(left_item, right_item, f"{path}.{index}"))
        return tuple(result)
    return () if left == right else (path or "<root>",)


def _state_differences(left: IntegratedNPSA, right: IntegratedNPSA) -> tuple[str, ...]:
    left_state = left.state_dict()
    right_state = right.state_dict()
    if tuple(left_state) != tuple(right_state):
        _fail("state-dict tensor names or ordering differ")
    differences: list[str] = []
    for name in left_state:
        left_value = left_state[name]
        right_value = right_state[name]
        if (
            left_value.shape != right_value.shape
            or left_value.dtype != right_value.dtype
            or left_value.device != right_value.device
        ):
            _fail(f"state-dict metadata differs for {name}")
        if not torch.equal(left_value, right_value):
            differences.append(name)
    return tuple(differences)


def _linear_shape(module: nn.Module) -> tuple[int, ...]:
    if not isinstance(module, nn.Linear) or module.bias is not None:
        _fail("registered graph maps must be bias-free Linear modules")
    return tuple(module.weight.shape)


def _audit_registered_structure(arm: ArmInstance) -> None:
    model = arm.model
    if type(model) is not IntegratedNPSA or "forward" in model.__dict__:
        _fail(f"arm {arm.name.value} has an unregistered model/forward implementation")
    if model.config != registered_integrated_config():
        _fail(f"arm {arm.name.value} integrated configuration differs")
    if len(model.stages) != 2:
        _fail(f"arm {arm.name.value} does not have exactly D=2 stages")
    if any(stage.config != model.config for stage in model.stages):
        _fail(f"arm {arm.name.value} stage-local configuration differs")
    if any(
        parameter.dtype != torch.float64 or parameter.device.type != "cpu"
        for parameter in model.parameters()
    ):
        _fail(f"arm {arm.name.value} is not entirely CPU float64")

    graph = model.mreh.graph
    if graph.nodes != REGISTERED_NODES:
        _fail(f"arm {arm.name.value} node specifications differ")
    if graph.node_order != tuple(node.name for node in REGISTERED_NODES):
        _fail(f"arm {arm.name.value} node order differs")
    if graph.observed_node_order != graph.node_order:
        _fail(f"arm {arm.name.value} observed cue map set differs")
    endpoints = tuple((edge.source, edge.target) for edge in graph.edges)
    if endpoints != REGISTERED_EDGE_ENDPOINTS:
        _fail(f"arm {arm.name.value} ordered edge endpoints differ")
    expected_weight = 0.0 if arm.name is ArmName.RELATION_EDGES_DISABLED else 0.5
    if any(edge.weight != expected_weight for edge in graph.edges):
        _fail(f"arm {arm.name.value} edge weights differ from registration")

    state_dims = {node.name: node.state_dim for node in REGISTERED_NODES}
    expected_observation_shapes = {
        name: (3, state_dims[name]) for name in graph.node_order
    }
    actual_observation_shapes = {
        name: _linear_shape(graph.observation_maps[name]) for name in graph.node_order
    }
    if actual_observation_shapes != expected_observation_shapes:
        _fail(f"arm {arm.name.value} observation-map shapes differ")
    expected_predictor_shapes = tuple(
        (state_dims[target], state_dims[source])
        for source, target in REGISTERED_EDGE_ENDPOINTS
    )
    actual_predictor_shapes = tuple(
        _linear_shape(module) for module in graph.edge_predictors
    )
    if actual_predictor_shapes != expected_predictor_shapes:
        _fail(f"arm {arm.name.value} relation predictor shapes differ")

    if (
        model.mreh.rounds != 2
        or model.mreh.step_size != 0.05
        or model.mreh.sparsity != 0.0
        or model.mreh.create_graph is not True
    ):
        _fail(f"arm {arm.name.value} MREH numerical settings differ")
    if tuple(model.relational_initial) != graph.node_order:
        _fail(f"arm {arm.name.value} relational initialization maps differ")
    if tuple(model.relational_cue) != graph.observed_node_order:
        _fail(f"arm {arm.name.value} relational cue maps differ")
    if _linear_shape(model.relational_output_projection) != (12, 12):
        _fail(f"arm {arm.name.value} relational output projection differs")

    projection = model.relational_output_projection.weight
    if arm.name is ArmName.GRAPH_OUTPUT_DISABLED:
        if projection.requires_grad or bool(torch.count_nonzero(projection)):
            _fail("arm B relational output projection is not exact zero/frozen")
    elif not projection.requires_grad:
        _fail(f"arm {arm.name.value} relational output projection is unexpectedly frozen")


def optimizer_parameter_names(arm: ArmInstance) -> tuple[str, ...]:
    named = dict(arm.model.named_parameters())
    by_id = {id(parameter): name for name, parameter in named.items()}
    actual: list[str] = []
    for group in arm.optimizer.param_groups:
        for parameter in group["params"]:
            try:
                actual.append(by_id[id(parameter)])
            except KeyError as error:
                raise InterventionAuditError(
                    f"arm {arm.name.value} optimizer contains a foreign parameter"
                ) from error
    return tuple(actual)


def _audit_optimizer(arm: ArmInstance) -> tuple[str, ...]:
    if type(arm.optimizer) is not torch.optim.Adam:
        _fail(f"arm {arm.name.value} optimizer is not registered Adam")
    if len(arm.optimizer.param_groups) != 1:
        _fail(f"arm {arm.name.value} optimizer group count differs")
    group = arm.optimizer.param_groups[0]
    for key, expected in REGISTERED_OPTIMIZER.items():
        if group[key] != expected:
            _fail(f"arm {arm.name.value} optimizer setting {key} differs")
    for key, expected in REGISTERED_OPTIONAL_OPTIMIZER.items():
        if key in group and group[key] != expected:
            _fail(f"arm {arm.name.value} optional optimizer setting {key} differs")
    expected_names = tuple(name for name, _ in arm.model.named_parameters())
    actual_names = optimizer_parameter_names(arm)
    if actual_names != expected_names:
        _fail(f"arm {arm.name.value} optimizer parameter membership differs")
    if arm.optimizer.state:
        _fail(f"arm {arm.name.value} optimizer state must be empty before training")
    return actual_names


def audit_arm_bundle(bundle: ArmBundle) -> InterventionAuditReport:
    """Reject every difference outside B projection and C edge-weight allowlists."""

    if bundle.paired_seed not in REGISTERED_PAIRED_SEEDS:
        _fail("bundle seed is not registered")
    if set(bundle.arms) != set(ArmName):
        _fail("bundle does not contain exactly A/B/C")
    if any(bundle.arms[name].name is not name for name in ArmName):
        _fail("bundle arm key/name mismatch")

    expected_pre = fingerprint_model(build_registered_reference(bundle.paired_seed))
    if any(bundle.pre_intervention.get(name) != expected_pre for name in ArmName):
        _fail("arms did not originate from one registered initialization")

    for name in ArmName:
        _audit_registered_structure(bundle.arms[name])
        current = fingerprint_model(bundle.arms[name].model)
        if bundle.post_intervention.get(name) != current:
            _fail(f"arm {name.value} post-intervention fingerprint is stale")

    a = bundle.arm(ArmName.FULL)
    b = bundle.arm(ArmName.GRAPH_OUTPUT_DISABLED)
    c = bundle.arm(ArmName.RELATION_EDGES_DISABLED)
    if fingerprint_model(a.model) != expected_pre:
        _fail("arm A is not the unchanged registered reference")

    state_b = _state_differences(a.model, b.model)
    state_c = _state_differences(a.model, c.model)
    if state_b != ("relational_output_projection.weight",):
        _fail("arm B state differences exceed the projection allowlist")
    if state_c:
        _fail("arm C state_dict differs even though edges are configuration-only")

    config_a = model_configuration_payload(a.model)
    config_b = model_configuration_payload(b.model)
    config_c = model_configuration_payload(c.model)
    config_diff_b = _difference_paths(config_a, config_b)
    config_diff_c = _difference_paths(config_a, config_c)
    if config_diff_b != ("requires_grad.relational_output_projection.weight",):
        _fail("arm B configuration differences exceed the trainability allowlist")
    expected_c_paths = tuple(f"edges.{index}.weight" for index in range(4))
    if config_diff_c != expected_c_paths:
        _fail("arm C configuration differences exceed the edge-weight allowlist")

    a_flags = {name: parameter.requires_grad for name, parameter in a.model.named_parameters()}
    b_flags = {name: parameter.requires_grad for name, parameter in b.model.named_parameters()}
    c_flags = {name: parameter.requires_grad for name, parameter in c.model.named_parameters()}
    for name in a_flags:
        expected_b = False if name == "relational_output_projection.weight" else a_flags[name]
        if b_flags[name] is not expected_b or c_flags[name] is not a_flags[name]:
            _fail("arm parameter trainability differs outside the B projection")

    optimizer_names = tuple(_audit_optimizer(bundle.arms[name]) for name in ArmName)
    if not optimizer_names[0] == optimizer_names[1] == optimizer_names[2]:
        _fail("optimizer parameter membership differs across arms")
    if len({id(bundle.arms[name].optimizer) for name in ArmName}) != 3:
        _fail("optimizer objects are shared across arms")
    if len({id(bundle.arms[name].optimizer.state) for name in ArmName}) != 3:
        _fail("optimizer state containers are shared across arms")

    module_maps = {
        name: dict(bundle.arms[name].model.named_modules()) for name in ArmName
    }
    if not all(
        tuple(module_maps[name]) == tuple(module_maps[ArmName.FULL])
        for name in ArmName
    ):
        _fail("module names or ordering differ across arms")
    for module_name in module_maps[ArmName.FULL]:
        if len({id(module_maps[name][module_name]) for name in ArmName}) != 3:
            _fail(f"module object is shared across arms: {module_name}")

    parameter_maps = {
        name: dict(bundle.arms[name].model.named_parameters()) for name in ArmName
    }
    for parameter_name in parameter_maps[ArmName.FULL]:
        pointers = {
            parameter_maps[name][parameter_name].data_ptr() for name in ArmName
        }
        if len(pointers) != 3:
            _fail(f"parameter storage is shared across arms: {parameter_name}")

    buffer_maps = {
        name: dict(bundle.arms[name].model.named_buffers()) for name in ArmName
    }
    if not all(
        tuple(buffer_maps[name]) == tuple(buffer_maps[ArmName.FULL]) for name in ArmName
    ):
        _fail("buffer names or ordering differ across arms")
    for buffer_name in buffer_maps[ArmName.FULL]:
        buffers = tuple(buffer_maps[name][buffer_name] for name in ArmName)
        if any(not torch.equal(buffers[0], buffer) for buffer in buffers[1:]):
            _fail(f"buffer value differs across arms: {buffer_name}")
        if buffers[0].numel() and len({buffer.data_ptr() for buffer in buffers}) != 3:
            _fail(f"buffer storage is shared across arms: {buffer_name}")

    return InterventionAuditReport(
        paired_seed=bundle.paired_seed,
        pre_intervention_fingerprint=expected_pre,
        post_intervention_fingerprints=tuple(
            (name, bundle.post_intervention[name]) for name in ArmName
        ),
        state_difference_names=(
            (ArmName.GRAPH_OUTPUT_DISABLED, state_b),
            (ArmName.RELATION_EDGES_DISABLED, state_c),
        ),
        configuration_difference_paths=(
            (ArmName.GRAPH_OUTPUT_DISABLED, config_diff_b),
            (ArmName.RELATION_EDGES_DISABLED, config_diff_c),
        ),
        optimizer_parameter_names=optimizer_names[0],
    )
