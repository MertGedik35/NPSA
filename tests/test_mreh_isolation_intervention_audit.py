from __future__ import annotations

from dataclasses import replace
from types import MethodType

import pytest
import torch

from npsa.experiments.mreh_isolation import (
    ArmName,
    InterventionAuditError,
    audit_arm_bundle,
    build_registered_reference,
    construct_registered_arms,
)
from npsa.mreh import EdgeSpec


def _unintended_parameter_mutation(bundle) -> None:
    with torch.no_grad():
        bundle.arm(ArmName.RELATION_EDGES_DISABLED).model.token_embedding.weight[0, 0] += 1


def _mismatched_graph_edge_weight(bundle) -> None:
    model = bundle.arm(ArmName.FULL).model
    edges = list(model.mreh.graph.edges)
    edges[0] = EdgeSpec(edges[0].source, edges[0].target, weight=0.6)
    model.mreh.graph.edges = tuple(edges)


def _altered_graph_endpoint(bundle) -> None:
    model = bundle.arm(ArmName.FULL).model
    edges = list(model.mreh.graph.edges)
    edges[0] = EdgeSpec("part_a", "part_b", weight=0.5)
    model.mreh.graph.edges = tuple(edges)


def _different_initialization(bundle) -> None:
    other = build_registered_reference(211)
    with torch.no_grad():
        bundle.arm(ArmName.RELATION_EDGES_DISABLED).model.token_embedding.weight.copy_(
            other.token_embedding.weight
        )


def _nonzero_b_projection(bundle) -> None:
    with torch.no_grad():
        bundle.arm(ArmName.GRAPH_OUTPUT_DISABLED).model.relational_output_projection.weight.fill_(
            0.1
        )


def _unintended_b_graph_to_logit_path(bundle) -> None:
    model = bundle.arm(ArmName.GRAPH_OUTPUT_DISABLED).model
    original = model.forward

    def altered_forward(self, *args, **kwargs):
        output = original(*args, **kwargs)
        return output

    model.forward = MethodType(altered_forward, model)


def _active_c_relation_edge(bundle) -> None:
    model = bundle.arm(ArmName.RELATION_EDGES_DISABLED).model
    edges = list(model.mreh.graph.edges)
    edges[0] = EdgeSpec(edges[0].source, edges[0].target, weight=0.5)
    model.mreh.graph.edges = tuple(edges)


def _disabled_c_cue_path(bundle) -> None:
    bundle.arm(
        ArmName.RELATION_EDGES_DISABLED
    ).model.relational_cue["root"].weight.requires_grad_(False)


def _altered_round_count(bundle) -> None:
    bundle.arm(ArmName.FULL).model.mreh.rounds = 3


def _altered_step_size(bundle) -> None:
    bundle.arm(ArmName.FULL).model.mreh.step_size = 0.06


def _altered_dendrite_activation(bundle) -> None:
    bundle.arm(ArmName.GRAPH_OUTPUT_DISABLED).model.stages[
        0
    ].dendrite.activation_name = "relu"


def _altered_layer_norm_epsilon(bundle) -> None:
    bundle.arm(ArmName.GRAPH_OUTPUT_DISABLED).model.stages[0].input_norm.eps = 1.0e-4


def _altered_stage_local_configuration(bundle) -> None:
    stage = bundle.arm(ArmName.GRAPH_OUTPUT_DISABLED).model.stages[0]
    stage.config = replace(stage.config, transition_epsilon=0.5)


def _unexpected_optimizer_group_change(bundle) -> None:
    bundle.arm(ArmName.FULL).optimizer.param_groups[0]["params"].pop()


def _altered_optimizer_configuration(bundle) -> None:
    bundle.arm(ArmName.FULL).optimizer.param_groups[0]["lr"] = 0.006


def _optimizer_maximize_enabled(bundle) -> None:
    bundle.arm(ArmName.FULL).optimizer.param_groups[0]["maximize"] = True


def _optimizer_amsgrad_enabled(bundle) -> None:
    bundle.arm(ArmName.FULL).optimizer.param_groups[0]["amsgrad"] = True


def _optimizer_decoupled_weight_decay_enabled(bundle) -> None:
    bundle.arm(ArmName.FULL).optimizer.param_groups[0][
        "decoupled_weight_decay"
    ] = True


@pytest.mark.parametrize(
    "fault",
    (
        _unintended_parameter_mutation,
        _mismatched_graph_edge_weight,
        _altered_graph_endpoint,
        _different_initialization,
        _nonzero_b_projection,
        _unintended_b_graph_to_logit_path,
        _active_c_relation_edge,
        _disabled_c_cue_path,
        _altered_round_count,
        _altered_step_size,
        _altered_dendrite_activation,
        _altered_layer_norm_epsilon,
        _altered_stage_local_configuration,
        _unexpected_optimizer_group_change,
        _altered_optimizer_configuration,
        _optimizer_maximize_enabled,
        _optimizer_amsgrad_enabled,
        _optimizer_decoupled_weight_decay_enabled,
    ),
    ids=(
        "unintended-parameter",
        "edge-weight",
        "edge-endpoint",
        "different-initialization",
        "nonzero-b-projection",
        "b-graph-logit-path",
        "active-c-edge",
        "disabled-c-cue",
        "round-count",
        "step-size",
        "dendrite-activation",
        "layernorm-epsilon",
        "stage-local-config",
        "optimizer-membership",
        "optimizer-configuration",
        "optimizer-maximize",
        "optimizer-amsgrad",
        "optimizer-decoupled-weight-decay",
    ),
)
def test_intervention_audit_rejects_every_unregistered_difference(fault) -> None:
    bundle = construct_registered_arms(101)
    fault(bundle)
    with pytest.raises(InterventionAuditError):
        audit_arm_bundle(bundle)
