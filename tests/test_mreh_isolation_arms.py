from __future__ import annotations

import pytest
import torch

from npsa.experiments.mreh_isolation import (
    REGISTERED_EDGE_ENDPOINTS,
    REGISTERED_PAIRED_SEEDS,
    ArmName,
    audit_arm_bundle,
    audit_integrated_causality,
    build_registered_optimizer,
    build_registered_reference,
    construct_registered_arms,
    fingerprint_model,
)


TOKENS = torch.arange(24, dtype=torch.int64).reshape(1, 24)


def _forward(model, session: str):
    return model(
        TOKENS,
        encoder_version="wp3-arm-forward-v1",
        session_ids=(session,),
    )


def _assert_route_evidence_equal(left, right) -> None:
    for left_block, right_block in zip(
        left.session_traces[0].blocks,
        right.session_traces[0].blocks,
        strict=True,
    ):
        torch.testing.assert_close(
            left_block.prepared.block_query,
            right_block.prepared.block_query,
            rtol=0,
            atol=0,
        )
        assert torch.equal(
            left_block.prepared.shortlist_ids,
            right_block.prepared.shortlist_ids,
        )
        for left_read, right_read in zip(
            left_block.stage_reads, right_block.stage_reads, strict=True
        ):
            assert torch.equal(
                left_read.selected_chunk_ids,
                right_read.selected_chunk_ids,
            )
            torch.testing.assert_close(
                left_read.context_read, right_read.context_read, rtol=0, atol=0
            )


def test_arm_a_exactly_reproduces_registered_integrated_reference() -> None:
    reference = build_registered_reference(101)
    bundle = construct_registered_arms(101)
    audit = audit_arm_bundle(bundle)
    expected = _forward(reference, "reference")
    actual = _forward(bundle.arm(ArmName.FULL).model, "arm-a")

    assert audit.state_difference_names == (
        (ArmName.GRAPH_OUTPUT_DISABLED, ("relational_output_projection.weight",)),
        (ArmName.RELATION_EDGES_DISABLED, ()),
    )
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.pre_fusion_hidden, expected.pre_fusion_hidden, rtol=0, atol=0
    )
    for name in reference.mreh.graph.node_order:
        torch.testing.assert_close(
            actual.graph_states[name], expected.graph_states[name], rtol=0, atol=0
        )
    _assert_route_evidence_equal(actual, expected)


def test_pairing_hashes_and_serialization_are_deterministic_and_sealed() -> None:
    first = construct_registered_arms(101)
    second = construct_registered_arms(101)
    audit_arm_bundle(first)
    audit_arm_bundle(second)
    assert first.pre_intervention == second.pre_intervention
    assert first.post_intervention == second.post_intervention
    assert len(set(first.pre_intervention.values())) == 1
    # Pairing remains exact within the current execution environment.


@pytest.mark.parametrize(
    ("phase", "arm", "field", "expected"),
    [
        ("pre_intervention", ArmName.FULL, "state_sha256",
         "3f4c736a8b924741ab80802bed6da3925368b4033aecc4a463d2dc09b1fcf786"),
        ("pre_intervention", ArmName.FULL, "configuration_sha256",
         "51bfddb4fa4ea059831d1f996471ebd0ae5b9dc5f21a436c0a1fde5c649712eb"),
        ("post_intervention", ArmName.GRAPH_OUTPUT_DISABLED, "state_sha256",
         "87eb52c53571a8f0cc8cb0e0e262a7c6d610c1ed2116d39c02061e7867133aa4"),
        ("post_intervention", ArmName.RELATION_EDGES_DISABLED, "configuration_sha256",
         "7b265154fe57caeb944e2cfd0ec4bdd760d352577e45532745ca56211dd299be"),
    ],
    ids=["initial-state", "initial-configuration", "graph-off-state", "relation-off-configuration"],
)
def test_historical_sealed_fingerprint(phase, arm, field, expected) -> None:
    bundle = construct_registered_arms(101)
    audit_arm_bundle(bundle)
    actual = getattr(getattr(bundle, phase)[arm], field)
    assert actual == expected, f"{phase}/{arm.value}/{field}: {actual} != {expected}"


def test_all_registered_seeds_build_and_unregistered_seed_fails_closed() -> None:
    hashes = {
        fingerprint_model(build_registered_reference(seed)).state_sha256
        for seed in REGISTERED_PAIRED_SEEDS
    }
    assert len(hashes) == len(REGISTERED_PAIRED_SEEDS)
    with pytest.raises(ValueError, match="not one of the ten registered seeds"):
        build_registered_reference(102)


def test_arm_b_is_exact_unfused_control_and_graph_output_independent() -> None:
    arm = construct_registered_arms(101).arm(ArmName.GRAPH_OUTPUT_DISABLED)
    before = _forward(arm.model, "b-before")
    assert torch.equal(before.fused_hidden, before.pre_fusion_hidden)
    assert torch.equal(before.logits, before.unfused_logits)
    assert not arm.model.relational_output_projection.weight.requires_grad
    assert torch.count_nonzero(arm.model.relational_output_projection.weight) == 0

    with torch.no_grad():
        for predictor in arm.model.mreh.graph.edge_predictors:
            predictor.weight.add_(0.25)
    after = _forward(arm.model, "b-after")
    assert torch.equal(after.logits, before.logits)
    assert any(
        not torch.equal(after.graph_states[name], before.graph_states[name])
        for name in arm.model.mreh.graph.node_order
    )


def test_all_arms_preserve_causal_routes_and_registered_boundaries() -> None:
    bundle = construct_registered_arms(101)
    outputs = {
        name: _forward(bundle.arm(name).model, f"route-{name.value}")
        for name in ArmName
    }
    for name in (ArmName.GRAPH_OUTPUT_DISABLED, ArmName.RELATION_EDGES_DISABLED):
        torch.testing.assert_close(
            outputs[name].pre_fusion_hidden,
            outputs[ArmName.FULL].pre_fusion_hidden,
            rtol=0,
            atol=0,
        )
        _assert_route_evidence_equal(outputs[name], outputs[ArmName.FULL])

    reports = {
        name: audit_integrated_causality(bundle.arm(name).model, TOKENS)
        for name in ArmName
    }
    assert len(set(reports.values())) == 1
    assert next(iter(reports.values())).block_spans == ((1, 8), (9, 16), (17, 24))


def test_registered_graph_endpoint_order_is_exact() -> None:
    model = build_registered_reference(101)
    assert tuple((edge.source, edge.target) for edge in model.mreh.graph.edges) == (
        REGISTERED_EDGE_ENDPOINTS
    )
    assert tuple(edge.weight for edge in model.mreh.graph.edges) == (0.5,) * 4


def test_optimizer_constructor_omits_options_unavailable_in_older_torch(
    monkeypatch,
) -> None:
    captured = {}

    def legacy_adam(parameters, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(torch.optim, "Adam", legacy_adam)
    build_registered_optimizer(build_registered_reference(101))
    assert "decoupled_weight_decay" not in captured
    assert captured["maximize"] is False
    assert captured["amsgrad"] is False
