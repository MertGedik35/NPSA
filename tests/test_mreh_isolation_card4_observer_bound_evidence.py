from __future__ import annotations

import pytest
import torch

from npsa.experiments.mreh_isolation.analysis_schema import (
    CorrectnessEvidence,
    EvidenceState,
    GateEvidence,
)
from npsa.experiments.mreh_isolation.card4_observer_bound_evidence import (
    Card4IntegratedEvidenceObserver,
    aggregate_card4_states,
    assert_observer_matches_session_trace,
    expected_block_indices_from_session_trace,
    refuse_correctness_evidence_production_pass_injection,
)
from npsa.experiments.mreh_isolation.card4_provisional_evidence import (
    CARD4_GATE,
    Card4EvidenceState,
    build_card4_provisional_evidence,
)
from npsa.experiments.mreh_isolation.schema import ContractValidationError
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    sha256_hex,
)

from integrated_helpers import make_integrated_model


ENCODER_VERSION = "encoder-v1"


def _expected_from_output(output) -> tuple[int, ...]:
    return expected_block_indices_from_session_trace(len(output.session_traces[0].blocks))


def _run_observed(*, synthetic_fixture: bool = True, arm: str | None = "A"):
    model = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    model.eval()
    tokens = torch.arange(8, dtype=torch.int64).unsqueeze(0) % 17
    store = model.create_store(session_id="session-a", encoder_version=ENCODER_VERSION)
    observer = Card4IntegratedEvidenceObserver(
        routing_block_size=model.config.routing_block_size,
        synthetic_fixture=synthetic_fixture,
        arm=arm,
        paired_run_seed=101 if arm is not None else None,
    )
    with torch.no_grad():
        output = model(
            tokens,
            encoder_version=ENCODER_VERSION,
            session_ids=("session-a",),
            stores=(store,),
            block_evidence_observer=observer,
        )
    return model, store, observer, output


def test_observer_captures_prepare_before_publish_and_publish_after() -> None:
    _, store, observer, output = _run_observed()
    expected = _expected_from_output(output)
    evidence = observer.materialize_provisional_evidence(
        expected_block_indices=expected
    )
    assert evidence.state is Card4EvidenceState.PASS
    assert evidence.synthetic_fixture is True
    assert len(evidence.blocks) == 4
    for block in evidence.blocks:
        assert block.prepare_store_version == block.block_index
        assert block.published_store_version == block.block_index + 1
        assert block.encode_source == "pre_fusion"
        assert int(block.prepare_snapshot_payload["store_version"]) == block.block_index
    assert store.snapshot(expected_encoder_version=ENCODER_VERSION).root.store_version == 4
    trace = output.session_traces[0]
    assert_observer_matches_session_trace(
        observer=observer,
        session_id="session-a",
        snapshot_versions=tuple(block.snapshot_version for block in trace.blocks),
        published_versions=tuple(block.published_version for block in trace.blocks),
    )


def test_encode_from_pre_fusion_is_observed() -> None:
    _, _, observer, _ = _run_observed()
    records = observer.observed_encode_records()
    assert records
    for record in records:
        assert record["encode_source"] == "pre_fusion"
        assert record["encode_input_is_pre_fusion"] is True
        assert record["encode_input_is_not_fused"] is True
        assert record["encode_input_tensor_id"] == record["pre_fusion_tensor_id"]
        assert record["encode_input_tensor_id"] != record["fused_tensor_id"]
        assert len(record["encode_input_digest"]) == 64


def test_disabled_observer_output_state_equivalence() -> None:
    model = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    model.eval()
    tokens = torch.arange(8, dtype=torch.int64).unsqueeze(0) % 17

    store_a = model.create_store(session_id="session-a", encoder_version=ENCODER_VERSION)
    with torch.no_grad():
        out_a = model(
            tokens,
            encoder_version=ENCODER_VERSION,
            session_ids=("session-a",),
            stores=(store_a,),
            block_evidence_observer=None,
        )

    model_b = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    model_b.eval()
    store_b = model_b.create_store(session_id="session-a", encoder_version=ENCODER_VERSION)
    observer = Card4IntegratedEvidenceObserver(
        routing_block_size=model_b.config.routing_block_size,
        synthetic_fixture=True,
    )
    with torch.no_grad():
        out_b = model_b(
            tokens,
            encoder_version=ENCODER_VERSION,
            session_ids=("session-a",),
            stores=(store_b,),
            block_evidence_observer=observer,
        )

    assert torch.equal(out_a.logits, out_b.logits)
    assert torch.equal(out_a.unfused_logits, out_b.unfused_logits)
    assert torch.equal(out_a.pre_fusion_hidden, out_b.pre_fusion_hidden)
    assert torch.equal(out_a.fused_hidden, out_b.fused_hidden)
    for name in out_a.graph_states:
        assert torch.equal(out_a.graph_states[name], out_b.graph_states[name])
    assert out_a.session_traces[0].final_store_version == (
        out_b.session_traces[0].final_store_version
    )
    snap_a = store_a.snapshot(expected_encoder_version=ENCODER_VERSION)
    snap_b = store_b.snapshot(expected_encoder_version=ENCODER_VERSION)
    assert snap_a.root.store_version == snap_b.root.store_version
    assert list(snap_a.root.chunk_ids.tolist()) == list(snap_b.root.chunk_ids.tolist())
    evidence = observer.materialize_provisional_evidence(
        expected_block_indices=_expected_from_output(out_b)
    )
    assert evidence.state is Card4EvidenceState.PASS


def test_current_future_visibility_and_wrong_identity_bindings() -> None:
    model = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    store = model.create_store(session_id="session-a", encoder_version=ENCODER_VERSION)
    observer = Card4IntegratedEvidenceObserver(
        routing_block_size=model.config.routing_block_size,
        synthetic_fixture=True,
    )
    snap = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    observer.observe_prepare(
        session_id="session-b",
        encoder_version=ENCODER_VERSION,
        block_index=0,
        chunk_id=0,
        snapshot=snap,
        shortlist_ids=(),
    )
    evidence = observer.materialize_provisional_evidence(expected_block_indices=(0,))
    assert evidence.state is Card4EvidenceState.FAIL
    assert any("prepare observation failed" in reason for reason in evidence.failure_reasons)

    observer2 = Card4IntegratedEvidenceObserver(
        routing_block_size=model.config.routing_block_size,
        synthetic_fixture=True,
    )
    observer2.observe_prepare(
        session_id="session-a",
        encoder_version="encoder-v2",
        block_index=0,
        chunk_id=0,
        snapshot=snap,
        shortlist_ids=(),
    )
    evidence2 = observer2.materialize_provisional_evidence(expected_block_indices=(0,))
    assert evidence2.state is Card4EvidenceState.FAIL

    observer3 = Card4IntegratedEvidenceObserver(
        routing_block_size=model.config.routing_block_size,
        synthetic_fixture=True,
    )
    observer3.observe_prepare(
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        block_index=0,
        chunk_id=0,
        snapshot=snap,
        shortlist_ids=(0,),
    )
    evidence3 = observer3.materialize_provisional_evidence(expected_block_indices=(0,))
    assert evidence3.state is Card4EvidenceState.FAIL


def test_encode_without_prepare_is_fail_not_missing() -> None:
    observer = Card4IntegratedEvidenceObserver(routing_block_size=2, synthetic_fixture=True)
    pre_fusion = torch.zeros((2, 6), dtype=torch.float64)
    fused = torch.ones((2, 6), dtype=torch.float64)
    observer.observe_encode(
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        block_index=0,
        chunk_id=0,
        selected_chunk_ids=(),
        encode_input=pre_fusion,
        pre_fusion_hidden=pre_fusion,
        fused_hidden=fused,
    )
    evidence = observer.materialize_provisional_evidence(expected_block_indices=())
    assert evidence.state is Card4EvidenceState.FAIL
    assert evidence.session_id == "session-a"
    assert evidence.encoder_version == ENCODER_VERSION
    assert any("encode observed without prepare" in reason for reason in evidence.failure_reasons)


def test_publish_without_prepare_is_fail_not_missing() -> None:
    model = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    store = model.create_store(session_id="session-a", encoder_version=ENCODER_VERSION)
    snap = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    observer = Card4IntegratedEvidenceObserver(
        routing_block_size=model.config.routing_block_size,
        synthetic_fixture=True,
    )
    observer.observe_publish(
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        block_index=0,
        chunk_id=0,
        published=snap,
    )
    evidence = observer.materialize_provisional_evidence(expected_block_indices=())
    assert evidence.state is Card4EvidenceState.FAIL
    assert evidence.session_id == "session-a"
    assert any("publish observed without prepare" in reason for reason in evidence.failure_reasons)


def test_publish_without_encode_and_duplicate_events_fail() -> None:
    model = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    store = model.create_store(session_id="session-a", encoder_version=ENCODER_VERSION)
    snap = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    observer = Card4IntegratedEvidenceObserver(
        routing_block_size=model.config.routing_block_size,
        synthetic_fixture=True,
    )
    observer.observe_prepare(
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        block_index=0,
        chunk_id=0,
        snapshot=snap,
        shortlist_ids=(),
    )
    observer.observe_publish(
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        block_index=0,
        chunk_id=0,
        published=snap,
    )
    evidence = observer.materialize_provisional_evidence(expected_block_indices=(0,))
    assert evidence.state is Card4EvidenceState.FAIL
    assert any("publish observed without encode" in reason for reason in evidence.failure_reasons)

    # Duplicate prepare must FAIL and must not erase the earlier prepare seal.
    observer.observe_prepare(
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        block_index=0,
        chunk_id=0,
        snapshot=snap,
        shortlist_ids=(),
    )
    evidence2 = observer.materialize_provisional_evidence(expected_block_indices=(0,))
    assert evidence2.state is Card4EvidenceState.FAIL
    assert any("duplicate prepare" in reason for reason in evidence2.failure_reasons)


def test_chunk_id_must_equal_block_index() -> None:
    model = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    store = model.create_store(session_id="session-a", encoder_version=ENCODER_VERSION)
    snap = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    observer = Card4IntegratedEvidenceObserver(
        routing_block_size=model.config.routing_block_size,
        synthetic_fixture=True,
    )
    observer.observe_prepare(
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        block_index=0,
        chunk_id=1,
        snapshot=snap,
        shortlist_ids=(),
    )
    evidence = observer.materialize_provisional_evidence(expected_block_indices=(0,))
    assert evidence.state is Card4EvidenceState.FAIL
    assert any("chunk_id must equal block_index" in reason for reason in evidence.failure_reasons)


def test_partial_observed_blocks_cannot_pass_without_expected_boundary() -> None:
    _, _, observer, output = _run_observed()
    # Declaring only a subset of the completed diagnostic session must FAIL.
    evidence = observer.materialize_provisional_evidence(expected_block_indices=(0, 1))
    assert evidence.state is Card4EvidenceState.FAIL
    assert any(
        "expected_block_indices include blocks without a complete observed chain"
        in reason
        or "observed complete blocks are not a subset" in reason
        for reason in evidence.failure_reasons
    )
    # Full explicit boundary from the executed session may PASS synthetically.
    full = observer.materialize_provisional_evidence(
        expected_block_indices=_expected_from_output(output)
    )
    assert full.state is Card4EvidenceState.PASS


def test_unused_observer_is_missing_while_failures_are_fail() -> None:
    unused = Card4IntegratedEvidenceObserver(routing_block_size=2, synthetic_fixture=True)
    missing = unused.materialize_provisional_evidence(expected_block_indices=())
    assert missing.state is Card4EvidenceState.MISSING
    assert not missing.failure_reasons

    failed = Card4IntegratedEvidenceObserver(routing_block_size=2, synthetic_fixture=True)
    failed.observe_encode(
        session_id="session-x",
        encoder_version="encoder-x",
        block_index=0,
        chunk_id=0,
        selected_chunk_ids=(),
        encode_input=torch.zeros(1, 2),
        pre_fusion_hidden=torch.zeros(1, 2),
        fused_hidden=torch.ones(1, 2),
    )
    evidence = failed.materialize_provisional_evidence(expected_block_indices=())
    assert evidence.state is Card4EvidenceState.FAIL
    assert evidence.failure_reasons


def test_encode_input_must_match_observed_pre_fusion_identity() -> None:
    model = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    store = model.create_store(session_id="session-a", encoder_version=ENCODER_VERSION)
    observer = Card4IntegratedEvidenceObserver(
        routing_block_size=model.config.routing_block_size,
        synthetic_fixture=True,
    )
    snap = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    observer.observe_prepare(
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        block_index=0,
        chunk_id=0,
        snapshot=snap,
        shortlist_ids=(),
    )
    pre_fusion = torch.zeros((2, 6), dtype=torch.float64)
    other = torch.zeros((2, 6), dtype=torch.float64)
    fused = torch.ones((2, 6), dtype=torch.float64)
    observer.observe_encode(
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        block_index=0,
        chunk_id=0,
        selected_chunk_ids=(),
        encode_input=other,
        pre_fusion_hidden=pre_fusion,
        fused_hidden=fused,
    )
    evidence = observer.materialize_provisional_evidence(expected_block_indices=(0,))
    assert evidence.state is Card4EvidenceState.FAIL
    assert any("does not match pre_fusion_hidden" in reason for reason in evidence.failure_reasons)


def test_tampering_after_observation_and_declared_mismatch() -> None:
    _, _, observer, output = _run_observed()
    evidence = observer.materialize_provisional_evidence(
        expected_block_indices=_expected_from_output(output)
    )
    before = evidence.canonical_bytes()
    exported = evidence.primitive()
    exported["blocks"][0]["prepare_snapshot_payload"]["session_id"] = "mutated"
    exported["blocks"][0]["published_store_version"] = 99
    assert evidence.canonical_bytes() == before

    with pytest.raises(ContractValidationError, match="publish store version"):
        assert_observer_matches_session_trace(
            observer=observer,
            session_id="session-a",
            snapshot_versions=tuple(
                block.snapshot_version for block in output.session_traces[0].blocks
            ),
            published_versions=tuple(
                block.published_version + 1 for block in output.session_traces[0].blocks
            ),
        )


def test_missing_arm_identity_stays_null_not_invented() -> None:
    _, _, observer, output = _run_observed(arm=None)
    evidence = observer.materialize_provisional_evidence(
        expected_block_indices=_expected_from_output(output)
    )
    assert evidence.state is Card4EvidenceState.PASS
    assert evidence.arm is None
    assert evidence.model_state_sha256 is None
    assert evidence.paired_run_seed is None


def test_fail_before_missing_and_synthetic_only_pass() -> None:
    assert aggregate_card4_states(
        (Card4EvidenceState.PASS, Card4EvidenceState.MISSING)
    ) is Card4EvidenceState.MISSING
    assert aggregate_card4_states(
        (Card4EvidenceState.MISSING, Card4EvidenceState.FAIL)
    ) is Card4EvidenceState.FAIL

    _, _, observer, output = _run_observed(synthetic_fixture=False)
    evidence = observer.materialize_provisional_evidence(
        expected_block_indices=_expected_from_output(output)
    )
    assert evidence.state is Card4EvidenceState.FAIL
    assert any("production Card 4 PASS unavailable" in reason for reason in evidence.failure_reasons)
    with pytest.raises(ContractValidationError, match="production Card 4 PASS"):
        build_card4_provisional_evidence(
            state=Card4EvidenceState.PASS,
            synthetic_fixture=False,
            session_id="session-a",
            encoder_version=ENCODER_VERSION,
            blocks=evidence.blocks,
        )


def test_production_pass_firewall_and_wp5_rejection() -> None:
    _, _, observer, output = _run_observed(synthetic_fixture=True)
    evidence = observer.materialize_provisional_evidence(
        expected_block_indices=_expected_from_output(output)
    )
    assert evidence.state is Card4EvidenceState.PASS
    fields = {name: getattr(evidence, name) for name in evidence.__dataclass_fields__}
    with pytest.raises(ContractValidationError, match="production Card 4 PASS"):
        type(evidence)(**{**fields, "synthetic_fixture": False})
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        refuse_correctness_evidence_production_pass_injection()
    with pytest.raises(ContractValidationError, match="production PASS evidence is blocked"):
        CorrectnessEvidence(
            gates=tuple(
                GateEvidence(item.gate, EvidenceState.PASS, "a" * 64)
                for item in CorrectnessEvidence.missing().gates
            ),
            synthetic_fixture=False,
        )
    assert CorrectnessEvidence.synthetic_all_pass().gates[3].gate == CARD4_GATE


def test_observer_bound_artifact_digest_reconstruction() -> None:
    _, _, observer, output = _run_observed()
    evidence = observer.materialize_provisional_evidence(
        expected_block_indices=_expected_from_output(output)
    )
    assert evidence.artifact_sha256 == evidence.payload_sha256
    assert evidence.payload_sha256 == sha256_hex(
        canonical_json_bytes(evidence.payload_without_digests())
    )
    payload_copy = evidence.blocks[0].primitive()["prepare_snapshot_payload"]
    payload_copy["session_id"] = "tampered"
    assert evidence.blocks[0].prepare_snapshot_payload_sha256 == sha256_hex(
        canonical_json_bytes(evidence.blocks[0].prepare_snapshot_payload)
    )
    assert evidence.blocks[0].prepare_snapshot_payload["session_id"] == "session-a"
