from __future__ import annotations

import pytest

from npsa.experiments.mreh_isolation.analysis_schema import (
    CorrectnessEvidence,
    EvidenceState,
    GateEvidence,
)
from npsa.experiments.mreh_isolation.card4_provisional_evidence import (
    CARD4_GATE,
    CARD4_PROVISIONAL_SCHEMA,
    CARD4_PROVISIONAL_SCHEMA_STATUS,
    Card4EvidenceState,
    aggregate_card4_states,
    assert_no_current_or_future_ids,
    assert_prefix_consistent_snapshot,
    assert_publication_order,
    attest_prepare_snapshot,
    build_block_attestation_after_publish,
    build_card4_provisional_evidence,
    missing_card4_provisional_evidence,
    refuse_correctness_evidence_production_pass_injection,
    reject_production_card4_pass,
    seal_snapshot_digest,
)
from npsa.experiments.mreh_isolation.schema import ContractValidationError
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    sha256_hex,
)
from npsa.experiments.mreh_isolation.validation import DatasetValidationError

from kia_helpers import BLOCK_SIZE, ENCODER_VERSION, append_record, make_module, make_store


def _attest_empty_then_one_block(module, store):
    prepare = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    payload, digest, hashes = attest_prepare_snapshot(
        prepare,
        block_index=0,
        expected_session_id="session-a",
        expected_encoder_version=ENCODER_VERSION,
        routing_block_size=BLOCK_SIZE,
        shortlist_ids=(),
        selected_chunk_ids=(),
    )
    append_record(module, store)
    published = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    block = build_block_attestation_after_publish(
        block_index=0,
        prepare_snapshot_payload=payload,
        prepare_snapshot_payload_sha256=digest,
        prepare_chunk_ids=(),
        shortlist_ids=(),
        selected_chunk_ids=(),
        exact_record_content_hashes=hashes,
        published_store_version=published.root.store_version,
    )
    return block, digest, payload


def test_schema_round_trip_and_canonical_bytes() -> None:
    module = make_module()
    store = make_store(module)
    block, _, payload = _attest_empty_then_one_block(module, store)
    assert canonical_json_bytes(block.prepare_snapshot_payload) == canonical_json_bytes(
        payload
    )
    assert block.prepare_snapshot_payload_sha256 == sha256_hex(
        canonical_json_bytes(payload)
    )
    evidence = build_card4_provisional_evidence(
        state=Card4EvidenceState.PASS,
        synthetic_fixture=True,
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        arm="A",
        paired_run_seed=101,
        blocks=(block,),
    )
    assert evidence.gate == CARD4_GATE
    assert evidence.schema == CARD4_PROVISIONAL_SCHEMA
    assert evidence.schema_status == CARD4_PROVISIONAL_SCHEMA_STATUS
    raw = evidence.canonical_bytes()
    assert raw == canonical_json_bytes(evidence.primitive())
    assert evidence.payload_sha256 == sha256_hex(
        canonical_json_bytes(evidence.payload_without_digests())
    )
    # E8-aligned provisional identity: artifact == payload; no wrapper hash.
    assert evidence.artifact_sha256 == evidence.payload_sha256


def test_digest_reconstruction_and_mutable_snapshot_aliasing() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    sealed = seal_snapshot_digest(snapshot)
    historical = sealed
    # Mutate live tensor alias after sealing. Re-seal must fail closed on integrity.
    snapshot.records[0].token_ids[0] = (
        int(snapshot.records[0].token_ids[0]) + 1
    ) % 128
    with pytest.raises(DatasetValidationError, match="integrity"):
        seal_snapshot_digest(snapshot)
    # Previously recorded digest identity is unchanged (copy-based seal).
    assert historical == sealed
    assert len(historical) == 64


def test_valid_historical_prefix_sequence() -> None:
    module = make_module()
    store = make_store(module)
    empty = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    assert_prefix_consistent_snapshot(
        empty,
        expected_block_index=0,
        expected_session_id="session-a",
        expected_encoder_version=ENCODER_VERSION,
        routing_block_size=BLOCK_SIZE,
    )
    append_record(module, store)
    after = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    assert_prefix_consistent_snapshot(
        after,
        expected_block_index=1,
        expected_session_id="session-a",
        expected_encoder_version=ENCODER_VERSION,
        routing_block_size=BLOCK_SIZE,
    )


def test_invalid_current_or_future_chunk_visibility() -> None:
    with pytest.raises(DatasetValidationError, match="current or future"):
        assert_no_current_or_future_ids((0, 1), block_index=1)
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    # Claiming an earlier block index against a later store version fails closed.
    with pytest.raises(DatasetValidationError, match="store version is stale"):
        assert_prefix_consistent_snapshot(
            snapshot,
            expected_block_index=1,
            expected_session_id="session-a",
            expected_encoder_version=ENCODER_VERSION,
            routing_block_size=BLOCK_SIZE,
        )
    # Force id-visibility failure independent of store_version match.
    assert_no_current_or_future_ids((0,), block_index=1)
    with pytest.raises(DatasetValidationError, match="current or future"):
        assert_no_current_or_future_ids((0, 2), block_index=2)


def test_wrong_session_or_encoder_version() -> None:
    module = make_module()
    store = make_store(module)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    with pytest.raises(DatasetValidationError, match="another session"):
        assert_prefix_consistent_snapshot(
            snapshot,
            expected_block_index=0,
            expected_session_id="session-b",
            expected_encoder_version=ENCODER_VERSION,
            routing_block_size=BLOCK_SIZE,
        )
    with pytest.raises(DatasetValidationError, match="stale encoder"):
        assert_prefix_consistent_snapshot(
            snapshot,
            expected_block_index=0,
            expected_session_id="session-a",
            expected_encoder_version="encoder-v2",
            routing_block_size=BLOCK_SIZE,
        )


def test_corrupted_record_contents_fail_seal() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    from dataclasses import replace

    from npsa.kia import StoreSnapshot

    corrupt_tokens = snapshot.records[0].token_ids.clone()
    corrupt_tokens[0] = (int(corrupt_tokens[0]) + 1) % 128
    corrupt = StoreSnapshot(
        snapshot.root,
        (replace(snapshot.records[0], token_ids=corrupt_tokens),),
    )
    with pytest.raises(DatasetValidationError, match="integrity"):
        seal_snapshot_digest(corrupt)


def test_publication_order_violations() -> None:
    with pytest.raises(DatasetValidationError, match="prepare store version"):
        assert_publication_order(
            prepare_store_version=1,
            published_store_version=2,
            block_index=0,
        )
    with pytest.raises(DatasetValidationError, match="publication did not advance"):
        assert_publication_order(
            prepare_store_version=0,
            published_store_version=0,
            block_index=0,
        )


def test_missing_evidence_and_fail_before_missing_aggregation() -> None:
    missing = missing_card4_provisional_evidence()
    assert missing.state is Card4EvidenceState.MISSING
    assert missing.artifact_sha256 is None
    assert aggregate_card4_states(
        (Card4EvidenceState.PASS, Card4EvidenceState.MISSING)
    ) is Card4EvidenceState.MISSING
    assert aggregate_card4_states(
        (Card4EvidenceState.MISSING, Card4EvidenceState.FAIL)
    ) is Card4EvidenceState.FAIL
    assert aggregate_card4_states(
        (Card4EvidenceState.PASS, Card4EvidenceState.PASS)
    ) is Card4EvidenceState.PASS
    assert aggregate_card4_states(()) is Card4EvidenceState.MISSING


def test_synthetic_provenance_preserved_and_production_pass_rejected() -> None:
    module = make_module()
    store = make_store(module)
    block, _, _ = _attest_empty_then_one_block(module, store)
    with pytest.raises(ContractValidationError, match="production Card 4 PASS"):
        build_card4_provisional_evidence(
            state=Card4EvidenceState.PASS,
            synthetic_fixture=False,
            session_id="session-a",
            encoder_version=ENCODER_VERSION,
            blocks=(block,),
        )
    synthetic = build_card4_provisional_evidence(
        state=Card4EvidenceState.PASS,
        synthetic_fixture=True,
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        blocks=(block,),
    )
    assert synthetic.synthetic_fixture is True
    reject_production_card4_pass(synthetic)
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        refuse_correctness_evidence_production_pass_injection()


def test_wp5_correctness_evidence_production_pass_firewall_intact() -> None:
    with pytest.raises(ContractValidationError, match="production PASS evidence is blocked"):
        CorrectnessEvidence(
            gates=tuple(
                GateEvidence(item.gate, EvidenceState.PASS, "a" * 64)
                for item in CorrectnessEvidence.missing().gates
            ),
            synthetic_fixture=False,
        )
    # Synthetic PASS still allowed on WP5 fixtures only.
    synthetic = CorrectnessEvidence.synthetic_all_pass()
    assert synthetic.synthetic_fixture is True
    assert synthetic.gates[3].gate == CARD4_GATE


def test_fail_evidence_requires_reasons_and_digest() -> None:
    evidence = build_card4_provisional_evidence(
        state=Card4EvidenceState.FAIL,
        synthetic_fixture=False,
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        failure_reasons=("unexpected current chunk id",),
    )
    assert evidence.state is Card4EvidenceState.FAIL
    assert evidence.artifact_sha256 is not None
    assert evidence.artifact_sha256 == evidence.payload_sha256
    with pytest.raises(ContractValidationError, match="failure_reasons"):
        build_card4_provisional_evidence(
            state=Card4EvidenceState.FAIL,
            synthetic_fixture=False,
            session_id="session-a",
            encoder_version=ENCODER_VERSION,
            failure_reasons=(),
        )


def test_digest_mismatch_rejected_on_construction() -> None:
    module = make_module()
    store = make_store(module)
    block, _, _ = _attest_empty_then_one_block(module, store)
    evidence = build_card4_provisional_evidence(
        state=Card4EvidenceState.PASS,
        synthetic_fixture=True,
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        blocks=(block,),
    )
    fields = {
        field: getattr(evidence, field) for field in evidence.__dataclass_fields__
    }
    with pytest.raises(ContractValidationError, match="payload_sha256"):
        type(evidence)(**{**fields, "payload_sha256": "b" * 64})
    with pytest.raises(ContractValidationError, match="artifact_sha256"):
        type(evidence)(**{**fields, "artifact_sha256": "c" * 64})


def test_sealed_payload_cross_binds_content_hashes() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    prepare = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    payload, digest, hashes = attest_prepare_snapshot(
        prepare,
        block_index=1,
        expected_session_id="session-a",
        expected_encoder_version=ENCODER_VERSION,
        routing_block_size=BLOCK_SIZE,
        shortlist_ids=(0,),
        selected_chunk_ids=(0,),
    )
    append_record(module, store)
    published = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    with pytest.raises(ContractValidationError, match="exact_record_content_hashes"):
        build_block_attestation_after_publish(
            block_index=1,
            prepare_snapshot_payload=payload,
            prepare_snapshot_payload_sha256=digest,
            prepare_chunk_ids=(0,),
            shortlist_ids=(0,),
            selected_chunk_ids=(0,),
            exact_record_content_hashes=("d" * 64,),
            published_store_version=published.root.store_version,
        )
    assert hashes == (payload["records"][0]["content_hash"],)


def test_cross_envelope_session_or_encoder_substitution_rejected() -> None:
    module = make_module()
    store = make_store(module)
    block, _, _ = _attest_empty_then_one_block(module, store)
    with pytest.raises(ContractValidationError, match="session_id disagrees"):
        build_card4_provisional_evidence(
            state=Card4EvidenceState.PASS,
            synthetic_fixture=True,
            session_id="session-b",
            encoder_version=ENCODER_VERSION,
            blocks=(block,),
        )
    with pytest.raises(ContractValidationError, match="encoder_version disagrees"):
        build_card4_provisional_evidence(
            state=Card4EvidenceState.PASS,
            synthetic_fixture=True,
            session_id="session-a",
            encoder_version="encoder-v2",
            blocks=(block,),
        )


def test_nested_payload_mutation_cannot_rewrite_sealed_evidence() -> None:
    module = make_module()
    store = make_store(module)
    prepare = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    payload, digest, hashes = attest_prepare_snapshot(
        prepare,
        block_index=0,
        expected_session_id="session-a",
        expected_encoder_version=ENCODER_VERSION,
        routing_block_size=BLOCK_SIZE,
        shortlist_ids=(),
        selected_chunk_ids=(),
    )
    append_record(module, store)
    published = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    block = build_block_attestation_after_publish(
        block_index=0,
        prepare_snapshot_payload=payload,
        prepare_snapshot_payload_sha256=digest,
        prepare_chunk_ids=(),
        shortlist_ids=(),
        selected_chunk_ids=(),
        exact_record_content_hashes=hashes,
        published_store_version=published.root.store_version,
    )
    evidence = build_card4_provisional_evidence(
        state=Card4EvidenceState.PASS,
        synthetic_fixture=True,
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        blocks=(block,),
    )
    before = evidence.canonical_bytes()
    # Mutate the original caller dictionary and nested lists.
    payload["session_id"] = "session-mutated"
    payload["chunk_ids"] = [99]
    payload["token_span"] = [[1, 2]]
    # Mutate primitive() return values (must be detached copies).
    exported_block = block.primitive()
    exported_block["prepare_snapshot_payload"]["session_id"] = "session-exported"
    exported_block["prepare_snapshot_payload"]["records"] = [{"tampered": True}]
    exported_evidence = evidence.primitive()
    exported_evidence["blocks"][0]["prepare_snapshot_payload"]["encoder_version"] = (
        "encoder-mutated"
    )
    exported_evidence["session_id"] = "session-exported-envelope"
    after = evidence.canonical_bytes()
    assert after == before
    assert evidence.payload_sha256 == sha256_hex(
        canonical_json_bytes(evidence.payload_without_digests())
    )
    assert evidence.artifact_sha256 == evidence.payload_sha256
    # MappingProxy freeze rejects in-place assignment on sealed payload.
    with pytest.raises(TypeError):
        block.prepare_snapshot_payload["session_id"] = "should-fail"  # type: ignore[index]


def test_synthetic_pass_cannot_be_presented_as_production() -> None:
    module = make_module()
    store = make_store(module)
    block, _, _ = _attest_empty_then_one_block(module, store)
    synthetic = build_card4_provisional_evidence(
        state=Card4EvidenceState.PASS,
        synthetic_fixture=True,
        session_id="session-a",
        encoder_version=ENCODER_VERSION,
        blocks=(block,),
    )
    fields = {
        field: getattr(synthetic, field) for field in synthetic.__dataclass_fields__
    }
    with pytest.raises(ContractValidationError, match="production Card 4 PASS"):
        type(synthetic)(**{**fields, "synthetic_fixture": False})
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        refuse_correctness_evidence_production_pass_injection()
