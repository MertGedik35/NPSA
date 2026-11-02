from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from npsa.experiments.mreh_isolation import (
    DatasetValidationError,
    audit_session_store,
    audit_store_snapshot,
)
from npsa.kia import StoreSnapshot

from kia_helpers import (
    BLOCK_SIZE,
    ENCODER_VERSION,
    append_record,
    make_module,
    make_store,
)


def test_store_audit_accepts_exact_append_only_snapshot() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    append_record(module, store)
    report = audit_session_store(
        store,
        expected_session_id="session-a",
        expected_encoder_version=ENCODER_VERSION,
    )
    assert report.store_version == 2
    assert report.chunk_spans == ((0, 1, 4), (1, 5, 8))


def test_staged_current_block_is_invisible_until_publication() -> None:
    module = make_module()
    store = make_store(module)
    hidden = torch.randn(BLOCK_SIZE, 5, dtype=torch.float64)
    key, summary = module.encode_completed_block(hidden)
    staged = store.stage_chunk(
        base_version=0,
        chunk_id=0,
        token_start=1,
        token_end=BLOCK_SIZE,
        token_ids=torch.arange(1, BLOCK_SIZE + 1, dtype=torch.int64),
        tokenizer_version="tokenizer-v1",
        source_id="source-0",
        key=key,
        summary=summary,
    )
    before = audit_session_store(
        store,
        expected_session_id="session-a",
        expected_encoder_version=ENCODER_VERSION,
    )
    assert before.store_version == 0
    assert before.chunk_spans == ()
    store.publish(staged)
    after = audit_session_store(
        store,
        expected_session_id="session-a",
        expected_encoder_version=ENCODER_VERSION,
    )
    assert after.store_version == 1


def test_store_audit_rejects_corrupt_hash_cross_session_and_stale_encoder() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)

    corrupt_tokens = snapshot.records[0].token_ids.clone()
    corrupt_tokens[0] += 1
    corrupt = StoreSnapshot(
        snapshot.root,
        (replace(snapshot.records[0], token_ids=corrupt_tokens),),
    )
    with pytest.raises(DatasetValidationError, match="integrity"):
        audit_store_snapshot(
            corrupt,
            expected_session_id="session-a",
            expected_encoder_version=ENCODER_VERSION,
            routing_block_size=BLOCK_SIZE,
        )
    with pytest.raises(DatasetValidationError, match="another session"):
        audit_store_snapshot(
            snapshot,
            expected_session_id="session-b",
            expected_encoder_version=ENCODER_VERSION,
            routing_block_size=BLOCK_SIZE,
        )
    with pytest.raises(DatasetValidationError, match="stale encoder"):
        audit_store_snapshot(
            snapshot,
            expected_session_id="session-a",
            expected_encoder_version="encoder-v2",
            routing_block_size=BLOCK_SIZE,
        )


def test_store_audit_rejects_root_index_payload_span_mismatch() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    bad_spans = snapshot.root.token_span.clone()
    bad_spans[0, 0] = 2
    inconsistent = StoreSnapshot(
        replace(snapshot.root, token_span=bad_spans), snapshot.records
    )
    with pytest.raises(DatasetValidationError, match="integrity"):
        audit_store_snapshot(
            inconsistent,
            expected_session_id="session-a",
            expected_encoder_version=ENCODER_VERSION,
            routing_block_size=BLOCK_SIZE,
        )


def test_historical_snapshot_remains_immutable_and_visibility_clock_fails_closed() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    historical = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    append_record(module, store)

    report = audit_store_snapshot(
        historical,
        expected_session_id="session-a",
        expected_encoder_version=ENCODER_VERSION,
        routing_block_size=BLOCK_SIZE,
        expected_store_version=1,
    )
    assert report.chunk_spans == ((0, 1, 4),)

    latest = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    with pytest.raises(DatasetValidationError, match="store version is stale"):
        audit_store_snapshot(
            latest,
            expected_session_id="session-a",
            expected_encoder_version=ENCODER_VERSION,
            routing_block_size=BLOCK_SIZE,
            expected_store_version=1,
        )
