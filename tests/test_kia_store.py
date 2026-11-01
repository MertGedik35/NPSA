from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from npsa.kia import (
    ChunkRecord,
    RecordIntegrityError,
    RecordNotFoundError,
    StoreSnapshot,
    StoreVersionError,
    absolute_block_spans,
    create_chunk_record,
)

from kia_helpers import (
    BLOCK_SIZE,
    ENCODER_VERSION,
    MODEL_DIM,
    ROUTE_DIM,
    SUMMARY_DIM,
    append_record,
    make_module,
    make_store,
)


def _recreate_record(record: ChunkRecord, **overrides: object) -> ChunkRecord:
    fields: dict[str, object] = {
        "chunk_id": record.chunk_id,
        "session_id": record.session_id,
        "token_start": record.token_start,
        "token_end": record.token_end,
        "token_ids": record.token_ids,
        "tokenizer_version": record.tokenizer_version,
        "source_id": record.source_id,
        "source_byte_start": record.source_byte_start,
        "source_byte_end": record.source_byte_end,
        "source_bytes": record.source_bytes,
        "store_version": record.store_version,
        "encoder_version": record.encoder_version,
        "key": record.key,
        "summary": record.summary,
    }
    fields.update(overrides)
    return create_chunk_record(**fields)  # type: ignore[arg-type]


def test_exact_record_preserves_registered_span_hash_and_token_payload() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    record = snapshot.get_record(
        0,
        expected_store_version=1,
        expected_encoder_version=ENCODER_VERSION,
    )
    record.validate()
    assert (record.token_start, record.token_end) == (1, BLOCK_SIZE)
    assert record.token_ids.tolist() == list(range(1, BLOCK_SIZE + 1))
    assert len(record.content_hash) == 32
    assert record.token_exact is True
    assert record.byte_exact is False


def test_missing_corrupt_and_stale_records_fail_closed() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    with pytest.raises(RecordNotFoundError, match="invalid chunk address"):
        snapshot.get_record(99)
    with pytest.raises(StoreVersionError, match="stale store snapshot"):
        snapshot.get_record(0, expected_store_version=0)
    with pytest.raises(StoreVersionError, match="stale encoder"):
        snapshot.get_record(0, expected_encoder_version="encoder-v0")

    corrupted_ids = snapshot.records[0].token_ids.clone()
    corrupted_ids[0] += 1
    corrupted = replace(snapshot.records[0], token_ids=corrupted_ids)
    corrupt_snapshot = StoreSnapshot(snapshot.root, (corrupted,))
    with pytest.raises(RecordIntegrityError, match="content hash mismatch"):
        corrupt_snapshot.get_record(0)


def test_staging_is_invisible_until_atomic_next_version_publication() -> None:
    module = make_module()
    store = make_store(module)
    old = store.snapshot(expected_encoder_version=ENCODER_VERSION)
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
    assert old.root.chunk_count == 0
    assert store.snapshot(expected_encoder_version=ENCODER_VERSION).root.chunk_count == 0
    with pytest.raises(RecordNotFoundError):
        old.get_record(0)

    new = store.publish(staged)
    assert old.root.store_version == 0
    assert old.root.chunk_count == 0
    assert new.root.store_version == 1
    assert new.get_record(0).token_ids.tolist() == list(range(1, BLOCK_SIZE + 1))


def test_atomic_publish_rejects_stale_stage_and_mixed_root_payload_versions() -> None:
    module = make_module()
    store = make_store(module)
    hidden = torch.randn(BLOCK_SIZE, 5, dtype=torch.float64)
    key, summary = module.encode_completed_block(hidden)
    stale = store.stage_chunk(
        base_version=0,
        chunk_id=0,
        token_start=1,
        token_end=BLOCK_SIZE,
        token_ids=torch.arange(1, BLOCK_SIZE + 1, dtype=torch.int64),
        tokenizer_version="tokenizer-v1",
        source_id="source",
        key=key,
        summary=summary,
    )
    append_record(module, store)
    with pytest.raises(StoreVersionError, match="stale staged"):
        store.publish(stale)

    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    wrong_versions = snapshot.root.record_store_version.clone()
    wrong_versions[0] += 10
    mixed = StoreSnapshot(replace(snapshot.root, record_store_version=wrong_versions), snapshot.records)
    with pytest.raises(StoreVersionError, match="root metadata"):
        mixed.validate()
    with pytest.raises(StoreVersionError, match="payload version"):
        mixed.get_record(0)


def test_actual_record_read_rejects_older_root_and_different_session() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)

    older_root = StoreSnapshot(
        replace(snapshot.root, store_version=0), snapshot.records
    )
    with pytest.raises(StoreVersionError, match="publication count"):
        older_root.get_record(0, expected_store_version=0)

    wrong_session = StoreSnapshot(
        replace(snapshot.root, session_id="different-session"), snapshot.records
    )
    with pytest.raises(StoreVersionError, match="session IDs differ"):
        wrong_session.get_record(0)


@pytest.mark.parametrize(
    "replacement",
    [
        {"chunk_id": 1},
        {"token_start": 2, "token_end": BLOCK_SIZE + 1},
    ],
)
def test_actual_record_read_rejects_chunk_id_and_token_span_mismatch(
    replacement: dict[str, object],
) -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    inconsistent = StoreSnapshot(
        snapshot.root,
        (_recreate_record(snapshot.records[0], **replacement),),
    )
    with pytest.raises(StoreVersionError, match="append-only|metadata"):
        inconsistent.get_record(0)


def test_snapshot_rejects_inconsistent_record_publication_sequence() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    second = _recreate_record(snapshot.records[1], store_version=1)
    index_versions = snapshot.root.record_store_version.clone()
    index_versions[1] = 1
    inconsistent = StoreSnapshot(
        replace(snapshot.root, record_store_version=index_versions),
        (snapshot.records[0], second),
    )
    with pytest.raises(StoreVersionError, match="append-only publication sequence"):
        inconsistent.validate()


@pytest.mark.parametrize("k", [1, 0])
def test_read_block_rejects_invalid_snapshot_before_routing_or_root_only_context(
    k: int,
) -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    invalid = StoreSnapshot(
        replace(snapshot.root, store_version=0), snapshot.records
    )
    hidden = torch.randn(2, MODEL_DIM, dtype=torch.float64)
    with pytest.raises(StoreVersionError, match="publication count"):
        module.read_block(
            invalid,
            hidden,
            expected_encoder_version=ENCODER_VERSION,
            width=1,
            k=k,
            execution_chunk_size=2,
        )


def test_historical_snapshot_remains_readable_after_later_publication() -> None:
    module = make_module()
    store = make_store(module)
    append_record(module, store)
    historical = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    append_record(module, store)

    record = historical.get_record(0, expected_store_version=1)
    assert record.store_version == 1
    result = module.read_block(
        historical,
        torch.randn(2, MODEL_DIM, dtype=torch.float64),
        expected_encoder_version=ENCODER_VERSION,
        width=1,
        k=1,
        execution_chunk_size=1,
    )
    assert result.snapshot_version == 1
    assert result.shortlist_ids.tolist() == [0]


def test_empty_root_shapes_running_mean_and_encoder_version_are_coherent() -> None:
    module = make_module()
    store = make_store(module)
    empty = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    assert empty.root.store_key.shape == (0, ROUTE_DIM)
    assert empty.root.chunk_summary.shape == (0, SUMMARY_DIM)
    torch.testing.assert_close(empty.root.root_summary, module.empty_summary)
    append_record(module, store)
    append_record(module, store)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    expected = torch.stack([record.summary for record in snapshot.records]).mean(0)
    torch.testing.assert_close(snapshot.root.root_summary, expected, rtol=0, atol=0)
    with pytest.raises(StoreVersionError, match="stale encoder"):
        store.snapshot(expected_encoder_version="encoder-v2")


def test_absolute_partitions_and_short_final_block_are_exact() -> None:
    assert absolute_block_spans(10, BLOCK_SIZE) == ((1, 4), (5, 8), (9, 10))
    module = make_module()
    store = make_store(module)
    append_record(module, store, token_count=3)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    key, summary = module.encode_completed_block(
        torch.randn(BLOCK_SIZE, 5, dtype=torch.float64)
    )
    with pytest.raises(RecordIntegrityError, match="short final routing block"):
        store.stage_chunk(
            base_version=snapshot.root.store_version,
            chunk_id=1,
            token_start=5,
            token_end=8,
            token_ids=torch.tensor([5, 6, 7, 8], dtype=torch.int64),
            tokenizer_version="tokenizer-v1",
            source_id="after-final",
            key=key,
            summary=summary,
        )
    boundary_store = make_store(module, session_id="boundary-session")
    append_record(module, boundary_store)
    boundary_snapshot = boundary_store.snapshot(
        expected_encoder_version=ENCODER_VERSION
    )
    with pytest.raises(RecordIntegrityError, match="absolute routing boundary"):
        boundary_store.stage_chunk(
            base_version=boundary_snapshot.root.store_version,
            chunk_id=1,
            token_start=6,
            token_end=8,
            token_ids=torch.tensor([6, 7, 8], dtype=torch.int64),
            tokenizer_version="tokenizer-v1",
            source_id="bad",
            key=torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
            summary=torch.ones(SUMMARY_DIM, dtype=torch.float64),
        )

@pytest.mark.parametrize(
    ("key", "summary", "message"),
    [
        (
            torch.ones(ROUTE_DIM + 1, dtype=torch.float64),
            torch.ones(SUMMARY_DIM, dtype=torch.float64),
            "key must have shape",
        ),
        (
            torch.ones(ROUTE_DIM, dtype=torch.float64),
            torch.ones(SUMMARY_DIM + 1, dtype=torch.float64),
            "summary must have shape",
        ),
        (
            torch.ones(ROUTE_DIM, dtype=torch.float32),
            torch.ones(SUMMARY_DIM, dtype=torch.float64),
            "dtype must match",
        ),
        (
            torch.ones(ROUTE_DIM, dtype=torch.float64),
            torch.ones(SUMMARY_DIM, dtype=torch.float64),
            "unit-normalized",
        ),
    ],
)
def test_store_rejects_incoherent_key_and_summary_tensors(
    key: torch.Tensor, summary: torch.Tensor, message: str
) -> None:
    module = make_module()
    store = make_store(module)
    with pytest.raises(RecordIntegrityError, match=message):
        store.stage_chunk(
            base_version=0,
            chunk_id=0,
            token_start=1,
            token_end=BLOCK_SIZE,
            token_ids=torch.arange(1, BLOCK_SIZE + 1, dtype=torch.int64),
            tokenizer_version="tokenizer-v1",
            source_id="source",
            key=key,
            summary=summary,
        )


def test_byte_exact_source_and_mandatory_identifiers_are_explicit() -> None:
    record = create_chunk_record(
        chunk_id=0,
        session_id="session",
        token_start=1,
        token_end=2,
        token_ids=torch.tensor([7, 8], dtype=torch.int64),
        tokenizer_version="tokenizer-v1",
        source_id="source",
        source_byte_start=10,
        source_byte_end=13,
        source_bytes=b"abc",
        store_version=1,
        encoder_version=ENCODER_VERSION,
        key=torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        summary=torch.ones(SUMMARY_DIM, dtype=torch.float64),
    )
    assert record.byte_exact is True
    assert record.source_bytes == b"abc"
    with pytest.raises(RecordIntegrityError, match="identifiers"):
        create_chunk_record(
            chunk_id=0,
            session_id="session",
            token_start=1,
            token_end=1,
            token_ids=torch.tensor([7], dtype=torch.int64),
            tokenizer_version="",
            source_id="source",
            source_byte_start=None,
            source_byte_end=None,
            source_bytes=None,
            store_version=1,
            encoder_version=ENCODER_VERSION,
            key=torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
            summary=torch.ones(SUMMARY_DIM, dtype=torch.float64),
        )
