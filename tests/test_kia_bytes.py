from __future__ import annotations

import torch

from npsa.kia import tensor_nbytes

from kia_helpers import ENCODER_VERSION, MODEL_DIM, make_module, populated_store


def _text_nbytes(value: str) -> int:
    return 8 + len(value.encode("utf-8"))


def test_access_byte_counters_match_independent_tensor_and_serialized_counts() -> None:
    module = make_module()
    store = populated_store(module, 3)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    hidden = torch.randn(4, MODEL_DIM, dtype=torch.float64)
    result = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=2,
        k=1,
        execution_chunk_size=3,
    )
    root = snapshot.root
    expected_block_index = (
        16
        + _text_nbytes(root.session_id)
        + _text_nbytes(root.encoder_version)
        + tensor_nbytes(root.store_key)
        + tensor_nbytes(root.chunk_ids)
    )
    shortlist_rows = result.shortlist_ids.numel()
    expected_token_index = hidden.shape[0] * (
        shortlist_rows * root.store_key.shape[-1] * root.store_key.element_size()
        + shortlist_rows * 8
    )
    expected_record_index = 0
    expected_chunk_summary = 0
    expected_payload = 0
    for chunk_id in result.selected_chunk_ids.flatten().tolist():
        record = snapshot.get_record(chunk_id)
        payload = tensor_nbytes(record.token_ids) + (
            0 if record.source_bytes is None else len(record.source_bytes)
        )
        summary = tensor_nbytes(record.summary)
        expected_record_index += record.record_nbytes - payload - summary
        expected_chunk_summary += summary
        expected_payload += payload
    expected_root_summary = (hidden.shape[0] + 1) * tensor_nbytes(root.root_summary)

    count = result.access_bytes
    assert count.block_index_bytes == expected_block_index
    assert count.token_index_bytes == expected_token_index
    assert count.record_index_bytes == expected_record_index
    assert count.root_summary_bytes == expected_root_summary
    assert count.chunk_summary_bytes == expected_chunk_summary
    assert count.payload_bytes == expected_payload
    assert count.index_bytes == expected_block_index + expected_token_index + expected_record_index
    assert count.summary_bytes == expected_root_summary + expected_chunk_summary
    assert count.access_bytes == count.index_bytes + count.summary_bytes + count.payload_bytes


def test_logical_reads_are_counted_even_when_the_same_payload_is_reused() -> None:
    module = make_module()
    store = populated_store(module, 1)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    result = module.read_block(
        snapshot,
        torch.randn(3, MODEL_DIM, dtype=torch.float64),
        expected_encoder_version=ENCODER_VERSION,
        width=1,
        k=1,
        execution_chunk_size=3,
    )
    one_payload = tensor_nbytes(snapshot.records[0].token_ids)
    assert result.access_bytes.payload_bytes == 3 * one_payload
