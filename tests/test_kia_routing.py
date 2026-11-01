from __future__ import annotations

import torch

from npsa.kia import stable_topk

from kia_helpers import (
    CONTEXT_DIM,
    ENCODER_VERSION,
    MODEL_DIM,
    append_record,
    make_module,
    make_store,
    populated_store,
)


def test_stable_topw_and_topk_break_duplicate_scores_by_ascending_chunk_id() -> None:
    scores = torch.tensor([0.5, 1.0, 1.0, 0.5], dtype=torch.float64)
    ids = torch.tensor([9, 7, 3, 1], dtype=torch.int64)
    expected = torch.tensor([2, 1, 3, 0], dtype=torch.int64)
    for _ in range(10):
        torch.testing.assert_close(stable_topk(scores, ids, 4), expected, rtol=0, atol=0)

    module = make_module()
    store = make_store(module)
    tied_key = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    for index in range(3):
        append_record(
            module,
            store,
            key=tied_key,
            summary=torch.full((4,), float(index), dtype=torch.float64),
        )
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    hidden = torch.zeros(2, MODEL_DIM, dtype=torch.float64)
    first = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=2,
        k=2,
        execution_chunk_size=2,
    )
    second = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=2,
        k=2,
        execution_chunk_size=1,
    )
    assert first.shortlist_ids.tolist() == [0, 1]
    torch.testing.assert_close(first.selected_chunk_ids, second.selected_chunk_ids)


def test_selected_weights_are_softmax_of_final_scores_and_sum_to_one() -> None:
    module = make_module()
    store = populated_store(module, 4)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    hidden = torch.randn(5, MODEL_DIM, dtype=torch.float64)
    result = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=3,
        k=2,
        execution_chunk_size=3,
    )
    torch.testing.assert_close(
        result.selected_weights,
        torch.softmax(result.selected_scores, dim=-1),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        result.selected_weights.sum(-1),
        torch.ones(hidden.shape[0], dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )


def test_k_zero_is_root_only_for_empty_and_nonempty_stores() -> None:
    module = make_module()
    for store in (make_store(module, session_id="empty"), populated_store(module, 2)):
        snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
        hidden = torch.randn(3, MODEL_DIM, dtype=torch.float64)
        result = module.read_block(
            snapshot,
            hidden,
            expected_encoder_version=ENCODER_VERSION,
            width=2,
            k=0,
            execution_chunk_size=2,
        )
        expected = module.root_context(
            module.make_route_query(hidden), snapshot.root.root_summary.expand(3, -1)
        )
        assert result.context_read.shape == (3, CONTEXT_DIM)
        assert result.selected_chunk_ids.shape == (3, 0)
        assert result.access_bytes.payload_bytes == 0
        assert result.access_bytes.chunk_summary_bytes == 0
        torch.testing.assert_close(result.context_read, expected, rtol=0, atol=0)


def test_one_record_routes_and_returns_its_exact_identifier() -> None:
    module = make_module()
    store = populated_store(module, 1)
    result = module.read_block(
        store.snapshot(expected_encoder_version=ENCODER_VERSION),
        torch.randn(3, MODEL_DIM, dtype=torch.float64),
        expected_encoder_version=ENCODER_VERSION,
        width=4,
        k=4,
        execution_chunk_size=1,
    )
    assert result.shortlist_ids.tolist() == [0]
    assert result.selected_chunk_ids.tolist() == [[0], [0], [0]]
    torch.testing.assert_close(result.selected_weights, torch.ones(3, 1, dtype=torch.float64))
