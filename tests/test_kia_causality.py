from __future__ import annotations

import torch

from npsa.kia import run_kia_session

from kia_helpers import (
    BLOCK_SIZE,
    ENCODER_VERSION,
    MODEL_DIM,
    VOCAB_SIZE,
    make_module,
    make_store,
    populated_store,
)


def test_future_token_mutation_preserves_block_query_shortlist_and_earlier_reads() -> None:
    module = make_module()
    store = populated_store(module, 4)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    hidden = torch.randn(6, MODEL_DIM, dtype=torch.float64)
    previous = torch.randn(MODEL_DIM, dtype=torch.float64)
    reference = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=3,
        k=2,
        execution_chunk_size=4,
        previous_hidden=previous,
    )
    changed = hidden.clone()
    changed[3:] = 100.0 * torch.randn_like(changed[3:])
    actual = module.read_block(
        snapshot,
        changed,
        expected_encoder_version=ENCODER_VERSION,
        width=3,
        k=2,
        execution_chunk_size=2,
        previous_hidden=previous,
    )
    torch.testing.assert_close(actual.block_query, reference.block_query, rtol=0, atol=0)
    torch.testing.assert_close(actual.shortlist_ids, reference.shortlist_ids, rtol=0, atol=0)
    torch.testing.assert_close(actual.candidate_scores[:3], reference.candidate_scores[:3], rtol=0, atol=0)
    torch.testing.assert_close(actual.selected_chunk_ids[:3], reference.selected_chunk_ids[:3], rtol=0, atol=0)
    torch.testing.assert_close(actual.context_read[:3], reference.context_read[:3], rtol=0, atol=0)


def test_execution_chunk_size_does_not_redefine_routing_results() -> None:
    module = make_module()
    store = populated_store(module, 4)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    hidden = torch.randn(7, MODEL_DIM, dtype=torch.float64)
    results = [
        module.read_block(
            snapshot,
            hidden,
            expected_encoder_version=ENCODER_VERSION,
            width=3,
            k=2,
            execution_chunk_size=size,
        )
        for size in (1, 2, 7)
    ]
    for actual in results[1:]:
        for name in (
            "block_query",
            "block_scores",
            "shortlist_ids",
            "route_query",
            "candidate_scores",
            "selected_chunk_ids",
            "selected_scores",
            "selected_weights",
            "context_read",
        ):
            torch.testing.assert_close(getattr(actual, name), getattr(results[0], name), rtol=0, atol=0)
        assert actual.access_bytes == results[0].access_bytes


def test_session_clock_keeps_current_record_hidden_and_handles_short_final_block() -> None:
    module = make_module()
    tokens = torch.arange(10, dtype=torch.int64).remainder(VOCAB_SIZE)
    hidden = torch.randn(10, MODEL_DIM, dtype=torch.float64)
    execution = run_kia_session(
        module,
        make_store(module),
        tokens,
        hidden,
        encoder_version=ENCODER_VERSION,
        tokenizer_version="tokenizer-v1",
        source_id="source",
        width=8,
        k=1,
        execution_chunk_size=3,
    )
    assert [(b.token_start, b.token_end) for b in execution.blocks] == [
        (1, 4),
        (5, 8),
        (9, 10),
    ]
    assert execution.blocks[0].read.shortlist_ids.numel() == 0
    assert execution.blocks[1].read.shortlist_ids.tolist() == [0]
    assert 1 not in execution.blocks[1].read.shortlist_ids.tolist()
    assert set(execution.blocks[2].read.shortlist_ids.tolist()) == {0, 1}
    assert 2 not in execution.blocks[2].read.shortlist_ids.tolist()
    assert execution.final_store_version == 3


def test_full_session_execution_partition_invariance() -> None:
    tokens = torch.arange(11, dtype=torch.int64).remainder(VOCAB_SIZE)
    hidden = torch.randn(11, MODEL_DIM, dtype=torch.float64)
    module_a = make_module()
    module_b = make_module()
    run_a = run_kia_session(
        module_a,
        make_store(module_a, session_id="same"),
        tokens,
        hidden,
        encoder_version=ENCODER_VERSION,
        tokenizer_version="tokenizer-v1",
        source_id="source",
        width=3,
        k=2,
        execution_chunk_size=1,
    )
    run_b = run_kia_session(
        module_b,
        make_store(module_b, session_id="same"),
        tokens,
        hidden,
        encoder_version=ENCODER_VERSION,
        tokenizer_version="tokenizer-v1",
        source_id="source",
        width=3,
        k=2,
        execution_chunk_size=7,
    )
    torch.testing.assert_close(run_a.context_read, run_b.context_read, rtol=0, atol=0)
    for block_a, block_b in zip(run_a.blocks, run_b.blocks, strict=True):
        torch.testing.assert_close(block_a.read.shortlist_ids, block_b.read.shortlist_ids)
        torch.testing.assert_close(block_a.read.selected_chunk_ids, block_b.read.selected_chunk_ids)


def test_empty_session_preserves_the_published_store_version() -> None:
    module = make_module()
    store = populated_store(module, 2)
    execution = run_kia_session(
        module,
        store,
        torch.empty(0, dtype=torch.int64),
        torch.empty(0, MODEL_DIM, dtype=torch.float64),
        encoder_version=ENCODER_VERSION,
        tokenizer_version="tokenizer-v1",
        source_id="source",
        width=2,
        k=1,
        execution_chunk_size=1,
    )
    assert execution.blocks == ()
    assert execution.final_store_version == 2
