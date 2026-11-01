"""I2 end-to-end causal and execution-partition invariance."""

from __future__ import annotations

import torch

from integrated_helpers import make_integrated_model


def test_i2_future_mutation_leaves_earlier_outputs_and_routes_unchanged() -> None:
    model = make_integrated_model(block_size=2, width=3, k=2)
    original = torch.tensor([[1, 2, 3, 4, 5, 6]])
    mutated = original.clone()
    mutated[0, 4:] = torch.tensor([14, 15])

    first = model(original, encoder_version="causal-v1", session_ids=("first",))
    second = model(mutated, encoder_version="causal-v1", session_ids=("second",))

    torch.testing.assert_close(first.logits[:, :4], second.logits[:, :4], rtol=0, atol=0)
    for block_a, block_b in zip(
        first.session_traces[0].blocks[:2],
        second.session_traces[0].blocks[:2],
        strict=True,
    ):
        torch.testing.assert_close(block_a.prepared.block_query, block_b.prepared.block_query)
        assert torch.equal(block_a.prepared.shortlist_ids, block_b.prepared.shortlist_ids)
        for read_a, read_b in zip(block_a.stage_reads, block_b.stage_reads, strict=True):
            assert torch.equal(read_a.selected_chunk_ids, read_b.selected_chunk_ids)
            torch.testing.assert_close(read_a.context_read, read_b.context_read)


def test_i2_execution_partition_does_not_change_model_result_or_routes() -> None:
    model = make_integrated_model(block_size=3, width=3, k=2)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    one = model(
        tokens,
        encoder_version="partition-v1",
        session_ids=("one",),
        execution_chunk_size=1,
    )
    four = model(
        tokens,
        encoder_version="partition-v1",
        session_ids=("four",),
        execution_chunk_size=4,
    )

    torch.testing.assert_close(one.logits, four.logits, rtol=0, atol=0)
    torch.testing.assert_close(one.pre_fusion_hidden, four.pre_fusion_hidden, rtol=0, atol=0)
    for block_a, block_b in zip(
        one.session_traces[0].blocks,
        four.session_traces[0].blocks,
        strict=True,
    ):
        assert torch.equal(block_a.prepared.shortlist_ids, block_b.prepared.shortlist_ids)
        for read_a, read_b in zip(block_a.stage_reads, block_b.stage_reads, strict=True):
            assert torch.equal(read_a.selected_chunk_ids, read_b.selected_chunk_ids)
            torch.testing.assert_close(read_a.selected_weights, read_b.selected_weights)

