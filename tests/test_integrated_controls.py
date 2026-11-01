"""Direct integrated controls not covered by isolated subsystem tests."""

from __future__ import annotations

import torch

from integrated_helpers import make_integrated_model


def test_k_zero_is_validated_root_only_for_both_stages() -> None:
    model = make_integrated_model(block_size=2, width=3, k=0)
    output = model(torch.tensor([[1, 2, 3, 4, 5]]), encoder_version="k0-v1")
    for block in output.session_traces[0].blocks:
        assert block.prepared.root_only
        assert block.prepared.shortlist_ids.numel() == 0
        assert block.prepared.access_bytes.payload_bytes == 0
        for read in block.stage_reads:
            assert read.selected_chunk_ids.shape[-1] == 0
            assert read.access_bytes.payload_bytes == 0


def test_w_equals_n_and_k_equals_n_matches_full_policy_end_to_end() -> None:
    model = make_integrated_model(block_size=2, width=3, k=3)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    kia = model(tokens, encoder_version="full-v1", session_ids=("kia",), policy="kia")
    full = model(tokens, encoder_version="full-v1", session_ids=("full",), policy="full")

    torch.testing.assert_close(kia.logits, full.logits, rtol=0, atol=0)
    for left, right in zip(
        kia.session_traces[0].blocks, full.session_traces[0].blocks, strict=True
    ):
        assert torch.equal(left.prepared.shortlist_ids, right.prepared.shortlist_ids)
        for read_left, read_right in zip(left.stage_reads, right.stage_reads, strict=True):
            assert torch.equal(
                read_left.selected_chunk_ids, read_right.selected_chunk_ids
            )
            torch.testing.assert_close(read_left.context_read, read_right.context_read)


def test_stage_states_start_zero_and_carry_across_blocks_independently() -> None:
    model = make_integrated_model(block_size=2)
    output = model(torch.tensor([[1, 2, 3, 4]]), encoder_version="carry-v1")
    first, second = output.session_traces[0].blocks

    for initial in first.stage_initial_states:
        assert torch.equal(initial.fast_memory, torch.zeros_like(initial.fast_memory))
        assert torch.equal(initial.scan_state, torch.zeros_like(initial.scan_state))
    for stage_index in range(2):
        previous = first.stage_final_states[stage_index]
        carried = second.stage_initial_states[stage_index]
        assert torch.equal(previous.fast_memory, carried.fast_memory)
        assert torch.equal(previous.scan_state, carried.scan_state)
        assert bool((carried.fast_memory.abs() > 0).any())
        assert bool((carried.scan_state.abs() > 0).any())
    assert first.stage_final_states[0].fast_memory.data_ptr() != first.stage_final_states[1].fast_memory.data_ptr()


def test_batch_sessions_match_independent_single_session_forwards() -> None:
    model = make_integrated_model(block_size=2)
    tokens = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    batch = model(tokens, encoder_version="batch-v1", session_ids=("a", "b"))
    first = model(tokens[:1], encoder_version="batch-v1", session_ids=("first",))
    second = model(tokens[1:], encoder_version="batch-v1", session_ids=("second",))

    torch.testing.assert_close(batch.logits[0], first.logits[0], rtol=0, atol=0)
    torch.testing.assert_close(batch.logits[1], second.logits[0], rtol=0, atol=0)
    assert batch.session_traces[0].session_id == "a"
    assert batch.session_traces[1].session_id == "b"


def test_integrated_graph_states_match_direct_fixed_round_reference() -> None:
    model = make_integrated_model(block_size=2)
    output = model(torch.tensor([[1, 2, 3, 4]]), encoder_version="graph-v1")
    hidden = output.pre_fusion_hidden
    initial = {
        name: model.relational_initial[name](hidden)
        for name in model.mreh.graph.node_order
    }
    cues = {
        name: model.relational_cue[name](hidden)
        for name in model.mreh.graph.observed_node_order
    }
    direct = model.mreh(initial, cues)
    assert isinstance(direct, dict)
    for name in model.mreh.graph.node_order:
        torch.testing.assert_close(output.graph_states[name], direct[name])

