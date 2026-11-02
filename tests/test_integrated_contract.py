"""I0/I1/I3/I5 structural and clock tests for the first integrated model."""

from __future__ import annotations

import pytest
import torch

from integrated_helpers import make_integrated_model


def test_i0_shapes_depth_store_levels_and_graph_order() -> None:
    model = make_integrated_model()
    tokens = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
    output = model(tokens, encoder_version="shape-v1", session_ids=("a", "b"))

    assert len(model.stages) == 2
    assert [
        name
        for name, _ in model.named_parameters()
        if name == "kia.token_projection.weight"
    ] == ["kia.token_projection.weight"]
    for stage in model.stages:
        assert stage.fast_query.bias is None
        assert stage.fast_key.bias is None
        assert stage.fast_value.bias is None
        assert stage.fast_gate.bias is not None
    assert output.logits.shape == (2, 5, 17)
    assert output.pre_fusion_hidden.shape == (2, 5, 6)
    assert output.fused_hidden.shape == (2, 5, 6)
    assert tuple(output.graph_states) == model.mreh.graph.node_order
    assert output.graph_states["root"].shape == (2, 5, 3)
    assert output.graph_states["part"].shape == (2, 5, 2)
    assert all(trace.final_store_version == 3 for trace in output.session_traces)


def test_i1_snapshot_publication_and_shared_block_access() -> None:
    model = make_integrated_model(block_size=2, width=2, k=1)
    store = model.create_store(session_id="clock", encoder_version="clock-v1")
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    output = model(
        tokens,
        encoder_version="clock-v1",
        session_ids=("clock",),
        stores=(store,),
    )
    blocks = output.session_traces[0].blocks

    assert [(block.snapshot_version, block.published_version) for block in blocks] == [
        (0, 1),
        (1, 2),
        (2, 3),
    ]
    assert blocks[0].prepared.shortlist_ids.numel() == 0
    assert torch.equal(blocks[1].prepared.shortlist_ids, torch.tensor([0]))
    for block in blocks:
        assert block.stage_reads[0].block_query.data_ptr() == block.prepared.block_query.data_ptr()
        assert block.stage_reads[1].block_query.data_ptr() == block.prepared.block_query.data_ptr()
        expected = block.prepared.access_bytes.access_bytes
        expected += block.stage_reads[0].access_bytes.access_bytes
        expected += block.stage_reads[1].access_bytes.access_bytes
        assert block.access_bytes.access_bytes == expected

    snapshot = store.snapshot(expected_encoder_version="clock-v1")
    snapshot.validate()
    assert [record.token_ids.tolist() for record in snapshot.records] == [
        [1, 2],
        [3, 4],
        [5],
    ]


def test_stage_delta_memory_reads_before_first_write() -> None:
    model = make_integrated_model()
    stage = model.stages[0]
    hidden = torch.randn(2, 6, dtype=torch.float64)
    context = torch.randn(2, 5, dtype=torch.float64)
    root_summary = torch.randn(4, dtype=torch.float64)
    result = stage(hidden, context, root_summary, stage.initial_state(hidden))

    assert torch.equal(result.memory_read[0], torch.zeros_like(result.memory_read[0]))
    assert torch.all(result.transition > 0)
    assert torch.all(result.transition < 1.0 - model.config.transition_epsilon)
    assert result.coefficients.shape == (2, 4, 3)
    assert result.affine_bias.shape == (2, 4, 2)


def test_i3_zero_relational_projection_is_exact_unfused_control() -> None:
    model = make_integrated_model()
    with torch.no_grad():
        model.relational_output_projection.weight.zero_()
    output = model(torch.tensor([[1, 2, 3, 4]]), encoder_version="off-v1")

    assert torch.equal(output.fused_hidden, output.pre_fusion_hidden)
    assert torch.equal(output.logits, output.unfused_logits)


def test_i5_stale_encoder_store_fails_closed() -> None:
    model = make_integrated_model()
    store = model.create_store(session_id="stale", encoder_version="encoder-v1")
    with pytest.raises(Exception, match="stale encoder"):
        model(
            torch.tensor([[1, 2]]),
            encoder_version="encoder-v2",
            session_ids=("stale",),
            stores=(store,),
        )


def test_absolute_position_range_is_validated() -> None:
    model = make_integrated_model()
    tokens = torch.zeros(1, model.config.max_sequence_length + 1, dtype=torch.int64)
    with pytest.raises(ValueError, match="absolute position"):
        model(tokens, encoder_version="position-v1")

