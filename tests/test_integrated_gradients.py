"""I4 complete selected continuous and finite-round MREH gradient paths."""

from __future__ import annotations

import torch

from integrated_helpers import make_integrated_model


def _nonzero(parameter: torch.Tensor) -> bool:
    return parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()) and bool(
        (parameter.grad.abs() > 0).any()
    )


def test_i4_gradients_reach_kia_mreh_and_late_fusion_maps() -> None:
    model = make_integrated_model(block_size=2, width=3, k=2, sparsity=0.0)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    output = model(tokens, encoder_version="gradient-v1")
    last = output.session_traces[0].blocks[-1]
    assert last.prepared.shortlist_ids.numel() >= 2
    assert last.stage_reads[0].selected_chunk_ids.shape[-1] == 2
    score_gap = (
        last.stage_reads[0].selected_scores[:, 0]
        - last.stage_reads[0].selected_scores[:, 1]
    ).abs()
    assert torch.all(score_gap > 1.0e-8)
    for selected in last.stage_reads[0].selected_chunk_ids:
        first = last.prepared.snapshot.get_record(int(selected[0]))
        second = last.prepared.snapshot.get_record(int(selected[1]))
        assert not torch.equal(first.token_ids, second.token_ids)

    loss = output.logits[:, -2:].square().mean()
    loss.backward()

    assert _nonzero(model.relational_output_projection.weight)
    assert _nonzero(model.relational_initial["root"].weight)
    assert _nonzero(model.relational_initial["part"].weight)
    assert _nonzero(model.relational_cue["root"].weight)
    assert _nonzero(model.relational_cue["part"].weight)
    assert _nonzero(model.mreh.graph.edge_predictors[0].weight)
    assert _nonzero(model.mreh.graph.edge_predictors[1].weight)
    assert _nonzero(model.kia.block_projection.weight)
    assert _nonzero(model.kia.token_projection.weight)
    assert _nonzero(model.kia.key_projection.weight)
    assert _nonzero(model.kia.summary_projection.weight)
    assert _nonzero(model.kia.root_projection.weight)
    assert _nonzero(model.kia.chunk_projection.weight)
    assert _nonzero(model.kia.token_embedding.weight)
    assert _nonzero(model.token_embedding.weight)
    assert _nonzero(model.position_embedding.weight)
    assert _nonzero(model.vocabulary_head.weight)
    for stage in model.stages:
        assert _nonzero(stage.fast_query.weight)
        assert _nonzero(stage.fast_key.weight)
        assert _nonzero(stage.fast_value.weight)
        assert _nonzero(stage.fast_gate.weight)
        assert _nonzero(stage.dendrite.weight_input)
        assert _nonzero(stage.dendrite.weight_read)
        assert _nonzero(stage.dendrite.weight_context)
        assert _nonzero(stage.dendrite.weight_output)
        assert _nonzero(stage.transition_projection.weight)
        assert _nonzero(stage.tau_raw)
        assert _nonzero(stage.interaction_raw)
        assert _nonzero(stage.output_projection.weight)


def test_no_grad_inference_matches_normal_forward() -> None:
    model = make_integrated_model(create_graph=False)
    tokens = torch.tensor([[2, 4, 6, 8]])
    normal = model(tokens, encoder_version="normal-v1", session_ids=("normal",))
    with torch.no_grad():
        inference = model(tokens, encoder_version="normal-v1", session_ids=("inference",))
    torch.testing.assert_close(normal.logits, inference.logits, rtol=1e-12, atol=1e-12)

