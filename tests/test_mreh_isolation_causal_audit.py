from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from npsa.experiments.mreh_isolation import (
    DatasetValidationError,
    audit_integrated_causality,
)
from npsa.model import IntegratedConfig, IntegratedNPSA
from npsa.mreh import DenseMREHGraph, DenseMREHReference, EdgeSpec, NodeSpec

from mreh_isolation_helpers import sealed_episode


class _QueryLeakingModel(nn.Module):
    """Test double that leaks token 16 into the second source-block logits."""

    def __init__(self, reference: IntegratedNPSA) -> None:
        super().__init__()
        self.reference = reference
        self.config = reference.config

    def forward(self, token_ids, **kwargs):
        output = self.reference(token_ids, **kwargs)
        logits = output.logits.clone()
        logits[:, 8, 0] += token_ids[:, 16].to(logits.dtype)
        return replace(output, logits=logits)


def _model(*, block_size: int = 8) -> IntegratedNPSA:
    torch.manual_seed(9917)
    dtype = torch.float64
    nodes = (
        NodeSpec("root", state_dim=3, cue_dim=2, level=0),
        NodeSpec("part", state_dim=2, cue_dim=2, level=1),
    )
    graph = DenseMREHGraph(
        nodes,
        (EdgeSpec("root", "part", weight=0.7), EdgeSpec("part", "root", weight=0.5)),
        observation_maps={
            "root": nn.Linear(3, 2, bias=False, dtype=dtype),
            "part": nn.Linear(2, 2, bias=False, dtype=dtype),
        },
        edge_predictors=(
            nn.Linear(3, 2, bias=False, dtype=dtype),
            nn.Linear(2, 3, bias=False, dtype=dtype),
        ),
    )
    mreh = DenseMREHReference(
        graph,
        rounds=2,
        step_size=0.08,
        sparsity=0.0,
        create_graph=False,
    )
    config = IntegratedConfig(
        vocab_size=66,
        max_sequence_length=24,
        model_dim=6,
        fast_dim=4,
        value_dim=5,
        state_dim=4,
        route_dim=3,
        summary_dim=4,
        context_dim=5,
        dendrite_branches=2,
        dendrite_branch_dim=3,
        routing_block_size=block_size,
        shortlist_width=2,
        top_k=2,
        execution_chunk_size=2,
    )
    return IntegratedNPSA(config, mreh, dtype=dtype)


def test_integrated_causal_audit_covers_publication_and_answer_prefix() -> None:
    tokens = torch.tensor([sealed_episode().token_ids], dtype=torch.int64)
    model = _model()
    report = audit_integrated_causality(model, tokens)
    assert audit_integrated_causality(model, tokens) == report
    assert report.block_spans == ((1, 8), (9, 16), (17, 24))
    assert report.snapshot_versions == (0, 1, 2)
    assert report.published_versions == (1, 2, 3)
    assert report.answer_prefix_length == 21


def test_causal_audit_rejects_wrong_shape_and_block_contract() -> None:
    tokens = torch.tensor([sealed_episode().token_ids], dtype=torch.int64)
    with pytest.raises(DatasetValidationError, match="shape"):
        audit_integrated_causality(_model(), tokens[:, :-1])
    with pytest.raises(DatasetValidationError, match="block size 8"):
        audit_integrated_causality(_model(block_size=4), tokens)


def test_query_block_leak_into_second_source_block_is_rejected() -> None:
    tokens = torch.tensor([sealed_episode().token_ids], dtype=torch.int64)
    with pytest.raises(DatasetValidationError, match="future mutation changed fused logits"):
        audit_integrated_causality(_QueryLeakingModel(_model()), tokens)
