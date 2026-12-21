"""Small CPU example of the integrated reference; no training or benchmark."""

from __future__ import annotations

import torch
from torch import nn

from npsa.model import IntegratedConfig, IntegratedNPSA
from npsa.mreh import DenseMREHGraph, DenseMREHReference, EdgeSpec, NodeSpec


def build_model(
    *,
    seed: int = 4107,
    block_size: int = 2,
    width: int = 3,
    k: int = 2,
    sparsity: float = 0.0,
    create_graph: bool = True,
) -> IntegratedNPSA:
    torch.manual_seed(seed)
    dtype = torch.float64
    nodes = (
        NodeSpec("root", state_dim=3, cue_dim=2, level=0),
        NodeSpec("part", state_dim=2, cue_dim=2, level=1),
    )
    edges = (
        EdgeSpec("root", "part", weight=0.7),
        EdgeSpec("part", "root", weight=0.5),
    )
    graph = DenseMREHGraph(
        nodes,
        edges,
        observation_maps={
            "root": nn.Linear(3, 2, bias=False, dtype=dtype),
            "part": nn.Linear(2, 2, bias=False, dtype=dtype),
        },
        edge_predictors=(
            nn.Linear(3, 2, bias=False, dtype=dtype),
            nn.Linear(2, 3, bias=False, dtype=dtype),
        ),
    )
    reference = DenseMREHReference(
        graph,
        rounds=2,
        step_size=0.08,
        sparsity=sparsity,
        create_graph=create_graph,
    )
    config = IntegratedConfig(
        vocab_size=17,
        max_sequence_length=16,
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
        shortlist_width=width,
        top_k=k,
        execution_chunk_size=2,
    )
    return IntegratedNPSA(config, reference, dtype=dtype)


if __name__ == "__main__":
    model = build_model()
    model.eval()
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    output = model(tokens, encoder_version="example-v1", session_ids=("example",))
    assert output.logits.shape == (1, 5, 17)
    assert torch.isfinite(output.logits).all()
    print("Logits shape:", tuple(output.logits.shape))
    print("Published store version:", output.session_traces[0].final_store_version)
    print("Untrained reference; no quality or performance claim.")
