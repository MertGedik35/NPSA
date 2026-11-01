from __future__ import annotations

import torch
from torch import nn

from npsa.mreh import DenseMREHGraph, EdgeSpec, NodeSpec


DTYPE = torch.float64


def make_heterogeneous_graph() -> DenseMREHGraph:
    nodes = (
        NodeSpec("coarse", state_dim=4, cue_dim=3, sigma=1.5, cost=1.2, level=1),
        NodeSpec("fine_a", state_dim=3, cue_dim=2, sigma=0.75, cost=0.8, level=0),
        NodeSpec("fine_b", state_dim=5, cost=1.5, level=0),
    )
    edges = (
        EdgeSpec("coarse", "fine_a", weight=0.7),
        EdgeSpec("fine_a", "coarse", weight=0.4),
        EdgeSpec("coarse", "fine_b", weight=0.9),
    )
    observations = {
        "coarse": nn.Linear(4, 3, bias=False, dtype=DTYPE),
        "fine_a": nn.Linear(3, 2, bias=False, dtype=DTYPE),
    }
    predictors = (
        nn.Linear(4, 3, bias=False, dtype=DTYPE),
        nn.Linear(3, 4, bias=False, dtype=DTYPE),
        nn.Linear(4, 5, bias=False, dtype=DTYPE),
    )
    graph = DenseMREHGraph(nodes, edges, observations, predictors)
    with torch.no_grad():
        for index, parameter in enumerate(graph.parameters(), start=1):
            values = torch.arange(
                1, parameter.numel() + 1, dtype=DTYPE
            ).reshape_as(parameter)
            parameter.copy_(values * (0.01 * index))
    return graph


def make_two_node_graph(*, cue: bool = True) -> DenseMREHGraph:
    nodes = (
        NodeSpec("left", 1, cue_dim=1 if cue else None, cost=1.0, level=0),
        NodeSpec("right", 1, cost=1.0, level=0),
    )
    observations = {"left": nn.Identity()} if cue else {}
    predictor = nn.Linear(1, 1, bias=False, dtype=DTYPE)
    with torch.no_grad():
        predictor.weight.fill_(1.0)
    return DenseMREHGraph(
        nodes,
        (EdgeSpec("left", "right", weight=1.0),),
        observations,
        (predictor,),
    )
