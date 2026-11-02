"""Execute the frozen G0-Integrated trainability/recall experiment card."""

from __future__ import annotations

import json
import platform
import time
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from npsa.model import IntegratedConfig, IntegratedNPSA
from npsa.mreh import DenseMREHGraph, DenseMREHReference, EdgeSpec, NodeSpec


def build_model(*, seed: int, relation_weight: float) -> IntegratedNPSA:
    torch.manual_seed(seed)
    dtype = torch.float64
    nodes = (
        NodeSpec("root", state_dim=4, cue_dim=3, level=0),
        NodeSpec("part_a", state_dim=3, cue_dim=3, level=1),
        NodeSpec("part_b", state_dim=5, cue_dim=3, level=1),
    )
    edge_pairs = (
        ("root", "part_a"),
        ("root", "part_b"),
        ("part_a", "root"),
        ("part_b", "root"),
    )
    edges = tuple(
        EdgeSpec(source, target, weight=relation_weight)
        for source, target in edge_pairs
    )
    state_dims = {node.name: node.state_dim for node in nodes}
    graph = DenseMREHGraph(
        nodes,
        edges,
        observation_maps={
            node.name: nn.Linear(
                node.state_dim, node.cue_dim, bias=False, dtype=dtype
            )
            for node in nodes
        },
        edge_predictors=tuple(
            nn.Linear(
                state_dims[source], state_dims[target], bias=False, dtype=dtype
            )
            for source, target in edge_pairs
        ),
    )
    reference = DenseMREHReference(
        graph, rounds=2, step_size=0.05, sparsity=0.0, create_graph=True
    )
    config = IntegratedConfig(
        vocab_size=16,
        max_sequence_length=8,
        model_dim=12,
        fast_dim=8,
        value_dim=8,
        state_dim=8,
        route_dim=6,
        summary_dim=8,
        context_dim=8,
        dendrite_branches=2,
        dendrite_branch_dim=6,
        routing_block_size=4,
        shortlist_width=2,
        top_k=2,
        execution_chunk_size=2,
    )
    return IntegratedNPSA(config, reference, dtype=dtype)


def next_token_loss(logits: Tensor, tokens: Tensor) -> Tensor:
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        tokens[:, 1:].reshape(-1),
    )


def evaluate(model: IntegratedNPSA, tokens: Tensor, version: str) -> tuple[float, Tensor]:
    output = model(tokens, encoder_version=version)
    return float(next_token_loss(output.logits, tokens).detach()), output.logits.detach()


def parameter_update_norm(model: nn.Module, initial: dict[str, Tensor]) -> float:
    total = torch.zeros((), dtype=torch.float64)
    for name, parameter in model.named_parameters():
        total = total + (parameter.detach() - initial[name]).square().sum()
    return float(torch.sqrt(total))


def gradient_present(parameter: Tensor) -> bool:
    return parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()) and bool(
        (parameter.grad.abs() > 0).any()
    )


def train_condition(
    *,
    name: str,
    tokens: Tensor,
    seed: int,
    relation_weight: float,
    graph_off: bool,
    steps: int,
    learning_rate: float,
    recall_position: int | None = None,
) -> dict[str, Any]:
    model = build_model(seed=seed, relation_weight=relation_weight)
    if graph_off:
        with torch.no_grad():
            model.relational_output_projection.weight.zero_()
        model.relational_output_projection.weight.requires_grad_(False)
    initial_parameters = {
        parameter_name: parameter.detach().clone()
        for parameter_name, parameter in model.named_parameters()
    }
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=learning_rate)
    initial_loss, initial_logits = evaluate(model, tokens, f"{name}-initial")
    first_gradients: dict[str, bool] | None = None
    start = time.perf_counter()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        output = model(tokens, encoder_version=f"{name}-step-{step}")
        loss = next_token_loss(output.logits, tokens)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"{name} loss became non-finite at step {step}")
        loss.backward()
        if step == 0:
            first_gradients = {
                "vocabulary_head": gradient_present(model.vocabulary_head.weight),
                "relational_initial": gradient_present(
                    model.relational_initial["root"].weight
                ),
                "relational_cue": gradient_present(model.relational_cue["root"].weight),
                "edge_predictor": gradient_present(
                    model.mreh.graph.edge_predictors[0].weight
                ),
                "relational_output": gradient_present(
                    model.relational_output_projection.weight
                ),
            }
        optimizer.step()
    duration = time.perf_counter() - start
    final_loss, final_logits = evaluate(model, tokens, f"{name}-final")
    result: dict[str, Any] = {
        "name": name,
        "seed": seed,
        "steps": steps,
        "learning_rate": learning_rate,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_decreased": final_loss < initial_loss,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "parameter_update_l2": parameter_update_norm(model, initial_parameters),
        "first_step_gradients": first_gradients,
        "duration_seconds": duration,
    }
    if recall_position is not None:
        targets = tokens[:, recall_position + 1]
        initial_predictions = initial_logits[:, recall_position].argmax(dim=-1)
        final_predictions = final_logits[:, recall_position].argmax(dim=-1)
        result.update(
            {
                "recall_targets": targets.tolist(),
                "initial_recall_predictions": initial_predictions.tolist(),
                "final_recall_predictions": final_predictions.tolist(),
                "initial_recall_exact_match": float(
                    (initial_predictions == targets).double().mean()
                ),
                "final_recall_exact_match": float(
                    (final_predictions == targets).double().mean()
                ),
            }
        )
    return result


def main() -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    overfit_tokens = torch.tensor(
        [
            [1, 2, 3, 4, 1, 2, 3, 4],
            [2, 3, 4, 1, 2, 3, 4, 1],
            [3, 4, 1, 2, 3, 4, 1, 2],
            [4, 1, 2, 3, 4, 1, 2, 3],
        ],
        dtype=torch.int64,
    )
    recall_tokens = torch.tensor(
        [[key, value, 0, 0, key, value] for key, value in zip(range(1, 5), range(8, 12))],
        dtype=torch.int64,
    )
    results = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pytest": pytest.__version__,
            "platform": platform.platform(),
            "device": "cpu",
            "dtype": "torch.float64",
            "deterministic_algorithms": True,
        },
        "overfit": train_condition(
            name="overfit-full",
            tokens=overfit_tokens,
            seed=0,
            relation_weight=0.5,
            graph_off=False,
            steps=40,
            learning_rate=0.02,
        ),
        "recall": [
            train_condition(
                name="recall-full",
                tokens=recall_tokens,
                seed=7,
                relation_weight=0.5,
                graph_off=False,
                steps=60,
                learning_rate=0.015,
                recall_position=4,
            ),
            train_condition(
                name="recall-graph-off",
                tokens=recall_tokens,
                seed=7,
                relation_weight=0.5,
                graph_off=True,
                steps=60,
                learning_rate=0.015,
                recall_position=4,
            ),
            train_condition(
                name="recall-relations-off",
                tokens=recall_tokens,
                seed=7,
                relation_weight=0.0,
                graph_off=False,
                steps=60,
                learning_rate=0.015,
                recall_position=4,
            ),
        ],
    }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
