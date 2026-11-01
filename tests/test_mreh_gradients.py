from __future__ import annotations

import pytest
import torch

from mreh_helpers import DTYPE, make_heterogeneous_graph, make_two_node_graph
from npsa.mreh import DenseMREHReference


def _central_difference(function, value: torch.Tensor, index: tuple[int, ...], eps: float) -> float:
    with torch.no_grad():
        original = float(value[index])
        value[index] = original + eps
    plus = float(function().detach())
    with torch.no_grad():
        value[index] = original - eps
    minus = float(function().detach())
    with torch.no_grad():
        value[index] = original
    return (plus - minus) / (2.0 * eps)


def test_smooth_energy_gradient_matches_finite_difference() -> None:
    graph = make_heterogeneous_graph()
    states = {
        "coarse": torch.tensor([[0.1, -0.2, 0.3, -0.4]], dtype=DTYPE, requires_grad=True),
        "fine_a": torch.tensor([[0.2, 0.1, -0.3]], dtype=DTYPE, requires_grad=True),
        "fine_b": torch.tensor([[0.3, -0.1, 0.2, -0.2, 0.1]], dtype=DTYPE, requires_grad=True),
    }
    cues = {
        "coarse": torch.tensor([[0.2, -0.1, 0.05]], dtype=DTYPE),
        "fine_a": torch.tensor([[0.1, -0.2]], dtype=DTYPE),
    }
    energy = graph.smooth_energy(states, cues)
    (gradient,) = torch.autograd.grad(energy, states["coarse"])

    detached = {name: value.detach().clone() for name, value in states.items()}
    numeric = _central_difference(
        lambda: graph.smooth_energy(detached, cues), detached["coarse"], (0, 2), 1e-6
    )
    assert gradient[0, 2].item() == pytest.approx(numeric, rel=1e-5, abs=1e-7)


@pytest.mark.parametrize("sparsity", [0.0, 0.1])
def test_unrolled_parameter_gradient_matches_finite_difference_away_from_kink(
    sparsity: float,
) -> None:
    graph = make_two_node_graph()
    reference = DenseMREHReference(
        graph, rounds=2, step_size=0.2, sparsity=sparsity, create_graph=True
    )
    initial = {
        "left": torch.tensor([0.3], dtype=DTYPE),
        "right": torch.tensor([-0.4], dtype=DTYPE),
    }
    cues = {"left": torch.tensor([1.2], dtype=DTYPE)}

    def objective() -> torch.Tensor:
        result = reference(initial, cues)
        return result["left"].square().sum() + 0.7 * result["right"].square().sum()

    loss = objective()
    (gradient,) = torch.autograd.grad(loss, graph.edge_predictors[0].weight)
    numeric = _central_difference(
        objective, graph.edge_predictors[0].weight, (0, 0), 1e-6
    )
    assert gradient[0, 0].item() == pytest.approx(numeric, rel=2e-4, abs=2e-6)


def test_nonzero_training_gradients_reach_graph_cue_initialization_and_readout() -> None:
    from npsa.mreh import StandaloneMREHModel

    graph = make_heterogeneous_graph()
    reference = DenseMREHReference(graph, rounds=2, step_size=0.1, sparsity=0.1)
    model = StandaloneMREHModel(
        vocab_size=7, hidden_dim=6, reference=reference, dtype=DTYPE
    )
    tokens = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    logits = model(tokens)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 7), tokens[:, 1:].reshape(-1)
    )
    loss.backward()

    checked = {
        "edge": graph.edge_predictors[0].weight.grad,
        "cue": model.cue_projections["coarse"].weight.grad,
        "initial": model.initial_projections["coarse"].weight.grad,
        "readout": model.readout.weight.grad,
    }
    for name, gradient in checked.items():
        assert gradient is not None, name
        assert bool(torch.isfinite(gradient).all()), name
        assert float(gradient.abs().max()) > 0.0, name
