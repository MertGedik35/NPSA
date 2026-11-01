from __future__ import annotations

import pytest
import torch
from torch import nn

from mreh_helpers import DTYPE, make_heterogeneous_graph
from npsa.mreh import DenseMREHGraph, EdgeSpec, NodeSpec


def test_heterogeneous_shapes_and_declared_concatenation_order() -> None:
    graph = make_heterogeneous_graph()
    states = {
        "coarse": torch.full((2, 4), 1.0, dtype=DTYPE),
        "fine_a": torch.full((2, 3), 2.0, dtype=DTYPE),
        "fine_b": torch.full((2, 5), 3.0, dtype=DTYPE),
    }
    joined = graph.concatenate(states)
    assert graph.node_order == ("coarse", "fine_a", "fine_b")
    assert graph.total_state_dim == 12
    assert joined.shape == (2, 12)
    torch.testing.assert_close(joined[0], torch.tensor([1.0] * 4 + [2.0] * 3 + [3.0] * 5, dtype=DTYPE))


def test_cue_and_relation_energies_match_independent_scalar_example() -> None:
    graph = DenseMREHGraph(
        (NodeSpec("a", 1, cue_dim=1, sigma=2.0), NodeSpec("b", 1)),
        (EdgeSpec("a", "b", weight=3.0),),
        {"a": nn.Identity()},
        (nn.Linear(1, 1, bias=False, dtype=DTYPE),),
    )
    with torch.no_grad():
        graph.edge_predictors[0].weight.fill_(2.0)
    terms = graph.energy_terms(
        {"a": torch.tensor([1.0], dtype=DTYPE), "b": torch.tensor([4.0], dtype=DTYPE)},
        {"a": torch.tensor([0.0], dtype=DTYPE)},
    )
    torch.testing.assert_close(terms.cue, torch.tensor(0.125, dtype=DTYPE))
    torch.testing.assert_close(terms.relation, torch.tensor(6.0, dtype=DTYPE))
    torch.testing.assert_close(terms.smooth, torch.tensor(6.125, dtype=DTYPE))


def test_change_and_total_energy_match_independent_group_norm() -> None:
    graph = DenseMREHGraph(
        (NodeSpec("a", 2, cue_dim=2, cost=2.0),),
        (),
        {"a": nn.Identity()},
        (),
    )
    baseline = {"a": torch.zeros(2, dtype=DTYPE)}
    states = {"a": torch.tensor([3.0, 4.0], dtype=DTYPE)}
    cues = {"a": torch.zeros(2, dtype=DTYPE)}
    torch.testing.assert_close(
        graph.change_energy(states, baseline, sparsity=0.1),
        torch.tensor(1.0, dtype=DTYPE),
    )
    torch.testing.assert_close(
        graph.total_energy(states, cues, baseline, sparsity=0.1),
        torch.tensor(13.5, dtype=DTYPE),
    )


def test_energy_preserves_batch_and_time_leading_axes() -> None:
    graph = make_heterogeneous_graph()
    states = {
        "coarse": torch.randn(2, 3, 4, dtype=DTYPE),
        "fine_a": torch.randn(2, 3, 3, dtype=DTYPE),
        "fine_b": torch.randn(2, 3, 5, dtype=DTYPE),
    }
    cues = {
        "coarse": torch.randn(2, 3, 3, dtype=DTYPE),
        "fine_a": torch.randn(2, 3, 2, dtype=DTYPE),
    }
    terms = graph.energy_terms(states, cues)
    assert terms.cue.shape == (2, 3)
    assert terms.relation.shape == (2, 3)
    torch.testing.assert_close(graph.smooth_energy(states, cues), terms.smooth.sum())


def test_cross_scale_edges_use_explicit_heterogeneous_maps() -> None:
    graph = make_heterogeneous_graph()
    assert [(edge.source, edge.target) for edge in graph.edges] == [
        ("coarse", "fine_a"),
        ("fine_a", "coarse"),
        ("coarse", "fine_b"),
    ]
    assert [tuple(module.weight.shape) for module in graph.edge_predictors] == [
        (3, 4),
        (4, 3),
        (5, 4),
    ]


def test_full_gradient_contains_cue_incoming_and_outgoing_terms() -> None:
    nodes = (
        NodeSpec("source", 1, cue_dim=1, sigma=2.0),
        NodeSpec("middle", 1),
        NodeSpec("target", 1),
    )
    incoming = nn.Linear(1, 1, bias=False, dtype=DTYPE)
    outgoing = nn.Linear(1, 1, bias=False, dtype=DTYPE)
    with torch.no_grad():
        incoming.weight.fill_(3.0)
        outgoing.weight.fill_(2.0)
    graph = DenseMREHGraph(
        nodes,
        (
            EdgeSpec("source", "middle", weight=0.5),
            EdgeSpec("middle", "target", weight=0.25),
        ),
        {"source": nn.Identity()},
        (incoming, outgoing),
    )
    source = torch.tensor([0.4], dtype=DTYPE, requires_grad=True)
    middle = torch.tensor([-0.2], dtype=DTYPE, requires_grad=True)
    target = torch.tensor([0.7], dtype=DTYPE, requires_grad=True)
    cue = torch.tensor([0.1], dtype=DTYPE)
    energy = graph.smooth_energy(
        {"source": source, "middle": middle, "target": target}, {"source": cue}
    )
    (actual,) = torch.autograd.grad(energy, middle)
    incoming_residual = middle.detach() - 3.0 * source.detach()
    outgoing_residual = target.detach() - 2.0 * middle.detach()
    expected = 0.5 * incoming_residual - 0.25 * 2.0 * outgoing_residual
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "node",
    [
        NodeSpec("a", 1),
        NodeSpec("a", 1, cue_dim=1),
    ],
)
def test_node_spec_round_trip(node: NodeSpec) -> None:
    assert node.state_dim == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "state_dim": 1},
        {"name": "a.b", "state_dim": 1},
        {"name": "a", "state_dim": 0},
        {"name": "a", "state_dim": 1, "cue_dim": 0},
        {"name": "a", "state_dim": 1, "sigma": 0.0},
        {"name": "a", "state_dim": 1, "cost": -1.0},
        {"name": "a", "state_dim": 1, "level": -1},
    ],
)
def test_invalid_node_specs_fail_explicitly(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        NodeSpec(**kwargs)  # type: ignore[arg-type]


def test_invalid_graph_structure_fails_explicitly() -> None:
    with pytest.raises(ValueError, match="at least one"):
        DenseMREHGraph((), (), {}, ())
    with pytest.raises(ValueError, match="unique"):
        DenseMREHGraph((NodeSpec("a", 1), NodeSpec("a", 2)), (), {}, ())
    with pytest.raises(ValueError, match="observation_maps"):
        DenseMREHGraph((NodeSpec("a", 1, cue_dim=1),), (), {}, ())
    with pytest.raises(ValueError, match="predictor"):
        DenseMREHGraph(
            (NodeSpec("a", 1), NodeSpec("b", 1)),
            (EdgeSpec("a", "b"),),
            {},
            (),
        )


def test_invalid_state_cue_and_predictor_shapes_fail_explicitly() -> None:
    graph = make_heterogeneous_graph()
    states = {
        "coarse": torch.zeros(2, 4, dtype=DTYPE),
        "fine_a": torch.zeros(2, 3, dtype=DTYPE),
        "fine_b": torch.zeros(2, 5, dtype=DTYPE),
    }
    with pytest.raises(ValueError, match="exactly"):
        graph.energy_terms({"coarse": states["coarse"]}, {})
    bad_states = dict(states)
    bad_states["fine_b"] = torch.zeros(3, 5, dtype=DTYPE)
    with pytest.raises(ValueError, match="leading"):
        graph.energy_terms(bad_states, {})
    with pytest.raises(ValueError, match="cue"):
        graph.energy_terms(states, {"fine_b": torch.zeros(2, 1, dtype=DTYPE)})


def test_nonfinite_state_fails_closed() -> None:
    graph = make_heterogeneous_graph()
    states = {
        "coarse": torch.zeros(1, 4, dtype=DTYPE),
        "fine_a": torch.zeros(1, 3, dtype=DTYPE),
        "fine_b": torch.tensor([[0.0, 0.0, float("nan"), 0.0, 0.0]], dtype=DTYPE),
    }
    with pytest.raises(FloatingPointError, match="non-finite"):
        graph.energy_terms(states, {})
