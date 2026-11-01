from __future__ import annotations

import pytest
import torch

from mreh_helpers import DTYPE, make_heterogeneous_graph, make_two_node_graph
from npsa.mreh import DenseMREHReference, group_soft_threshold


def test_group_soft_threshold_matches_direct_formula() -> None:
    value = torch.tensor([[3.0, 4.0], [0.3, 0.4]], dtype=DTYPE)
    actual = group_soft_threshold(value, 1.0)
    expected = torch.tensor([[2.4, 3.2], [0.0, 0.0]], dtype=DTYPE)
    torch.testing.assert_close(actual, expected)


def test_group_soft_threshold_zero_norm_is_exact_and_finite() -> None:
    zero = torch.zeros(3, 4, dtype=DTYPE, requires_grad=True)
    output = group_soft_threshold(zero, 0.2)
    assert torch.equal(output, zero)
    assert bool(torch.isfinite(output).all())
    output.sum().backward()
    assert bool(torch.isfinite(zero.grad).all())


def test_zero_threshold_is_exact_identity() -> None:
    value = torch.tensor([[0.0, 0.0], [1.0, -2.0]], dtype=DTYPE)
    assert group_soft_threshold(value, 0.0) is value


def test_lambda_zero_matches_one_full_gradient_step() -> None:
    graph = make_two_node_graph()
    reference = DenseMREHReference(graph, rounds=1, step_size=0.25, sparsity=0.0)
    initial = {
        "left": torch.tensor([0.0], dtype=DTYPE),
        "right": torch.tensor([0.0], dtype=DTYPE),
    }
    result = reference(initial, {"left": torch.tensor([1.0], dtype=DTYPE)})
    torch.testing.assert_close(result["left"], torch.tensor([0.25], dtype=DTYPE))
    torch.testing.assert_close(result["right"], torch.tensor([0.0], dtype=DTYPE))


def test_positive_lambda_matches_direct_block_shrinkage() -> None:
    graph = make_two_node_graph()
    reference = DenseMREHReference(graph, rounds=1, step_size=0.25, sparsity=0.1)
    initial = {
        "left": torch.tensor([0.0], dtype=DTYPE),
        "right": torch.tensor([0.0], dtype=DTYPE),
    }
    result = reference(initial, {"left": torch.tensor([1.0], dtype=DTYPE)})
    torch.testing.assert_close(result["left"], torch.tensor([0.225], dtype=DTYPE))
    torch.testing.assert_close(result["right"], torch.tensor([0.0], dtype=DTYPE))


def test_worked_two_node_example_matches_both_finite_rounds() -> None:
    graph = make_two_node_graph()
    reference = DenseMREHReference(graph, rounds=2, step_size=0.25, sparsity=0.1)
    initial = {
        "left": torch.tensor([0.0], dtype=DTYPE),
        "right": torch.tensor([0.0], dtype=DTYPE),
    }
    result, trajectory = reference(
        initial, {"left": torch.tensor([1.0], dtype=DTYPE)}, return_trajectory=True
    )
    assert len(trajectory) == 3
    torch.testing.assert_close(trajectory[1]["left"], torch.tensor([0.225], dtype=DTYPE))
    torch.testing.assert_close(trajectory[1]["right"], torch.tensor([0.0], dtype=DTYPE))
    torch.testing.assert_close(result["left"], torch.tensor([0.3375], dtype=DTYPE))
    torch.testing.assert_close(result["right"], torch.tensor([0.03125], dtype=DTYPE))


def test_no_grad_matches_normal_graph_states() -> None:
    graph = make_heterogeneous_graph()
    reference = DenseMREHReference(
        graph, rounds=2, step_size=0.1, sparsity=0.1
    )
    initial = {
        "coarse": torch.randn(2, 4, dtype=DTYPE) * 0.1,
        "fine_a": torch.randn(2, 3, dtype=DTYPE) * 0.1,
        "fine_b": torch.randn(2, 5, dtype=DTYPE) * 0.1,
    }
    cues = {
        "coarse": torch.randn(2, 3, dtype=DTYPE) * 0.1,
        "fine_a": torch.randn(2, 2, dtype=DTYPE) * 0.1,
    }
    expected = reference(initial, cues)
    with torch.no_grad():
        actual = reference(initial, cues)
    for name in graph.node_order:
        torch.testing.assert_close(actual[name], expected[name], rtol=0.0, atol=0.0)


def test_worked_two_node_example_is_correct_under_no_grad() -> None:
    graph = make_two_node_graph()
    reference = DenseMREHReference(
        graph, rounds=2, step_size=0.25, sparsity=0.1
    )
    initial = {
        "left": torch.tensor([0.0], dtype=DTYPE),
        "right": torch.tensor([0.0], dtype=DTYPE),
    }
    with torch.no_grad():
        result = reference(initial, {"left": torch.tensor([1.0], dtype=DTYPE)})
    torch.testing.assert_close(result["left"], torch.tensor([0.3375], dtype=DTYPE))
    torch.testing.assert_close(result["right"], torch.tensor([0.03125], dtype=DTYPE))


def test_create_graph_false_matches_create_graph_true_forward_values() -> None:
    training_reference = DenseMREHReference(
        make_two_node_graph(),
        rounds=2,
        step_size=0.25,
        sparsity=0.1,
        create_graph=True,
    )
    inference_graph = make_two_node_graph()
    inference_graph.load_state_dict(training_reference.graph.state_dict())
    inference_reference = DenseMREHReference(
        inference_graph,
        rounds=2,
        step_size=0.25,
        sparsity=0.1,
        create_graph=False,
    )
    initial = {
        "left": torch.tensor([0.0], dtype=DTYPE),
        "right": torch.tensor([0.0], dtype=DTYPE),
    }
    cues = {"left": torch.tensor([1.0], dtype=DTYPE)}
    expected = training_reference(initial, cues)
    with torch.no_grad():
        actual = inference_reference(initial, cues)
    for name in training_reference.graph.node_order:
        torch.testing.assert_close(actual[name], expected[name], rtol=0.0, atol=0.0)


def test_disconnected_node_has_legitimate_zero_gradient_update() -> None:
    from torch import nn

    from npsa.mreh import DenseMREHGraph, NodeSpec

    graph = DenseMREHGraph(
        (NodeSpec("observed", 1, cue_dim=1), NodeSpec("disconnected", 2)),
        (),
        {"observed": nn.Identity()},
        (),
    )
    reference = DenseMREHReference(
        graph, rounds=2, step_size=0.25, sparsity=0.0
    )
    initial = {
        "observed": torch.tensor([0.0], dtype=DTYPE),
        "disconnected": torch.tensor([0.3, -0.7], dtype=DTYPE),
    }
    with torch.no_grad():
        result = reference(initial, {"observed": torch.tensor([1.0], dtype=DTYPE)})
    assert not torch.equal(result["observed"], initial["observed"])
    torch.testing.assert_close(
        result["disconnected"], initial["disconnected"], rtol=0.0, atol=0.0
    )


def test_inference_mode_fails_explicitly_instead_of_returning_wrong_states() -> None:
    reference = DenseMREHReference(
        make_two_node_graph(), rounds=2, step_size=0.25, sparsity=0.1
    )
    initial = {
        "left": torch.tensor([0.0], dtype=DTYPE),
        "right": torch.tensor([0.0], dtype=DTYPE),
    }
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference_mode"):
        reference(initial, {"left": torch.tensor([1.0], dtype=DTYPE)})


def test_round_updates_are_synchronous_from_one_snapshot() -> None:
    graph = make_two_node_graph()
    reference = DenseMREHReference(graph, rounds=1, step_size=0.5, sparsity=0.0)
    result = reference(
        {"left": torch.tensor([0.0], dtype=DTYPE), "right": torch.tensor([0.0], dtype=DTYPE)},
        {"left": torch.tensor([1.0], dtype=DTYPE)},
    )
    torch.testing.assert_close(result["left"], torch.tensor([0.5], dtype=DTYPE))
    torch.testing.assert_close(result["right"], torch.tensor([0.0], dtype=DTYPE))


def test_batched_heterogeneous_reference_shapes_and_finiteness() -> None:
    graph = make_heterogeneous_graph()
    reference = DenseMREHReference(graph, rounds=4, step_size=0.05, sparsity=0.1)
    initial = {
        "coarse": torch.randn(2, 3, 4, dtype=DTYPE) * 0.1,
        "fine_a": torch.randn(2, 3, 3, dtype=DTYPE) * 0.1,
        "fine_b": torch.randn(2, 3, 5, dtype=DTYPE) * 0.1,
    }
    cues = {
        "coarse": torch.randn(2, 3, 3, dtype=DTYPE) * 0.1,
        "fine_a": torch.randn(2, 3, 2, dtype=DTYPE) * 0.1,
    }
    result = reference(initial, cues)
    assert {name: tuple(value.shape) for name, value in result.items()} == {
        "coarse": (2, 3, 4),
        "fine_a": (2, 3, 3),
        "fine_b": (2, 3, 5),
    }
    assert all(bool(torch.isfinite(value).all()) for value in result.values())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rounds": 0, "step_size": 0.1, "sparsity": 0.0}, "rounds"),
        ({"rounds": 1, "step_size": 0.0, "sparsity": 0.0}, "step_size"),
        ({"rounds": 1, "step_size": 0.1, "sparsity": -0.1}, "sparsity"),
    ],
)
def test_invalid_reference_configuration_fails(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DenseMREHReference(make_two_node_graph(), **kwargs)  # type: ignore[arg-type]


def test_invalid_threshold_fails() -> None:
    value = torch.ones(2, dtype=DTYPE)
    with pytest.raises(ValueError, match="threshold"):
        group_soft_threshold(value, -0.1)
