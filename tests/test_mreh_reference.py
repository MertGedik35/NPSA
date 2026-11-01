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
