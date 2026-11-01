from __future__ import annotations

import pytest
import torch

from npsa.core.scan import (
    associative_prefix,
    compose_affine,
    parallel_affine_scan,
    sequential_affine_scan,
    structured_affine_maps,
)


def _random_maps(
    seed: int, length: int, *, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    shape = (2, length, 5)
    decay = 0.65 + 0.3 * torch.rand(shape, generator=generator, dtype=dtype)
    interaction = 0.2 * torch.randn(shape, generator=generator, dtype=dtype)
    transition = 0.55 + 0.35 * torch.rand(shape, generator=generator, dtype=dtype)
    dendritic = torch.randn(shape, generator=generator, dtype=dtype)
    coefficients, affine_bias = structured_affine_maps(
        decay, interaction, transition, dendritic
    )
    initial_state = torch.randn(2, 5, 2, generator=generator, dtype=dtype)
    return coefficients, affine_bias, initial_state


@pytest.mark.parametrize("seed", [0, 1, 7, 42])
@pytest.mark.parametrize("length", [1, 2, 3, 8, 31, 64])
def test_parallel_scan_matches_sequential_float64(seed: int, length: int) -> None:
    coefficients, affine_bias, initial_state = _random_maps(
        seed, length, dtype=torch.float64
    )
    reference = sequential_affine_scan(coefficients, affine_bias, initial_state)
    actual = parallel_affine_scan(coefficients, affine_bias, initial_state)
    torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("seed", [0, 7, 42])
@pytest.mark.parametrize("length", [3, 17, 65])
def test_parallel_scan_meets_preregistered_float32_tolerance(
    seed: int, length: int
) -> None:
    coefficients, affine_bias, initial_state = _random_maps(
        seed, length, dtype=torch.float32
    )
    reference = sequential_affine_scan(coefficients, affine_bias, initial_state)
    actual = parallel_affine_scan(coefficients, affine_bias, initial_state)
    difference = (actual - reference).abs()
    tolerance = 1e-5 + 1e-4 * reference.abs()
    assert torch.all(difference <= tolerance)


def _to_dense(coefficients: torch.Tensor) -> torch.Tensor:
    top_left, bottom_left, bottom_right = coefficients.unbind(dim=-1)
    zero = torch.zeros_like(top_left)
    return torch.stack(
        (
            torch.stack((top_left, zero), dim=-1),
            torch.stack((bottom_left, bottom_right), dim=-1),
        ),
        dim=-2,
    )


def test_general_2x2_lower_triangular_class_is_closed() -> None:
    torch.manual_seed(1)
    first = torch.randn(4, 6, 3, dtype=torch.float64)
    second = torch.randn(4, 6, 3, dtype=torch.float64)
    first_bias = torch.randn(4, 6, 2, dtype=torch.float64)
    second_bias = torch.randn(4, 6, 2, dtype=torch.float64)

    composed, composed_bias = compose_affine(second, second_bias, first, first_bias)
    expected_matrix = _to_dense(second) @ _to_dense(first)
    expected_bias = (
        _to_dense(second) @ first_bias.unsqueeze(dim=-1)
    ).squeeze(dim=-1) + second_bias

    torch.testing.assert_close(_to_dense(composed), expected_matrix)
    torch.testing.assert_close(composed_bias, expected_bias)
    assert torch.count_nonzero(expected_matrix[..., 0, 1]) == 0


def test_composed_bottom_left_is_not_forced_to_one_step_form() -> None:
    decay = torch.tensor([[[0.8], [0.7]]], dtype=torch.float64)
    interaction = torch.tensor([[[0.25], [0.25]]], dtype=torch.float64)
    transition = torch.tensor([[[0.5], [0.6]]], dtype=torch.float64)
    dendritic = torch.zeros_like(decay)
    coefficients, affine_bias = structured_affine_maps(
        decay, interaction, transition, dendritic
    )
    prefix, _ = associative_prefix(coefficients, affine_bias)
    composed_bottom_left = prefix[0, 1, 0, 1]
    forced_one_step_value = interaction[0, 1, 0] * (
        decay[0, 0, 0] * decay[0, 1, 0]
    )
    assert not torch.isclose(composed_bottom_left, forced_one_step_value)


def test_structured_map_matches_leaky_and_soma_equations() -> None:
    decay = torch.tensor([[[0.8]]], dtype=torch.float64)
    interaction = torch.tensor([[[0.25]]], dtype=torch.float64)
    transition = torch.tensor([[[0.5]]], dtype=torch.float64)
    dendritic = torch.tensor([[[2.0]]], dtype=torch.float64)
    coefficients, affine_bias = structured_affine_maps(
        decay, interaction, transition, dendritic
    )
    initial = torch.zeros(1, 1, 2, dtype=torch.float64)
    result = sequential_affine_scan(coefficients, affine_bias, initial)
    expected = torch.tensor([[[[0.4, 0.1]]]], dtype=torch.float64)
    torch.testing.assert_close(result, expected)
