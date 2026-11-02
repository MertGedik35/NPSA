from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from npsa.core.memory import (
    associative_delta_prefix,
    delta_affine_maps,
    delta_memory_chunkwise,
    delta_memory_sequential,
)


def _memory_case(
    seed: int, length: int, *, dtype: torch.dtype
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    initial = 0.1 * torch.randn(2, 3, 5, generator=generator, dtype=dtype)
    keys = F.normalize(
        torch.randn(2, length, 5, generator=generator, dtype=dtype), dim=-1
    )
    values = torch.randn(2, length, 3, generator=generator, dtype=dtype)
    beta = torch.sigmoid(torch.randn(2, length, generator=generator, dtype=dtype))
    queries = F.normalize(
        torch.randn(2, length, 5, generator=generator, dtype=dtype), dim=-1
    )
    return initial, keys, values, beta, queries


@pytest.mark.parametrize("seed", [0, 1, 7, 42])
@pytest.mark.parametrize("length,chunk_size", [(1, 1), (7, 1), (7, 3), (17, 5), (32, 32)])
def test_chunkwise_delta_matches_sequential_float64(
    seed: int, length: int, chunk_size: int
) -> None:
    case = _memory_case(seed, length, dtype=torch.float64)
    reference_reads, reference_memory = delta_memory_sequential(*case)
    actual_reads, actual_memory = delta_memory_chunkwise(*case, chunk_size=chunk_size)
    torch.testing.assert_close(actual_reads, reference_reads, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(actual_memory, reference_memory, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("chunk_size", [1, 2, 5, 13])
def test_delta_memory_chunk_boundary_invariance(chunk_size: int) -> None:
    case = _memory_case(7, 13, dtype=torch.float64)
    expected = delta_memory_chunkwise(*case, chunk_size=13)
    actual = delta_memory_chunkwise(*case, chunk_size=chunk_size)
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-10, atol=1e-11)


def test_write_then_read_later_inside_same_chunk() -> None:
    initial = torch.tensor([[0.0, 2.0]], dtype=torch.float64)
    keys = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    values = torch.tensor([[7.0], [0.0]], dtype=torch.float64)
    beta = torch.tensor([1.0, 0.0], dtype=torch.float64)
    queries = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)

    reads, final_memory = delta_memory_chunkwise(
        initial, keys, values, beta, queries, chunk_size=2
    )
    torch.testing.assert_close(reads[:, 0], torch.tensor([0.0, 7.0], dtype=torch.float64))
    torch.testing.assert_close(final_memory, torch.tensor([[7.0, 2.0]], dtype=torch.float64))


def test_query_read_and_key_based_write_residual_are_distinct() -> None:
    """Guard frozen Eq. 30 when the read query differs from the write key."""

    initial = torch.tensor([[2.0, 3.0]], dtype=torch.float64)
    keys = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    queries = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    values = torch.tensor([[7.0]], dtype=torch.float64)
    beta = torch.tensor([1.0], dtype=torch.float64)

    sequential = delta_memory_sequential(initial, keys, values, beta, queries)
    chunkwise = delta_memory_chunkwise(
        initial, keys, values, beta, queries, chunk_size=1
    )

    expected_read = torch.tensor([[3.0]], dtype=torch.float64)  # M @ query
    expected_memory = torch.tensor([[7.0, 3.0]], dtype=torch.float64)  # residual uses M @ key
    wrong_query_residual_memory = torch.tensor([[6.0, 3.0]], dtype=torch.float64)
    for reads, final_memory in (sequential, chunkwise):
        torch.testing.assert_close(reads, expected_read, rtol=0, atol=0)
        torch.testing.assert_close(final_memory, expected_memory, rtol=0, atol=0)
        assert not torch.equal(final_memory, wrong_query_residual_memory)


def test_delta_prefix_represents_the_full_memory_update() -> None:
    initial, keys, values, beta, _ = _memory_case(1, 9, dtype=torch.float64)
    a_maps, b_maps = delta_affine_maps(keys, values, beta)
    prefix_a, prefix_b = associative_delta_prefix(a_maps, b_maps)
    _, expected = delta_memory_sequential(initial, keys, values, beta)
    actual = initial @ prefix_a[..., -1, :, :] + prefix_b[..., -1, :, :]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_chunkwise_delta_meets_preregistered_float32_tolerance(seed: int) -> None:
    case = _memory_case(seed, 33, dtype=torch.float32)
    reference_reads, reference_memory = delta_memory_sequential(*case)
    actual_reads, actual_memory = delta_memory_chunkwise(*case, chunk_size=8)
    for actual, reference in (
        (actual_reads, reference_reads),
        (actual_memory, reference_memory),
    ):
        assert torch.all((actual - reference).abs() <= 1e-5 + 1e-4 * reference.abs())
