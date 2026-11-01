from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from npsa.core.memory import delta_memory_chunkwise, delta_memory_sequential
from npsa.core.scan import (
    parallel_affine_scan,
    sequential_affine_scan,
    structured_affine_maps,
)


@pytest.mark.stability
def test_long_bounded_structured_scan_is_finite_and_accurate() -> None:
    generator = torch.Generator().manual_seed(42)
    length = 4096
    shape = (length, 8)
    decay = 0.97 + 0.029 * torch.rand(shape, generator=generator, dtype=torch.float64)
    interaction = 0.05 * torch.randn(shape, generator=generator, dtype=torch.float64)
    transition = 0.90 + 0.09 * torch.rand(shape, generator=generator, dtype=torch.float64)
    dendritic = 0.1 * torch.randn(shape, generator=generator, dtype=torch.float64)
    coefficients, affine_bias = structured_affine_maps(
        decay, interaction, transition, dendritic
    )
    initial = torch.zeros(8, 2, dtype=torch.float64)
    reference = sequential_affine_scan(coefficients, affine_bias, initial)
    actual = parallel_affine_scan(coefficients, affine_bias, initial)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, reference, rtol=2e-9, atol=2e-11)


@pytest.mark.stability
def test_long_delta_memory_is_finite_and_chunk_invariant() -> None:
    generator = torch.Generator().manual_seed(42)
    length = 257
    initial = torch.zeros(4, 8, dtype=torch.float64)
    keys = F.normalize(
        torch.randn(length, 8, generator=generator, dtype=torch.float64), dim=-1
    )
    values = 0.2 * torch.randn(length, 4, generator=generator, dtype=torch.float64)
    beta = 0.15 * torch.rand(length, generator=generator, dtype=torch.float64)
    queries = F.normalize(
        torch.randn(length, 8, generator=generator, dtype=torch.float64), dim=-1
    )
    reference = delta_memory_sequential(initial, keys, values, beta, queries)
    actual = delta_memory_chunkwise(
        initial, keys, values, beta, queries, chunk_size=31
    )

    assert torch.isfinite(actual[0]).all()
    assert torch.isfinite(actual[1]).all()
    torch.testing.assert_close(actual[0], reference[0], rtol=2e-9, atol=2e-11)
    torch.testing.assert_close(actual[1], reference[1], rtol=2e-9, atol=2e-11)
