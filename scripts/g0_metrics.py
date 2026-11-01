"""Emit reproducible numerical error observations for the G0-Core report."""

from __future__ import annotations

import json
import platform

import pytest
import torch
from torch.nn import functional as F

from npsa.core.memory import delta_memory_chunkwise, delta_memory_sequential
from npsa.core.scan import (
    parallel_affine_scan,
    sequential_affine_scan,
    structured_affine_maps,
)


def scan_error(length: int, dtype: torch.dtype, seed: int) -> float:
    generator = torch.Generator().manual_seed(seed)
    shape = (length, 8)
    decay = 0.65 + 0.34 * torch.rand(shape, generator=generator, dtype=dtype)
    interaction = 0.1 * torch.randn(shape, generator=generator, dtype=dtype)
    transition = 0.55 + 0.44 * torch.rand(shape, generator=generator, dtype=dtype)
    dendritic = 0.2 * torch.randn(shape, generator=generator, dtype=dtype)
    coefficients, affine_bias = structured_affine_maps(
        decay, interaction, transition, dendritic
    )
    initial = torch.randn(8, 2, generator=generator, dtype=dtype)
    sequential = sequential_affine_scan(coefficients, affine_bias, initial)
    parallel = parallel_affine_scan(coefficients, affine_bias, initial)
    return float((parallel - sequential).abs().max())


def memory_error(length: int, dtype: torch.dtype, seed: int) -> tuple[float, float]:
    generator = torch.Generator().manual_seed(seed)
    initial = 0.1 * torch.randn(4, 8, generator=generator, dtype=dtype)
    keys = F.normalize(
        torch.randn(length, 8, generator=generator, dtype=dtype), dim=-1
    )
    values = 0.2 * torch.randn(length, 4, generator=generator, dtype=dtype)
    beta = 0.2 * torch.rand(length, generator=generator, dtype=dtype)
    queries = F.normalize(
        torch.randn(length, 8, generator=generator, dtype=dtype), dim=-1
    )
    sequential_reads, sequential_final = delta_memory_sequential(
        initial, keys, values, beta, queries
    )
    chunk_reads, chunk_final = delta_memory_chunkwise(
        initial, keys, values, beta, queries, chunk_size=31
    )
    return (
        float((chunk_reads - sequential_reads).abs().max()),
        float((chunk_final - sequential_final).abs().max()),
    )


def main() -> None:
    torch.set_num_threads(1)
    payload = {
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor() or "not reported by platform",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "pytest": pytest.__version__,
            "device": "cpu",
        },
        "max_absolute_error": {
            "scan_float64_T4096": scan_error(4096, torch.float64, 42),
            "scan_float32_T65": scan_error(65, torch.float32, 42),
            "memory_float64_T257_reads_final": memory_error(
                257, torch.float64, 42
            ),
            "memory_float32_T33_reads_final": memory_error(33, torch.float32, 42),
        },
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
