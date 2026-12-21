"""Compare sequential and parallel structured recurrence on a small CPU input."""
import torch
from npsa import parallel_affine_scan, sequential_affine_scan
from npsa.core.scan import structured_affine_maps


def main():
    shape = (4, 2)
    decay = torch.full(shape, 0.5, dtype=torch.float64)
    interaction = torch.full_like(decay, 0.25)
    transition = torch.full_like(decay, 0.75)
    inputs = torch.arange(8, dtype=torch.float64).reshape(shape) / 8
    coefficients, bias = structured_affine_maps(decay, interaction, transition, inputs)
    initial = torch.zeros((2, 2), dtype=torch.float64)
    sequential = sequential_affine_scan(coefficients, bias, initial)
    parallel = parallel_affine_scan(coefficients, bias, initial)
    torch.testing.assert_close(sequential, parallel, rtol=1e-12, atol=1e-12)
    print("State shape:", tuple(parallel.shape))
    print("Maximum absolute difference:", (sequential - parallel).abs().max().item())


if __name__ == "__main__":
    main()
