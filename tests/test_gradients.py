from __future__ import annotations

import torch

from npsa.core.dendrite import DendriticOperator
from npsa.core.memory import delta_memory_chunkwise
from npsa.core.scan import parallel_affine_scan


def test_dendritic_input_gradients_match_finite_differences() -> None:
    torch.manual_seed(0)
    operator = DendriticOperator(
        2, 2, 2, 2, branches=2, branch_dim=2, dtype=torch.float64
    )
    x = torch.randn(2, dtype=torch.float64, requires_grad=True)
    read = torch.randn(2, dtype=torch.float64, requires_grad=True)
    context = torch.randn(2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(operator, (x, read, context), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_parallel_scan_gradients_match_finite_differences() -> None:
    torch.manual_seed(1)
    coefficients = (0.2 * torch.randn(4, 2, 3, dtype=torch.float64)).requires_grad_()
    affine_bias = (0.2 * torch.randn(4, 2, 2, dtype=torch.float64)).requires_grad_()
    initial = (0.2 * torch.randn(2, 2, dtype=torch.float64)).requires_grad_()

    def function(c: torch.Tensor, b: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return parallel_affine_scan(c, b, s)

    assert torch.autograd.gradcheck(
        function, (coefficients, affine_bias, initial), eps=1e-6, atol=1e-5, rtol=1e-4
    )


def test_chunkwise_delta_gradients_match_finite_differences() -> None:
    torch.manual_seed(7)
    initial = (0.1 * torch.randn(2, 2, dtype=torch.float64)).requires_grad_()
    keys = (0.3 * torch.randn(3, 2, dtype=torch.float64)).requires_grad_()
    values = (0.3 * torch.randn(3, 2, dtype=torch.float64)).requires_grad_()
    beta = torch.full((3,), 0.4, dtype=torch.float64, requires_grad=True)
    queries = (0.3 * torch.randn(3, 2, dtype=torch.float64)).requires_grad_()

    def function(
        m: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        q: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return delta_memory_chunkwise(m, k, v, gate, q, chunk_size=2)

    assert torch.autograd.gradcheck(
        function,
        (initial, keys, values, beta, queries),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
