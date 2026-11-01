"""Bounded branch-wise nonlinear computation from NPSA v1.4 Eq. 23."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_ACTIVATIONS: dict[str, Callable[[Tensor], Tensor]] = {
    "tanh": torch.tanh,
    "silu": F.silu,
    "relu": F.relu,
}


class DendriticOperator(nn.Module):
    """Compute a sum of bounded nonlinear dendritic branches.

    The operation is

        p = sum_j V_j phi_j(W_j x + U_j read + Q_j context + b_j).

    The v1.4 specification does not freeze the activation or branch width. They
    are explicit constructor choices here; ``tanh`` is the default.
    """

    def __init__(
        self,
        input_dim: int,
        read_dim: int,
        context_dim: int,
        output_dim: int,
        *,
        branches: int,
        branch_dim: int,
        activation: str = "tanh",
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        dimensions = (input_dim, read_dim, context_dim, output_dim, branches, branch_dim)
        if any(d <= 0 for d in dimensions):
            raise ValueError("all dimensions and the branch count must be positive")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unsupported activation {activation!r}; choose {sorted(_ACTIVATIONS)}")

        factory_kwargs = {"dtype": dtype, "device": device}
        self.input_dim = input_dim
        self.read_dim = read_dim
        self.context_dim = context_dim
        self.output_dim = output_dim
        self.branches = branches
        self.branch_dim = branch_dim
        self.activation_name = activation

        self.weight_input = nn.Parameter(
            torch.empty(branches, branch_dim, input_dim, **factory_kwargs)
        )
        self.weight_read = nn.Parameter(
            torch.empty(branches, branch_dim, read_dim, **factory_kwargs)
        )
        self.weight_context = nn.Parameter(
            torch.empty(branches, branch_dim, context_dim, **factory_kwargs)
        )
        self.bias = nn.Parameter(torch.empty(branches, branch_dim, **factory_kwargs))
        self.weight_output = nn.Parameter(
            torch.empty(branches, output_dim, branch_dim, **factory_kwargs)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for branch in range(self.branches):
            nn.init.xavier_uniform_(self.weight_input[branch])
            nn.init.xavier_uniform_(self.weight_read[branch])
            nn.init.xavier_uniform_(self.weight_context[branch])
            nn.init.xavier_uniform_(self.weight_output[branch])
        nn.init.zeros_(self.bias)

    def forward(self, x: Tensor, read: Tensor, context: Tensor) -> Tensor:
        """Return dendritic features while preserving arbitrary leading axes."""

        self._validate_input("x", x, self.input_dim)
        self._validate_input("read", read, self.read_dim)
        self._validate_input("context", context, self.context_dim)
        if x.shape[:-1] != read.shape[:-1] or x.shape[:-1] != context.shape[:-1]:
            raise ValueError("x, read, and context must have identical leading dimensions")

        preactivation = (
            torch.einsum("...x,rhx->...rh", x, self.weight_input)
            + torch.einsum("...m,rhm->...rh", read, self.weight_read)
            + torch.einsum("...c,rhc->...rh", context, self.weight_context)
            + self.bias
        )
        activated = _ACTIVATIONS[self.activation_name](preactivation)
        branch_outputs = torch.einsum(
            "...rh,roh->...ro", activated, self.weight_output
        )
        return branch_outputs.sum(dim=-2)

    @staticmethod
    def _validate_input(name: str, tensor: Tensor, expected: int) -> None:
        if tensor.ndim < 1 or tensor.shape[-1] != expected:
            raise ValueError(
                f"{name} must end in dimension {expected}, got shape {tuple(tensor.shape)}"
            )
