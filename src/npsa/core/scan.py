"""Structured lower-triangular 2x2 affine recurrence and prefix scan."""

from __future__ import annotations

import torch
from torch import Tensor


def _validate_maps(coefficients: Tensor, affine_bias: Tensor) -> None:
    if coefficients.ndim < 3 or coefficients.shape[-1] != 3:
        raise ValueError("coefficients must have shape (..., time, state_dim, 3)")
    if affine_bias.ndim < 3 or affine_bias.shape[-1] != 2:
        raise ValueError("affine_bias must have shape (..., time, state_dim, 2)")
    if coefficients.shape[:-1] != affine_bias.shape[:-1]:
        raise ValueError("coefficients and affine_bias axes must match")


def compose_affine(
    second_coefficients: Tensor,
    second_bias: Tensor,
    first_coefficients: Tensor,
    first_bias: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compose ``first`` followed by ``second`` without forming dense matrices.

    Coefficients store ``(top_left, bottom_left, bottom_right)``. The omitted
    top-right entry is exactly zero and remains zero under this operation.
    """

    _validate_maps(second_coefficients, second_bias)
    _validate_maps(first_coefficients, first_bias)
    if second_coefficients.shape != first_coefficients.shape:
        raise ValueError("both maps must have identical coefficient shapes")

    a2, c2, d2 = second_coefficients.unbind(dim=-1)
    a1, c1, d1 = first_coefficients.unbind(dim=-1)
    composed_coefficients = torch.stack(
        (a2 * a1, c2 * a1 + d2 * c1, d2 * d1), dim=-1
    )

    b10, b11 = first_bias.unbind(dim=-1)
    b20, b21 = second_bias.unbind(dim=-1)
    composed_bias = torch.stack(
        (a2 * b10 + b20, c2 * b10 + d2 * b11 + b21), dim=-1
    )
    return composed_coefficients, composed_bias


def apply_affine(coefficients: Tensor, affine_bias: Tensor, state: Tensor) -> Tensor:
    """Apply lower-triangular coordinate maps to state ``(..., d_s, 2)``."""

    if coefficients.shape[-1] != 3 or affine_bias.shape[-1] != 2:
        raise ValueError("invalid structured affine map")
    if state.shape[-1] != 2:
        raise ValueError("state must have final axis (dendritic, fast) of length 2")
    a, c, d = coefficients.unbind(dim=-1)
    x, y = state.unbind(dim=-1)
    b0, b1 = affine_bias.unbind(dim=-1)
    return torch.stack((a * x + b0, c * x + d * y + b1), dim=-1)


def structured_affine_maps(
    decay: Tensor,
    interaction: Tensor,
    transition: Tensor,
    dendritic_input: Tensor,
) -> tuple[Tensor, Tensor]:
    """Build one-step Eq. 27 maps and Eq. 26 affine biases.

    All inputs have shape ``(..., time, d_s)`` and are presumed predetermined
    for the scanned block, as required by the v1.4 contract.
    """

    if not (
        decay.shape
        == interaction.shape
        == transition.shape
        == dendritic_input.shape
    ):
        raise ValueError("decay, interaction, transition, and input shapes must match")
    if decay.ndim < 2:
        raise ValueError("inputs must include time and state dimensions")

    one_minus_decay_input = (1.0 - decay) * dendritic_input
    coefficients = torch.stack(
        (decay, interaction * decay, transition), dim=-1
    )
    affine_bias = torch.stack(
        (one_minus_decay_input, interaction * one_minus_decay_input), dim=-1
    )
    return coefficients, affine_bias


def associative_prefix(
    coefficients: Tensor, affine_bias: Tensor
) -> tuple[Tensor, Tensor]:
    """Inclusive Hillis-Steele prefix scan using Eq. 28 composition.

    The Python loop has logarithmic depth; each round operates on all eligible
    time positions as one tensor operation. This is a correctness reference,
    not a claim about hardware speed.
    """

    _validate_maps(coefficients, affine_bias)
    length = coefficients.shape[-3]
    if length < 1:
        raise ValueError("the scan requires at least one time step")

    prefix_coefficients = coefficients
    prefix_bias = affine_bias
    offset = 1
    while offset < length:
        tail_coefficients, tail_bias = compose_affine(
            prefix_coefficients[..., offset:, :, :],
            prefix_bias[..., offset:, :, :],
            prefix_coefficients[..., :-offset, :, :],
            prefix_bias[..., :-offset, :, :],
        )
        prefix_coefficients = torch.cat(
            (prefix_coefficients[..., :offset, :, :], tail_coefficients), dim=-3
        )
        prefix_bias = torch.cat(
            (prefix_bias[..., :offset, :, :], tail_bias), dim=-3
        )
        offset *= 2
    return prefix_coefficients, prefix_bias


def sequential_affine_scan(
    coefficients: Tensor, affine_bias: Tensor, initial_state: Tensor
) -> Tensor:
    """Token-by-token reference recurrence for Eq. 26."""

    _validate_maps(coefficients, affine_bias)
    if initial_state.shape != coefficients.shape[:-3] + coefficients.shape[-2:-1] + (2,):
        raise ValueError("initial_state must have shape (..., state_dim, 2)")
    state = initial_state
    outputs: list[Tensor] = []
    for step in range(coefficients.shape[-3]):
        state = apply_affine(
            coefficients.select(dim=-3, index=step),
            affine_bias.select(dim=-3, index=step),
            state,
        )
        outputs.append(state)
    return torch.stack(outputs, dim=-3)


def parallel_affine_scan(
    coefficients: Tensor, affine_bias: Tensor, initial_state: Tensor
) -> Tensor:
    """Evaluate every state from associative inclusive prefixes."""

    prefix_coefficients, prefix_bias = associative_prefix(coefficients, affine_bias)
    return apply_affine(
        prefix_coefficients,
        prefix_bias,
        initial_state.unsqueeze(dim=-3),
    )
