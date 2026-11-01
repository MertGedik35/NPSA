"""Causal delta-rule associative memory from NPSA v1.4 Eqs. 29-32."""

from __future__ import annotations

import torch
from torch import Tensor


def _normalize_beta(beta: Tensor, keys: Tensor) -> Tensor:
    expected = keys.shape[:-1]
    if beta.shape == expected + (1,):
        beta = beta.squeeze(dim=-1)
    if beta.shape != expected:
        raise ValueError(f"beta must have shape {expected}, got {tuple(beta.shape)}")
    return beta


def _validate_delta_inputs(
    initial_memory: Tensor,
    keys: Tensor,
    values: Tensor,
    beta: Tensor,
    queries: Tensor,
) -> Tensor:
    if initial_memory.ndim < 2 or keys.ndim < 2 or values.ndim < 2:
        raise ValueError("memory and sequence tensors have insufficient rank")
    if keys.shape[:-1] != queries.shape[:-1]:
        raise ValueError("keys and queries must have matching leading axes")
    if keys.shape[:-1] != values.shape[:-1]:
        raise ValueError("keys and values must have matching leading axes")
    if initial_memory.shape[:-2] != keys.shape[:-2]:
        raise ValueError("initial_memory batch axes must match sequence batch axes")
    if initial_memory.shape[-1] != keys.shape[-1] or queries.shape[-1] != keys.shape[-1]:
        raise ValueError("memory columns, keys, and queries must share d_k")
    if initial_memory.shape[-2] != values.shape[-1]:
        raise ValueError("memory rows and values must share d_v")
    if keys.shape[-2] < 1:
        raise ValueError("the sequence must contain at least one token")
    return _normalize_beta(beta, keys)


def delta_affine_maps(keys: Tensor, values: Tensor, beta: Tensor) -> tuple[Tensor, Tensor]:
    """Return Eq. 31 row-affine maps ``M <- M @ A + B``."""

    if keys.shape[:-1] != values.shape[:-1]:
        raise ValueError("keys and values must have identical leading axes")
    beta = _normalize_beta(beta, keys)
    key_outer = keys.unsqueeze(dim=-1) * keys.unsqueeze(dim=-2)
    eye = torch.eye(keys.shape[-1], dtype=keys.dtype, device=keys.device)
    a_maps = eye - beta[..., None, None] * key_outer
    b_maps = beta[..., None, None] * (
        values.unsqueeze(dim=-1) * keys.unsqueeze(dim=-2)
    )
    return a_maps, b_maps


def compose_delta_maps(
    second_a: Tensor,
    second_b: Tensor,
    first_a: Tensor,
    first_b: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compose chronological memory maps ``first`` then ``second`` (Eq. 32)."""

    if second_a.shape != first_a.shape or second_b.shape != first_b.shape:
        raise ValueError("delta maps being composed must have matching shapes")
    return first_a @ second_a, first_b @ second_a + second_b


def associative_delta_prefix(a_maps: Tensor, b_maps: Tensor) -> tuple[Tensor, Tensor]:
    """Inclusive associative prefixes for the delta memory affine maps."""

    if a_maps.ndim < 3 or a_maps.shape[-1] != a_maps.shape[-2]:
        raise ValueError("A maps must have shape (..., time, d_k, d_k)")
    if b_maps.ndim < 3 or b_maps.shape[:-2] != a_maps.shape[:-2]:
        raise ValueError("B maps must share A's leading and time axes")
    if b_maps.shape[-1] != a_maps.shape[-1]:
        raise ValueError("B map columns must match A dimensions")
    length = a_maps.shape[-3]
    if length < 1:
        raise ValueError("the prefix requires at least one time step")

    prefix_a = a_maps
    prefix_b = b_maps
    offset = 1
    while offset < length:
        tail_a, tail_b = compose_delta_maps(
            prefix_a[..., offset:, :, :],
            prefix_b[..., offset:, :, :],
            prefix_a[..., :-offset, :, :],
            prefix_b[..., :-offset, :, :],
        )
        prefix_a = torch.cat((prefix_a[..., :offset, :, :], tail_a), dim=-3)
        prefix_b = torch.cat((prefix_b[..., :offset, :, :], tail_b), dim=-3)
        offset *= 2
    return prefix_a, prefix_b


def delta_memory_sequential(
    initial_memory: Tensor,
    keys: Tensor,
    values: Tensor,
    beta: Tensor,
    queries: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Read ``M[t-1]`` then write ``M[t]`` token by token."""

    if queries is None:
        queries = keys
    beta = _validate_delta_inputs(initial_memory, keys, values, beta, queries)
    memory = initial_memory
    reads: list[Tensor] = []
    for step in range(keys.shape[-2]):
        key = keys.select(dim=-2, index=step)
        value = values.select(dim=-2, index=step)
        query = queries.select(dim=-2, index=step)
        read = (memory @ query.unsqueeze(dim=-1)).squeeze(dim=-1)
        prediction = (memory @ key.unsqueeze(dim=-1)).squeeze(dim=-1)
        correction = beta.select(dim=-1, index=step).unsqueeze(dim=-1) * (
            value - prediction
        )
        memory = memory + correction.unsqueeze(dim=-1) * key.unsqueeze(dim=-2)
        reads.append(read)
    return torch.stack(reads, dim=-2), memory


def _delta_memory_parallel_block(
    initial_memory: Tensor,
    keys: Tensor,
    values: Tensor,
    beta: Tensor,
    queries: Tensor,
) -> tuple[Tensor, Tensor]:
    beta = _validate_delta_inputs(initial_memory, keys, values, beta, queries)
    a_maps, b_maps = delta_affine_maps(keys, values, beta)
    prefix_a, prefix_b = associative_delta_prefix(a_maps, b_maps)

    batch_axes = keys.shape[:-2]
    d_key = keys.shape[-1]
    d_value = values.shape[-1]
    identity = torch.eye(d_key, dtype=keys.dtype, device=keys.device).reshape(
        (1,) * len(batch_axes) + (1, d_key, d_key)
    ).expand(batch_axes + (1, d_key, d_key))
    zero = torch.zeros(
        batch_axes + (1, d_value, d_key), dtype=keys.dtype, device=keys.device
    )
    exclusive_a = torch.cat((identity, prefix_a[..., :-1, :, :]), dim=-3)
    exclusive_b = torch.cat((zero, prefix_b[..., :-1, :, :]), dim=-3)
    memory_before = initial_memory.unsqueeze(dim=-3) @ exclusive_a + exclusive_b
    reads = (memory_before @ queries.unsqueeze(dim=-1)).squeeze(dim=-1)
    final_memory = initial_memory @ prefix_a[..., -1, :, :] + prefix_b[..., -1, :, :]
    return reads, final_memory


def delta_memory_chunkwise(
    initial_memory: Tensor,
    keys: Tensor,
    values: Tensor,
    beta: Tensor,
    queries: Tensor | None = None,
    *,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Evaluate causal delta memory in associative chunks.

    This dense-prefix implementation validates the v1.4 algebra and boundary
    invariance. It is intentionally not presented as the deferred efficient WY
    or triangular-solver implementation.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if queries is None:
        queries = keys
    beta = _validate_delta_inputs(initial_memory, keys, values, beta, queries)

    memory = initial_memory
    read_chunks: list[Tensor] = []
    length = keys.shape[-2]
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        block_reads, memory = _delta_memory_parallel_block(
            memory,
            keys[..., start:stop, :],
            values[..., start:stop, :],
            beta[..., start:stop],
            queries[..., start:stop, :],
        )
        read_chunks.append(block_reads)
    return torch.cat(read_chunks, dim=-2), memory
