"""End-to-end G0-KIA session clock over caller-supplied causal hidden states."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from npsa.kia.routing import KIAReadResult, KIAReference, RoutingPolicy
from npsa.kia.store import SessionStore, absolute_block_spans


@dataclass(frozen=True)
class BlockExecution:
    """One routing block, from captured snapshot through atomic publication."""

    chunk_id: int
    token_start: int
    token_end: int
    read: KIAReadResult
    published_version: int


@dataclass(frozen=True)
class SessionExecution:
    """Complete causal KIA trace without MREH, training, or G1 evaluation."""

    blocks: tuple[BlockExecution, ...]
    final_store_version: int

    @property
    def context_read(self) -> Tensor:
        if not self.blocks:
            raise ValueError("an empty session has no token context tensor")
        return torch.cat([block.read.context_read for block in self.blocks], dim=0)


def run_kia_session(
    module: KIAReference,
    store: SessionStore,
    token_ids: Tensor,
    causal_hidden: Tensor,
    *,
    encoder_version: str,
    tokenizer_version: str,
    source_id: str,
    width: int,
    k: int,
    execution_chunk_size: int,
    policy: RoutingPolicy = "kia",
) -> SessionExecution:
    """Apply the absolute block clock and publish only after each block output.

    ``causal_hidden[t]`` is the caller-provided pre-fusion final-stage state for
    token ``t``. This reference never pools the current block to form its block
    query; completed states are used only for post-output record publication.
    """

    if token_ids.dtype != torch.int64 or token_ids.ndim != 1:
        raise ValueError("token_ids must be a one-dimensional int64 tensor")
    if causal_hidden.ndim != 2 or causal_hidden.shape[0] != token_ids.numel():
        raise ValueError("causal_hidden must have one row per token")
    if causal_hidden.shape[-1] != module.model_dim:
        raise ValueError("causal_hidden has the wrong model dimension")
    if token_ids.numel() == 0:
        snapshot = store.snapshot(expected_encoder_version=encoder_version)
        return SessionExecution(
            blocks=(), final_store_version=snapshot.root.store_version
        )

    spans = absolute_block_spans(token_ids.numel(), store.routing_block_size)
    executions: list[BlockExecution] = []
    for chunk_id, (token_start, token_end) in enumerate(spans):
        start = token_start - 1
        stop = token_end
        snapshot = store.snapshot(expected_encoder_version=encoder_version)
        previous_hidden = None if start == 0 else causal_hidden[start - 1]
        read = module.read_block(
            snapshot,
            causal_hidden[start:stop],
            expected_encoder_version=encoder_version,
            width=width,
            k=k,
            execution_chunk_size=execution_chunk_size,
            previous_hidden=previous_hidden,
            policy=policy,
        )
        key, summary = module.encode_completed_block(causal_hidden[start:stop])
        staged = store.stage_chunk(
            base_version=snapshot.root.store_version,
            chunk_id=chunk_id,
            token_start=token_start,
            token_end=token_end,
            token_ids=token_ids[start:stop],
            tokenizer_version=tokenizer_version,
            source_id=f"{source_id}:{chunk_id}",
            key=key,
            summary=summary,
        )
        published = store.publish(staged)
        executions.append(
            BlockExecution(
                chunk_id=chunk_id,
                token_start=token_start,
                token_end=token_end,
                read=read,
                published_version=published.root.store_version,
            )
        )
    return SessionExecution(
        blocks=tuple(executions),
        final_store_version=executions[-1].published_version,
    )
