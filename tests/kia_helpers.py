from __future__ import annotations

import torch
from torch.nn import functional as F

from npsa.kia import KIAReference, SessionStore


MODEL_DIM = 5
ROUTE_DIM = 3
SUMMARY_DIM = 4
CONTEXT_DIM = 6
VOCAB_SIZE = 128
BLOCK_SIZE = 4
ENCODER_VERSION = "encoder-v1"


def make_module(
    seed: int = 123, *, dtype: torch.dtype = torch.float64
) -> KIAReference:
    torch.manual_seed(seed)
    return KIAReference(
        model_dim=MODEL_DIM,
        route_dim=ROUTE_DIM,
        summary_dim=SUMMARY_DIM,
        context_dim=CONTEXT_DIM,
        vocab_size=VOCAB_SIZE,
        dtype=dtype,
    )


def make_store(module: KIAReference, *, session_id: str = "session-a") -> SessionStore:
    return module.create_store(
        session_id=session_id,
        encoder_version=ENCODER_VERSION,
        routing_block_size=BLOCK_SIZE,
    )


def append_record(
    module: KIAReference,
    store: SessionStore,
    *,
    hidden: torch.Tensor | None = None,
    key: torch.Tensor | None = None,
    summary: torch.Tensor | None = None,
    token_count: int = BLOCK_SIZE,
) -> None:
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    chunk_id = snapshot.root.chunk_count
    if hidden is None:
        generator = torch.Generator().manual_seed(100 + chunk_id)
        dtype = next(module.parameters()).dtype
        hidden = torch.randn(token_count, MODEL_DIM, generator=generator, dtype=dtype)
    if key is None or summary is None:
        encoded_key, encoded_summary = module.encode_completed_block(hidden)
        key = encoded_key if key is None else key
        summary = encoded_summary if summary is None else summary
    token_start = chunk_id * BLOCK_SIZE + 1
    token_end = token_start + token_count - 1
    token_ids = torch.arange(
        token_start, token_end + 1, dtype=torch.int64
    ).remainder(VOCAB_SIZE)
    staged = store.stage_chunk(
        base_version=snapshot.root.store_version,
        chunk_id=chunk_id,
        token_start=token_start,
        token_end=token_end,
        token_ids=token_ids,
        tokenizer_version="tokenizer-v1",
        source_id=f"source-{chunk_id}",
        key=F.normalize(key, dim=-1),
        summary=summary,
    )
    store.publish(staged)


def populated_store(module: KIAReference, count: int = 4) -> SessionStore:
    store = make_store(module)
    for _ in range(count):
        append_record(module, store)
    return store
