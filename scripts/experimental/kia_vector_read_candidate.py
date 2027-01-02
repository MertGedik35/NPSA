"""Opt-in diagnostic rank and context candidates; not frozen reference.
Rank batches stable sorting/ID transfer without changing score arithmetic.
Context additionally reuses differentiable payload means and batches projection;
its accumulation order may differ. No concurrent mutation or custom module hooks.
"""
from contextlib import contextmanager
import math
from unittest.mock import patch
import torch
from torch import Tensor
from npsa.kia.records import RecordByteBreakdown, StoreVersionError, tensor_nbytes
from npsa.kia.routing import AccessByteCount, KIAReadResult, KIAReference, PreparedKIAAccess
from npsa.kia.store import StoreSnapshot
from kia_grouped_read_candidate import (
    _REFERENCE_READ, _snapshot_stamp, _assert_unchanged, grouped_scope, read_prepared_grouped,
)

def read_prepared_vector(
    self,
    prepared: PreparedKIAAccess,
    token_hidden: Tensor,
    *,
    execution_chunk_size: int,
    batch_context: bool = False,
) -> KIAReadResult:
    """Perform one stage's token Top-K/read from shared prepared access."""

    # The reference remains the path for subclasses, inference tensors or
    # root-only routing. No assumption is made about user-defined implementations.
    if type(self) is not KIAReference or type(prepared.snapshot) is not StoreSnapshot or prepared.root_only:
        return _REFERENCE_READ(self, prepared, token_hidden,
                               execution_chunk_size=execution_chunk_size)
    # Preserve module-hook call order and custom embedding/projection semantics.
    if any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
           for m in self.modules()):
        return read_prepared_grouped(self, prepared, token_hidden,
                                     execution_chunk_size=execution_chunk_size)
    snapshot = prepared.snapshot
    stamps = _snapshot_stamp(snapshot)
    if stamps is None:
        return _REFERENCE_READ(self, prepared, token_hidden,
                               execution_chunk_size=execution_chunk_size)
    if execution_chunk_size <= 0:
        raise ValueError("execution_chunk_size must be positive")
    self._validate_hidden(token_hidden)
    if token_hidden.ndim != 2 or token_hidden.shape[0] < 1:
        raise ValueError("token_hidden must have shape [block_tokens, model_dim]")
    snapshot = prepared.snapshot
    snapshot.validate_coherence()
    root = snapshot.root
    if root.encoder_version != prepared.expected_encoder_version:
        raise StoreVersionError("stale encoder metadata")

    token_count = token_hidden.shape[0]
    route_query = self.make_route_query(token_hidden)
    if prepared.root_only:
        context = self.root_context(
            route_query, root.root_summary.expand(token_count, -1)
        )
        empty_ids = torch.empty(
            token_count, 0, dtype=torch.int64, device=token_hidden.device
        )
        empty_scores = token_hidden.new_empty(token_count, 0)
        return KIAReadResult(
            snapshot_version=root.store_version,
            block_query=prepared.block_query,
            block_scores=prepared.block_scores,
            shortlist_ids=prepared.shortlist_ids,
            route_query=route_query,
            candidate_scores=empty_scores,
            selected_chunk_ids=empty_ids,
            selected_scores=empty_scores,
            selected_weights=empty_scores,
            context_read=context,
            access_bytes=AccessByteCount(
                root_summary_bytes=token_count * tensor_nbytes(root.root_summary)
            ),
        )

    scale = math.sqrt(self.route_dim)
    score_parts: list[Tensor] = []
    selected_ids: list[Tensor] = []
    selected_scores: list[Tensor] = []
    selected_weights: list[Tensor] = []
    contexts: list[Tensor] = []
    record_index_bytes = 0
    chunk_summary_bytes = 0
    payload_bytes = 0
    # Strictly call-local; nothing survives the stage read. Only touched records
    # are opened, in original first-use order. Never cache context or embeddings.
    validated = {}
    payloads = {}

    if (prepared.shortlist_ids.ndim != 1 or prepared.shortlist_ids.dtype != torch.int64
            or prepared.selected_limit < 0):
        return read_prepared_grouped(self, prepared, token_hidden,
                                     execution_chunk_size=execution_chunk_size)
    for start in range(0, token_count, execution_chunk_size):
        stop = min(start + execution_chunk_size, token_count)
        queries = route_query[start:stop]
        # Preserve the exact original GEMV and score graph. Batch only ranking
        # and host transfer, with identical stable ascending-ID tie breaks.
        block_scores = [(prepared.candidate_keys @ q) / scale
                        + prepared.candidate_block_scores for q in queries]
        by_id = torch.argsort(prepared.shortlist_ids, stable=True)
        rank = torch.argsort(torch.stack([v.detach() for v in block_scores])[:, by_id],
                             dim=-1, descending=True, stable=True)
        chosen = by_id[rank[:, :prepared.selected_limit]]
        block_ids = prepared.shortlist_ids[chosen]
        hosts = block_ids.tolist()
        for query, final_scores, chosen_local, ids, host_ids in zip(
                queries, block_scores, chosen, block_ids, hosts):
            score_parts.append(final_scores)
            scores = final_scores[chosen_local]
            weights = torch.softmax(scores, dim=-1) if scores.numel() else scores
            root_value = self.root_context(query, root.root_summary)
            if ids.numel():
                chunk_values: list[Tensor] = []
                for chunk_id in host_ids:
                    if chunk_id not in validated:
                        record = snapshot.get_record(
                            chunk_id,
                            expected_store_version=root.store_version,
                            expected_encoder_version=prepared.expected_encoder_version,
                        )
                        sizes: RecordByteBreakdown = record.byte_breakdown()
                        validated[chunk_id] = (record, sizes)
                    else:
                        record, sizes = validated[chunk_id]
                    # Count every logical access exactly as the reference does.
                    record_index_bytes += sizes.index_bytes
                    chunk_summary_bytes += sizes.summary_bytes
                    payload_bytes += sizes.payload_bytes
                    if batch_context:
                        # Identical payload mean per record, reused within this
                        # stage only. Projection is batched per token.
                        if chunk_id not in payloads:
                            token_ids = record.token_ids
                            if token_ids.dtype != torch.int64 or token_ids.ndim != 1 or token_ids.numel() < 1:
                                raise ValueError("exact chunk token_ids must be a nonempty int64 vector")
                            if torch.any(token_ids < 0) or torch.any(token_ids >= self.vocab_size):
                                raise ValueError("exact chunk contains a token outside the embedding vocabulary")
                            payloads[chunk_id] = self.token_embedding(token_ids).mean(dim=0)
                        chunk_values.append(torch.cat((query, payloads[chunk_id], record.summary), dim=-1))
                    else:
                        chunk_values.append(self.chunk_context(query, record.token_ids, record.summary))
                chunk_tensor = torch.stack(chunk_values)
                if batch_context:
                    chunk_tensor = torch.tanh(self.chunk_projection(chunk_tensor))
                context = root_value + (
                    weights.unsqueeze(-1) * chunk_tensor
                ).sum(dim=0)
            else:
                context = root_value
            selected_ids.append(ids)
            selected_scores.append(scores)
            selected_weights.append(weights)
            contexts.append(context)

    # Fail closed on tracked in-place mutation anywhere in the snapshot, and
    # independently recheck root coherence and all touched payload hashes before
    # releasing any result. Unselected payloads stay unopened.
    _assert_unchanged(snapshot, stamps)
    snapshot.validate_coherence()
    for record, _ in validated.values():
        record.validate()
    _assert_unchanged(snapshot, stamps)

    candidate_scores = (
        torch.stack(score_parts)
        if score_parts
        else token_hidden.new_empty(token_count, 0)
    )
    selected_id_tensor = (
        torch.stack(selected_ids)
        if selected_ids
        else torch.empty(token_count, 0, dtype=torch.int64, device=token_hidden.device)
    )
    selected_score_tensor = (
        torch.stack(selected_scores)
        if selected_scores
        else token_hidden.new_empty(token_count, 0)
    )
    selected_weight_tensor = (
        torch.stack(selected_weights)
        if selected_weights
        else token_hidden.new_empty(token_count, 0)
    )
    token_index_bytes = token_count * (
        tensor_nbytes(prepared.candidate_keys)
        + tensor_nbytes(prepared.shortlist_ids)
    )
    return KIAReadResult(
        snapshot_version=root.store_version,
        block_query=prepared.block_query,
        block_scores=prepared.block_scores,
        shortlist_ids=prepared.shortlist_ids,
        route_query=route_query,
        candidate_scores=candidate_scores,
        selected_chunk_ids=selected_id_tensor,
        selected_scores=selected_score_tensor,
        selected_weights=selected_weight_tensor,
        context_read=torch.stack(contexts),
        access_bytes=AccessByteCount(
            token_index_bytes=token_index_bytes,
            record_index_bytes=record_index_bytes,
            root_summary_bytes=token_count * tensor_nbytes(root.root_summary),
            chunk_summary_bytes=chunk_summary_bytes,
            payload_bytes=payload_bytes,
        ),
    )


@contextmanager
def vector_scope(*, mode="rank"):
    if mode not in ("grouped", "rank", "context"):
        raise ValueError("unknown mode")
    with grouped_scope():
        if mode == "grouped":
            yield
        else:
            def read(self, *args, **kwargs):
                return read_prepared_vector(self, *args, batch_context=(mode == "context"), **kwargs)
            with patch.object(KIAReference, "read_prepared", read):
                yield
