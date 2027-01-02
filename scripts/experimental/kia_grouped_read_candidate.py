"""Experimental per-stage exact-read grouping; never a persistent cache.
Scoped to single-threaded frozen-reference execution with no concurrent writes.
PyTorch version checks catch tracked in-place mutation; unsafe .data writes or
foreign raw-storage writers are outside the contract. Recheck hashes before
returning to catch persistent corruption. Frozen reference is untouched.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import fields
import math
from unittest.mock import patch

import torch
from torch import Tensor
from npsa.kia.records import RecordByteBreakdown, RecordIntegrityError, StoreVersionError, tensor_nbytes
from npsa.kia.routing import AccessByteCount, KIAReadResult, KIAReference, PreparedKIAAccess, stable_topk
from npsa.kia.store import StoreSnapshot
from kia_exact_read_candidate import candidate_scope

_REFERENCE_READ = KIAReference.read_prepared


def _snapshot_stamp(snapshot):
    """Identity, non-tensor metadata, and tensor mutation version."""
    items = (snapshot.root, *snapshot.records)
    stamps = []
    try:
        for obj in items:
            values = []
            for field in fields(obj):
                value = getattr(obj, field.name)
                values.append((field.name, value, value._version if isinstance(value, Tensor) else None))
            stamps.append((obj, values))
    except RuntimeError:
        # Inference tensors expose no version counter; do not group.
        return None
    return stamps


def _assert_unchanged(snapshot, stamps):
    current = (snapshot.root, *snapshot.records)
    if len(current) != len(stamps):
        raise RecordIntegrityError("snapshot mutated during grouped read")
    for obj, (original, values) in zip(current, stamps):
        if obj is not original:
            raise RecordIntegrityError("snapshot mutated during grouped read")
        for name, old, version in values:
            value = getattr(obj, name)
            if version is not None:
                if value is not old or value._version != version:
                    raise RecordIntegrityError("snapshot mutated during grouped read")
            elif value != old:
                raise RecordIntegrityError("snapshot mutated during grouped read")


def read_prepared_grouped(
    self,
    prepared: PreparedKIAAccess,
    token_hidden: Tensor,
    *,
    execution_chunk_size: int,
) -> KIAReadResult:
    """Perform one stage's token Top-K/read from shared prepared access."""

    # The reference remains the path for subclasses, inference tensors or
    # root-only routing. No assumption is made about user-defined implementations.
    if type(self) is not KIAReference or type(prepared.snapshot) is not StoreSnapshot or prepared.root_only:
        return _REFERENCE_READ(self, prepared, token_hidden,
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

    for start in range(0, token_count, execution_chunk_size):
        stop = min(start + execution_chunk_size, token_count)
        for query in route_query[start:stop]:
            final_scores = (
                prepared.candidate_keys @ query
            ) / scale + prepared.candidate_block_scores
            score_parts.append(final_scores)
            chosen_local = stable_topk(
                final_scores, prepared.shortlist_ids, prepared.selected_limit
            )
            ids = prepared.shortlist_ids[chosen_local]
            scores = final_scores[chosen_local]
            weights = torch.softmax(scores, dim=-1) if scores.numel() else scores
            root_value = self.root_context(query, root.root_summary)
            if ids.numel():
                chunk_values: list[Tensor] = []
                for chunk_id in ids.tolist():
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
                    chunk_values.append(
                        self.chunk_context(query, record.token_ids, record.summary)
                    )
                context = root_value + (
                    weights.unsqueeze(-1) * torch.stack(chunk_values)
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
def grouped_scope(*, grouped=True):
    """Compose with the best prior candidate; opt-in only."""
    with candidate_scope(batched=True, single_serialization=True, direct=False):
        if grouped:
            with patch.object(KIAReference, "read_prepared", read_prepared_grouped):
                yield
        else:
            yield
