"""Causal deterministic routing and selected-score weighted KIA reads."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from npsa.kia.records import RecordByteBreakdown, StoreVersionError, tensor_nbytes
from npsa.kia.store import SessionStore, StoreSnapshot


RoutingPolicy = Literal["kia", "flat", "full"]


def stable_topk(scores: Tensor, chunk_ids: Tensor, limit: int) -> Tensor:
    """Return score-ranked positions with ascending ``chunk_id`` tie breaks."""

    if scores.ndim != 1 or chunk_ids.ndim != 1 or scores.shape != chunk_ids.shape:
        raise ValueError("scores and chunk_ids must be one-dimensional and shape-matched")
    if chunk_ids.dtype != torch.int64:
        raise ValueError("chunk_ids must use int64")
    if limit < 0:
        raise ValueError("selection limit must be nonnegative")
    if scores.numel() == 0 or limit == 0:
        return torch.empty(0, dtype=torch.int64, device=scores.device)
    by_id = torch.argsort(chunk_ids, stable=True)
    ranked_in_id_order = torch.argsort(scores[by_id], descending=True, stable=True)
    return by_id[ranked_in_id_order[: min(limit, scores.numel())]]


@dataclass(frozen=True)
class AccessByteCount:
    """Logical reads under v1.4.1 Eq. A10, never physical-cache adjusted."""

    block_index_bytes: int = 0
    token_index_bytes: int = 0
    record_index_bytes: int = 0
    root_summary_bytes: int = 0
    chunk_summary_bytes: int = 0
    payload_bytes: int = 0

    @property
    def index_bytes(self) -> int:
        return self.block_index_bytes + self.token_index_bytes + self.record_index_bytes

    @property
    def summary_bytes(self) -> int:
        return self.root_summary_bytes + self.chunk_summary_bytes

    @property
    def access_bytes(self) -> int:
        return self.index_bytes + self.summary_bytes + self.payload_bytes

    def __add__(self, other: AccessByteCount) -> AccessByteCount:
        if not isinstance(other, AccessByteCount):
            return NotImplemented
        return AccessByteCount(
            block_index_bytes=self.block_index_bytes + other.block_index_bytes,
            token_index_bytes=self.token_index_bytes + other.token_index_bytes,
            record_index_bytes=self.record_index_bytes + other.record_index_bytes,
            root_summary_bytes=self.root_summary_bytes + other.root_summary_bytes,
            chunk_summary_bytes=self.chunk_summary_bytes + other.chunk_summary_bytes,
            payload_bytes=self.payload_bytes + other.payload_bytes,
        )


@dataclass(frozen=True)
class KIAReadResult:
    """One immutable block-start snapshot evaluated for a token block."""

    snapshot_version: int
    block_query: Tensor
    block_scores: Tensor
    shortlist_ids: Tensor
    route_query: Tensor
    candidate_scores: Tensor
    selected_chunk_ids: Tensor
    selected_scores: Tensor
    selected_weights: Tensor
    context_read: Tensor
    access_bytes: AccessByteCount


@dataclass(frozen=True)
class PreparedKIAAccess:
    """One validated block-start snapshot, query and StableTopW result.

    The object is immutable and can be consumed by both D=2 stages. Its
    ``access_bytes`` contains only the logical work shared by the block; each
    stage read reports its own token/detail work separately.
    """

    snapshot: StoreSnapshot
    expected_encoder_version: str
    policy: RoutingPolicy
    root_only: bool
    block_query: Tensor
    block_scores: Tensor
    shortlist_ids: Tensor
    candidate_keys: Tensor
    candidate_block_scores: Tensor
    selected_limit: int
    access_bytes: AccessByteCount


def _text_nbytes(value: str) -> int:
    return 8 + len(value.encode("utf-8"))


class KIAReference(nn.Module):
    """Learnable CPU reference for v1.4.1 Eqs. A1 and A3--A7.

    Top-W/Top-K membership is discrete. Conditional on the selected sets, the
    gathered combined scores remain differentiable and directly determine the
    softmax read weights.
    """

    def __init__(
        self,
        *,
        model_dim: int,
        route_dim: int,
        summary_dim: int,
        context_dim: int,
        vocab_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        dimensions = (model_dim, route_dim, summary_dim, context_dim, vocab_size)
        if any(value <= 0 for value in dimensions):
            raise ValueError("all KIA dimensions must be positive")
        factory = {"dtype": dtype, "device": device}
        self.model_dim = model_dim
        self.route_dim = route_dim
        self.summary_dim = summary_dim
        self.context_dim = context_dim
        self.vocab_size = vocab_size

        self.beginning_of_sequence = nn.Parameter(torch.zeros(model_dim, **factory))
        self.empty_summary = nn.Parameter(torch.zeros(summary_dim, **factory))
        self.block_norm = nn.LayerNorm(model_dim + summary_dim, **factory)
        self.block_projection = nn.Linear(
            model_dim + summary_dim, route_dim, **factory
        )
        self.token_norm = nn.LayerNorm(model_dim, **factory)
        self.token_projection = nn.Linear(model_dim, route_dim, **factory)
        self.record_norm = nn.LayerNorm(model_dim, **factory)
        self.key_projection = nn.Linear(model_dim, route_dim, **factory)
        self.summary_projection = nn.Linear(model_dim, summary_dim, **factory)
        self.root_projection = nn.Linear(
            route_dim + summary_dim, context_dim, **factory
        )
        self.token_embedding = nn.Embedding(vocab_size, summary_dim, **factory)
        self.chunk_projection = nn.Linear(
            route_dim + 2 * summary_dim, context_dim, **factory
        )

    def create_store(
        self,
        *,
        session_id: str,
        encoder_version: str,
        routing_block_size: int,
    ) -> SessionStore:
        return SessionStore(
            session_id=session_id,
            encoder_version=encoder_version,
            empty_summary=self.empty_summary,
            route_dim=self.route_dim,
            routing_block_size=routing_block_size,
        )

    def encode_completed_block(self, completed_hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Produce Eq. A3 metadata only after a block has completed."""

        self._validate_hidden(completed_hidden)
        if completed_hidden.ndim != 2 or completed_hidden.shape[0] < 1:
            raise ValueError("completed_hidden must have shape [block_tokens, model_dim]")
        pooled = completed_hidden.mean(dim=0)
        normalized = self.record_norm(pooled)
        key = F.normalize(self.key_projection(normalized), dim=-1)
        summary = self.summary_projection(normalized)
        return key, summary

    def make_block_query(self, previous_hidden: Tensor | None, root_summary: Tensor) -> Tensor:
        """Compute Eq. A1 from pre-block state and the captured root only."""

        if previous_hidden is None:
            previous_hidden = self.beginning_of_sequence
        if previous_hidden.shape != (self.model_dim,):
            raise ValueError("previous_hidden must have shape [model_dim]")
        if root_summary.shape != (self.summary_dim,):
            raise ValueError("root_summary must have shape [summary_dim]")
        joined = torch.cat((previous_hidden, root_summary), dim=-1)
        return F.normalize(self.block_projection(self.block_norm(joined)), dim=-1)

    def make_route_query(self, hidden: Tensor) -> Tensor:
        self._validate_hidden(hidden)
        return F.normalize(self.token_projection(self.token_norm(hidden)), dim=-1)

    def root_context(self, route_query: Tensor, root_summary: Tensor) -> Tensor:
        return torch.tanh(self.root_projection(torch.cat((route_query, root_summary), -1)))

    def chunk_context(self, route_query: Tensor, token_ids: Tensor, summary: Tensor) -> Tensor:
        if token_ids.dtype != torch.int64 or token_ids.ndim != 1 or token_ids.numel() < 1:
            raise ValueError("exact chunk token_ids must be a nonempty int64 vector")
        if torch.any(token_ids < 0) or torch.any(token_ids >= self.vocab_size):
            raise ValueError("exact chunk contains a token outside the embedding vocabulary")
        payload = self.token_embedding(token_ids).mean(dim=0)
        joined = torch.cat((route_query, payload, summary), dim=-1)
        return torch.tanh(self.chunk_projection(joined))

    def read_block(
        self,
        snapshot: StoreSnapshot,
        token_hidden: Tensor,
        *,
        expected_encoder_version: str,
        width: int,
        k: int,
        execution_chunk_size: int,
        previous_hidden: Tensor | None = None,
        policy: RoutingPolicy = "kia",
    ) -> KIAReadResult:
        """Read one block through the reusable shared-block interface."""

        prepared = self.prepare_block(
            snapshot,
            expected_encoder_version=expected_encoder_version,
            width=width,
            k=k,
            previous_hidden=previous_hidden,
            policy=policy,
        )
        stage_read = self.read_prepared(
            prepared,
            token_hidden,
            execution_chunk_size=execution_chunk_size,
        )
        return KIAReadResult(
            snapshot_version=stage_read.snapshot_version,
            block_query=stage_read.block_query,
            block_scores=stage_read.block_scores,
            shortlist_ids=stage_read.shortlist_ids,
            route_query=stage_read.route_query,
            candidate_scores=stage_read.candidate_scores,
            selected_chunk_ids=stage_read.selected_chunk_ids,
            selected_scores=stage_read.selected_scores,
            selected_weights=stage_read.selected_weights,
            context_read=stage_read.context_read,
            access_bytes=prepared.access_bytes + stage_read.access_bytes,
        )

    def prepare_block(
        self,
        snapshot: StoreSnapshot,
        *,
        expected_encoder_version: str,
        width: int,
        k: int,
        previous_hidden: Tensor | None = None,
        policy: RoutingPolicy = "kia",
    ) -> PreparedKIAAccess:
        """Validate and prepare the single block query/StableTopW operation."""

        if width < 0 or k < 0:
            raise ValueError("width and k must be nonnegative")
        if policy not in ("kia", "flat", "full"):
            raise ValueError(f"unknown routing policy {policy!r}")
        snapshot.validate_coherence()
        root = snapshot.root
        if root.encoder_version != expected_encoder_version:
            raise StoreVersionError("stale encoder metadata")
        if root.store_key.shape[-1] != self.route_dim:
            raise ValueError("store route dimension does not match the KIA module")
        if root.root_summary.shape != (self.summary_dim,):
            raise ValueError("store summary dimension does not match the KIA module")

        block_query = self.make_block_query(previous_hidden, root.root_summary)
        root_meta = 16 + _text_nbytes(root.session_id) + _text_nbytes(root.encoder_version)
        root_only = k == 0 and policy != "full"
        if root_only:
            block_scores = root.store_key.new_empty(0)
            candidate_ids = torch.empty(
                0, dtype=torch.int64, device=root.chunk_ids.device
            )
            candidate_keys = root.store_key.new_empty(0, self.route_dim)
            candidate_block_scores = root.store_key.new_empty(0)
            selected_limit = 0
            block_index_bytes = root_meta
        else:
            scale = math.sqrt(self.route_dim)
            block_scores = (root.store_key @ block_query) / scale
            inspected = width if policy == "kia" else root.chunk_count
            candidate_rows = stable_topk(block_scores, root.chunk_ids, inspected)
            candidate_ids = root.chunk_ids[candidate_rows]
            candidate_keys = root.store_key[candidate_rows]
            candidate_block_scores = block_scores[candidate_rows]
            selected_limit = (
                root.chunk_count
                if policy == "full"
                else min(k, candidate_ids.numel())
            )
            block_index_bytes = (
                root_meta + tensor_nbytes(root.store_key) + tensor_nbytes(root.chunk_ids)
            )
        return PreparedKIAAccess(
            snapshot=snapshot,
            expected_encoder_version=expected_encoder_version,
            policy=policy,
            root_only=root_only,
            block_query=block_query,
            block_scores=block_scores,
            shortlist_ids=candidate_ids,
            candidate_keys=candidate_keys,
            candidate_block_scores=candidate_block_scores,
            selected_limit=selected_limit,
            access_bytes=AccessByteCount(
                block_index_bytes=block_index_bytes,
                root_summary_bytes=tensor_nbytes(root.root_summary),
            ),
        )

    def read_prepared(
        self,
        prepared: PreparedKIAAccess,
        token_hidden: Tensor,
        *,
        execution_chunk_size: int,
    ) -> KIAReadResult:
        """Perform one stage's token Top-K/read from shared prepared access."""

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
                        record = snapshot.get_record(
                            chunk_id,
                            expected_store_version=root.store_version,
                            expected_encoder_version=prepared.expected_encoder_version,
                        )
                        sizes: RecordByteBreakdown = record.byte_breakdown()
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

    def _validate_hidden(self, hidden: Tensor) -> None:
        if hidden.ndim < 1 or hidden.shape[-1] != self.model_dim:
            raise ValueError(
                f"hidden must end in model_dim={self.model_dim}, got {tuple(hidden.shape)}"
            )
