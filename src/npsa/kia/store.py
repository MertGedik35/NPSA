"""Append-only two-level session store with atomic next-block publication."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

import torch
from torch import Tensor

from npsa.kia.records import (
    ChunkRecord,
    RecordIntegrityError,
    RecordNotFoundError,
    StoreVersionError,
    create_chunk_record,
)


@dataclass(frozen=True)
class RootRecord:
    """Level-0 root and flat index for an immutable published version."""

    session_id: str
    store_version: int
    encoder_version: str
    chunk_count: int
    chunk_ids: Tensor
    token_span: Tensor
    record_store_version: Tensor
    root_summary: Tensor
    store_key: Tensor
    chunk_summary: Tensor
    record_nbytes: Tensor


@dataclass(frozen=True)
class StoreSnapshot:
    """Immutable root plus exact level-1 records visible to one routing block."""

    root: RootRecord
    records: tuple[ChunkRecord, ...]

    def validate_coherence(self) -> None:
        """Validate all routing-visible metadata without opening exact payloads."""

        root = self.root
        n = len(self.records)
        if root.chunk_count != n:
            raise StoreVersionError("root chunk_count does not match payload count")
        if root.store_version != n:
            raise StoreVersionError(
                "root store_version does not match the append-only publication count"
            )
        expected_shapes = {
            "chunk_ids": (n,),
            "token_span": (n, 2),
            "record_store_version": (n,),
            "store_key": (n, root.store_key.shape[-1]),
            "chunk_summary": (n, root.root_summary.shape[-1]),
            "record_nbytes": (n,),
        }
        for name, shape in expected_shapes.items():
            if tuple(getattr(root, name).shape) != shape:
                raise StoreVersionError(f"root {name} has an incoherent shape")
        if root.chunk_ids.dtype != torch.int64:
            raise StoreVersionError("root chunk_ids must use int64")
        if root.token_span.dtype != torch.int64:
            raise StoreVersionError("root token_span must use int64")
        if root.record_store_version.dtype != torch.int64:
            raise StoreVersionError("root record_store_version must use int64")
        if root.record_nbytes.dtype != torch.int64:
            raise StoreVersionError("root record_nbytes must use int64")
        expected_ids = torch.arange(n, dtype=torch.int64, device=root.chunk_ids.device)
        if not torch.equal(root.chunk_ids, expected_ids):
            raise StoreVersionError("root chunk IDs violate the append-only sequence")

        ids = [record.chunk_id for record in self.records]
        if ids != sorted(ids) or len(ids) != len(set(ids)):
            raise StoreVersionError("chunk records must be strictly ordered by chunk_id")
        for row, record in enumerate(self.records):
            if record.session_id != root.session_id:
                raise StoreVersionError("root and payload session IDs differ")
            if record.encoder_version != root.encoder_version:
                raise StoreVersionError("mixed encoder versions are not readable")
            if record.store_version > root.store_version:
                raise StoreVersionError("record version is newer than its root")
            if record.chunk_id != row or record.store_version != row + 1:
                raise StoreVersionError(
                    "payload records violate the append-only publication sequence"
                )
            if (
                int(root.chunk_ids[row]) != record.chunk_id
                or int(root.token_span[row, 0]) != record.token_start
                or int(root.token_span[row, 1]) != record.token_end
            ):
                raise StoreVersionError("root metadata and exact record disagree")
            if int(root.record_store_version[row]) != record.store_version:
                raise StoreVersionError(
                    "root metadata and exact record disagree: "
                    "payload version differs from root index"
                )
            if int(root.record_nbytes[row]) != record.record_nbytes:
                raise RecordIntegrityError(
                    "root metadata and exact record disagree: "
                    "payload byte size differs from root index"
                )
            if not torch.equal(root.store_key[row], record.key):
                raise StoreVersionError("root key and exact record key disagree")
            if not torch.equal(root.chunk_summary[row], record.summary):
                raise StoreVersionError("root summary row and record summary disagree")
        if n:
            expected_root = torch.stack([record.summary for record in self.records]).mean(0)
            if not torch.equal(root.root_summary, expected_root):
                raise StoreVersionError("root summary is not the deterministic running mean")

    def validate(self) -> None:
        """Validate snapshot coherence and every exact payload hash."""

        self.validate_coherence()
        for record in self.records:
            record.validate()

    def get_record(
        self,
        chunk_id: int,
        *,
        expected_store_version: int | None = None,
        expected_encoder_version: str | None = None,
    ) -> ChunkRecord:
        self.validate_coherence()
        if expected_store_version is not None and self.root.store_version != expected_store_version:
            raise StoreVersionError(
                f"stale store snapshot: expected {expected_store_version}, "
                f"got {self.root.store_version}"
            )
        if (
            expected_encoder_version is not None
            and self.root.encoder_version != expected_encoder_version
        ):
            raise StoreVersionError("stale encoder metadata")
        position = torch.searchsorted(
            self.root.chunk_ids, torch.tensor(chunk_id, device=self.root.chunk_ids.device)
        )
        if position.numel() != 1:
            raise RecordNotFoundError(f"invalid chunk address {chunk_id}")
        row = int(position)
        if row >= self.root.chunk_count or int(self.root.chunk_ids[row]) != chunk_id:
            raise RecordNotFoundError(f"invalid chunk address {chunk_id}")
        record = self.records[row]
        record.validate()
        if record.encoder_version != self.root.encoder_version:
            raise StoreVersionError("payload encoder version differs from root")
        if int(self.root.record_store_version[row]) != record.store_version:
            raise StoreVersionError("payload version differs from root index")
        if int(self.root.record_nbytes[row]) != record.record_nbytes:
            raise RecordIntegrityError("payload byte size differs from root index")
        if not torch.equal(self.root.store_key[row], record.key):
            raise StoreVersionError("payload key differs from root index")
        if not torch.equal(self.root.chunk_summary[row], record.summary):
            raise StoreVersionError("payload summary differs from root index")
        return record


@dataclass(frozen=True)
class StagedChunk:
    """A complete but not-yet-visible record tied to one base snapshot."""

    base_version: int
    record: ChunkRecord


def absolute_block_spans(token_count: int, routing_block_size: int) -> tuple[tuple[int, int], ...]:
    """Return one-based inclusive spans for the fixed absolute partition."""

    if token_count < 0:
        raise ValueError("token_count must be nonnegative")
    if routing_block_size <= 0:
        raise ValueError("routing_block_size must be positive")
    return tuple(
        (start + 1, min(start + routing_block_size, token_count))
        for start in range(0, token_count, routing_block_size)
    )


class SessionStore:
    """Exactly two logical levels: one root and immutable exact chunks."""

    def __init__(
        self,
        *,
        session_id: str,
        encoder_version: str,
        empty_summary: Tensor,
        route_dim: int,
        routing_block_size: int,
    ) -> None:
        if not session_id or not encoder_version:
            raise ValueError("session_id and encoder_version must be nonempty")
        if empty_summary.ndim != 1 or empty_summary.numel() < 1:
            raise ValueError("empty_summary must be a nonempty vector")
        if not empty_summary.is_floating_point():
            raise ValueError("empty_summary must be a floating-point vector")
        if route_dim <= 0 or routing_block_size <= 0:
            raise ValueError("route_dim and routing_block_size must be positive")
        self.routing_block_size = routing_block_size
        self._lock = RLock()
        empty_i64 = torch.empty(0, dtype=torch.int64, device=empty_summary.device)
        root = RootRecord(
            session_id=session_id,
            store_version=0,
            encoder_version=encoder_version,
            chunk_count=0,
            chunk_ids=empty_i64,
            token_span=torch.empty(0, 2, dtype=torch.int64, device=empty_summary.device),
            record_store_version=empty_i64.clone(),
            root_summary=empty_summary.clone(),
            store_key=torch.empty(
                0, route_dim, dtype=empty_summary.dtype, device=empty_summary.device
            ),
            chunk_summary=torch.empty(
                0,
                empty_summary.numel(),
                dtype=empty_summary.dtype,
                device=empty_summary.device,
            ),
            record_nbytes=empty_i64.clone(),
        )
        self._snapshot = StoreSnapshot(root=root, records=())
        self._snapshot.validate()

    def snapshot(self, *, expected_encoder_version: str) -> StoreSnapshot:
        with self._lock:
            if self._snapshot.root.encoder_version != expected_encoder_version:
                raise StoreVersionError("stale encoder metadata; rebuild or re-encode the store")
            return self._snapshot

    def stage_chunk(
        self,
        *,
        base_version: int,
        chunk_id: int,
        token_start: int,
        token_end: int,
        token_ids: Tensor,
        tokenizer_version: str,
        source_id: str,
        key: Tensor,
        summary: Tensor,
        source_byte_start: int | None = None,
        source_byte_end: int | None = None,
        source_bytes: bytes | None = None,
    ) -> StagedChunk:
        """Build a complete record without making it visible."""

        with self._lock:
            current = self._snapshot
            if base_version != current.root.store_version:
                raise StoreVersionError("cannot stage from a stale store version")
            if chunk_id != current.root.chunk_count:
                raise RecordIntegrityError("chunk_id must equal the next absolute block index")
            if current.records:
                previous = current.records[-1]
                previous_full_end = (previous.chunk_id + 1) * self.routing_block_size
                if previous.token_end != previous_full_end:
                    raise RecordIntegrityError(
                        "cannot append after a short final routing block"
                    )
            expected_start = chunk_id * self.routing_block_size + 1
            if token_start != expected_start:
                raise RecordIntegrityError("chunk does not start on its absolute routing boundary")
            max_end = expected_start + self.routing_block_size - 1
            if token_end > max_end:
                raise RecordIntegrityError("chunk crosses its absolute routing boundary")
            expected_key_shape = (current.root.store_key.shape[-1],)
            expected_summary_shape = (current.root.root_summary.shape[-1],)
            if key.shape != expected_key_shape:
                raise RecordIntegrityError(
                    f"key must have shape {expected_key_shape}, got {tuple(key.shape)}"
                )
            if summary.shape != expected_summary_shape:
                raise RecordIntegrityError(
                    "summary must have shape "
                    f"{expected_summary_shape}, got {tuple(summary.shape)}"
                )
            if not key.is_floating_point() or not summary.is_floating_point():
                raise RecordIntegrityError("key and summary must be floating-point tensors")
            if (
                key.dtype != current.root.store_key.dtype
                or summary.dtype != current.root.root_summary.dtype
            ):
                raise RecordIntegrityError("key and summary dtype must match the store dtype")
            if (
                key.device != current.root.store_key.device
                or summary.device != current.root.root_summary.device
            ):
                raise RecordIntegrityError("key and summary device must match the store device")
            record = create_chunk_record(
                chunk_id=chunk_id,
                session_id=current.root.session_id,
                token_start=token_start,
                token_end=token_end,
                token_ids=token_ids,
                tokenizer_version=tokenizer_version,
                source_id=source_id,
                source_byte_start=source_byte_start,
                source_byte_end=source_byte_end,
                source_bytes=source_bytes,
                store_version=base_version + 1,
                encoder_version=current.root.encoder_version,
                key=key,
                summary=summary,
            )
            return StagedChunk(base_version=base_version, record=record)

    def publish(self, staged: StagedChunk) -> StoreSnapshot:
        """Atomically swap the old snapshot for a coherent append-only version."""

        with self._lock:
            old = self._snapshot
            if staged.base_version != old.root.store_version:
                raise StoreVersionError("atomic publish rejected a stale staged record")
            if staged.record.store_version != old.root.store_version + 1:
                raise StoreVersionError("staged record has the wrong publication version")
            if staged.record.chunk_id != old.root.chunk_count:
                raise StoreVersionError("staged record is not the next append-only chunk")
            records = old.records + (staged.record,)
            device = staged.record.key.device
            new_root = RootRecord(
                session_id=old.root.session_id,
                store_version=old.root.store_version + 1,
                encoder_version=old.root.encoder_version,
                chunk_count=len(records),
                chunk_ids=torch.tensor(
                    [record.chunk_id for record in records], dtype=torch.int64, device=device
                ),
                token_span=torch.tensor(
                    [[record.token_start, record.token_end] for record in records],
                    dtype=torch.int64,
                    device=device,
                ),
                record_store_version=torch.tensor(
                    [record.store_version for record in records],
                    dtype=torch.int64,
                    device=device,
                ),
                root_summary=torch.stack([record.summary for record in records]).mean(0),
                store_key=torch.stack([record.key for record in records]),
                chunk_summary=torch.stack([record.summary for record in records]),
                record_nbytes=torch.tensor(
                    [record.record_nbytes for record in records],
                    dtype=torch.int64,
                    device=device,
                ),
            )
            published = StoreSnapshot(root=new_root, records=records)
            published.validate()
            self._snapshot = published
            return published
