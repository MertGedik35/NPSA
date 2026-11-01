"""Exact immutable record types for the frozen NPSA v1.4.1 KIA contract."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct

import torch
from torch import Tensor


class KIARecordError(RuntimeError):
    """Base class for fail-closed exact-record errors."""


class RecordIntegrityError(KIARecordError):
    """Raised when an exact record fails span, hash, or metadata validation."""


class RecordNotFoundError(KIARecordError):
    """Raised instead of guessing when a requested chunk does not exist."""


class StoreVersionError(KIARecordError):
    """Raised for stale encoder/store versions or incoherent snapshots."""


def tensor_nbytes(tensor: Tensor) -> int:
    """Return logical tensor payload bytes, independent of cache residency."""

    return tensor.numel() * tensor.element_size()


def _pack_i64(value: int) -> bytes:
    return struct.pack("<q", value)


def _pack_u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def _encode_bytes(value: bytes) -> bytes:
    return _pack_u64(len(value)) + value


def _encode_text(value: str) -> bytes:
    return _encode_bytes(value.encode("utf-8"))


def _encode_optional_i64(value: int | None) -> bytes:
    return b"\x00" if value is None else b"\x01" + _pack_i64(value)


def _encode_optional_bytes(value: bytes | None) -> bytes:
    return b"\x00" if value is None else b"\x01" + _encode_bytes(value)


def _tensor_header(tensor: Tensor) -> bytes:
    dtype = _encode_text(str(tensor.dtype))
    shape = _pack_u64(tensor.ndim) + b"".join(_pack_i64(x) for x in tensor.shape)
    return dtype + shape


def _tensor_raw(tensor: Tensor) -> bytes:
    return tensor.detach().cpu().contiguous().numpy().tobytes(order="C")


def _encode_tensor(tensor: Tensor) -> bytes:
    return _tensor_header(tensor) + _tensor_raw(tensor)


@dataclass(frozen=True)
class RecordByteBreakdown:
    """Deterministic serialized bytes excluding the ``record_nbytes`` field."""

    index_bytes: int
    summary_bytes: int
    payload_bytes: int

    @property
    def total(self) -> int:
        return self.index_bytes + self.summary_bytes + self.payload_bytes


@dataclass(frozen=True)
class ChunkRecord:
    """One exact, append-only, session-local chunk record."""

    chunk_id: int
    session_id: str
    token_start: int
    token_end: int
    token_ids: Tensor
    tokenizer_version: str
    source_id: str
    source_byte_start: int | None
    source_byte_end: int | None
    source_bytes: bytes | None
    content_hash: bytes
    store_version: int
    encoder_version: str
    key: Tensor
    summary: Tensor
    record_nbytes: int

    @property
    def token_exact(self) -> bool:
        return True

    @property
    def byte_exact(self) -> bool:
        return self.source_bytes is not None

    def validate(self) -> None:
        """Fail closed on any corrupt exact field or derived metadata."""

        _validate_record_fields(
            chunk_id=self.chunk_id,
            session_id=self.session_id,
            token_start=self.token_start,
            token_end=self.token_end,
            token_ids=self.token_ids,
            tokenizer_version=self.tokenizer_version,
            source_id=self.source_id,
            source_byte_start=self.source_byte_start,
            source_byte_end=self.source_byte_end,
            source_bytes=self.source_bytes,
            key=self.key,
            summary=self.summary,
            encoder_version=self.encoder_version,
            store_version=self.store_version,
            content_hash=self.content_hash,
        )
        expected_hash = hashlib.sha256(_record_hash_preimage(self)).digest()
        if self.content_hash != expected_hash:
            raise RecordIntegrityError(f"content hash mismatch for chunk {self.chunk_id}")
        expected_bytes = len(_record_hash_preimage(self)) + len(self.content_hash)
        if self.record_nbytes != expected_bytes:
            raise RecordIntegrityError(
                f"record_nbytes mismatch for chunk {self.chunk_id}: "
                f"expected {expected_bytes}, got {self.record_nbytes}"
            )

    def byte_breakdown(self) -> RecordByteBreakdown:
        """Partition serialized bytes into index/summary/exact-payload classes."""

        index = (
            8  # chunk_id
            + len(_encode_text(self.session_id))
            + 8  # token_start
            + 8  # token_end
            + len(_tensor_header(self.token_ids))
            + len(_encode_text(self.tokenizer_version))
            + len(_encode_text(self.source_id))
            + len(_encode_optional_i64(self.source_byte_start))
            + len(_encode_optional_i64(self.source_byte_end))
            + (1 if self.source_bytes is None else 1 + 8)
            + 8  # store_version
            + len(_encode_text(self.encoder_version))
            + len(_tensor_header(self.key))
            + tensor_nbytes(self.key)
            + len(_tensor_header(self.summary))
            + len(self.content_hash)
        )
        payload = tensor_nbytes(self.token_ids) + (
            0 if self.source_bytes is None else len(self.source_bytes)
        )
        summary = tensor_nbytes(self.summary)
        result = RecordByteBreakdown(index, summary, payload)
        if result.total != self.record_nbytes:
            raise RecordIntegrityError("record byte partition does not match serialization")
        return result


def _validate_record_fields(
    *,
    chunk_id: int,
    session_id: str,
    token_start: int,
    token_end: int,
    token_ids: Tensor,
    tokenizer_version: str,
    source_id: str,
    source_byte_start: int | None,
    source_byte_end: int | None,
    source_bytes: bytes | None,
    key: Tensor,
    summary: Tensor,
    encoder_version: str,
    store_version: int | None = None,
    content_hash: bytes | None = None,
) -> None:
    if chunk_id < 0:
        raise RecordIntegrityError("chunk_id must be nonnegative")
    if not session_id or not tokenizer_version or not source_id or not encoder_version:
        raise RecordIntegrityError(
            "session, tokenizer, source, and encoder identifiers must be present"
        )
    if token_start < 1 or token_end < token_start:
        raise RecordIntegrityError("token span must be one-based, inclusive, and nonempty")
    if token_ids.dtype != torch.int64 or token_ids.ndim != 1:
        raise RecordIntegrityError("token_ids must be a one-dimensional int64 tensor")
    if token_ids.numel() != token_end - token_start + 1:
        raise RecordIntegrityError("token span length does not match token_ids")
    if store_version is not None and store_version < 1:
        raise RecordIntegrityError("store_version must be a positive publication version")
    if key.ndim != 1 or summary.ndim != 1:
        raise RecordIntegrityError("record key and summary must be one-dimensional")
    if not key.is_floating_point() or not summary.is_floating_point():
        raise RecordIntegrityError("record key and summary must be floating-point tensors")
    if not torch.isfinite(key).all() or not torch.isfinite(summary).all():
        raise RecordIntegrityError("record key and summary must be finite")
    key_norm = torch.linalg.vector_norm(key)
    if not torch.isclose(
        key_norm, key_norm.new_tensor(1.0), rtol=1e-5, atol=1e-7
    ):
        raise RecordIntegrityError("record key must be unit-normalized")
    offsets_present = source_byte_start is not None or source_byte_end is not None
    if offsets_present and (source_byte_start is None or source_byte_end is None):
        raise RecordIntegrityError("source byte offsets must be both present or both absent")
    if source_bytes is not None:
        if source_byte_start is None or source_byte_end is None:
            raise RecordIntegrityError("source_bytes require a declared half-open byte range")
        if source_byte_start < 0 or source_byte_end < source_byte_start:
            raise RecordIntegrityError("source byte range is invalid")
        if source_byte_end - source_byte_start != len(source_bytes):
            raise RecordIntegrityError("source byte range length does not match source_bytes")
    elif offsets_present and source_byte_start is not None and source_byte_start < 0:
        raise RecordIntegrityError("source byte offsets must be nonnegative")
    if content_hash is not None and len(content_hash) != 32:
        raise RecordIntegrityError("content_hash must contain exactly 32 bytes")


def _record_hash_preimage(record: ChunkRecord) -> bytes:
    return b"".join(
        (
            _pack_i64(record.chunk_id),
            _encode_text(record.session_id),
            _pack_i64(record.token_start),
            _pack_i64(record.token_end),
            _encode_tensor(record.token_ids),
            _encode_text(record.tokenizer_version),
            _encode_text(record.source_id),
            _encode_optional_i64(record.source_byte_start),
            _encode_optional_i64(record.source_byte_end),
            _encode_optional_bytes(record.source_bytes),
            _pack_i64(record.store_version),
            _encode_text(record.encoder_version),
            _encode_tensor(record.key),
            _encode_tensor(record.summary),
        )
    )


def create_chunk_record(
    *,
    chunk_id: int,
    session_id: str,
    token_start: int,
    token_end: int,
    token_ids: Tensor,
    tokenizer_version: str,
    source_id: str,
    source_byte_start: int | None,
    source_byte_end: int | None,
    source_bytes: bytes | None,
    store_version: int,
    encoder_version: str,
    key: Tensor,
    summary: Tensor,
) -> ChunkRecord:
    """Construct and hash a validated exact record deterministically."""

    token_ids = token_ids.detach().clone()
    key = key.clone()
    summary = summary.clone()
    _validate_record_fields(
        chunk_id=chunk_id,
        session_id=session_id,
        token_start=token_start,
        token_end=token_end,
        token_ids=token_ids,
        tokenizer_version=tokenizer_version,
        source_id=source_id,
        source_byte_start=source_byte_start,
        source_byte_end=source_byte_end,
        source_bytes=source_bytes,
        key=key,
        summary=summary,
        encoder_version=encoder_version,
        store_version=store_version,
    )
    provisional = ChunkRecord(
        chunk_id=chunk_id,
        session_id=session_id,
        token_start=token_start,
        token_end=token_end,
        token_ids=token_ids,
        tokenizer_version=tokenizer_version,
        source_id=source_id,
        source_byte_start=source_byte_start,
        source_byte_end=source_byte_end,
        source_bytes=source_bytes,
        content_hash=b"",
        store_version=store_version,
        encoder_version=encoder_version,
        key=key,
        summary=summary,
        record_nbytes=0,
    )
    digest = hashlib.sha256(_record_hash_preimage(provisional)).digest()
    record = ChunkRecord(
        **{
            **provisional.__dict__,
            "content_hash": digest,
            "record_nbytes": len(_record_hash_preimage(provisional)) + len(digest),
        }
    )
    record.validate()
    return record
