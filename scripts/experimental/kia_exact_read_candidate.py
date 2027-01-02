"""Opt-in KIA validation/address candidates; frozen source remains unchanged.
No cross-call cache, no skipped validation or hash, no altered routing.
Assumes single-threaded execution with no concurrent tensor mutation.
"""
from __future__ import annotations
import hashlib
from contextlib import contextmanager, ExitStack
from unittest.mock import patch

import torch
from torch import Tensor
from npsa.kia import records, store
from npsa.kia.records import (ChunkRecord, RecordIntegrityError, RecordNotFoundError,
                              StoreVersionError, _validate_record_fields,
                              _record_hash_preimage)
from npsa.kia.store import StoreSnapshot
from kia_batched_validation import batched_validate_coherence

_REFERENCE_GET = StoreSnapshot.get_record

def validate_once(self: ChunkRecord) -> None:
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
    preimage = _record_hash_preimage(self)
    expected_hash = hashlib.sha256(preimage).digest()
    if self.content_hash != expected_hash:
        raise RecordIntegrityError(f"content hash mismatch for chunk {self.chunk_id}")
    expected_bytes = len(preimage) + len(self.content_hash)
    if self.record_nbytes != expected_bytes:
        raise RecordIntegrityError(
            f"record_nbytes mismatch for chunk {self.chunk_id}: "
            f"expected {expected_bytes}, got {self.record_nbytes}"
        )

def create_chunk_record_once(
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
    preimage = _record_hash_preimage(provisional)
    digest = hashlib.sha256(preimage).digest()
    record = ChunkRecord(
        **{
            **provisional.__dict__,
            "content_hash": digest,
            "record_nbytes": len(preimage) + len(digest),
        }
    )
    record.validate()
    return record

def get_record_direct(
    self,
    chunk_id: int,
    *,
    expected_store_version: int | None = None,
    expected_encoder_version: str | None = None,
) -> ChunkRecord:
    # Keep the public reference's unusual non-int address handling exactly.
    if type(chunk_id) is not int or not -(2**63) <= chunk_id < 2**63:
        return _REFERENCE_GET(self, chunk_id,
                              expected_store_version=expected_store_version,
                              expected_encoder_version=expected_encoder_version)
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
    # validate_coherence proves root.chunk_ids == arange(n), version == n,
    # and records[row].chunk_id == row. No GPU scalar lookup needed.
    row = chunk_id
    if row < 0 or row >= self.root.chunk_count:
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

@contextmanager
def candidate_scope(*, batched=True, single_serialization=True, direct=True):
    """Explicit diagnostic scope. Restore reference methods on exit."""
    with ExitStack() as stack:
        if batched:
            stack.enter_context(patch.object(StoreSnapshot, "validate_coherence",
                                             batched_validate_coherence))
        if single_serialization:
            stack.enter_context(patch.object(ChunkRecord, "validate", validate_once))
            stack.enter_context(patch.object(records, "create_chunk_record",
                                             create_chunk_record_once))
            stack.enter_context(patch.object(store, "create_chunk_record",
                                             create_chunk_record_once))
        if direct:
            stack.enter_context(patch.object(StoreSnapshot, "get_record", get_record_direct))
        yield
