"""WP2 wrappers for authoritative KIA exact-record and store integrity checks."""

from __future__ import annotations

from dataclasses import dataclass

from npsa.kia.records import KIARecordError
from npsa.kia.store import SessionStore, StoreSnapshot

from .validation import DatasetValidationError


@dataclass(frozen=True)
class StoreAuditReport:
    session_id: str
    encoder_version: str
    store_version: int
    chunk_spans: tuple[tuple[int, int, int], ...]


def audit_store_snapshot(
    snapshot: StoreSnapshot,
    *,
    expected_session_id: str,
    expected_encoder_version: str,
    routing_block_size: int,
    expected_store_version: int | None = None,
) -> StoreAuditReport:
    """Fail closed through KIA authority, then verify the absolute block clock."""

    if not expected_session_id or not expected_encoder_version:
        raise DatasetValidationError("expected session and encoder versions are required")
    if routing_block_size <= 0:
        raise DatasetValidationError("routing_block_size must be positive")
    try:
        snapshot.validate()
    except KIARecordError as error:
        raise DatasetValidationError("KIA snapshot integrity validation failed") from error
    root = snapshot.root
    if root.session_id != expected_session_id:
        raise DatasetValidationError("KIA snapshot belongs to another session")
    if root.encoder_version != expected_encoder_version:
        raise DatasetValidationError("KIA snapshot uses a stale encoder version")
    if expected_store_version is not None and root.store_version != expected_store_version:
        raise DatasetValidationError("KIA snapshot store version is stale")

    spans: list[tuple[int, int, int]] = []
    for index, record in enumerate(snapshot.records):
        expected_start = index * routing_block_size + 1
        maximum_end = expected_start + routing_block_size - 1
        if record.chunk_id != index or record.token_start != expected_start:
            raise DatasetValidationError("KIA record violates absolute chunk identity")
        if record.token_end > maximum_end:
            raise DatasetValidationError("KIA record crosses an absolute block boundary")
        if index < len(snapshot.records) - 1 and record.token_end != maximum_end:
            raise DatasetValidationError("a non-final KIA record is short")
        spans.append((record.chunk_id, record.token_start, record.token_end))
    return StoreAuditReport(
        session_id=root.session_id,
        encoder_version=root.encoder_version,
        store_version=root.store_version,
        chunk_spans=tuple(spans),
    )


def audit_session_store(
    store: SessionStore,
    *,
    expected_session_id: str,
    expected_encoder_version: str,
) -> StoreAuditReport:
    try:
        snapshot = store.snapshot(expected_encoder_version=expected_encoder_version)
    except KIARecordError as error:
        raise DatasetValidationError("KIA store rejected the expected encoder version") from error
    return audit_store_snapshot(
        snapshot,
        expected_session_id=expected_session_id,
        expected_encoder_version=expected_encoder_version,
        routing_block_size=store.routing_block_size,
    )
