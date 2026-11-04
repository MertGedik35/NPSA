"""Provisional, non-normative Card 4 evidence schema and synthetic writer.

Quarantine rules
----------------
* Schema id is explicitly provisional and does **not** activate ``0.1.4-draft``.
* Positive ``pass`` classifications require ``synthetic_fixture=True``.
* This module never mutates WP5 ``CorrectnessEvidence`` production firewalls.
* Digests seal **copied** snapshot payloads; they do not prove the absence of
  arbitrary private-memory mutation outside the observed trust boundary.
* Card 4 evidence density is independent of Decision Card A sampling.

Not MREH mechanism benefit. Not a production PASS authorization.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

from torch import Tensor

from npsa.kia.records import ChunkRecord, KIARecordError
from npsa.kia.store import StoreSnapshot

from .artifact_validation import require_sha256
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS
from .serialization import canonical_json_bytes, sha256_hex
from .store_audit import audit_store_snapshot
from .validation import DatasetValidationError


CARD4_GATE = "kia_current_block_exact_record_encoder_version"
CARD4_PROVISIONAL_SCHEMA = "npsa-g0-mreh-card4-provisional-evidence-v1"
CARD4_PROVISIONAL_SCHEMA_STATUS = "PROSPECTIVE_NON_NORMATIVE"
CARD4_VALIDATOR_ID = "card4-provisional-evidence-v1"
REGISTERED_ARMS = ("A", "B", "C")
_ENCODE_SOURCES = frozenset({"pre_fusion"})


class Card4EvidenceState(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    MISSING = "missing"


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ContractValidationError(f"{name} must be a nonempty string")
    return value


def _require_nonneg_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractValidationError(f"{name} must be a nonnegative integer")
    return value


def _tensor_content_digest(tensor: Tensor) -> str:
    cloned = tensor.detach().to("cpu").contiguous().clone()
    header = {
        "dtype": str(cloned.dtype),
        "shape": list(cloned.shape),
        "sha256": sha256_hex(cloned.numpy().tobytes()),
    }
    return sha256_hex(canonical_json_bytes(header))


def clone_and_seal_snapshot_payload(snapshot: StoreSnapshot) -> dict[str, Any]:
    """Copy snapshot tensors and build a float-free canonical seal payload.

    The returned mapping is independent of later in-place mutation of the live
    snapshot tensors. Sealing does **not** prove that private ``_snapshot``
    mutation never occurred elsewhere.
    """

    try:
        snapshot.validate()
    except KIARecordError as error:
        raise DatasetValidationError(
            "cannot seal a snapshot that fails KIA integrity validation"
        ) from error

    root = snapshot.root
    record_payloads: list[dict[str, Any]] = []
    for record in snapshot.records:
        token_ids = record.token_ids.detach().to("cpu").contiguous().clone()
        key = record.key.detach().to("cpu").contiguous().clone()
        summary = record.summary.detach().to("cpu").contiguous().clone()
        sealed_record = ChunkRecord(
            chunk_id=record.chunk_id,
            session_id=record.session_id,
            token_start=record.token_start,
            token_end=record.token_end,
            token_ids=token_ids,
            tokenizer_version=record.tokenizer_version,
            source_id=record.source_id,
            source_byte_start=record.source_byte_start,
            source_byte_end=record.source_byte_end,
            source_bytes=(
                None if record.source_bytes is None else bytes(record.source_bytes)
            ),
            content_hash=bytes(record.content_hash),
            store_version=record.store_version,
            encoder_version=record.encoder_version,
            key=key,
            summary=summary,
            record_nbytes=record.record_nbytes,
        )
        sealed_record.validate()
        record_payloads.append(
            {
                "chunk_id": sealed_record.chunk_id,
                "content_hash": sealed_record.content_hash.hex(),
                "encoder_version": sealed_record.encoder_version,
                "key_digest": _tensor_content_digest(key),
                "record_nbytes": sealed_record.record_nbytes,
                "session_id": sealed_record.session_id,
                "source_byte_end": sealed_record.source_byte_end,
                "source_byte_start": sealed_record.source_byte_start,
                "source_id": sealed_record.source_id,
                "store_version": sealed_record.store_version,
                "summary_digest": _tensor_content_digest(summary),
                "token_end": sealed_record.token_end,
                "token_ids_digest": _tensor_content_digest(token_ids),
                "token_start": sealed_record.token_start,
                "tokenizer_version": sealed_record.tokenizer_version,
            }
        )

    return {
        "chunk_count": int(root.chunk_count),
        "chunk_ids": [int(value) for value in root.chunk_ids.detach().cpu().tolist()],
        "encoder_version": root.encoder_version,
        "records": record_payloads,
        "session_id": root.session_id,
        "store_version": int(root.store_version),
        "token_span": [
            [int(start), int(end)]
            for start, end in root.token_span.detach().cpu().tolist()
        ],
    }


def seal_snapshot_digest(snapshot: StoreSnapshot) -> str:
    payload = clone_and_seal_snapshot_payload(snapshot)
    return sha256_hex(canonical_json_bytes(payload))


def assert_prefix_consistent_snapshot(
    snapshot: StoreSnapshot,
    *,
    expected_block_index: int,
    expected_session_id: str,
    expected_encoder_version: str,
    routing_block_size: int,
) -> None:
    """Fail closed unless snapshot equals published chunks ``{0..c-1}``."""

    block_index = _require_nonneg_int("expected_block_index", expected_block_index)
    audit_store_snapshot(
        snapshot,
        expected_session_id=expected_session_id,
        expected_encoder_version=expected_encoder_version,
        routing_block_size=routing_block_size,
        expected_store_version=block_index,
    )
    root = snapshot.root
    if int(root.chunk_count) != block_index:
        raise DatasetValidationError("snapshot chunk_count is not prefix-consistent")
    expected_ids = list(range(block_index))
    actual_ids = [int(value) for value in root.chunk_ids.detach().cpu().tolist()]
    if actual_ids != expected_ids:
        raise DatasetValidationError("snapshot chunk_ids are not prefix-consistent")
    if any(chunk_id >= block_index for chunk_id in actual_ids):
        raise DatasetValidationError("snapshot exposes current or future chunks")


def assert_no_current_or_future_ids(
    candidate_ids: Sequence[int], *, block_index: int
) -> None:
    block_index = _require_nonneg_int("block_index", block_index)
    for candidate in candidate_ids:
        if isinstance(candidate, bool) or not isinstance(candidate, int):
            raise DatasetValidationError("candidate ids must be integers")
        if candidate >= block_index:
            raise DatasetValidationError(
                "routing evidence exposes current or future chunk ids"
            )


def assert_publication_order(
    *,
    prepare_store_version: int,
    published_store_version: int,
    block_index: int,
) -> None:
    prepare = _require_nonneg_int("prepare_store_version", prepare_store_version)
    published = _require_nonneg_int("published_store_version", published_store_version)
    block = _require_nonneg_int("block_index", block_index)
    if prepare != block:
        raise DatasetValidationError("prepare store version disagrees with block index")
    if published != block + 1:
        raise DatasetValidationError("publication did not advance store version by one")


@dataclass(frozen=True)
class Card4BlockAttestation:
    block_index: int
    prepare_store_version: int
    published_store_version: int
    prepare_chunk_ids: tuple[int, ...]
    shortlist_ids: tuple[int, ...]
    selected_chunk_ids: tuple[int, ...]
    prepare_snapshot_payload: dict[str, Any]
    prepare_snapshot_payload_sha256: str
    publication_boundary_ok: bool
    encode_source: str
    exact_record_content_hashes: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonneg_int("block_index", self.block_index)
        _require_nonneg_int("prepare_store_version", self.prepare_store_version)
        _require_nonneg_int("published_store_version", self.published_store_version)
        require_sha256(
            "prepare_snapshot_payload_sha256", self.prepare_snapshot_payload_sha256
        )
        if not isinstance(self.prepare_snapshot_payload, dict):
            raise ContractValidationError("prepare_snapshot_payload must be an object")
        expected_digest = sha256_hex(
            canonical_json_bytes(self.prepare_snapshot_payload)
        )
        if expected_digest != self.prepare_snapshot_payload_sha256:
            raise ContractValidationError(
                "prepare_snapshot_payload_sha256 does not match sealed payload bytes"
            )
        payload_hashes = tuple(
            str(record["content_hash"])
            for record in self.prepare_snapshot_payload.get("records", ())
        )
        if payload_hashes != self.exact_record_content_hashes:
            raise ContractValidationError(
                "exact_record_content_hashes must match sealed snapshot records"
            )
        if not isinstance(self.publication_boundary_ok, bool):
            raise ContractValidationError("publication_boundary_ok must be boolean")
        if self.encode_source not in _ENCODE_SOURCES:
            raise ContractValidationError("encode_source must be registered pre_fusion")
        if self.prepare_store_version != self.block_index:
            raise ContractValidationError("prepare_store_version must equal block_index")
        if self.published_store_version != self.block_index + 1:
            raise ContractValidationError(
                "published_store_version must equal block_index + 1"
            )
        if list(self.prepare_chunk_ids) != list(range(self.block_index)):
            raise ContractValidationError("prepare_chunk_ids must equal range(block_index)")
        if int(self.prepare_snapshot_payload.get("chunk_count", -1)) != self.block_index:
            raise ContractValidationError(
                "sealed payload chunk_count must equal block_index"
            )
        for name, values in (
            ("shortlist_ids", self.shortlist_ids),
            ("selected_chunk_ids", self.selected_chunk_ids),
        ):
            for value in values:
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ContractValidationError(f"{name} must be nonnegative integers")
                if value >= self.block_index:
                    raise ContractValidationError(
                        f"{name} must not contain current/future chunk ids"
                    )
        if len(self.exact_record_content_hashes) != self.block_index:
            raise ContractValidationError(
                "exact_record_content_hashes length must equal block_index"
            )
        for digest in self.exact_record_content_hashes:
            require_sha256("exact_record_content_hash", digest)
        if not self.publication_boundary_ok:
            raise ContractValidationError(
                "attestation cannot claim publication_boundary_ok=false; use FAIL state"
            )

    def primitive(self) -> dict[str, Any]:
        return {
            "block_index": self.block_index,
            "encode_source": self.encode_source,
            "exact_record_content_hashes": list(self.exact_record_content_hashes),
            "prepare_chunk_ids": list(self.prepare_chunk_ids),
            "prepare_snapshot_payload": self.prepare_snapshot_payload,
            "prepare_snapshot_payload_sha256": self.prepare_snapshot_payload_sha256,
            "prepare_store_version": self.prepare_store_version,
            "publication_boundary_ok": self.publication_boundary_ok,
            "published_store_version": self.published_store_version,
            "selected_chunk_ids": list(self.selected_chunk_ids),
            "shortlist_ids": list(self.shortlist_ids),
        }


@dataclass(frozen=True)
class Card4ProvisionalEvidence:
    """Isolated Card 4 evidence envelope — provisional and non-normative."""

    gate: str
    schema: str
    schema_status: str
    synthetic_fixture: bool
    state: Card4EvidenceState
    study_id: str | None
    session_id: str
    arm: str | None
    paired_run_seed: int | None
    model_state_sha256: str | None
    encoder_version: str
    validator_id: str
    encode_source_policy: str
    blocks: tuple[Card4BlockAttestation, ...]
    failure_reasons: tuple[str, ...]
    payload_sha256: str
    artifact_sha256: str | None

    def __post_init__(self) -> None:
        if self.gate != CARD4_GATE:
            raise ContractValidationError("Card 4 provisional evidence gate mismatch")
        if self.schema != CARD4_PROVISIONAL_SCHEMA:
            raise ContractValidationError("Card 4 provisional schema mismatch")
        if self.schema_status != CARD4_PROVISIONAL_SCHEMA_STATUS:
            raise ContractValidationError("Card 4 schema status must remain prospective")
        if not isinstance(self.synthetic_fixture, bool):
            raise ContractValidationError("synthetic_fixture must be boolean")
        if not isinstance(self.state, Card4EvidenceState):
            raise ContractValidationError("Card 4 evidence state is invalid")
        _require_nonempty_str("session_id", self.session_id)
        _require_nonempty_str("encoder_version", self.encoder_version)
        if self.validator_id != CARD4_VALIDATOR_ID:
            raise ContractValidationError("validator_id mismatch")
        if self.encode_source_policy != "pre_fusion":
            raise ContractValidationError("encode_source_policy must be pre_fusion")
        if self.arm is not None and self.arm not in REGISTERED_ARMS:
            raise ContractValidationError("arm must be A, B, C, or null")
        if self.paired_run_seed is not None and (
            self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS
        ):
            raise ContractValidationError("paired_run_seed is not preregistered")
        if self.study_id is not None:
            _require_nonempty_str("study_id", self.study_id)
        if self.model_state_sha256 is not None:
            require_sha256("model_state_sha256", self.model_state_sha256)
        require_sha256("payload_sha256", self.payload_sha256)
        expected_payload = sha256_hex(canonical_json_bytes(self.payload_without_digests()))
        if expected_payload != self.payload_sha256:
            raise ContractValidationError("payload_sha256 does not match canonical payload")
        if self.state is Card4EvidenceState.MISSING:
            if self.artifact_sha256 is not None:
                raise ContractValidationError(
                    "missing Card 4 evidence cannot claim an artifact digest"
                )
            if self.blocks:
                raise ContractValidationError(
                    "missing Card 4 evidence cannot carry block attestations"
                )
        else:
            if self.artifact_sha256 is None:
                raise ContractValidationError(
                    "pass/fail Card 4 evidence requires an artifact digest"
                )
            require_sha256("artifact_sha256", self.artifact_sha256)
            expected_artifact = _artifact_digest(
                self.payload_sha256, synthetic_fixture=self.synthetic_fixture
            )
            if self.artifact_sha256 != expected_artifact:
                raise ContractValidationError(
                    "artifact_sha256 does not match derived artifact identity"
                )
        if self.state is Card4EvidenceState.PASS:
            if not self.synthetic_fixture:
                raise ContractValidationError(
                    "production Card 4 PASS is blocked; synthetic_fixture required"
                )
            if not self.blocks:
                raise ContractValidationError("PASS requires at least one block attestation")
            if self.failure_reasons:
                raise ContractValidationError("PASS cannot include failure_reasons")
            if any(not block.publication_boundary_ok for block in self.blocks):
                raise ContractValidationError("PASS requires publication_boundary_ok")
        if self.state is Card4EvidenceState.FAIL and not self.failure_reasons:
            raise ContractValidationError("FAIL requires nonempty failure_reasons")

    def payload_without_digests(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "blocks": [block.primitive() for block in self.blocks],
            "encode_source_policy": self.encode_source_policy,
            "encoder_version": self.encoder_version,
            "failure_reasons": list(self.failure_reasons),
            "gate": self.gate,
            "model_state_sha256": self.model_state_sha256,
            "paired_run_seed": self.paired_run_seed,
            "schema": self.schema,
            "schema_status": self.schema_status,
            "session_id": self.session_id,
            "state": self.state.value,
            "study_id": self.study_id,
            "synthetic_fixture": self.synthetic_fixture,
            "validator_id": self.validator_id,
        }

    def primitive(self) -> dict[str, Any]:
        return {
            **self.payload_without_digests(),
            "artifact_sha256": self.artifact_sha256,
            "payload_sha256": self.payload_sha256,
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.primitive())


def _artifact_digest(payload_sha256: str, *, synthetic_fixture: bool) -> str:
    return sha256_hex(
        canonical_json_bytes(
            {
                "payload_sha256": payload_sha256,
                "schema": CARD4_PROVISIONAL_SCHEMA,
                "synthetic_fixture": synthetic_fixture,
            }
        )
    )


def build_card4_provisional_evidence(
    *,
    state: Card4EvidenceState,
    synthetic_fixture: bool,
    session_id: str,
    encoder_version: str,
    blocks: Sequence[Card4BlockAttestation] = (),
    failure_reasons: Sequence[str] = (),
    study_id: str | None = None,
    arm: str | None = None,
    paired_run_seed: int | None = None,
    model_state_sha256: str | None = None,
) -> Card4ProvisionalEvidence:
    """Construct a validated provisional Card 4 envelope (synthetic PASS only)."""

    block_tuple = tuple(blocks)
    reason_tuple = tuple(failure_reasons)
    payload = {
        "arm": arm,
        "blocks": [block.primitive() for block in block_tuple],
        "encode_source_policy": "pre_fusion",
        "encoder_version": encoder_version,
        "failure_reasons": list(reason_tuple),
        "gate": CARD4_GATE,
        "model_state_sha256": model_state_sha256,
        "paired_run_seed": paired_run_seed,
        "schema": CARD4_PROVISIONAL_SCHEMA,
        "schema_status": CARD4_PROVISIONAL_SCHEMA_STATUS,
        "session_id": session_id,
        "state": state.value,
        "study_id": study_id,
        "synthetic_fixture": synthetic_fixture,
        "validator_id": CARD4_VALIDATOR_ID,
    }
    payload_sha256 = sha256_hex(canonical_json_bytes(payload))
    artifact_sha256 = (
        None
        if state is Card4EvidenceState.MISSING
        else _artifact_digest(payload_sha256, synthetic_fixture=synthetic_fixture)
    )
    evidence = Card4ProvisionalEvidence(
        gate=CARD4_GATE,
        schema=CARD4_PROVISIONAL_SCHEMA,
        schema_status=CARD4_PROVISIONAL_SCHEMA_STATUS,
        synthetic_fixture=synthetic_fixture,
        state=state,
        study_id=study_id,
        session_id=session_id,
        arm=arm,
        paired_run_seed=paired_run_seed,
        model_state_sha256=model_state_sha256,
        encoder_version=encoder_version,
        validator_id=CARD4_VALIDATOR_ID,
        encode_source_policy="pre_fusion",
        blocks=block_tuple,
        failure_reasons=reason_tuple,
        payload_sha256=payload_sha256,
        artifact_sha256=artifact_sha256,
    )
    reject_production_card4_pass(evidence)
    return evidence


def missing_card4_provisional_evidence(
    *,
    session_id: str = "unspecified",
    encoder_version: str = "unspecified",
    synthetic_fixture: bool = False,
) -> Card4ProvisionalEvidence:
    return build_card4_provisional_evidence(
        state=Card4EvidenceState.MISSING,
        synthetic_fixture=synthetic_fixture,
        session_id=session_id,
        encoder_version=encoder_version,
        blocks=(),
        failure_reasons=(),
    )


def aggregate_card4_states(states: Sequence[Card4EvidenceState]) -> Card4EvidenceState:
    """Preserve FAIL > MISSING > PASS."""

    if any(state is Card4EvidenceState.FAIL for state in states):
        return Card4EvidenceState.FAIL
    if not states or any(state is Card4EvidenceState.MISSING for state in states):
        return Card4EvidenceState.MISSING
    if all(state is Card4EvidenceState.PASS for state in states):
        return Card4EvidenceState.PASS
    return Card4EvidenceState.MISSING


def reject_production_card4_pass(evidence: Card4ProvisionalEvidence) -> None:
    """Fail closed if provisional evidence claims a non-synthetic PASS."""

    if evidence.state is Card4EvidenceState.PASS and not evidence.synthetic_fixture:
        raise ContractValidationError(
            "production Card 4 PASS is unavailable under the provisional writer"
        )


def refuse_correctness_evidence_production_pass_injection() -> None:
    """Documented firewall: this module must not write WP5 production PASS."""

    raise ContractValidationError(
        "Card 4 provisional evidence cannot inject production CorrectnessEvidence PASS"
    )


def attest_prepare_snapshot(
    snapshot: StoreSnapshot,
    *,
    block_index: int,
    expected_session_id: str,
    expected_encoder_version: str,
    routing_block_size: int,
    shortlist_ids: Sequence[int],
    selected_chunk_ids: Sequence[int],
) -> tuple[dict[str, Any], str, tuple[str, ...]]:
    """Validate prepare-time visibility; return sealed payload, digest, hashes."""

    assert_prefix_consistent_snapshot(
        snapshot,
        expected_block_index=block_index,
        expected_session_id=expected_session_id,
        expected_encoder_version=expected_encoder_version,
        routing_block_size=routing_block_size,
    )
    assert_no_current_or_future_ids(shortlist_ids, block_index=block_index)
    assert_no_current_or_future_ids(selected_chunk_ids, block_index=block_index)
    payload = clone_and_seal_snapshot_payload(snapshot)
    digest = sha256_hex(canonical_json_bytes(payload))
    hashes = tuple(str(record["content_hash"]) for record in payload["records"])
    return payload, digest, hashes


def build_block_attestation_after_publish(
    *,
    block_index: int,
    prepare_snapshot_payload: dict[str, Any],
    prepare_snapshot_payload_sha256: str,
    prepare_chunk_ids: Sequence[int],
    shortlist_ids: Sequence[int],
    selected_chunk_ids: Sequence[int],
    exact_record_content_hashes: Sequence[str],
    published_store_version: int,
    encode_source: str = "pre_fusion",
) -> Card4BlockAttestation:
    assert_publication_order(
        prepare_store_version=block_index,
        published_store_version=published_store_version,
        block_index=block_index,
    )
    return Card4BlockAttestation(
        block_index=block_index,
        prepare_store_version=block_index,
        published_store_version=published_store_version,
        prepare_chunk_ids=tuple(prepare_chunk_ids),
        shortlist_ids=tuple(shortlist_ids),
        selected_chunk_ids=tuple(selected_chunk_ids),
        prepare_snapshot_payload=prepare_snapshot_payload,
        prepare_snapshot_payload_sha256=prepare_snapshot_payload_sha256,
        publication_boundary_ok=True,
        encode_source=encode_source,
        exact_record_content_hashes=tuple(exact_record_content_hashes),
    )
