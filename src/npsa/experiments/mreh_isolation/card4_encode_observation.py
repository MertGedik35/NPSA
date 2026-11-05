"""Digest-bound Card 4 encode observations (prospective, non-normative).

Status
------
* Serializes observed encode-from-pre_fusion evidence without durable Python
  ``id()`` values.
* Does **not** enable WP5 production PASS or activate ``0.1.4-draft``.
* Observations must be derived from observer events, never from caller
  declarations alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .artifact_validation import require_sha256
from .schema import ContractValidationError
from .serialization import canonical_json_bytes, sha256_hex


CARD4_ENCODE_OBSERVATION_SCHEMA = "npsa-g0-mreh-card4-encode-observation-v1"
CARD4_ENCODE_OBSERVATION_SCHEMA_STATUS = "prospective"


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ContractValidationError(f"{name} must be a bool")
    return value


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ContractValidationError(f"{name} must be a nonempty string")
    return value


def _require_nonneg_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractValidationError(f"{name} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class Card4EncodeObservation:
    """Independently digest-bound encode observation for one audited block."""

    session_id: str
    block_index: int
    encoder_version: str
    encode_input_digest: str
    encode_input_is_pre_fusion: bool
    encode_input_is_not_fused: bool
    prepare_snapshot_payload_sha256: str
    published_store_version: int
    payload_sha256: str
    model_state_sha256: str | None = None
    block_attestation_payload_sha256: str | None = None
    schema: str = CARD4_ENCODE_OBSERVATION_SCHEMA
    schema_status: str = CARD4_ENCODE_OBSERVATION_SCHEMA_STATUS

    def __post_init__(self) -> None:
        if self.schema != CARD4_ENCODE_OBSERVATION_SCHEMA:
            raise ContractValidationError("Card 4 encode observation schema mismatch")
        if self.schema_status != CARD4_ENCODE_OBSERVATION_SCHEMA_STATUS:
            raise ContractValidationError(
                "Card 4 encode observation schema_status must remain prospective"
            )
        _require_nonempty_str("session_id", self.session_id)
        _require_nonempty_str("encoder_version", self.encoder_version)
        _require_nonneg_int("block_index", self.block_index)
        _require_nonneg_int("published_store_version", self.published_store_version)
        require_sha256("encode_input_digest", self.encode_input_digest)
        require_sha256(
            "prepare_snapshot_payload_sha256", self.prepare_snapshot_payload_sha256
        )
        require_sha256("payload_sha256", self.payload_sha256)
        _require_bool("encode_input_is_pre_fusion", self.encode_input_is_pre_fusion)
        _require_bool("encode_input_is_not_fused", self.encode_input_is_not_fused)
        if self.model_state_sha256 is not None:
            require_sha256("model_state_sha256", self.model_state_sha256)
        if self.block_attestation_payload_sha256 is not None:
            require_sha256(
                "block_attestation_payload_sha256",
                self.block_attestation_payload_sha256,
            )
        if self.published_store_version != self.block_index + 1:
            raise ContractValidationError(
                "published_store_version must equal block_index + 1"
            )
        expected = sha256_hex(canonical_json_bytes(self.payload_without_digest()))
        if expected != self.payload_sha256:
            raise ContractValidationError(
                "encode observation payload_sha256 does not match canonical payload"
            )

    def payload_without_digest(self) -> dict[str, Any]:
        return {
            "block_attestation_payload_sha256": self.block_attestation_payload_sha256,
            "block_index": self.block_index,
            "encode_input_digest": self.encode_input_digest,
            "encode_input_is_not_fused": self.encode_input_is_not_fused,
            "encode_input_is_pre_fusion": self.encode_input_is_pre_fusion,
            "encoder_version": self.encoder_version,
            "model_state_sha256": self.model_state_sha256,
            "prepare_snapshot_payload_sha256": self.prepare_snapshot_payload_sha256,
            "published_store_version": self.published_store_version,
            "schema": self.schema,
            "schema_status": self.schema_status,
            "session_id": self.session_id,
        }

    def primitive(self) -> dict[str, Any]:
        return {**self.payload_without_digest(), "payload_sha256": self.payload_sha256}


def build_card4_encode_observation(
    *,
    session_id: str,
    block_index: int,
    encoder_version: str,
    encode_input_digest: str,
    encode_input_is_pre_fusion: bool,
    encode_input_is_not_fused: bool,
    prepare_snapshot_payload_sha256: str,
    published_store_version: int,
    model_state_sha256: str | None = None,
    block_attestation_payload_sha256: str | None = None,
) -> Card4EncodeObservation:
    """Seal one encode observation from observer-derived fields only."""

    payload = {
        "block_attestation_payload_sha256": block_attestation_payload_sha256,
        "block_index": block_index,
        "encode_input_digest": encode_input_digest,
        "encode_input_is_not_fused": encode_input_is_not_fused,
        "encode_input_is_pre_fusion": encode_input_is_pre_fusion,
        "encoder_version": encoder_version,
        "model_state_sha256": model_state_sha256,
        "prepare_snapshot_payload_sha256": prepare_snapshot_payload_sha256,
        "published_store_version": published_store_version,
        "schema": CARD4_ENCODE_OBSERVATION_SCHEMA,
        "schema_status": CARD4_ENCODE_OBSERVATION_SCHEMA_STATUS,
        "session_id": session_id,
    }
    digest = sha256_hex(canonical_json_bytes(payload))
    return Card4EncodeObservation(
        session_id=session_id,
        block_index=block_index,
        encoder_version=encoder_version,
        encode_input_digest=encode_input_digest,
        encode_input_is_pre_fusion=encode_input_is_pre_fusion,
        encode_input_is_not_fused=encode_input_is_not_fused,
        prepare_snapshot_payload_sha256=prepare_snapshot_payload_sha256,
        published_store_version=published_store_version,
        model_state_sha256=model_state_sha256,
        block_attestation_payload_sha256=block_attestation_payload_sha256,
        payload_sha256=digest,
    )


def reconstruct_card4_encode_observation(
    payload: Mapping[str, Any],
) -> Card4EncodeObservation:
    """Rebuild and verify one sealed encode observation from source bytes/object."""

    if not isinstance(payload, Mapping):
        raise ContractValidationError("encode observation payload must be an object")
    required = {
        "block_attestation_payload_sha256",
        "block_index",
        "encode_input_digest",
        "encode_input_is_not_fused",
        "encode_input_is_pre_fusion",
        "encoder_version",
        "model_state_sha256",
        "payload_sha256",
        "prepare_snapshot_payload_sha256",
        "published_store_version",
        "schema",
        "schema_status",
        "session_id",
    }
    if set(payload) != required:
        raise ContractValidationError("encode observation payload keys mismatch")
    return Card4EncodeObservation(
        session_id=_require_payload_str("session_id", payload["session_id"]),
        block_index=_require_payload_int("block_index", payload["block_index"]),
        encoder_version=_require_payload_str(
            "encoder_version", payload["encoder_version"]
        ),
        encode_input_digest=_require_payload_str(
            "encode_input_digest", payload["encode_input_digest"]
        ),
        encode_input_is_pre_fusion=_require_payload_bool(
            "encode_input_is_pre_fusion", payload["encode_input_is_pre_fusion"]
        ),
        encode_input_is_not_fused=_require_payload_bool(
            "encode_input_is_not_fused", payload["encode_input_is_not_fused"]
        ),
        prepare_snapshot_payload_sha256=_require_payload_str(
            "prepare_snapshot_payload_sha256",
            payload["prepare_snapshot_payload_sha256"],
        ),
        published_store_version=_require_payload_int(
            "published_store_version", payload["published_store_version"]
        ),
        model_state_sha256=_require_optional_payload_str(
            "model_state_sha256", payload["model_state_sha256"]
        ),
        block_attestation_payload_sha256=_require_optional_payload_str(
            "block_attestation_payload_sha256",
            payload["block_attestation_payload_sha256"],
        ),
        payload_sha256=_require_payload_str("payload_sha256", payload["payload_sha256"]),
        schema=_require_payload_str("schema", payload["schema"]),
        schema_status=_require_payload_str("schema_status", payload["schema_status"]),
    )


def _require_payload_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise ContractValidationError(f"{name} must be a string")
    return value


def _require_optional_payload_str(name: str, value: object) -> str | None:
    if value is None:
        return None
    return _require_payload_str(name, value)


def _require_payload_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(f"{name} must be an exact integer")
    return value


def _require_payload_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ContractValidationError(f"{name} must be an exact bool")
    return value


def seal_encode_observations(
    observations: Sequence[Card4EncodeObservation],
) -> tuple[Card4EncodeObservation, ...]:
    sealed = tuple(observations)
    for item in sealed:
        reconstruct_card4_encode_observation(item.primitive())
    return sealed


__all__ = [
    "CARD4_ENCODE_OBSERVATION_SCHEMA",
    "CARD4_ENCODE_OBSERVATION_SCHEMA_STATUS",
    "Card4EncodeObservation",
    "build_card4_encode_observation",
    "reconstruct_card4_encode_observation",
    "seal_encode_observations",
]
