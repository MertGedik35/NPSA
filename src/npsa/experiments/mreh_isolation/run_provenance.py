"""Separately hashed run and result provenance for the WP1 contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import PurePosixPath
import re
from typing import Any

from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS
from .serialization import canonical_json_bytes, canonical_json_line, sha256_hex


RUN_MANIFEST_SCHEMA = "npsa-g0-mreh-isolation-run-manifest-v1"
CHECKSUM_MANIFEST_SCHEMA = "npsa-g0-mreh-isolation-checksum-manifest-v1"
REGISTERED_ARMS = ("A", "B", "C")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_RUN_KEYS = {
    "arm_id",
    "dataset_manifest_sha256",
    "execution_environment",
    "model_initialization_seed",
    "paired_run_seed",
    "result_id",
    "run_id",
    "run_manifest_schema",
    "run_manifest_sha256",
    "training_configuration",
}
_CHECKSUM_KEYS = {
    "artifacts",
    "checksum_manifest_schema",
    "checksum_manifest_sha256",
    "run_manifest_sha256",
}
_RESERVED_CHECKSUM_NAMES = {
    "checksum_manifest.json",
    "checksum_manifest.sha256",
    "run_manifest.json",
    "run_manifest.sha256",
}


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ContractValidationError(f"{name} must be lowercase SHA-256 hex")
    return value


def _canonical_object(name: str, value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not value:
        raise ContractValidationError(f"{name} must be a non-empty JSON object")
    encoded = canonical_json_bytes(value)
    decoded = json.loads(encoded.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise ContractValidationError(f"{name} must be a JSON object")
    return decoded


@dataclass(frozen=True)
class RunManifest:
    """Run provenance linked to, but excluded from, immutable dataset identity."""

    dataset_manifest_sha256: str
    paired_run_seed: int
    model_initialization_seed: int
    arm_id: str
    execution_environment: dict[str, Any]
    training_configuration: dict[str, Any]
    run_id: str
    result_id: str
    run_manifest_sha256: str
    run_manifest_schema: str = RUN_MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        _require_sha256("dataset_manifest_sha256", self.dataset_manifest_sha256)
        _require_sha256("run_manifest_sha256", self.run_manifest_sha256)
        if isinstance(self.paired_run_seed, bool) or not isinstance(
            self.paired_run_seed, int
        ):
            raise ContractValidationError("paired_run_seed must be an integer")
        if self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
            raise ContractValidationError("paired_run_seed is not preregistered")
        if isinstance(self.model_initialization_seed, bool) or not isinstance(
            self.model_initialization_seed, int
        ):
            raise ContractValidationError("model_initialization_seed must be an integer")
        if self.model_initialization_seed != self.paired_run_seed:
            raise ContractValidationError(
                "model_initialization_seed must equal the paired run seed"
            )
        if self.arm_id not in REGISTERED_ARMS:
            raise ContractValidationError("arm_id must be A, B, or C")
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ContractValidationError("run_id must be a non-empty string")
        if not isinstance(self.result_id, str) or not self.result_id:
            raise ContractValidationError("result_id must be a non-empty string")
        if self.run_manifest_schema != RUN_MANIFEST_SCHEMA:
            raise ContractValidationError("unsupported run manifest schema")
        object.__setattr__(
            self,
            "execution_environment",
            _canonical_object("execution_environment", self.execution_environment),
        )
        object.__setattr__(
            self,
            "training_configuration",
            _canonical_object("training_configuration", self.training_configuration),
        )

    def payload_without_hash(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "execution_environment": self.execution_environment,
            "model_initialization_seed": self.model_initialization_seed,
            "paired_run_seed": self.paired_run_seed,
            "result_id": self.result_id,
            "run_id": self.run_id,
            "run_manifest_schema": self.run_manifest_schema,
            "training_configuration": self.training_configuration,
        }

    def primitive(self) -> dict[str, Any]:
        return {
            **self.payload_without_hash(),
            "run_manifest_sha256": self.run_manifest_sha256,
        }


def build_run_manifest(
    *,
    dataset_manifest_sha256: str,
    paired_run_seed: int,
    arm_id: str,
    execution_environment: Mapping[str, Any],
    training_configuration: Mapping[str, Any],
    run_id: str,
    result_id: str,
    model_initialization_seed: int | None = None,
) -> RunManifest:
    """Build one run envelope without modifying or embedding dataset records."""

    if model_initialization_seed is None:
        model_initialization_seed = paired_run_seed
    provisional = RunManifest(
        dataset_manifest_sha256=dataset_manifest_sha256,
        paired_run_seed=paired_run_seed,
        model_initialization_seed=model_initialization_seed,
        arm_id=arm_id,
        execution_environment=dict(execution_environment),
        training_configuration=dict(training_configuration),
        run_id=run_id,
        result_id=result_id,
        run_manifest_sha256="0" * 64,
    )
    digest = sha256_hex(canonical_json_bytes(provisional.payload_without_hash()))
    return RunManifest(
        dataset_manifest_sha256=provisional.dataset_manifest_sha256,
        paired_run_seed=provisional.paired_run_seed,
        model_initialization_seed=provisional.model_initialization_seed,
        arm_id=provisional.arm_id,
        execution_environment=provisional.execution_environment,
        training_configuration=provisional.training_configuration,
        run_id=provisional.run_id,
        result_id=provisional.result_id,
        run_manifest_sha256=digest,
    )


def serialize_run_manifest(manifest: RunManifest) -> bytes:
    expected = sha256_hex(canonical_json_bytes(manifest.payload_without_hash()))
    if manifest.run_manifest_sha256 != expected:
        raise ContractValidationError("run manifest SHA-256 mismatch")
    return canonical_json_line(manifest.primitive())


def deserialize_run_manifest(data: bytes) -> RunManifest:
    value = _decode_canonical_line(data, "run manifest")
    if not isinstance(value, dict) or set(value) != _RUN_KEYS:
        raise ContractValidationError("run manifest keys mismatch")
    manifest = RunManifest(
        dataset_manifest_sha256=value["dataset_manifest_sha256"],
        paired_run_seed=value["paired_run_seed"],
        model_initialization_seed=value["model_initialization_seed"],
        arm_id=value["arm_id"],
        execution_environment=value["execution_environment"],
        training_configuration=value["training_configuration"],
        run_id=value["run_id"],
        result_id=value["result_id"],
        run_manifest_sha256=value["run_manifest_sha256"],
        run_manifest_schema=value["run_manifest_schema"],
    )
    if serialize_run_manifest(manifest) != data:
        raise ContractValidationError("run manifest bytes are not canonical")
    return manifest


@dataclass(frozen=True, order=True)
class ArtifactDigest:
    path: str
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ContractValidationError("artifact path must be non-empty")
        path = PurePosixPath(self.path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in self.path
            or str(path) != self.path
        ):
            raise ContractValidationError("artifact path must be normalized and relative")
        if path.name in _RESERVED_CHECKSUM_NAMES:
            raise ContractValidationError("self/envelope artifacts cannot be checksum children")
        _require_sha256("artifact sha256", self.sha256)

    def primitive(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass(frozen=True)
class ResultChecksumManifest:
    run_manifest_sha256: str
    artifacts: tuple[ArtifactDigest, ...]
    checksum_manifest_sha256: str
    checksum_manifest_schema: str = CHECKSUM_MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        _require_sha256("run_manifest_sha256", self.run_manifest_sha256)
        _require_sha256("checksum_manifest_sha256", self.checksum_manifest_sha256)
        if self.checksum_manifest_schema != CHECKSUM_MANIFEST_SCHEMA:
            raise ContractValidationError("unsupported checksum manifest schema")
        if not self.artifacts:
            raise ContractValidationError("checksum manifest requires an artifact")
        if self.artifacts != tuple(sorted(self.artifacts)):
            raise ContractValidationError("artifact digests must be sorted by path")
        if len({artifact.path for artifact in self.artifacts}) != len(self.artifacts):
            raise ContractValidationError("artifact paths must be unique")

    def payload_without_hash(self) -> dict[str, Any]:
        return {
            "artifacts": [artifact.primitive() for artifact in self.artifacts],
            "checksum_manifest_schema": self.checksum_manifest_schema,
            "run_manifest_sha256": self.run_manifest_sha256,
        }

    def primitive(self) -> dict[str, Any]:
        return {
            **self.payload_without_hash(),
            "checksum_manifest_sha256": self.checksum_manifest_sha256,
        }


def build_result_checksum_manifest(
    *, run_manifest_sha256: str, artifact_bytes: Mapping[str, bytes]
) -> ResultChecksumManifest:
    artifacts: list[ArtifactDigest] = []
    for path, value in artifact_bytes.items():
        if not isinstance(value, bytes):
            raise ContractValidationError("artifact values must be exact bytes")
        artifacts.append(ArtifactDigest(path=path, sha256=sha256_hex(value)))
    provisional = ResultChecksumManifest(
        run_manifest_sha256=run_manifest_sha256,
        artifacts=tuple(sorted(artifacts)),
        checksum_manifest_sha256="0" * 64,
    )
    digest = sha256_hex(canonical_json_bytes(provisional.payload_without_hash()))
    return ResultChecksumManifest(
        run_manifest_sha256=provisional.run_manifest_sha256,
        artifacts=provisional.artifacts,
        checksum_manifest_sha256=digest,
    )


def serialize_result_checksum_manifest(manifest: ResultChecksumManifest) -> bytes:
    expected = sha256_hex(canonical_json_bytes(manifest.payload_without_hash()))
    if manifest.checksum_manifest_sha256 != expected:
        raise ContractValidationError("checksum manifest SHA-256 mismatch")
    return canonical_json_line(manifest.primitive())


def deserialize_result_checksum_manifest(data: bytes) -> ResultChecksumManifest:
    value = _decode_canonical_line(data, "checksum manifest")
    if not isinstance(value, dict) or set(value) != _CHECKSUM_KEYS:
        raise ContractValidationError("checksum manifest keys mismatch")
    artifact_values = value["artifacts"]
    if not isinstance(artifact_values, list):
        raise ContractValidationError("checksum artifacts must be a list")
    artifacts: list[ArtifactDigest] = []
    for artifact in artifact_values:
        if not isinstance(artifact, dict) or set(artifact) != {"path", "sha256"}:
            raise ContractValidationError("checksum artifact keys mismatch")
        artifacts.append(ArtifactDigest(path=artifact["path"], sha256=artifact["sha256"]))
    manifest = ResultChecksumManifest(
        run_manifest_sha256=value["run_manifest_sha256"],
        artifacts=tuple(artifacts),
        checksum_manifest_sha256=value["checksum_manifest_sha256"],
        checksum_manifest_schema=value["checksum_manifest_schema"],
    )
    if serialize_result_checksum_manifest(manifest) != data:
        raise ContractValidationError("checksum manifest bytes are not canonical")
    return manifest


def _decode_canonical_line(data: bytes, name: str) -> object:
    if not isinstance(data, bytes):
        raise ContractValidationError(f"serialized {name} must be bytes")
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise ContractValidationError(f"canonical {name} must end in one LF")
    try:
        return json.loads(data[:-1].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(f"invalid UTF-8 {name} JSONL") from error
