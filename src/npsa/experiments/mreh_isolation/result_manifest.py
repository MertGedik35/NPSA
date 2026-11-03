"""Top-level WP4 result-manifest schema and completeness accounting."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable

from .batch_stream import build_batch_schedule
from .artifact_validation import (
    decode_canonical_json_line,
    require_exact_keys,
    require_sha256,
)
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS
from .serialization import canonical_json_bytes, canonical_json_line, sha256_hex


RESULT_MANIFEST_SCHEMA = "npsa-g0-mreh-result-manifest-v1"
_ARMS = ("A", "B", "C")
_ENVELOPE_KEYS = {"payload", "result_manifest_sha256"}
_PAYLOAD_KEYS = {
    "arm_manifest_sha256",
    "dataset_manifest_sha256",
    "environment_sha256",
    "failures_sha256",
    "missing_planned_runs",
    "runs",
    "schedules",
    "schema",
    "study_id",
    "study_status",
}


class StudyStatus(str, Enum):
    COMPLETED = "completed"
    FAILED_CORRECTNESS = "failed_correctness"
    INTERRUPTED_INFRASTRUCTURE = "interrupted_infrastructure"


@dataclass(frozen=True, order=True)
class ScheduleDescriptor:
    paired_run_seed: int
    batch_schedule_sha256: str

    def __post_init__(self) -> None:
        if self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
            raise ContractValidationError("schedule seed is not preregistered")
        require_sha256("batch_schedule_sha256", self.batch_schedule_sha256)
        expected = build_batch_schedule(self.paired_run_seed).batch_schedule_sha256
        if self.batch_schedule_sha256 != expected:
            raise ContractValidationError(
                "schedule digest does not match the seed-derived normative stream"
            )

    def primitive(self) -> dict[str, Any]:
        return {
            "batch_schedule_sha256": self.batch_schedule_sha256,
            "paired_run_seed": self.paired_run_seed,
        }


@dataclass(frozen=True, order=True)
class RunDescriptor:
    paired_run_seed: int
    arm: str
    run_id: str
    result_id: str
    status: str
    checksum_manifest_sha256: str

    def __post_init__(self) -> None:
        if self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
            raise ContractValidationError("run seed is not preregistered")
        if self.arm not in _ARMS:
            raise ContractValidationError("run arm must be A, B, or C")
        if not all(isinstance(value, str) and value for value in (self.run_id, self.result_id)):
            raise ContractValidationError("run and result IDs must be nonempty")
        if self.status not in {status.value for status in StudyStatus}:
            raise ContractValidationError("run status is invalid")
        require_sha256("checksum_manifest_sha256", self.checksum_manifest_sha256)

    def primitive(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "checksum_manifest_sha256": self.checksum_manifest_sha256,
            "paired_run_seed": self.paired_run_seed,
            "result_id": self.result_id,
            "run_id": self.run_id,
            "status": self.status,
        }


@dataclass(frozen=True, order=True)
class MissingRunDescriptor:
    paired_run_seed: int
    arm: str

    def __post_init__(self) -> None:
        if self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
            raise ContractValidationError("missing-run seed is not preregistered")
        if self.arm not in _ARMS:
            raise ContractValidationError("missing-run arm must be A, B, or C")

    def primitive(self) -> dict[str, Any]:
        return {"arm": self.arm, "paired_run_seed": self.paired_run_seed}


def _order_key(seed: int, arm: str) -> tuple[int, int]:
    return (REGISTERED_PAIRED_RUN_SEEDS.index(seed), _ARMS.index(arm))


@dataclass(frozen=True)
class ResultManifest:
    study_id: str
    dataset_manifest_sha256: str
    environment_sha256: str | None
    arm_manifest_sha256: str | None
    schedules: tuple[ScheduleDescriptor, ...]
    study_status: StudyStatus
    runs: tuple[RunDescriptor, ...]
    missing_planned_runs: tuple[MissingRunDescriptor, ...]
    failures_sha256: str
    result_manifest_sha256: str
    schema: str = RESULT_MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        if not self.study_id.startswith("g0-mreh-iso/study-v1/"):
            raise ContractValidationError("result manifest study_id is invalid")
        require_sha256("dataset_manifest_sha256", self.dataset_manifest_sha256)
        if self.environment_sha256 is not None:
            require_sha256("environment_sha256", self.environment_sha256)
        if self.arm_manifest_sha256 is not None:
            require_sha256("arm_manifest_sha256", self.arm_manifest_sha256)
        require_sha256("failures_sha256", self.failures_sha256)
        require_sha256("result_manifest_sha256", self.result_manifest_sha256)
        if not isinstance(self.study_status, StudyStatus):
            raise ContractValidationError("study_status is invalid")
        if self.schema != RESULT_MANIFEST_SCHEMA:
            raise ContractValidationError("unsupported result manifest schema")
        schedule_seeds = tuple(item.paired_run_seed for item in self.schedules)
        if schedule_seeds != tuple(
            seed for seed in REGISTERED_PAIRED_RUN_SEEDS if seed in schedule_seeds
        ) or len(schedule_seeds) != len(set(schedule_seeds)):
            raise ContractValidationError("schedule descriptors are duplicate or out of order")
        run_keys = tuple((item.paired_run_seed, item.arm) for item in self.runs)
        if run_keys != tuple(sorted(run_keys, key=lambda item: _order_key(*item))):
            raise ContractValidationError("run descriptors are out of order")
        missing_keys = tuple(
            (item.paired_run_seed, item.arm) for item in self.missing_planned_runs
        )
        if missing_keys != tuple(
            sorted(missing_keys, key=lambda item: _order_key(*item))
        ):
            raise ContractValidationError("missing-run descriptors are out of order")
        if len(set(run_keys)) != len(run_keys) or len(set(missing_keys)) != len(missing_keys):
            raise ContractValidationError("run descriptors contain duplicates")
        run_ids = tuple(item.run_id for item in self.runs)
        result_ids = tuple(item.result_id for item in self.runs)
        if len(set(run_ids)) != len(run_ids) or len(set(result_ids)) != len(result_ids):
            raise ContractValidationError("run and result IDs must be unique")
        planned = {
            (seed, arm) for seed in REGISTERED_PAIRED_RUN_SEEDS for arm in _ARMS
        }
        if set(run_keys) & set(missing_keys):
            raise ContractValidationError("a run cannot be both present and missing")
        completed_seeds = {
            item.paired_run_seed
            for item in self.runs
            if item.status == StudyStatus.COMPLETED.value
        }
        if self.study_status is StudyStatus.COMPLETED:
            if self.environment_sha256 is None or self.arm_manifest_sha256 is None:
                raise ContractValidationError("completed study requires environment and arm digests")
            if schedule_seeds != REGISTERED_PAIRED_RUN_SEEDS:
                raise ContractValidationError("completed study requires all ten schedules")
            if set(run_keys) != planned or missing_keys:
                raise ContractValidationError("completed study requires exactly 30 runs")
            if any(item.status != StudyStatus.COMPLETED.value for item in self.runs):
                raise ContractValidationError("completed study contains a non-completed run")
            if self.failures_sha256 != sha256_hex(b""):
                raise ContractValidationError("completed study requires an empty failures file")
        else:
            if completed_seeds:
                if self.environment_sha256 is None or self.arm_manifest_sha256 is None:
                    raise ContractValidationError(
                        "completed runs require environment and arm digests"
                    )
                if not completed_seeds.issubset(set(schedule_seeds)):
                    raise ContractValidationError(
                        "completed runs require their seed schedule descriptors"
                    )
            if set(run_keys) | set(missing_keys) != planned:
                raise ContractValidationError(
                    "terminal manifest must account for all 30 runs"
                )
            if self.failures_sha256 == sha256_hex(b""):
                raise ContractValidationError(
                    "terminal failure requires a nonempty failure record"
                )
        expected = sha256_hex(canonical_json_bytes(self.payload()))
        if self.result_manifest_sha256 != expected:
            raise ContractValidationError("result manifest SHA-256 mismatch")

    def payload(self) -> dict[str, Any]:
        return {
            "arm_manifest_sha256": self.arm_manifest_sha256,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "environment_sha256": self.environment_sha256,
            "failures_sha256": self.failures_sha256,
            "missing_planned_runs": [item.primitive() for item in self.missing_planned_runs],
            "runs": [item.primitive() for item in self.runs],
            "schedules": [item.primitive() for item in self.schedules],
            "schema": self.schema,
            "study_id": self.study_id,
            "study_status": self.study_status.value,
        }

    def envelope(self) -> dict[str, Any]:
        return {
            "payload": self.payload(),
            "result_manifest_sha256": self.result_manifest_sha256,
        }


def build_result_manifest(
    *,
    study_id: str,
    dataset_manifest_sha256: str,
    environment_sha256: str | None,
    arm_manifest_sha256: str | None,
    schedules: Iterable[ScheduleDescriptor],
    study_status: StudyStatus,
    runs: Iterable[RunDescriptor],
    missing_planned_runs: Iterable[MissingRunDescriptor],
    failures_sha256: str,
) -> ResultManifest:
    if not isinstance(study_status, StudyStatus):
        raise ContractValidationError("study_status is invalid")
    schedule_items = tuple(schedules)
    run_items = tuple(runs)
    missing_items = tuple(missing_planned_runs)
    payload = {
        "arm_manifest_sha256": arm_manifest_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "environment_sha256": environment_sha256,
        "failures_sha256": failures_sha256,
        "missing_planned_runs": [item.primitive() for item in missing_items],
        "runs": [item.primitive() for item in run_items],
        "schedules": [item.primitive() for item in schedule_items],
        "schema": RESULT_MANIFEST_SCHEMA,
        "study_id": study_id,
        "study_status": study_status.value,
    }
    return ResultManifest(
        study_id=study_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        environment_sha256=environment_sha256,
        arm_manifest_sha256=arm_manifest_sha256,
        schedules=schedule_items,
        study_status=study_status,
        runs=run_items,
        missing_planned_runs=missing_items,
        failures_sha256=failures_sha256,
        result_manifest_sha256=sha256_hex(canonical_json_bytes(payload)),
    )


def serialize_result_manifest(manifest: ResultManifest) -> bytes:
    manifest.__post_init__()
    return canonical_json_line(manifest.envelope())


def deserialize_result_manifest(data: bytes) -> ResultManifest:
    envelope = require_exact_keys(
        "result manifest envelope",
        decode_canonical_json_line(data, name="result manifest"),
        _ENVELOPE_KEYS,
    )
    payload = require_exact_keys("result manifest payload", envelope["payload"], _PAYLOAD_KEYS)
    try:
        status = StudyStatus(payload["study_status"])
    except ValueError as error:
        raise ContractValidationError("study_status is invalid") from error
    schedules = tuple(
        ScheduleDescriptor(**require_exact_keys("schedule descriptor", item, {"batch_schedule_sha256", "paired_run_seed"}))
        for item in payload["schedules"]
    )
    runs = tuple(
        RunDescriptor(**require_exact_keys("run descriptor", item, {"arm", "checksum_manifest_sha256", "paired_run_seed", "result_id", "run_id", "status"}))
        for item in payload["runs"]
    )
    missing = tuple(
        MissingRunDescriptor(**require_exact_keys("missing-run descriptor", item, {"arm", "paired_run_seed"}))
        for item in payload["missing_planned_runs"]
    )
    manifest = ResultManifest(
        study_id=payload["study_id"],
        dataset_manifest_sha256=payload["dataset_manifest_sha256"],
        environment_sha256=payload["environment_sha256"],
        arm_manifest_sha256=payload["arm_manifest_sha256"],
        schedules=schedules,
        study_status=status,
        runs=runs,
        missing_planned_runs=missing,
        failures_sha256=payload["failures_sha256"],
        result_manifest_sha256=envelope["result_manifest_sha256"],
        schema=payload["schema"],
    )
    if serialize_result_manifest(manifest) != data:
        raise ContractValidationError("result manifest bytes are not canonical")
    return manifest


__all__ = [
    "MissingRunDescriptor",
    "RESULT_MANIFEST_SCHEMA",
    "ResultManifest",
    "RunDescriptor",
    "ScheduleDescriptor",
    "StudyStatus",
    "build_result_manifest",
    "deserialize_result_manifest",
    "serialize_result_manifest",
]
