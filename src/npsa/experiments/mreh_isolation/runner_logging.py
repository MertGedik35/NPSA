"""Exact WP4 result records, parsers, and aggregate reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Iterable

from .artifact_validation import (
    decode_canonical_json_line,
    finite_float64_hex,
    parse_float64_hex,
    require_exact_keys,
    require_sha256,
)
from .batch_stream import build_batch_schedule
from .runner_config import (
    REGISTERED_EVALUATION_DOMAINS,
    REGISTERED_EVALUATION_STEPS,
    parse_encoder_version_value,
    validate_encoder_version_value,
)
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS, VOCAB_SIZE
from .serialization import canonical_json_bytes, canonical_json_line, sha256_hex


PREDICTION_SCHEMA = "npsa-g0-mreh-prediction-v1"
METRICS_SCHEMA = "npsa-g0-mreh-metrics-v1"
FAILURE_SCHEMA = "npsa-g0-mreh-failure-v1"
_PREDICTION_KEYS = {
    "answer_loss_hex",
    "correct",
    "encoder_version",
    "episode_id",
    "episode_sha256",
    "full_transition_loss_total_hex",
    "prediction",
    "result_id",
    "run_id",
    "schema",
    "split",
    "step",
    "target",
}
_METRIC_COMMON_KEYS = {
    "arm",
    "ordinal",
    "paired_run_seed",
    "record_type",
    "result_id",
    "run_id",
    "schema",
}
_EVALUATION_KEYS = _METRIC_COMMON_KEYS | {
    "answer_loss_hex",
    "correct_count",
    "domain",
    "encoder_version",
    "episode_count",
    "full_loss_hex",
    "logical_kia_access_bytes",
    "step",
}
_TRAIN_STEP_KEYS = _METRIC_COMMON_KEYS | {
    "batch_row_sha256",
    "encoder_version_after",
    "encoder_version_before",
    "full_loss_hex",
    "gradients_finite",
    "logical_kia_access_bytes",
    "loss_finite",
    "parameters_finite",
    "states_finite",
    "step",
}
_TERMINAL_KEYS = _METRIC_COMMON_KEYS | {
    "checkpoint_sha256",
    "status",
    "step",
}
_FAILURE_KEYS = {
    "arm",
    "exception_message",
    "exception_type",
    "failure_kind",
    "last_completed_step",
    "last_valid_digests",
    "paired_run_seed",
    "quarantine_inventory_sha256",
    "result_id",
    "run_id",
    "schema",
    "stage",
    "study_id",
    "terminal",
}


def _require_int(name: str, value: object, *, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or value > maximum
    ):
        raise ContractValidationError(f"{name} must be an integer in {minimum}..{maximum}")
    return value


def _require_nonempty(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ContractValidationError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class PredictionRecord:
    run_id: str
    result_id: str
    step: int
    split: str
    episode_id: int
    episode_sha256: str
    encoder_version: str
    target: int
    prediction: int
    correct: bool
    answer_loss_hex: str
    full_transition_loss_total_hex: str
    schema: str = PREDICTION_SCHEMA

    def __post_init__(self) -> None:
        _require_nonempty("run_id", self.run_id)
        _require_nonempty("result_id", self.result_id)
        if self.step not in REGISTERED_EVALUATION_STEPS:
            raise ContractValidationError("prediction step is not registered")
        if self.split not in REGISTERED_EVALUATION_DOMAINS:
            raise ContractValidationError("prediction split is not registered")
        _require_int("episode_id", self.episode_id, minimum=0, maximum=2**63 - 1)
        require_sha256("episode_sha256", self.episode_sha256)
        _, _, encoded_step, _ = parse_encoder_version_value(self.encoder_version)
        if encoded_step != self.step:
            raise ContractValidationError(
                "prediction encoder version does not match evaluation step"
            )
        _require_int("target", self.target, minimum=0, maximum=VOCAB_SIZE - 1)
        _require_int("prediction", self.prediction, minimum=0, maximum=VOCAB_SIZE - 1)
        if not isinstance(self.correct, bool) or self.correct != (
            self.target == self.prediction
        ):
            raise ContractValidationError("correct must equal target/prediction equality")
        parse_float64_hex("answer_loss_hex", self.answer_loss_hex)
        parse_float64_hex(
            "full_transition_loss_total_hex",
            self.full_transition_loss_total_hex,
        )
        if self.schema != PREDICTION_SCHEMA:
            raise ContractValidationError("unsupported prediction schema")

    def primitive(self) -> dict[str, Any]:
        return {
            "answer_loss_hex": self.answer_loss_hex,
            "correct": self.correct,
            "encoder_version": self.encoder_version,
            "episode_id": self.episode_id,
            "episode_sha256": self.episode_sha256,
            "full_transition_loss_total_hex": self.full_transition_loss_total_hex,
            "prediction": self.prediction,
            "result_id": self.result_id,
            "run_id": self.run_id,
            "schema": self.schema,
            "split": self.split,
            "step": self.step,
            "target": self.target,
        }


@dataclass(frozen=True)
class ReconstructedEvaluation:
    episode_count: int
    correct_count: int
    answer_loss_hex: str
    full_loss_hex: str


def serialize_prediction_records(records: Iterable[PredictionRecord]) -> bytes:
    materialized = tuple(records)
    _validate_prediction_order(materialized)
    if len(materialized) == 7 * 512:
        _validate_episode_identity_across_checkpoints(materialized)
    return b"".join(canonical_json_line(record.primitive()) for record in materialized)


def _prediction_from_value(value: object) -> PredictionRecord:
    item = require_exact_keys("prediction record", value, _PREDICTION_KEYS)
    return PredictionRecord(
        run_id=item["run_id"],
        result_id=item["result_id"],
        step=item["step"],
        split=item["split"],
        episode_id=item["episode_id"],
        episode_sha256=item["episode_sha256"],
        encoder_version=item["encoder_version"],
        target=item["target"],
        prediction=item["prediction"],
        correct=item["correct"],
        answer_loss_hex=item["answer_loss_hex"],
        full_transition_loss_total_hex=item["full_transition_loss_total_hex"],
        schema=item["schema"],
    )


def deserialize_prediction_records(
    data: bytes, *, expected_count: int | None = 7 * 512
) -> tuple[PredictionRecord, ...]:
    if not isinstance(data, bytes) or not data or not data.endswith(b"\n"):
        raise ContractValidationError("prediction JSONL must be nonempty and LF-terminated")
    lines = data.splitlines(keepends=True)
    if b"".join(lines) != data:
        raise ContractValidationError("prediction JSONL framing is invalid")
    records = tuple(
        _prediction_from_value(
            decode_canonical_json_line(line, name=f"prediction record {index}")
        )
        for index, line in enumerate(lines)
    )
    if expected_count is not None and len(records) != expected_count:
        raise ContractValidationError("prediction record count mismatch")
    _validate_prediction_order(records)
    identities = {(item.run_id, item.result_id, item.split) for item in records}
    if len(identities) != 1:
        raise ContractValidationError("prediction file mixes run/result/split identities")
    if expected_count == 7 * 512:
        expected_steps = tuple(
            step for step in REGISTERED_EVALUATION_STEPS for _ in range(512)
        )
        if tuple(item.step for item in records) != expected_steps:
            raise ContractValidationError("prediction checkpoint ordering is invalid")
        _validate_episode_identity_across_checkpoints(records)
    if serialize_prediction_records(records) != data:
        raise ContractValidationError("prediction JSONL bytes are not canonical")
    return records


def _validate_prediction_order(records: tuple[PredictionRecord, ...]) -> None:
    keys = [(record.step, record.episode_id) for record in records]
    if keys != sorted(keys) or len(keys) != len(set(keys)):
        raise ContractValidationError("prediction records are duplicate or out of order")
    groups: dict[tuple[int, str], list[int]] = {}
    for record in records:
        groups.setdefault((record.step, record.split), []).append(record.episode_id)
    for episode_ids in groups.values():
        if episode_ids != sorted(episode_ids):
            raise ContractValidationError("episode IDs must be ascending within evaluation")
    versions: dict[int, set[str]] = {}
    for record in records:
        versions.setdefault(record.step, set()).add(record.encoder_version)
    if any(len(values) != 1 for values in versions.values()):
        raise ContractValidationError(
            "prediction checkpoint mixes multiple encoder versions"
        )


def _validate_episode_identity_across_checkpoints(
    records: tuple[PredictionRecord, ...],
) -> None:
    if len(records) != 7 * 512:
        raise ContractValidationError("complete prediction file must contain 3584 rows")
    baseline = tuple(
        (record.episode_id, record.episode_sha256, record.target)
        for record in records[:512]
    )
    for offset in range(512, len(records), 512):
        current = tuple(
            (record.episode_id, record.episode_sha256, record.target)
            for record in records[offset : offset + 512]
        )
        if current != baseline:
            raise ContractValidationError(
                "prediction episode identity or target changed by checkpoint"
            )


def reconstruct_evaluation(
    records: Iterable[PredictionRecord], *, expected_count: int = 512
) -> ReconstructedEvaluation:
    materialized = tuple(records)
    if len(materialized) != expected_count or expected_count <= 0:
        raise ContractValidationError("evaluation episode count mismatch")
    _validate_prediction_order(materialized)
    steps = {record.step for record in materialized}
    splits = {record.split for record in materialized}
    runs = {(record.run_id, record.result_id, record.encoder_version) for record in materialized}
    if len(steps) != 1 or len(splits) != 1 or len(runs) != 1:
        raise ContractValidationError("evaluation records do not share one identity")
    correct_count = sum(int(record.correct) for record in materialized)
    answer_total = math.fsum(
        parse_float64_hex("answer_loss_hex", record.answer_loss_hex)
        for record in materialized
    )
    full_total = math.fsum(
        parse_float64_hex(
            "full_transition_loss_total_hex",
            record.full_transition_loss_total_hex,
        )
        for record in materialized
    )
    return ReconstructedEvaluation(
        episode_count=expected_count,
        correct_count=correct_count,
        answer_loss_hex=finite_float64_hex(answer_total / expected_count),
        full_loss_hex=finite_float64_hex(full_total / (expected_count * 23)),
    )


@dataclass(frozen=True)
class EvaluationMetricRecord:
    run_id: str
    result_id: str
    paired_run_seed: int
    arm: str
    ordinal: int
    step: int
    domain: str
    encoder_version: str
    episode_count: int
    correct_count: int
    full_loss_hex: str
    answer_loss_hex: str
    logical_kia_access_bytes: int
    record_type: str = "evaluation"
    schema: str = METRICS_SCHEMA

    def __post_init__(self) -> None:
        _validate_metric_common(self)
        if self.record_type != "evaluation":
            raise ContractValidationError("evaluation record_type is invalid")
        if self.step not in REGISTERED_EVALUATION_STEPS:
            raise ContractValidationError("evaluation step is not registered")
        if self.domain not in REGISTERED_EVALUATION_DOMAINS:
            raise ContractValidationError("evaluation domain is not registered")
        validate_encoder_version_value(
            self.encoder_version,
            paired_run_seed=self.paired_run_seed,
            arm=self.arm,
            completed_updates=self.step,
        )
        if self.episode_count != 512:
            raise ContractValidationError("evaluation episode_count must equal 512")
        _require_int(
            "correct_count", self.correct_count, minimum=0, maximum=self.episode_count
        )
        parse_float64_hex("full_loss_hex", self.full_loss_hex)
        parse_float64_hex("answer_loss_hex", self.answer_loss_hex)
        _require_int(
            "logical_kia_access_bytes",
            self.logical_kia_access_bytes,
            minimum=0,
            maximum=2**63 - 1,
        )

    def primitive(self) -> dict[str, Any]:
        return {
            "answer_loss_hex": self.answer_loss_hex,
            "arm": self.arm,
            "correct_count": self.correct_count,
            "domain": self.domain,
            "encoder_version": self.encoder_version,
            "episode_count": self.episode_count,
            "full_loss_hex": self.full_loss_hex,
            "logical_kia_access_bytes": self.logical_kia_access_bytes,
            "ordinal": self.ordinal,
            "paired_run_seed": self.paired_run_seed,
            "record_type": self.record_type,
            "result_id": self.result_id,
            "run_id": self.run_id,
            "schema": self.schema,
            "step": self.step,
        }


@dataclass(frozen=True)
class TrainStepMetricRecord:
    run_id: str
    result_id: str
    paired_run_seed: int
    arm: str
    ordinal: int
    step: int
    batch_row_sha256: str
    encoder_version_before: str
    encoder_version_after: str
    full_loss_hex: str
    states_finite: bool
    loss_finite: bool
    gradients_finite: bool
    parameters_finite: bool
    logical_kia_access_bytes: int
    record_type: str = "train_step"
    schema: str = METRICS_SCHEMA

    def __post_init__(self) -> None:
        _validate_metric_common(self)
        if self.record_type != "train_step":
            raise ContractValidationError("train_step record_type is invalid")
        _require_int("step", self.step, minimum=1, maximum=600)
        require_sha256("batch_row_sha256", self.batch_row_sha256)
        validate_encoder_version_value(
            self.encoder_version_before,
            paired_run_seed=self.paired_run_seed,
            arm=self.arm,
            completed_updates=self.step - 1,
        )
        validate_encoder_version_value(
            self.encoder_version_after,
            paired_run_seed=self.paired_run_seed,
            arm=self.arm,
            completed_updates=self.step,
        )
        if self.encoder_version_before == self.encoder_version_after:
            raise ContractValidationError("encoder version must advance after an update")
        parse_float64_hex("full_loss_hex", self.full_loss_hex)
        for name in (
            "states_finite",
            "loss_finite",
            "gradients_finite",
            "parameters_finite",
        ):
            if getattr(self, name) is not True:
                raise ContractValidationError(f"{name} must be true")
        _require_int(
            "logical_kia_access_bytes",
            self.logical_kia_access_bytes,
            minimum=0,
            maximum=2**63 - 1,
        )

    def primitive(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "batch_row_sha256": self.batch_row_sha256,
            "encoder_version_after": self.encoder_version_after,
            "encoder_version_before": self.encoder_version_before,
            "full_loss_hex": self.full_loss_hex,
            "gradients_finite": self.gradients_finite,
            "logical_kia_access_bytes": self.logical_kia_access_bytes,
            "loss_finite": self.loss_finite,
            "ordinal": self.ordinal,
            "paired_run_seed": self.paired_run_seed,
            "parameters_finite": self.parameters_finite,
            "record_type": self.record_type,
            "result_id": self.result_id,
            "run_id": self.run_id,
            "schema": self.schema,
            "states_finite": self.states_finite,
            "step": self.step,
        }


@dataclass(frozen=True)
class TerminalMetricRecord:
    run_id: str
    result_id: str
    paired_run_seed: int
    arm: str
    ordinal: int
    checkpoint_sha256: str
    step: int = 600
    status: str = "completed"
    record_type: str = "terminal"
    schema: str = METRICS_SCHEMA

    def __post_init__(self) -> None:
        _validate_metric_common(self)
        if self.record_type != "terminal" or self.step != 600 or self.status != "completed":
            raise ContractValidationError("terminal metric fields are invalid")
        require_sha256("checkpoint_sha256", self.checkpoint_sha256)

    def primitive(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "checkpoint_sha256": self.checkpoint_sha256,
            "ordinal": self.ordinal,
            "paired_run_seed": self.paired_run_seed,
            "record_type": self.record_type,
            "result_id": self.result_id,
            "run_id": self.run_id,
            "schema": self.schema,
            "status": self.status,
            "step": self.step,
        }


MetricRecord = EvaluationMetricRecord | TrainStepMetricRecord | TerminalMetricRecord


def _validate_metric_common(record: Any) -> None:
    _require_nonempty("run_id", record.run_id)
    _require_nonempty("result_id", record.result_id)
    if record.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
        raise ContractValidationError("paired_run_seed is not preregistered")
    if record.arm not in ("A", "B", "C"):
        raise ContractValidationError("arm must be A, B, or C")
    _require_int("ordinal", record.ordinal, minimum=0, maximum=628)
    if record.schema != METRICS_SCHEMA:
        raise ContractValidationError("unsupported metrics schema")


def serialize_metric_records(records: Iterable[MetricRecord]) -> bytes:
    materialized = tuple(records)
    if tuple(record.ordinal for record in materialized) != tuple(range(len(materialized))):
        raise ContractValidationError("metric ordinals must be contiguous from zero")
    _validate_metric_identity(materialized)
    return b"".join(canonical_json_line(record.primitive()) for record in materialized)


def _validate_metric_identity(records: tuple[MetricRecord, ...]) -> None:
    identities = {
        (record.run_id, record.result_id, record.paired_run_seed, record.arm)
        for record in records
    }
    if len(identities) > 1:
        raise ContractValidationError("metrics file mixes run/result/seed/arm identities")


def deserialize_metric_records(
    data: bytes, *, require_complete: bool = True
) -> tuple[MetricRecord, ...]:
    if not isinstance(data, bytes) or not data or not data.endswith(b"\n"):
        raise ContractValidationError("metrics JSONL must be nonempty and LF-terminated")
    lines = data.splitlines(keepends=True)
    if b"".join(lines) != data:
        raise ContractValidationError("metrics JSONL framing is invalid")
    records: list[MetricRecord] = []
    for index, line in enumerate(lines):
        value = decode_canonical_json_line(line, name=f"metrics record {index}")
        if not isinstance(value, dict):
            raise ContractValidationError("metrics record must be an object")
        record_type = value.get("record_type")
        if record_type == "evaluation":
            item = require_exact_keys("evaluation metric", value, _EVALUATION_KEYS)
            record: MetricRecord = EvaluationMetricRecord(
                run_id=item["run_id"],
                result_id=item["result_id"],
                paired_run_seed=item["paired_run_seed"],
                arm=item["arm"],
                ordinal=item["ordinal"],
                step=item["step"],
                domain=item["domain"],
                encoder_version=item["encoder_version"],
                episode_count=item["episode_count"],
                correct_count=item["correct_count"],
                full_loss_hex=item["full_loss_hex"],
                answer_loss_hex=item["answer_loss_hex"],
                logical_kia_access_bytes=item["logical_kia_access_bytes"],
                record_type=item["record_type"],
                schema=item["schema"],
            )
        elif record_type == "train_step":
            item = require_exact_keys("train-step metric", value, _TRAIN_STEP_KEYS)
            record = TrainStepMetricRecord(
                run_id=item["run_id"],
                result_id=item["result_id"],
                paired_run_seed=item["paired_run_seed"],
                arm=item["arm"],
                ordinal=item["ordinal"],
                step=item["step"],
                batch_row_sha256=item["batch_row_sha256"],
                encoder_version_before=item["encoder_version_before"],
                encoder_version_after=item["encoder_version_after"],
                full_loss_hex=item["full_loss_hex"],
                states_finite=item["states_finite"],
                loss_finite=item["loss_finite"],
                gradients_finite=item["gradients_finite"],
                parameters_finite=item["parameters_finite"],
                logical_kia_access_bytes=item["logical_kia_access_bytes"],
                record_type=item["record_type"],
                schema=item["schema"],
            )
        elif record_type == "terminal":
            item = require_exact_keys("terminal metric", value, _TERMINAL_KEYS)
            record = TerminalMetricRecord(
                run_id=item["run_id"],
                result_id=item["result_id"],
                paired_run_seed=item["paired_run_seed"],
                arm=item["arm"],
                ordinal=item["ordinal"],
                checkpoint_sha256=item["checkpoint_sha256"],
                step=item["step"],
                status=item["status"],
                record_type=item["record_type"],
                schema=item["schema"],
            )
        else:
            raise ContractValidationError("unknown metrics record_type")
        records.append(record)
    materialized = tuple(records)
    if serialize_metric_records(materialized) != data:
        raise ContractValidationError("metrics JSONL bytes are not canonical")
    if require_complete:
        _validate_complete_metric_sequence(materialized)
    return materialized


def _validate_complete_metric_sequence(records: tuple[MetricRecord, ...]) -> None:
    if len(records) != 629:
        raise ContractValidationError("complete metrics file must contain 629 records")
    _validate_metric_identity(records)
    schedule = build_batch_schedule(records[0].paired_run_seed)
    cursor = 0
    current_encoder_version: str | None = None
    for domain in REGISTERED_EVALUATION_DOMAINS:
        record = records[cursor]
        if not isinstance(record, EvaluationMetricRecord) or (
            record.step,
            record.domain,
        ) != (0, domain):
            raise ContractValidationError("step-zero evaluation order is invalid")
        if current_encoder_version is None:
            current_encoder_version = record.encoder_version
        elif record.encoder_version != current_encoder_version:
            raise ContractValidationError(
                "step-zero evaluations do not share one encoder version"
            )
        cursor += 1
    for step in range(1, 601):
        record = records[cursor]
        if not isinstance(record, TrainStepMetricRecord) or record.step != step:
            raise ContractValidationError("train-step metric order is invalid")
        expected_batch_sha256 = sha256_hex(
            canonical_json_bytes(list(schedule.batches[step - 1]))
        )
        if record.batch_row_sha256 != expected_batch_sha256:
            raise ContractValidationError(
                "train-step batch digest does not match normative schedule row"
            )
        if record.encoder_version_before != current_encoder_version:
            raise ContractValidationError("encoder-version update continuity is broken")
        current_encoder_version = record.encoder_version_after
        cursor += 1
        if step in REGISTERED_EVALUATION_STEPS:
            for domain in REGISTERED_EVALUATION_DOMAINS:
                record = records[cursor]
                if not isinstance(record, EvaluationMetricRecord) or (
                    record.step,
                    record.domain,
                ) != (step, domain):
                    raise ContractValidationError("evaluation metric order is invalid")
                if record.encoder_version != current_encoder_version:
                    raise ContractValidationError(
                        "evaluation encoder version does not match completed state"
                    )
                cursor += 1
    if not isinstance(records[cursor], TerminalMetricRecord) or cursor != 628:
        raise ContractValidationError("terminal metric order is invalid")


def validate_predictions_against_metrics(
    predictions: Iterable[PredictionRecord],
    metrics: Iterable[EvaluationMetricRecord],
) -> None:
    """Bind one complete domain prediction file to its evaluation metrics."""

    prediction_records = tuple(predictions)
    metric_records = tuple(metrics)
    if len(prediction_records) != 7 * 512 or len(metric_records) != 7:
        raise ContractValidationError("prediction/metric checkpoint count mismatch")
    _validate_prediction_order(prediction_records)
    _validate_episode_identity_across_checkpoints(prediction_records)
    prediction_identities = {
        (record.run_id, record.result_id, record.split)
        for record in prediction_records
    }
    metric_identities = {
        (
            record.run_id,
            record.result_id,
            record.domain,
            record.paired_run_seed,
            record.arm,
        )
        for record in metric_records
    }
    if len(prediction_identities) != 1 or len(metric_identities) != 1:
        raise ContractValidationError(
            "prediction/metric files mix run, result, domain, seed, or arm"
        )
    metric_by_step = {record.step: record for record in metric_records}
    if set(metric_by_step) != set(REGISTERED_EVALUATION_STEPS):
        raise ContractValidationError("evaluation metrics do not cover registered steps")
    if len(metric_by_step) != len(metric_records):
        raise ContractValidationError("evaluation metrics contain duplicate steps")
    for step in REGISTERED_EVALUATION_STEPS:
        group = tuple(record for record in prediction_records if record.step == step)
        metric = metric_by_step[step]
        if len(group) != 512:
            raise ContractValidationError("prediction checkpoint must contain 512 rows")
        first = group[0]
        if (
            first.run_id != metric.run_id
            or first.result_id != metric.result_id
            or first.split != metric.domain
            or first.encoder_version != metric.encoder_version
        ):
            raise ContractValidationError(
                "prediction checkpoint identity/version does not match metric"
            )
        reconstructed = reconstruct_evaluation(group)
        if (
            reconstructed.episode_count != metric.episode_count
            or reconstructed.correct_count != metric.correct_count
            or reconstructed.answer_loss_hex != metric.answer_loss_hex
            or reconstructed.full_loss_hex != metric.full_loss_hex
        ):
            raise ContractValidationError(
                "prediction checkpoint does not reconstruct its evaluation metric"
            )


class FailureKind(str, Enum):
    CORRECTNESS = "failed_correctness"
    INFRASTRUCTURE = "interrupted_infrastructure"


@dataclass(frozen=True)
class FailureRecord:
    study_id: str
    run_id: str | None
    result_id: str | None
    failure_kind: FailureKind
    stage: str
    paired_run_seed: int | None
    arm: str | None
    last_completed_step: int
    exception_type: str
    exception_message: str
    last_valid_digests: dict[str, str | None]
    quarantine_inventory_sha256: str
    terminal: bool = True
    schema: str = FAILURE_SCHEMA

    def __post_init__(self) -> None:
        if not self.study_id.startswith("g0-mreh-iso/study-v1/"):
            raise ContractValidationError("failure study_id is invalid")
        if not isinstance(self.failure_kind, FailureKind):
            raise ContractValidationError("failure_kind is invalid")
        _require_nonempty("stage", self.stage)
        _require_int(
            "last_completed_step", self.last_completed_step, minimum=0, maximum=600
        )
        _require_nonempty("exception_type", self.exception_type)
        if not isinstance(self.exception_message, str):
            raise ContractValidationError("exception_message must be a string")
        if len(self.exception_type) > 4096 or len(self.exception_message) > 4096:
            raise ContractValidationError("exception fields exceed 4096 characters")
        if "Traceback" in self.exception_message:
            raise ContractValidationError("traceback source text is prohibited")
        expected_digests = {
            "metrics_prefix_sha256",
            "model_state_sha256",
            "run_manifest_sha256",
        }
        if set(self.last_valid_digests) != expected_digests:
            raise ContractValidationError("last_valid_digests keys mismatch")
        for name, value in self.last_valid_digests.items():
            if value is not None:
                require_sha256(name, value)
        require_sha256("quarantine_inventory_sha256", self.quarantine_inventory_sha256)
        if self.terminal is not True or self.schema != FAILURE_SCHEMA:
            raise ContractValidationError("failure terminal/schema fields are invalid")
        pre_arm = self.arm is None
        fields = (self.run_id, self.result_id, self.paired_run_seed, self.arm)
        if pre_arm and any(value is not None for value in fields):
            raise ContractValidationError("pre-arm identity fields must all be null")
        if not pre_arm:
            if any(value is None for value in fields):
                raise ContractValidationError("post-arm identity fields must all be non-null")
            if self.arm not in ("A", "B", "C"):
                raise ContractValidationError("failure arm must be A, B, or C")
            if self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
                raise ContractValidationError("failure seed is not preregistered")
            _require_nonempty("run_id", self.run_id)
            _require_nonempty("result_id", self.result_id)

    def primitive(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "exception_message": self.exception_message,
            "exception_type": self.exception_type,
            "failure_kind": self.failure_kind.value,
            "last_completed_step": self.last_completed_step,
            "last_valid_digests": self.last_valid_digests,
            "paired_run_seed": self.paired_run_seed,
            "quarantine_inventory_sha256": self.quarantine_inventory_sha256,
            "result_id": self.result_id,
            "run_id": self.run_id,
            "schema": self.schema,
            "stage": self.stage,
            "study_id": self.study_id,
            "terminal": self.terminal,
        }


def serialize_failure_record(record: FailureRecord) -> bytes:
    return canonical_json_line(record.primitive())


def deserialize_failure_record(data: bytes) -> FailureRecord:
    item = require_exact_keys(
        "failure record",
        decode_canonical_json_line(data, name="failure record"),
        _FAILURE_KEYS,
    )
    try:
        failure_kind = FailureKind(item["failure_kind"])
    except ValueError as error:
        raise ContractValidationError("failure_kind is invalid") from error
    record = FailureRecord(
        study_id=item["study_id"],
        run_id=item["run_id"],
        result_id=item["result_id"],
        failure_kind=failure_kind,
        stage=item["stage"],
        paired_run_seed=item["paired_run_seed"],
        arm=item["arm"],
        last_completed_step=item["last_completed_step"],
        exception_type=item["exception_type"],
        exception_message=item["exception_message"],
        last_valid_digests=item["last_valid_digests"],
        quarantine_inventory_sha256=item["quarantine_inventory_sha256"],
        terminal=item["terminal"],
        schema=item["schema"],
    )
    if serialize_failure_record(record) != data:
        raise ContractValidationError("failure record bytes are not canonical")
    return record


__all__ = [
    "EvaluationMetricRecord",
    "FAILURE_SCHEMA",
    "FailureKind",
    "FailureRecord",
    "METRICS_SCHEMA",
    "MetricRecord",
    "PREDICTION_SCHEMA",
    "PredictionRecord",
    "ReconstructedEvaluation",
    "TerminalMetricRecord",
    "TrainStepMetricRecord",
    "deserialize_failure_record",
    "deserialize_metric_records",
    "deserialize_prediction_records",
    "reconstruct_evaluation",
    "serialize_failure_record",
    "serialize_metric_records",
    "serialize_prediction_records",
    "validate_predictions_against_metrics",
]
