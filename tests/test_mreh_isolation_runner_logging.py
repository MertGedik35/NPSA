from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math

import pytest

from npsa.experiments.mreh_isolation.runner_logging import (
    EvaluationMetricRecord,
    FailureKind,
    FailureRecord,
    PredictionRecord,
    TerminalMetricRecord,
    TrainStepMetricRecord,
    deserialize_failure_record,
    deserialize_metric_records,
    deserialize_prediction_records,
    reconstruct_evaluation,
    serialize_failure_record,
    serialize_metric_records,
    serialize_prediction_records,
)
from npsa.experiments.mreh_isolation.runner_config import (
    REGISTERED_EVALUATION_DOMAINS,
    REGISTERED_EVALUATION_STEPS,
)
from npsa.experiments.mreh_isolation.schema import ContractValidationError
from npsa.experiments.mreh_isolation.serialization import canonical_json_line


H64 = "a" * 64


def _version(
    step: int, *, seed: int = 101, arm: str = "A", state_sha256: str | None = None
) -> str:
    state = state_sha256 or hashlib.sha256(f"state-{step}".encode()).hexdigest()
    return (
        f"g0-mreh-iso/encoder-v1/seed-{seed}/arm-{arm}"
        f"/step-{step:03d}/state-{state}"
    )


def _prediction(episode_id: int, *, correct: bool) -> PredictionRecord:
    target = 18 + episode_id
    prediction = target if correct else target + 1
    return PredictionRecord(
        run_id="synthetic/run",
        result_id="synthetic/result",
        step=0,
        split="unseen_binding",
        episode_id=episode_id,
        episode_sha256=H64,
        encoder_version="synthetic/encoder/step-000",
        target=target,
        prediction=prediction,
        correct=correct,
        answer_loss_hex=float(episode_id + 1).hex(),
        full_transition_loss_total_hex=float((episode_id + 1) * 23).hex(),
    )


def test_prediction_round_trip_and_independent_aggregate_reconstruction() -> None:
    records = (_prediction(0, correct=True), _prediction(1, correct=False))
    encoded = serialize_prediction_records(records)
    decoded = deserialize_prediction_records(encoded, expected_count=2)
    assert decoded == records
    aggregate = reconstruct_evaluation(decoded, expected_count=2)
    assert aggregate.correct_count == 1
    assert float.fromhex(aggregate.answer_loss_hex) == 1.5
    assert float.fromhex(aggregate.full_loss_hex) == 1.5


def test_prediction_parser_rejects_duplicate_order_unknown_and_noncanonical_float() -> None:
    first = _prediction(0, correct=True)
    with pytest.raises(ContractValidationError, match="duplicate or out of order"):
        serialize_prediction_records((first, first))
    with pytest.raises(ContractValidationError, match="duplicate or out of order"):
        serialize_prediction_records((_prediction(1, correct=True), first))

    value = first.primitive()
    value["unknown"] = 1
    with pytest.raises(ContractValidationError, match="keys mismatch"):
        deserialize_prediction_records(canonical_json_line(value), expected_count=1)

    value = first.primitive()
    value["answer_loss_hex"] = "0x1.0p+00"
    with pytest.raises(ContractValidationError, match="canonical"):
        deserialize_prediction_records(canonical_json_line(value), expected_count=1)


def test_metric_records_have_contiguous_ordinals_and_strict_types() -> None:
    evaluation = EvaluationMetricRecord(
        run_id="synthetic/run",
        result_id="synthetic/result",
        paired_run_seed=101,
        arm="A",
        ordinal=0,
        step=0,
        domain="unseen_binding",
        encoder_version=_version(0),
        episode_count=512,
        correct_count=1,
        full_loss_hex=1.5.hex(),
        answer_loss_hex=1.5.hex(),
        logical_kia_access_bytes=12,
    )
    training = TrainStepMetricRecord(
        run_id="synthetic/run",
        result_id="synthetic/result",
        paired_run_seed=101,
        arm="A",
        ordinal=1,
        step=1,
        batch_row_sha256=H64,
        encoder_version_before=_version(0),
        encoder_version_after=_version(1),
        full_loss_hex=2.0.hex(),
        states_finite=True,
        loss_finite=True,
        gradients_finite=True,
        parameters_finite=True,
        logical_kia_access_bytes=24,
    )
    encoded = serialize_metric_records((evaluation, training))
    assert deserialize_metric_records(encoded, require_complete=False) == (
        evaluation,
        training,
    )
    with pytest.raises(ContractValidationError, match="629"):
        deserialize_metric_records(encoded, require_complete=True)
    with pytest.raises(ContractValidationError, match="contiguous"):
        serialize_metric_records((replace(evaluation, ordinal=1),))


def test_pre_arm_failure_round_trip_and_partial_identity_rejection() -> None:
    record = FailureRecord(
        study_id="g0-mreh-iso/study-v1/" + H64,
        run_id=None,
        result_id=None,
        failure_kind=FailureKind.CORRECTNESS,
        stage="environment-validation",
        paired_run_seed=None,
        arm=None,
        last_completed_step=0,
        exception_type="ContractValidationError",
        exception_message="synthetic fixture failure",
        last_valid_digests={
            "metrics_prefix_sha256": None,
            "model_state_sha256": None,
            "run_manifest_sha256": None,
        },
        quarantine_inventory_sha256=H64,
    )
    assert deserialize_failure_record(serialize_failure_record(record)) == record
    with pytest.raises(ContractValidationError, match="all be null"):
        replace(record, run_id="invented")


def test_nonfinite_hex_is_always_rejected() -> None:
    with pytest.raises(ContractValidationError):
        replace(_prediction(0, correct=True), answer_loss_hex=math.inf.hex())


def _complete_metrics():
    records = []
    ordinal = 0
    for domain in REGISTERED_EVALUATION_DOMAINS:
        records.append(
            EvaluationMetricRecord(
                run_id="run/A/101",
                result_id="result/A/101",
                paired_run_seed=101,
                arm="A",
                ordinal=ordinal,
                step=0,
                domain=domain,
                encoder_version=_version(0),
                episode_count=512,
                correct_count=0,
                full_loss_hex=1.0.hex(),
                answer_loss_hex=1.0.hex(),
                logical_kia_access_bytes=0,
            )
        )
        ordinal += 1
    for step in range(1, 601):
        records.append(
            TrainStepMetricRecord(
                run_id="run/A/101",
                result_id="result/A/101",
                paired_run_seed=101,
                arm="A",
                ordinal=ordinal,
                step=step,
                batch_row_sha256=H64,
                encoder_version_before=_version(step - 1),
                encoder_version_after=_version(step),
                full_loss_hex=1.0.hex(),
                states_finite=True,
                loss_finite=True,
                gradients_finite=True,
                parameters_finite=True,
                logical_kia_access_bytes=0,
            )
        )
        ordinal += 1
        if step in REGISTERED_EVALUATION_STEPS:
            for domain in REGISTERED_EVALUATION_DOMAINS:
                records.append(
                    EvaluationMetricRecord(
                        run_id="run/A/101",
                        result_id="result/A/101",
                        paired_run_seed=101,
                        arm="A",
                        ordinal=ordinal,
                        step=step,
                        domain=domain,
                        encoder_version=_version(step),
                        episode_count=512,
                        correct_count=0,
                        full_loss_hex=1.0.hex(),
                        answer_loss_hex=1.0.hex(),
                        logical_kia_access_bytes=0,
                    )
                )
                ordinal += 1
    records.append(
        TerminalMetricRecord(
            run_id="run/A/101",
            result_id="result/A/101",
            paired_run_seed=101,
            arm="A",
            ordinal=ordinal,
            checkpoint_sha256=H64,
        )
    )
    return tuple(records)


def _raw_metric_bytes(records) -> bytes:
    return b"".join(canonical_json_line(record.primitive()) for record in records)


def test_complete_metrics_bind_identity_and_encoder_clock_continuity() -> None:
    records = _complete_metrics()
    encoded = serialize_metric_records(records)
    assert deserialize_metric_records(encoded) == records

    mixed = list(records)
    mixed[4] = replace(mixed[4], run_id="run/B/101", result_id="result/B/101")
    with pytest.raises(ContractValidationError, match="mixes run/result"):
        deserialize_metric_records(_raw_metric_bytes(mixed))

    stale_update = list(records)
    stale_update[5] = replace(
        stale_update[5],
        encoder_version_before=_version(1, state_sha256="b" * 64),
    )
    with pytest.raises(ContractValidationError, match="continuity"):
        deserialize_metric_records(_raw_metric_bytes(stale_update))

    evaluation_index = next(
        index
        for index, record in enumerate(records)
        if isinstance(record, EvaluationMetricRecord) and record.step == 100
    )
    stale_evaluation = list(records)
    stale_evaluation[evaluation_index] = replace(
        stale_evaluation[evaluation_index],
        encoder_version=_version(100, state_sha256="c" * 64),
    )
    with pytest.raises(ContractValidationError, match="completed state"):
        deserialize_metric_records(_raw_metric_bytes(stale_evaluation))


def test_metric_encoder_versions_are_structurally_bound_to_seed_arm_and_step() -> None:
    with pytest.raises(ContractValidationError, match="invalid structure"):
        replace(_complete_metrics()[4], encoder_version_before="v0")
    with pytest.raises(ContractValidationError, match="seed, arm"):
        replace(_complete_metrics()[4], encoder_version_before=_version(0, seed=102))
