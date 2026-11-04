from __future__ import annotations

import json

import pytest

from npsa.experiments.mreh_isolation.batch_stream import build_batch_schedule
from npsa.experiments.mreh_isolation.result_manifest import (
    MissingRunDescriptor,
    RunDescriptor,
    ScheduleDescriptor,
    StudyStatus,
    build_result_manifest,
    deserialize_result_manifest,
    serialize_result_manifest,
)
from npsa.experiments.mreh_isolation.run_provenance import (
    deserialize_run_manifest,
    serialize_run_manifest,
)
from npsa.experiments.mreh_isolation.runner_config import (
    ExecutionAuthorization,
    build_study_id,
    build_wp4_run_manifest,
    deserialize_wp4_run_manifest,
)
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    REGISTERED_PAIRED_RUN_SEEDS,
)
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    canonical_json_line,
    sha256_hex,
)


H64 = "a" * 64
COMMIT = "b" * 40
ARMS = ("A", "B", "C")
EMPTY_FAILURE_HASH = sha256_hex(b"")
NONEMPTY_FAILURE_HASH = sha256_hex(b'{"failure":true}\n')


def _study() -> tuple[str, ExecutionAuthorization]:
    authorization = ExecutionAuthorization.synthetic_fixture()
    return (
        build_study_id(
            dataset_manifest_sha256=H64,
            execution_authorization_sha256=authorization.authorization_sha256,
            experiment_commit=COMMIT,
        ),
        authorization,
    )


def test_wp4_run_manifest_uses_exact_nested_contract_fields() -> None:
    study, authorization = _study()
    manifest = build_wp4_run_manifest(
        study_id=study,
        dataset_manifest_sha256=H64,
        environment_sha256=H64,
        arm_manifest_sha256=H64,
        batch_schedule_sha256=H64,
        execution_authorization_sha256=authorization.authorization_sha256,
        experiment_commit=COMMIT,
        paired_run_seed=101,
        arm="A",
    )
    assert set(manifest.execution_environment) == {
        "environment_sha256",
        "execution_authorization_sha256",
        "experiment_commit",
        "study_id",
    }
    assert set(manifest.training_configuration) == {
        "arm_manifest_sha256",
        "batch_schedule_sha256",
        "batch_size",
        "contract_version",
        "device",
        "dtype",
        "evaluation_domains",
        "evaluation_steps",
        "loss",
        "optimizer",
        "update_steps",
    }
    encoded = serialize_run_manifest(manifest)
    assert deserialize_run_manifest(encoded) == manifest
    assert deserialize_wp4_run_manifest(encoded) == manifest

    value = json.loads(encoded)
    value["training_configuration"]["unexpected"] = True
    payload = {key: item for key, item in value.items() if key != "run_manifest_sha256"}
    value["run_manifest_sha256"] = sha256_hex(canonical_json_bytes(payload))
    with pytest.raises(ContractValidationError, match="training_configuration keys"):
        deserialize_wp4_run_manifest(canonical_json_line(value))


def test_prearm_terminal_result_accounts_for_all_30_missing_runs() -> None:
    study, _ = _study()
    missing = tuple(
        MissingRunDescriptor(seed, arm)
        for seed in REGISTERED_PAIRED_RUN_SEEDS
        for arm in ARMS
    )
    manifest = build_result_manifest(
        study_id=study,
        dataset_manifest_sha256=H64,
        environment_sha256=None,
        arm_manifest_sha256=None,
        schedules=(),
        study_status=StudyStatus.FAILED_CORRECTNESS,
        runs=(),
        missing_planned_runs=missing,
        failures_sha256=NONEMPTY_FAILURE_HASH,
    )
    encoded = serialize_result_manifest(manifest)
    assert deserialize_result_manifest(encoded) == manifest
    assert manifest.payload()["environment_sha256"] is None


def test_completed_result_requires_ten_schedules_and_exactly_30_runs() -> None:
    study, _ = _study()
    schedules = tuple(
        ScheduleDescriptor(seed, build_batch_schedule(seed).batch_schedule_sha256)
        for seed in REGISTERED_PAIRED_RUN_SEEDS
    )
    runs = tuple(
        RunDescriptor(
            seed,
            arm,
            f"run-{seed}-{arm}",
            f"result-{seed}-{arm}",
            "completed",
            H64,
        )
        for seed in REGISTERED_PAIRED_RUN_SEEDS
        for arm in ARMS
    )
    manifest = build_result_manifest(
        study_id=study,
        dataset_manifest_sha256=H64,
        environment_sha256=H64,
        arm_manifest_sha256=H64,
        schedules=schedules,
        study_status=StudyStatus.COMPLETED,
        runs=runs,
        missing_planned_runs=(),
        failures_sha256=EMPTY_FAILURE_HASH,
    )
    assert deserialize_result_manifest(serialize_result_manifest(manifest)) == manifest
    with pytest.raises(ContractValidationError, match="seed-derived normative"):
        ScheduleDescriptor(101, H64)
    with pytest.raises(ContractValidationError, match="all ten schedules"):
        build_result_manifest(
            study_id=study,
            dataset_manifest_sha256=H64,
            environment_sha256=H64,
            arm_manifest_sha256=H64,
            schedules=schedules[:-1],
            study_status=StudyStatus.COMPLETED,
            runs=runs,
            missing_planned_runs=(),
            failures_sha256=EMPTY_FAILURE_HASH,
        )


@pytest.mark.parametrize("identity_field", ["run_id", "result_id"])
def test_result_manifest_rejects_reused_run_or_result_identity(
    identity_field: str,
) -> None:
    study, _ = _study()
    schedules = tuple(
        ScheduleDescriptor(seed, build_batch_schedule(seed).batch_schedule_sha256)
        for seed in REGISTERED_PAIRED_RUN_SEEDS
    )
    runs = [
        RunDescriptor(
            seed,
            arm,
            f"run-{seed}-{arm}",
            f"result-{seed}-{arm}",
            "completed",
            H64,
        )
        for seed in REGISTERED_PAIRED_RUN_SEEDS
        for arm in ARMS
    ]
    replacement = runs[1]
    first = runs[0]
    runs[1] = RunDescriptor(
        replacement.paired_run_seed,
        replacement.arm,
        first.run_id if identity_field == "run_id" else replacement.run_id,
        first.result_id if identity_field == "result_id" else replacement.result_id,
        replacement.status,
        replacement.checksum_manifest_sha256,
    )
    with pytest.raises(ContractValidationError, match="IDs must be unique"):
        build_result_manifest(
            study_id=study,
            dataset_manifest_sha256=H64,
            environment_sha256=H64,
            arm_manifest_sha256=H64,
            schedules=schedules,
            study_status=StudyStatus.COMPLETED,
            runs=runs,
            missing_planned_runs=(),
            failures_sha256=EMPTY_FAILURE_HASH,
        )


def test_result_manifest_rejects_self_hash_corruption_and_missing_accounting() -> None:
    study, _ = _study()
    missing = tuple(
        MissingRunDescriptor(seed, arm)
        for seed in REGISTERED_PAIRED_RUN_SEEDS
        for arm in ARMS
    )
    manifest = build_result_manifest(
        study_id=study,
        dataset_manifest_sha256=H64,
        environment_sha256=None,
        arm_manifest_sha256=None,
        schedules=(),
        study_status=StudyStatus.INTERRUPTED_INFRASTRUCTURE,
        runs=(),
        missing_planned_runs=missing,
        failures_sha256=H64,
    )
    value = json.loads(serialize_result_manifest(manifest))
    value["result_manifest_sha256"] = "0" * 64
    with pytest.raises(ContractValidationError, match="SHA-256 mismatch"):
        deserialize_result_manifest(canonical_json_line(value))
    with pytest.raises(ContractValidationError, match="account for all 30"):
        build_result_manifest(
            study_id=study,
            dataset_manifest_sha256=H64,
            environment_sha256=None,
            arm_manifest_sha256=None,
            schedules=(),
            study_status=StudyStatus.INTERRUPTED_INFRASTRUCTURE,
            runs=(),
            missing_planned_runs=missing[:-1],
            failures_sha256=H64,
        )


@pytest.mark.parametrize("missing_dependency", ["environment", "arm", "schedule"])
def test_terminal_result_preserves_completed_run_dependencies(
    missing_dependency: str,
) -> None:
    study, _ = _study()
    completed = RunDescriptor(101, "A", "run-101-A", "result-101-A", "completed", H64)
    missing = tuple(
        MissingRunDescriptor(seed, arm)
        for seed in REGISTERED_PAIRED_RUN_SEEDS
        for arm in ARMS
        if (seed, arm) != (101, "A")
    )
    environment_sha256 = None if missing_dependency == "environment" else H64
    arm_manifest_sha256 = None if missing_dependency == "arm" else H64
    schedules = ()
    if missing_dependency != "schedule":
        schedules = (
            ScheduleDescriptor(101, build_batch_schedule(101).batch_schedule_sha256),
        )
    with pytest.raises(ContractValidationError, match="completed runs require"):
        build_result_manifest(
            study_id=study,
            dataset_manifest_sha256=H64,
            environment_sha256=environment_sha256,
            arm_manifest_sha256=arm_manifest_sha256,
            schedules=schedules,
            study_status=StudyStatus.INTERRUPTED_INFRASTRUCTURE,
            runs=(completed,),
            missing_planned_runs=missing,
            failures_sha256=NONEMPTY_FAILURE_HASH,
        )
