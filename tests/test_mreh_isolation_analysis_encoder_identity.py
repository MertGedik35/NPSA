"""Semantic encoder/commit identity regressions for WP5 completed-study loading.

These fixtures are otherwise-valid synthetic study bytes. Digests are recomputed
so failures exercise the targeted semantic checks rather than earlier malformed
artifact parsing.
"""

from __future__ import annotations

from types import SimpleNamespace
import hashlib

import pytest
import torch

from npsa.experiments.mreh_isolation.analysis_schema import CorrectnessEvidence
from npsa.experiments.mreh_isolation.analysis_validation import (
    CompletedStudyArtifactBundle,
    DatasetEpisodeBinding,
    DomainEpisodeBinding,
    EpisodeBinding,
    RunArtifactBundle,
    _validate_run_bundle,
    validate_completed_study_artifacts,
)
from npsa.experiments.mreh_isolation.batch_stream import (
    build_batch_schedule,
    serialize_batch_schedule,
)
from npsa.experiments.mreh_isolation.checkpoint import (
    CheckpointMetadata,
    EncodedCheckpoint,
    TensorDescriptor,
)
from npsa.experiments.mreh_isolation.result_manifest import (
    RunDescriptor,
    ScheduleDescriptor,
    StudyStatus,
    build_result_manifest,
    serialize_result_manifest,
)
from npsa.experiments.mreh_isolation.run_provenance import (
    build_result_checksum_manifest,
    build_run_manifest,
    serialize_result_checksum_manifest,
    serialize_run_manifest,
)
from npsa.experiments.mreh_isolation.runner_config import (
    ExecutionAuthorization,
    REGISTERED_EVALUATION_DOMAINS,
    REGISTERED_EVALUATION_STEPS,
    THREAD_ENVIRONMENT,
    build_run_and_result_ids,
    build_study_id,
    build_wp4_run_manifest,
    deserialize_wp4_run_manifest,
)
from npsa.experiments.mreh_isolation.runner_logging import (
    EvaluationMetricRecord,
    PredictionRecord,
    TerminalMetricRecord,
    TrainStepMetricRecord,
    serialize_metric_records,
    serialize_prediction_records,
)
from npsa.experiments.mreh_isolation.runner_manifests import (
    build_arm_manifest,
    build_environment_manifest,
    registered_arm_descriptors,
    registered_model_configuration,
    registered_optimizer_configuration,
    serialize_arm_manifest,
    serialize_environment_manifest,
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
COMMIT_A = "b" * 40
COMMIT_B = "c" * 40
INIT_STATE = hashlib.sha256(b"state-0").hexdigest()
FORGED_INIT_STATE = hashlib.sha256(b"forged-init").hexdigest()
FORGED_FINAL_STATE = hashlib.sha256(b"forged-final").hexdigest()
POST_CONFIGURATION_SHA256 = "d" * 64
OPTIMIZER_CONFIG_SHA256 = sha256_hex(
    canonical_json_bytes(registered_optimizer_configuration())
)
def _authorization_sha256() -> str:
    return ExecutionAuthorization.synthetic_fixture().authorization_sha256


def _encoder_version(seed: int, arm: str, step: int, state_sha256: str) -> str:
    return (
        f"g0-mreh-iso/encoder-v1/seed-{seed}/arm-{arm}"
        f"/step-{step:03d}/state-{state_sha256}"
    )


def _state_at_step(step: int) -> str:
    return hashlib.sha256(f"state-{step}".encode()).hexdigest()


def _dataset_binding(digest: str = H64) -> DatasetEpisodeBinding:
    domains = tuple(
        DomainEpisodeBinding(
            domain,
            tuple(
                EpisodeBinding(index, f"{index:064x}", 18) for index in range(512)
            ),
        )
        for domain in REGISTERED_EVALUATION_DOMAINS
    )
    return DatasetEpisodeBinding(
        dataset_manifest_sha256=digest,
        domains=domains,
        binding_artifact_sha256="b" * 64,
        synthetic_fixture=True,
    )


def _arm_payload(*, post_state_sha256: str) -> dict[str, object]:
    fingerprints = {
        arm: {
            "post_configuration_sha256": POST_CONFIGURATION_SHA256,
            "post_state_sha256": post_state_sha256,
            "pre_configuration_sha256": H64,
            "pre_state_sha256": H64,
        }
        for arm in ("A", "B", "C")
    }
    return {
        "arms": registered_arm_descriptors(),
        "paired_seeds": [
            {"fingerprints": fingerprints, "seed": seed}
            for seed in REGISTERED_PAIRED_RUN_SEEDS
        ],
        "registered_model_configuration": registered_model_configuration(),
        "registered_optimizer_configuration": registered_optimizer_configuration(),
        "schema": "npsa-g0-mreh-arm-manifest-v1",
        "wp3_commit": "e" * 40,
    }


def _environment_payload(*, experiment_commit: str) -> dict[str, object]:
    return {
        "backends": {"blas": "x", "mkl": "x", "onednn": "x", "openmp": "x"},
        "cpu": {
            "architecture": "x86_64",
            "features": ["x"],
            "model": "x",
            "vendor": "x",
        },
        "experiment_commit": experiment_commit,
        "git_dirty": False,
        "numpy": {"build": "x", "config_sha256": H64, "version": "x"},
        "os": {"machine": "x", "name": "x", "version": "x"},
        "python": {
            "executable_sha256": H64,
            "implementation": "CPython",
            "version": "x",
        },
        "runtime": {
            "deterministic_algorithms": True,
            "deterministic_debug_mode": "error",
            "device": "cpu",
            "dtype": "torch.float64",
            "environment": dict(THREAD_ENVIRONMENT),
            "interop_threads": 1,
            "intraop_threads": 1,
            "locale": "C",
            "timezone": "UTC",
        },
        "schema": "npsa-g0-mreh-environment-v1",
        "torch": {"build": "x", "config_sha256": H64, "version": "x"},
    }


def _model_state_from_tensor(tensor: torch.Tensor) -> tuple[str, bytes]:
    raw = tensor.detach().cpu().contiguous().numpy().astype("<f8").tobytes(order="C")
    digest = sha256_hex(
        canonical_json_bytes(
            [
                {
                    "dtype": "torch.float64",
                    "name": "model.weight",
                    "shape": list(tensor.shape),
                    "value_sha256": hashlib.sha256(raw).hexdigest(),
                }
            ]
        )
    )
    return digest, raw


def _encode_checkpoint(
    *,
    seed: int,
    arm: str,
    run_id: str,
    result_id: str,
    model_state_sha256: str,
    tensor: torch.Tensor,
) -> EncodedCheckpoint:
    raw = tensor.detach().cpu().contiguous().numpy().astype("<f8").tobytes(order="C")
    descriptor = TensorDescriptor(
        name="model.weight",
        role="model",
        dtype="float64",
        shape=tuple(tensor.shape),
        byte_count=len(raw),
        relative_path="tensors/model.weight.bin",
        sha256=sha256_hex(raw),
    )
    encoder_version = _encoder_version(seed, arm, 600, model_state_sha256)
    provisional_payload = {
        "arm": arm,
        "completed_step": 600,
        "encoder_version": encoder_version,
        "model_configuration_sha256": POST_CONFIGURATION_SHA256,
        "model_state_sha256": model_state_sha256,
        "optimizer_configuration_sha256": OPTIMIZER_CONFIG_SHA256,
        "paired_run_seed": seed,
        "result_id": result_id,
        "run_id": run_id,
        "schema": "npsa-g0-mreh-checkpoint-v1",
        "tensors": [descriptor.primitive()],
    }
    metadata = CheckpointMetadata(
        run_id=run_id,
        result_id=result_id,
        paired_run_seed=seed,
        arm=arm,
        encoder_version=encoder_version,
        model_state_sha256=model_state_sha256,
        model_configuration_sha256=POST_CONFIGURATION_SHA256,
        optimizer_configuration_sha256=OPTIMIZER_CONFIG_SHA256,
        tensors=(descriptor,),
        checkpoint_metadata_sha256=sha256_hex(
            canonical_json_bytes(provisional_payload)
        ),
    )
    return EncodedCheckpoint(
        metadata=metadata,
        metadata_bytes=canonical_json_line(metadata.envelope()),
        tensor_bytes={"tensors/model.weight.bin": raw},
    )


def _metrics_and_predictions(
    *,
    seed: int,
    arm: str,
    run_id: str,
    result_id: str,
    checkpoint_sha256: str,
    initial_state_sha256: str,
    final_state_sha256: str | None = None,
) -> tuple[bytes, dict[str, bytes]]:
    schedule = build_batch_schedule(seed)
    states = {0: initial_state_sha256}
    for step in range(1, 600):
        states[step] = _state_at_step(step)
    states[600] = (
        final_state_sha256 if final_state_sha256 is not None else _state_at_step(600)
    )
    records: list[object] = []
    ordinal = 0
    for domain in REGISTERED_EVALUATION_DOMAINS:
        records.append(
            EvaluationMetricRecord(
                run_id=run_id,
                result_id=result_id,
                paired_run_seed=seed,
                arm=arm,
                ordinal=ordinal,
                step=0,
                domain=domain,
                encoder_version=_encoder_version(seed, arm, 0, states[0]),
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
                run_id=run_id,
                result_id=result_id,
                paired_run_seed=seed,
                arm=arm,
                ordinal=ordinal,
                step=step,
                batch_row_sha256=sha256_hex(
                    canonical_json_bytes(list(schedule.batches[step - 1]))
                ),
                encoder_version_before=_encoder_version(
                    seed, arm, step - 1, states[step - 1]
                ),
                encoder_version_after=_encoder_version(seed, arm, step, states[step]),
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
                        run_id=run_id,
                        result_id=result_id,
                        paired_run_seed=seed,
                        arm=arm,
                        ordinal=ordinal,
                        step=step,
                        domain=domain,
                        encoder_version=_encoder_version(
                            seed, arm, step, states[step]
                        ),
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
            run_id=run_id,
            result_id=result_id,
            paired_run_seed=seed,
            arm=arm,
            ordinal=ordinal,
            checkpoint_sha256=checkpoint_sha256,
        )
    )
    prediction_files: dict[str, bytes] = {}
    for domain in REGISTERED_EVALUATION_DOMAINS:
        domain_predictions = []
        for step in REGISTERED_EVALUATION_STEPS:
            for episode_id in range(512):
                domain_predictions.append(
                    PredictionRecord(
                        run_id=run_id,
                        result_id=result_id,
                        step=step,
                        split=domain,
                        episode_id=episode_id,
                        episode_sha256=f"{episode_id:064x}",
                        encoder_version=_encoder_version(
                            seed, arm, step, states[step]
                        ),
                        target=18,
                        prediction=19,
                        correct=False,
                        answer_loss_hex=1.0.hex(),
                        full_transition_loss_total_hex=23.0.hex(),
                    )
                )
        prediction_files[f"predictions/{domain}.jsonl"] = serialize_prediction_records(
            domain_predictions
        )
    return serialize_metric_records(tuple(records)), prediction_files


def _build_run_bundle(
    *,
    seed: int,
    arm: str,
    study_id: str,
    dataset_manifest_sha256: str,
    environment_sha256: str,
    arm_manifest_sha256: str,
    schedule_sha256: str,
    authorization_sha256: str,
    experiment_commit: str,
    initial_state_sha256: str = INIT_STATE,
    final_metric_state_sha256: str | None = None,
) -> tuple[RunArtifactBundle, str]:
    # Run IDs are derived from environment_sha256 + experiment_commit together, so
    # a mismatched environment payload commit can still produce coherent run IDs.
    run_id, result_id = build_run_and_result_ids(
        study_id=study_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        environment_sha256=environment_sha256,
        arm_manifest_sha256=arm_manifest_sha256,
        batch_schedule_sha256=schedule_sha256,
        execution_authorization_sha256=authorization_sha256,
        experiment_commit=experiment_commit,
        paired_run_seed=seed,
        arm=arm,
    )
    template = build_wp4_run_manifest(
        study_id=study_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        environment_sha256=environment_sha256,
        arm_manifest_sha256=arm_manifest_sha256,
        batch_schedule_sha256=schedule_sha256,
        execution_authorization_sha256=authorization_sha256,
        experiment_commit=experiment_commit,
        paired_run_seed=seed,
        arm=arm,
    )
    run_manifest = build_run_manifest(
        dataset_manifest_sha256=dataset_manifest_sha256,
        paired_run_seed=seed,
        arm_id=arm,
        execution_environment={
            "environment_sha256": environment_sha256,
            "execution_authorization_sha256": authorization_sha256,
            "experiment_commit": experiment_commit,
            "study_id": study_id,
        },
        training_configuration=dict(template.training_configuration),
        run_id=run_id,
        result_id=result_id,
    )
    tensor = torch.tensor([[float(seed % 97), 2.0]], dtype=torch.float64)
    model_state_sha256, _ = _model_state_from_tensor(tensor)
    checkpoint = _encode_checkpoint(
        seed=seed,
        arm=arm,
        run_id=run_manifest.run_id,
        result_id=run_manifest.result_id,
        model_state_sha256=model_state_sha256,
        tensor=tensor,
    )
    aligned_final_state = (
        final_metric_state_sha256
        if final_metric_state_sha256 is not None
        else model_state_sha256
    )
    metrics_bytes, prediction_files = _metrics_and_predictions(
        seed=seed,
        arm=arm,
        run_id=run_manifest.run_id,
        result_id=run_manifest.result_id,
        checkpoint_sha256=checkpoint.metadata.checkpoint_metadata_sha256,
        initial_state_sha256=initial_state_sha256,
        final_state_sha256=aligned_final_state,
    )
    artifacts = {
        "metrics.jsonl": metrics_bytes,
        "checkpoint/metadata.json": checkpoint.metadata_bytes,
        **{
            f"checkpoint/{path}": value
            for path, value in checkpoint.tensor_bytes.items()
        },
        **prediction_files,
    }
    run_manifest_bytes = serialize_run_manifest(run_manifest)
    checksum = build_result_checksum_manifest(
        run_manifest_sha256=run_manifest.run_manifest_sha256,
        artifact_bytes=artifacts,
    )
    bundle = RunArtifactBundle(
        run_manifest_bytes=run_manifest_bytes,
        checksum_manifest_bytes=serialize_result_checksum_manifest(checksum),
        artifacts=artifacts,
    )
    return bundle, checksum.checksum_manifest_sha256


def _single_run_context(
    *,
    arm_post_state_sha256: str = INIT_STATE,
    final_metric_state_sha256: str | None = None,
):
    seed = REGISTERED_PAIRED_RUN_SEEDS[0]
    arm = "A"
    authorization_sha256 = _authorization_sha256()
    dataset_manifest_sha256 = H64
    study_id = build_study_id(
        dataset_manifest_sha256=dataset_manifest_sha256,
        execution_authorization_sha256=authorization_sha256,
        experiment_commit=COMMIT_A,
    )
    environment_manifest = build_environment_manifest(
        _environment_payload(experiment_commit=COMMIT_A)
    )
    arm_manifest = build_arm_manifest(
        _arm_payload(post_state_sha256=arm_post_state_sha256)
    )
    schedule = build_batch_schedule(seed)
    run_bundle, checksum_sha256 = _build_run_bundle(
        seed=seed,
        arm=arm,
        study_id=study_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        environment_sha256=environment_manifest.environment_sha256,
        arm_manifest_sha256=arm_manifest.arm_manifest_sha256,
        schedule_sha256=schedule.batch_schedule_sha256,
        authorization_sha256=authorization_sha256,
        experiment_commit=COMMIT_A,
        initial_state_sha256=INIT_STATE,
        final_metric_state_sha256=final_metric_state_sha256,
    )
    run_manifest = build_wp4_run_manifest(
        study_id=study_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        environment_sha256=environment_manifest.environment_sha256,
        arm_manifest_sha256=arm_manifest.arm_manifest_sha256,
        batch_schedule_sha256=schedule.batch_schedule_sha256,
        execution_authorization_sha256=authorization_sha256,
        experiment_commit=COMMIT_A,
        paired_run_seed=seed,
        arm=arm,
    )
    descriptor = RunDescriptor(
        seed,
        arm,
        run_manifest.run_id,
        run_manifest.result_id,
        "completed",
        checksum_sha256,
    )
    # `_validate_run_bundle` only needs study/dataset/arm identity fields from the
    # top-level result manifest; avoid constructing a full 30-run COMPLETED envelope.
    result_manifest = SimpleNamespace(
        study_id=study_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        arm_manifest_sha256=arm_manifest.arm_manifest_sha256,
    )
    return {
        "seed": seed,
        "arm": arm,
        "descriptor": descriptor,
        "run_bundle": run_bundle,
        "result_manifest": result_manifest,
        "environment_manifest": environment_manifest,
        "arm_manifest": arm_manifest,
        "schedule_sha256": schedule.batch_schedule_sha256,
        "dataset_binding": _dataset_binding(dataset_manifest_sha256),
    }


def _full_study_bundle(
    *,
    experiment_commit: str,
    environment_commit: str,
):
    authorization_sha256 = _authorization_sha256()
    dataset_manifest_sha256 = H64
    study_id = build_study_id(
        dataset_manifest_sha256=dataset_manifest_sha256,
        execution_authorization_sha256=authorization_sha256,
        experiment_commit=experiment_commit,
    )
    environment_manifest = build_environment_manifest(
        _environment_payload(experiment_commit=environment_commit)
    )
    arm_manifest = build_arm_manifest(_arm_payload(post_state_sha256=INIT_STATE))
    schedules = {
        seed: serialize_batch_schedule(build_batch_schedule(seed))
        for seed in REGISTERED_PAIRED_RUN_SEEDS
    }
    schedule_digests = {
        seed: build_batch_schedule(seed).batch_schedule_sha256
        for seed in REGISTERED_PAIRED_RUN_SEEDS
    }
    runs = {}
    descriptors = []
    for seed in REGISTERED_PAIRED_RUN_SEEDS:
        for arm in ("A", "B", "C"):
            bundle, checksum_sha256 = _build_run_bundle(
                seed=seed,
                arm=arm,
                study_id=study_id,
                dataset_manifest_sha256=dataset_manifest_sha256,
                environment_sha256=environment_manifest.environment_sha256,
                arm_manifest_sha256=arm_manifest.arm_manifest_sha256,
                schedule_sha256=schedule_digests[seed],
                authorization_sha256=authorization_sha256,
                experiment_commit=experiment_commit,
            )
            runs[(seed, arm)] = bundle
            run_manifest = deserialize_wp4_run_manifest(bundle.run_manifest_bytes)
            descriptors.append(
                RunDescriptor(
                    seed,
                    arm,
                    run_manifest.run_id,
                    run_manifest.result_id,
                    "completed",
                    checksum_sha256,
                )
            )
    result_manifest = build_result_manifest(
        study_id=study_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        environment_sha256=environment_manifest.environment_sha256,
        arm_manifest_sha256=arm_manifest.arm_manifest_sha256,
        schedules=tuple(
            ScheduleDescriptor(seed, schedule_digests[seed])
            for seed in REGISTERED_PAIRED_RUN_SEEDS
        ),
        study_status=StudyStatus.COMPLETED,
        runs=tuple(descriptors),
        missing_planned_runs=(),
        failures_sha256=sha256_hex(b""),
    )
    return CompletedStudyArtifactBundle(
        result_manifest_bytes=serialize_result_manifest(result_manifest),
        environment_manifest_bytes=serialize_environment_manifest(
            environment_manifest
        ),
        arm_manifest_bytes=serialize_arm_manifest(arm_manifest),
        failures_bytes=b"",
        schedules=schedules,
        runs=runs,
        dataset_binding=_dataset_binding(dataset_manifest_sha256),
        correctness_evidence=CorrectnessEvidence.missing(synthetic_fixture=True),
    )


def test_step_zero_encoder_must_match_registered_arm_initialization() -> None:
    matched = _single_run_context(arm_post_state_sha256=INIT_STATE)
    _validate_run_bundle(
        descriptor=matched["descriptor"],
        bundle=matched["run_bundle"],
        result_manifest=matched["result_manifest"],
        environment_sha256=matched["environment_manifest"].environment_sha256,
        arm_manifest=matched["arm_manifest"],
        schedule_sha256=matched["schedule_sha256"],
        dataset_binding=matched["dataset_binding"],
    )

    forged = _single_run_context(arm_post_state_sha256=FORGED_INIT_STATE)
    with pytest.raises(
        ContractValidationError,
        match="step-zero encoder state differs from registered arm initialization",
    ):
        _validate_run_bundle(
            descriptor=forged["descriptor"],
            bundle=forged["run_bundle"],
            result_manifest=forged["result_manifest"],
            environment_sha256=forged["environment_manifest"].environment_sha256,
            arm_manifest=forged["arm_manifest"],
            schedule_sha256=forged["schedule_sha256"],
            dataset_binding=forged["dataset_binding"],
        )


def test_final_evaluation_encoder_must_match_checkpoint() -> None:
    matched = _single_run_context()
    _validate_run_bundle(
        descriptor=matched["descriptor"],
        bundle=matched["run_bundle"],
        result_manifest=matched["result_manifest"],
        environment_sha256=matched["environment_manifest"].environment_sha256,
        arm_manifest=matched["arm_manifest"],
        schedule_sha256=matched["schedule_sha256"],
        dataset_binding=matched["dataset_binding"],
    )

    mismatched = _single_run_context(
        final_metric_state_sha256=FORGED_FINAL_STATE
    )
    with pytest.raises(
        ContractValidationError,
        match="final evaluation encoder version differs from checkpoint",
    ):
        _validate_run_bundle(
            descriptor=mismatched["descriptor"],
            bundle=mismatched["run_bundle"],
            result_manifest=mismatched["result_manifest"],
            environment_sha256=mismatched["environment_manifest"].environment_sha256,
            arm_manifest=mismatched["arm_manifest"],
            schedule_sha256=mismatched["schedule_sha256"],
            dataset_binding=mismatched["dataset_binding"],
        )


def test_environment_experiment_commit_must_match_run_commit() -> None:
    aligned = _full_study_bundle(
        experiment_commit=COMMIT_A, environment_commit=COMMIT_A
    )
    validated = validate_completed_study_artifacts(aligned)
    assert validated.experiment_commit == COMMIT_A

    # Environment payload records COMMIT_B while every run still carries COMMIT_A.
    # Environment/result digests remain coherent; only the commit fields diverge.
    mismatched = _full_study_bundle(
        experiment_commit=COMMIT_A, environment_commit=COMMIT_B
    )
    with pytest.raises(
        ContractValidationError,
        match="environment and run manifests use different experiment commits",
    ):
        validate_completed_study_artifacts(mismatched)
