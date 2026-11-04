from __future__ import annotations

from dataclasses import replace
import hashlib

import pytest
import torch

from npsa.experiments.mreh_isolation.analysis_schema import (
    CORRECTNESS_GATES,
    CorrectnessEvidence,
    EvidenceState,
    GateEvidence,
)
from npsa.experiments.mreh_isolation.analysis_validation import (
    CompletedStudyArtifactBundle,
    DatasetEpisodeBinding,
    DomainEpisodeBinding,
    EpisodeBinding,
    RunArtifactBundle,
    reconstruct_checkpoint_model_state_sha256,
    validate_completed_study_artifacts,
)
from npsa.experiments.mreh_isolation.batch_stream import build_batch_schedule
from npsa.experiments.mreh_isolation.checkpoint import encode_diagnostic_checkpoint
from npsa.experiments.mreh_isolation.result_manifest import (
    MissingRunDescriptor,
    RunDescriptor,
    ScheduleDescriptor,
    StudyStatus,
    build_result_manifest,
    serialize_result_manifest,
)
from npsa.experiments.mreh_isolation.runner_config import (
    ExecutionAuthorization,
    REGISTERED_EVALUATION_DOMAINS,
)
from npsa.experiments.mreh_isolation.runner_logging import EvaluationMetricRecord
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    REGISTERED_PAIRED_RUN_SEEDS,
)
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    sha256_hex,
)


H64 = "a" * 64


def _dataset_binding(
    *, digest: str = H64, synthetic_fixture: bool = True
) -> DatasetEpisodeBinding:
    domains = tuple(
        DomainEpisodeBinding(
            domain,
            tuple(EpisodeBinding(index, f"{index:064x}", 18) for index in range(512)),
        )
        for domain in REGISTERED_EVALUATION_DOMAINS
    )
    return DatasetEpisodeBinding(
        dataset_manifest_sha256=digest,
        domains=domains,
        binding_artifact_sha256="b" * 64,
        synthetic_fixture=synthetic_fixture,
    )


def _failure_manifest_bytes() -> bytes:
    study_id = "g0-mreh-iso/study-v1/" + "c" * 64
    missing = tuple(
        MissingRunDescriptor(seed, arm)
        for seed in REGISTERED_PAIRED_RUN_SEEDS
        for arm in ("A", "B", "C")
    )
    manifest = build_result_manifest(
        study_id=study_id,
        dataset_manifest_sha256=H64,
        environment_sha256=None,
        arm_manifest_sha256=None,
        schedules=(),
        study_status=StudyStatus.FAILED_CORRECTNESS,
        runs=(),
        missing_planned_runs=missing,
        failures_sha256=sha256_hex(b"synthetic failure\n"),
    )
    return serialize_result_manifest(manifest)


def _completed_manifest_bytes(*, dataset_digest: str = H64) -> bytes:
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
        for arm in ("A", "B", "C")
    )
    manifest = build_result_manifest(
        study_id="g0-mreh-iso/study-v1/" + "c" * 64,
        dataset_manifest_sha256=dataset_digest,
        environment_sha256=H64,
        arm_manifest_sha256=H64,
        schedules=schedules,
        study_status=StudyStatus.COMPLETED,
        runs=runs,
        missing_planned_runs=(),
        failures_sha256=sha256_hex(b""),
    )
    return serialize_result_manifest(manifest)


def test_dataset_binding_requires_512_ordered_exact_identities_per_domain() -> None:
    binding = _dataset_binding()
    assert tuple(item.domain for item in binding.domains) == (
        "memorization",
        "seen_composition",
        "unseen_binding",
        "heldout_composition",
    )
    first = binding.domains[0]
    with pytest.raises(ContractValidationError, match="512 episodes"):
        replace(first, episodes=first.episodes[:-1])
    reordered = list(binding.domains)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    with pytest.raises(ContractValidationError, match="domain order"):
        replace(binding, domains=tuple(reordered))
    with pytest.raises(ContractValidationError, match="target"):
        replace(first.episodes[0], target=66)


def test_correctness_evidence_is_complete_ordered_and_missing_is_not_pass() -> None:
    missing = CorrectnessEvidence.missing()
    assert missing.any_missing and not missing.all_pass and not missing.synthetic_fixture
    gates = list(missing.gates)
    gates[0], gates[1] = gates[1], gates[0]
    with pytest.raises(ContractValidationError, match="every Section 9 gate"):
        CorrectnessEvidence(tuple(gates))
    with pytest.raises(ContractValidationError, match="requires an artifact"):
        GateEvidence(CORRECTNESS_GATES[0], EvidenceState.PASS, None)


def test_loader_rejects_failed_study_instead_of_returning_inconclusive() -> None:
    bundle = CompletedStudyArtifactBundle(
        result_manifest_bytes=_failure_manifest_bytes(),
        environment_manifest_bytes=b"",
        arm_manifest_bytes=b"",
        failures_bytes=b"synthetic failure\n",
        schedules={},
        runs={},
        dataset_binding=_dataset_binding(),
        correctness_evidence=CorrectnessEvidence.missing(synthetic_fixture=True),
    )
    with pytest.raises(ContractValidationError, match="completed top-level"):
        validate_completed_study_artifacts(bundle)


def test_loader_rejects_wrong_dataset_binding_before_trusting_run_summaries() -> None:
    bundle = CompletedStudyArtifactBundle(
        result_manifest_bytes=_completed_manifest_bytes(),
        environment_manifest_bytes=b"not trusted",
        arm_manifest_bytes=b"not trusted",
        failures_bytes=b"",
        schedules={},
        runs={},
        dataset_binding=_dataset_binding(digest="d" * 64),
        correctness_evidence=CorrectnessEvidence.missing(synthetic_fixture=True),
    )
    with pytest.raises(ContractValidationError, match="wrong manifest"):
        validate_completed_study_artifacts(bundle)


def test_synthetic_evidence_cannot_be_mixed_with_production_binding() -> None:
    with pytest.raises(
        ContractValidationError, match="production episode bindings are blocked"
    ):
        _dataset_binding(synthetic_fixture=False)

    with pytest.raises(ContractValidationError, match="synthetic provenance"):
        CompletedStudyArtifactBundle(
            result_manifest_bytes=_failure_manifest_bytes(),
            environment_manifest_bytes=b"",
            arm_manifest_bytes=b"",
            failures_bytes=b"synthetic failure\n",
            schedules={},
            runs={},
            dataset_binding=_dataset_binding(synthetic_fixture=True),
            correctness_evidence=CorrectnessEvidence.missing(synthetic_fixture=False),
        )


def test_production_pass_evidence_is_blocked_without_normative_schema() -> None:
    with pytest.raises(
        ContractValidationError, match="production PASS evidence is blocked"
    ):
        CorrectnessEvidence(
            tuple(
                GateEvidence(gate, EvidenceState.PASS, "a" * 64)
                for gate in CORRECTNESS_GATES
            ),
            synthetic_fixture=False,
        )


def test_run_artifact_paths_are_safe_and_exact_bytes_only() -> None:
    with pytest.raises(ContractValidationError, match="unsafe"):
        RunArtifactBundle(b"run", b"checksum", {"../metrics.jsonl": b"x"})
    with pytest.raises(ContractValidationError, match="exact bytes"):
        RunArtifactBundle(b"run", b"checksum", {"metrics.jsonl": "text"})  # type: ignore[dict-item]
    with pytest.raises(ContractValidationError, match="unsafe"):
        RunArtifactBundle(b"run", b"checksum", {"predictions\\x.jsonl": b"x"})


def test_pass_evidence_must_bind_dataset_and_result_manifest_digests() -> None:
    result_bytes = _completed_manifest_bytes()
    binding = _dataset_binding(synthetic_fixture=True)
    evidence = CorrectnessEvidence.synthetic_all_pass()
    bundle = CompletedStudyArtifactBundle(
        result_manifest_bytes=result_bytes,
        environment_manifest_bytes=b"not reached",
        arm_manifest_bytes=b"not reached",
        failures_bytes=b"",
        schedules={},
        runs={},
        dataset_binding=binding,
        correctness_evidence=evidence,
    )
    with pytest.raises(ContractValidationError, match="episode binding"):
        validate_completed_study_artifacts(bundle)

    gates = []
    for item in evidence.gates:
        digest = item.artifact_sha256
        if item.gate == "dataset_determinism_balance_disjointness":
            digest = binding.binding_artifact_sha256
        if item.gate == "artifact_and_provenance_integrity":
            digest = "e" * 64
        gates.append(GateEvidence(item.gate, item.state, digest))
    mismatched = replace(evidence, gates=tuple(gates))
    bundle = replace(bundle, correctness_evidence=mismatched)
    with pytest.raises(ContractValidationError, match="result manifest"):
        validate_completed_study_artifacts(bundle)


def test_wp4_metric_denominator_remains_exactly_512() -> None:
    with pytest.raises(ContractValidationError, match="must equal 512"):
        EvaluationMetricRecord(
            run_id="synthetic/run",
            result_id="synthetic/result",
            paired_run_seed=101,
            arm="A",
            ordinal=0,
            step=0,
            domain="unseen_binding",
            encoder_version=(
                "g0-mreh-iso/encoder-v1/seed-101/arm-A/step-000/state-"
                + H64
            ),
            episode_count=511,
            correct_count=1,
            full_loss_hex=1.0.hex(),
            answer_loss_hex=1.0.hex(),
            logical_kia_access_bytes=0,
        )


def test_checkpoint_model_state_is_reconstructed_from_exact_tensor_children() -> None:
    tensor = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    raw = tensor.detach().cpu().contiguous().numpy().astype("<f8").tobytes(order="C")
    state_sha256 = sha256_hex(
        canonical_json_bytes(
            [
                {
                    "dtype": "torch.float64",
                    "name": "model.weight",
                    "shape": [1, 2],
                    "value_sha256": hashlib.sha256(raw).hexdigest(),
                }
            ]
        )
    )
    checkpoint = encode_diagnostic_checkpoint(
        authorization=ExecutionAuthorization.synthetic_fixture(),
        run_id="synthetic/run",
        result_id="synthetic/result",
        paired_run_seed=101,
        arm="A",
        encoder_version=(
            "g0-mreh-iso/encoder-v1/seed-101/arm-A/step-600/state-"
            + state_sha256
        ),
        model_state_sha256=state_sha256,
        model_configuration_sha256=H64,
        optimizer_configuration_sha256=H64,
        tensors={"model.weight": ("model", tensor)},
    )
    assert reconstruct_checkpoint_model_state_sha256(checkpoint.metadata) == state_sha256
