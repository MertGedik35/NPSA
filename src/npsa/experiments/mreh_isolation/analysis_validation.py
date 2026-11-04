"""Read-only validation of future completed WP4 study artifacts for WP5.

The loader consumes exact bytes.  It never mutates source artifacts and never
accepts caller-supplied metric summaries in place of WP4 predictions/metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Mapping

from .analysis_schema import (
    CorrectnessEvidence,
    EvidenceState,
    FinalCountTable,
    FinalRunCounts,
    REGISTERED_ARMS,
    ValidatedStudyInput,
)
from .artifact_validation import require_sha256
from .batch_stream import deserialize_batch_schedule
from .checkpoint import deserialize_checkpoint_metadata
from .result_manifest import StudyStatus, deserialize_result_manifest
from .run_provenance import deserialize_result_checksum_manifest
from .runner_config import (
    CONTRACT_VERSION,
    REGISTERED_EVALUATION_DOMAINS,
    deserialize_wp4_run_manifest,
    parse_encoder_version_value,
)
from .runner_logging import (
    EvaluationMetricRecord,
    TerminalMetricRecord,
    deserialize_metric_records,
    deserialize_prediction_records,
    validate_predictions_against_metrics,
)
from .runner_manifests import (
    deserialize_arm_manifest,
    deserialize_environment_manifest,
    registered_optimizer_configuration,
)
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS, VOCAB_SIZE
from .serialization import canonical_json_bytes, sha256_hex


@dataclass(frozen=True, order=True)
class EpisodeBinding:
    episode_id: int
    episode_sha256: str
    target: int

    def __post_init__(self) -> None:
        if isinstance(self.episode_id, bool) or not isinstance(self.episode_id, int):
            raise ContractValidationError("episode binding ID must be an integer")
        if self.episode_id < 0:
            raise ContractValidationError("episode binding ID must be non-negative")
        require_sha256("episode binding digest", self.episode_sha256)
        if (
            isinstance(self.target, bool)
            or not isinstance(self.target, int)
            or not 0 <= self.target < VOCAB_SIZE
        ):
            raise ContractValidationError("episode binding target is out of range")


@dataclass(frozen=True)
class DomainEpisodeBinding:
    domain: str
    episodes: tuple[EpisodeBinding, ...]

    def __post_init__(self) -> None:
        if self.domain not in REGISTERED_EVALUATION_DOMAINS:
            raise ContractValidationError("dataset binding domain is not registered")
        if len(self.episodes) != 512:
            raise ContractValidationError("dataset binding domain must contain 512 episodes")
        ids = tuple(item.episode_id for item in self.episodes)
        if ids != tuple(sorted(ids)) or len(set(ids)) != 512:
            raise ContractValidationError(
                "dataset binding episode IDs must be unique and ascending"
            )


@dataclass(frozen=True)
class DatasetEpisodeBinding:
    dataset_manifest_sha256: str
    domains: tuple[DomainEpisodeBinding, ...]
    binding_artifact_sha256: str
    synthetic_fixture: bool = False

    def __post_init__(self) -> None:
        require_sha256("dataset manifest digest", self.dataset_manifest_sha256)
        require_sha256("dataset binding artifact digest", self.binding_artifact_sha256)
        if tuple(item.domain for item in self.domains) != REGISTERED_EVALUATION_DOMAINS:
            raise ContractValidationError(
                "dataset bindings must follow the registered evaluation-domain order"
            )
        if not isinstance(self.synthetic_fixture, bool):
            raise ContractValidationError("synthetic_fixture must be boolean")
        if not self.synthetic_fixture:
            raise ContractValidationError(
                "production episode bindings are blocked until their source-byte schema is normative"
            )

    def domain(self, name: str) -> DomainEpisodeBinding:
        for item in self.domains:
            if item.domain == name:
                return item
        raise ContractValidationError("dataset binding domain is absent")


@dataclass(frozen=True)
class RunArtifactBundle:
    run_manifest_bytes: bytes
    checksum_manifest_bytes: bytes
    artifacts: Mapping[str, bytes]

    def __post_init__(self) -> None:
        if not isinstance(self.run_manifest_bytes, bytes) or not isinstance(
            self.checksum_manifest_bytes, bytes
        ):
            raise ContractValidationError("run manifests must be exact bytes")
        for path, value in self.artifacts.items():
            if not isinstance(path, str) or not isinstance(value, bytes):
                raise ContractValidationError(
                    "run artifact mapping must contain string paths and exact bytes"
                )
            normalized = PurePosixPath(path)
            if (
                normalized.is_absolute()
                or ".." in normalized.parts
                or "\\" in path
                or str(normalized) != path
            ):
                raise ContractValidationError("run artifact path is unsafe")


@dataclass(frozen=True)
class CompletedStudyArtifactBundle:
    result_manifest_bytes: bytes
    environment_manifest_bytes: bytes
    arm_manifest_bytes: bytes
    failures_bytes: bytes
    schedules: Mapping[int, bytes]
    runs: Mapping[tuple[int, str], RunArtifactBundle]
    dataset_binding: DatasetEpisodeBinding
    correctness_evidence: CorrectnessEvidence

    def __post_init__(self) -> None:
        for value in (
            self.result_manifest_bytes,
            self.environment_manifest_bytes,
            self.arm_manifest_bytes,
            self.failures_bytes,
        ):
            if not isinstance(value, bytes):
                raise ContractValidationError("study artifacts must be exact bytes")
        if self.dataset_binding.synthetic_fixture != self.correctness_evidence.synthetic_fixture:
            raise ContractValidationError(
                "dataset and correctness evidence synthetic provenance disagree"
            )


def reconstruct_checkpoint_model_state_sha256(checkpoint) -> str:
    model_descriptors = tuple(
        item for item in checkpoint.tensors if item.role == "model"
    )
    if not model_descriptors:
        raise ContractValidationError("checkpoint lacks model-state tensor children")
    if any(item.role not in {"model", "optimizer"} for item in checkpoint.tensors):
        raise ContractValidationError("checkpoint tensor role is not registered")
    return sha256_hex(
        canonical_json_bytes(
            [
                {
                    "dtype": f"torch.{item.dtype}",
                    "name": item.name,
                    "shape": list(item.shape),
                    "value_sha256": item.sha256,
                }
                for item in model_descriptors
            ]
        )
    )


def _validate_prediction_binding(records: tuple, binding: DomainEpisodeBinding) -> None:
    baseline = tuple(
        (item.episode_id, item.episode_sha256, item.target) for item in records[:512]
    )
    expected = tuple(
        (item.episode_id, item.episode_sha256, item.target) for item in binding.episodes
    )
    if baseline != expected:
        raise ContractValidationError(
            "prediction episode identity/target does not match dataset binding"
        )


def _arm_fingerprint(arm_payload: Mapping[str, object], seed: int, arm: str) -> Mapping[str, str]:
    paired = arm_payload["paired_seeds"]
    if not isinstance(paired, list):
        raise ContractValidationError("arm paired-seed payload is invalid")
    for item in paired:
        if isinstance(item, dict) and item.get("seed") == seed:
            fingerprints = item.get("fingerprints")
            if isinstance(fingerprints, dict) and isinstance(fingerprints.get(arm), dict):
                return fingerprints[arm]
    raise ContractValidationError("arm fingerprint is absent")


def _validate_run_bundle(
    *,
    descriptor,
    bundle: RunArtifactBundle,
    result_manifest,
    environment_sha256: str,
    arm_manifest,
    schedule_sha256: str,
    dataset_binding: DatasetEpisodeBinding,
) -> tuple[FinalRunCounts, str, str]:
    run_manifest = deserialize_wp4_run_manifest(bundle.run_manifest_bytes)
    if (
        run_manifest.paired_run_seed != descriptor.paired_run_seed
        or run_manifest.arm_id != descriptor.arm
        or run_manifest.run_id != descriptor.run_id
        or run_manifest.result_id != descriptor.result_id
    ):
        raise ContractValidationError("run descriptor and run manifest identity mismatch")
    if run_manifest.dataset_manifest_sha256 != result_manifest.dataset_manifest_sha256:
        raise ContractValidationError("run uses a different dataset manifest")
    environment = run_manifest.execution_environment
    configuration = run_manifest.training_configuration
    if (
        environment["study_id"] != result_manifest.study_id
        or environment["environment_sha256"] != environment_sha256
        or configuration["arm_manifest_sha256"]
        != result_manifest.arm_manifest_sha256
        or configuration["batch_schedule_sha256"] != schedule_sha256
        or configuration["contract_version"] != CONTRACT_VERSION
    ):
        raise ContractValidationError("run provenance differs from completed study")

    checksum = deserialize_result_checksum_manifest(bundle.checksum_manifest_bytes)
    if checksum.checksum_manifest_sha256 != descriptor.checksum_manifest_sha256:
        raise ContractValidationError("run checksum digest differs from result manifest")
    if checksum.run_manifest_sha256 != run_manifest.run_manifest_sha256:
        raise ContractValidationError("checksum manifest references the wrong run manifest")
    expected_paths = tuple(item.path for item in checksum.artifacts)
    if set(bundle.artifacts) != set(expected_paths):
        raise ContractValidationError("run artifact path set differs from checksum manifest")
    for item in checksum.artifacts:
        if sha256_hex(bundle.artifacts[item.path]) != item.sha256:
            raise ContractValidationError(f"run artifact SHA-256 mismatch: {item.path}")

    required_paths = {
        "metrics.jsonl",
        "checkpoint/metadata.json",
        *(
            f"predictions/{domain}.jsonl"
            for domain in REGISTERED_EVALUATION_DOMAINS
        ),
    }
    if not required_paths.issubset(bundle.artifacts):
        raise ContractValidationError("run is missing a required analytical artifact")

    metrics = deserialize_metric_records(bundle.artifacts["metrics.jsonl"])
    metric_identity = {
        (item.run_id, item.result_id, item.paired_run_seed, item.arm)
        for item in metrics
    }
    if metric_identity != {
        (
            run_manifest.run_id,
            run_manifest.result_id,
            run_manifest.paired_run_seed,
            run_manifest.arm_id,
        )
    }:
        raise ContractValidationError("metrics identity differs from run manifest")
    fingerprint = _arm_fingerprint(
        arm_manifest.payload, run_manifest.paired_run_seed, run_manifest.arm_id
    )
    step_zero_versions = {
        item.encoder_version
        for item in metrics
        if isinstance(item, EvaluationMetricRecord) and item.step == 0
    }
    if len(step_zero_versions) != 1:
        raise ContractValidationError("step-zero metrics do not share one encoder version")
    _, _, _, initial_state_sha256 = parse_encoder_version_value(
        next(iter(step_zero_versions))
    )
    if initial_state_sha256 != fingerprint["post_state_sha256"]:
        raise ContractValidationError(
            "step-zero encoder state differs from registered arm initialization"
        )

    final_counts = []
    final_encoder_versions = set()
    for domain in REGISTERED_EVALUATION_DOMAINS:
        prediction_path = f"predictions/{domain}.jsonl"
        predictions = deserialize_prediction_records(bundle.artifacts[prediction_path])
        domain_metrics = tuple(
            item
            for item in metrics
            if isinstance(item, EvaluationMetricRecord) and item.domain == domain
        )
        validate_predictions_against_metrics(predictions, domain_metrics)
        _validate_prediction_binding(predictions, dataset_binding.domain(domain))
        final = tuple(item for item in domain_metrics if item.step == 600)
        if len(final) != 1:
            raise ContractValidationError("run lacks one final evaluation per domain")
        final_counts.append((domain, final[0].correct_count))
        final_encoder_versions.add(final[0].encoder_version)

    checkpoint = deserialize_checkpoint_metadata(
        bundle.artifacts["checkpoint/metadata.json"]
    )
    if (
        checkpoint.run_id != run_manifest.run_id
        or checkpoint.result_id != run_manifest.result_id
        or checkpoint.paired_run_seed != run_manifest.paired_run_seed
        or checkpoint.arm != run_manifest.arm_id
    ):
        raise ContractValidationError("checkpoint identity differs from run manifest")
    if final_encoder_versions != {checkpoint.encoder_version}:
        raise ContractValidationError(
            "final evaluation encoder version differs from checkpoint"
        )
    terminal = tuple(item for item in metrics if isinstance(item, TerminalMetricRecord))
    if len(terminal) != 1 or (
        terminal[0].checkpoint_sha256 != checkpoint.checkpoint_metadata_sha256
    ):
        raise ContractValidationError("terminal record references the wrong checkpoint")
    tensor_paths = {f"checkpoint/{item.relative_path}" for item in checkpoint.tensors}
    for descriptor_item in checkpoint.tensors:
        if descriptor_item.role not in {"model", "optimizer"}:
            raise ContractValidationError("checkpoint tensor role is not registered")
        path = f"checkpoint/{descriptor_item.relative_path}"
        if path not in bundle.artifacts:
            raise ContractValidationError("checkpoint tensor child is missing")
        value = bundle.artifacts[path]
        if len(value) != descriptor_item.byte_count or sha256_hex(value) != descriptor_item.sha256:
            raise ContractValidationError("checkpoint tensor bytes failed validation")
    actual_checkpoint_children = {
        path for path in bundle.artifacts if path.startswith("checkpoint/tensors/")
    }
    if actual_checkpoint_children != tensor_paths:
        raise ContractValidationError("checkpoint tensor path set mismatch")

    reconstructed_model_state = reconstruct_checkpoint_model_state_sha256(checkpoint)
    if reconstructed_model_state != checkpoint.model_state_sha256:
        raise ContractValidationError(
            "checkpoint model-state fingerprint does not match tensor children"
        )

    if (
        checkpoint.model_configuration_sha256
        != fingerprint["post_configuration_sha256"]
        or checkpoint.optimizer_configuration_sha256
        != sha256_hex(canonical_json_bytes(registered_optimizer_configuration()))
    ):
        raise ContractValidationError(
            "checkpoint configuration fingerprints differ from arm manifest"
        )

    return (
        FinalRunCounts(
            run_manifest.paired_run_seed,
            run_manifest.arm_id,
            tuple(final_counts),
        ),
        environment["execution_authorization_sha256"],
        environment["experiment_commit"],
    )


def validate_completed_study_artifacts(
    bundle: CompletedStudyArtifactBundle,
) -> ValidatedStudyInput:
    """Validate exact completed-study bytes and reconstruct step-600 counts.

    Missing Section 9 audit evidence is preserved as missing in the returned
    object.  Downstream classification therefore blocks instead of turning a
    correctness gap into an ordinary inconclusive result.
    """

    result_manifest = deserialize_result_manifest(bundle.result_manifest_bytes)
    if result_manifest.study_status is not StudyStatus.COMPLETED:
        raise ContractValidationError("WP5 requires a completed top-level result manifest")
    if bundle.failures_bytes != b"" or sha256_hex(bundle.failures_bytes) != result_manifest.failures_sha256:
        raise ContractValidationError("completed study failures artifact must be empty")
    if bundle.dataset_binding.dataset_manifest_sha256 != result_manifest.dataset_manifest_sha256:
        raise ContractValidationError("dataset binding references the wrong manifest")
    evidence_by_gate = {
        item.gate: item for item in bundle.correctness_evidence.gates
    }
    dataset_evidence = evidence_by_gate[
        "dataset_determinism_balance_disjointness"
    ]
    if (
        dataset_evidence.state is EvidenceState.PASS
        and dataset_evidence.artifact_sha256
        != bundle.dataset_binding.binding_artifact_sha256
    ):
        raise ContractValidationError(
            "dataset correctness evidence is not bound to the episode binding"
        )
    provenance_evidence = evidence_by_gate["artifact_and_provenance_integrity"]
    if (
        provenance_evidence.state is EvidenceState.PASS
        and provenance_evidence.artifact_sha256
        != result_manifest.result_manifest_sha256
    ):
        raise ContractValidationError(
            "artifact correctness evidence is not bound to the result manifest"
        )

    environment_manifest = deserialize_environment_manifest(
        bundle.environment_manifest_bytes
    )
    arm_manifest = deserialize_arm_manifest(bundle.arm_manifest_bytes)
    if environment_manifest.environment_sha256 != result_manifest.environment_sha256:
        raise ContractValidationError("environment digest differs from result manifest")
    if arm_manifest.arm_manifest_sha256 != result_manifest.arm_manifest_sha256:
        raise ContractValidationError("arm digest differs from result manifest")

    if set(bundle.schedules) != set(REGISTERED_PAIRED_RUN_SEEDS):
        raise ContractValidationError("study schedule set is incomplete")
    schedule_digests = {}
    descriptor_schedules = {
        item.paired_run_seed: item.batch_schedule_sha256
        for item in result_manifest.schedules
    }
    for seed in REGISTERED_PAIRED_RUN_SEEDS:
        schedule = deserialize_batch_schedule(bundle.schedules[seed])
        if schedule.paired_run_seed != seed:
            raise ContractValidationError("schedule seed differs from mapping key")
        if schedule.batch_schedule_sha256 != descriptor_schedules[seed]:
            raise ContractValidationError("schedule digest differs from result manifest")
        schedule_digests[seed] = schedule.batch_schedule_sha256

    expected_run_keys = {
        (seed, arm)
        for seed in REGISTERED_PAIRED_RUN_SEEDS
        for arm in REGISTERED_ARMS
    }
    if set(bundle.runs) != expected_run_keys:
        raise ContractValidationError("completed artifact bundle requires exactly 30 runs")
    descriptors = {
        (item.paired_run_seed, item.arm): item for item in result_manifest.runs
    }
    rows = []
    authorization_ids = set()
    experiment_commits = set()
    for seed in REGISTERED_PAIRED_RUN_SEEDS:
        for arm in REGISTERED_ARMS:
            row, authorization, experiment_commit = _validate_run_bundle(
                descriptor=descriptors[(seed, arm)],
                bundle=bundle.runs[(seed, arm)],
                result_manifest=result_manifest,
                environment_sha256=environment_manifest.environment_sha256,
                arm_manifest=arm_manifest,
                schedule_sha256=schedule_digests[seed],
                dataset_binding=bundle.dataset_binding,
            )
            rows.append(row)
            authorization_ids.add(authorization)
            experiment_commits.add(experiment_commit)
    if len(authorization_ids) != 1 or len(experiment_commits) != 1:
        raise ContractValidationError(
            "completed study mixes authorization or experiment identities"
        )
    experiment_commit = next(iter(experiment_commits))
    if environment_manifest.payload["experiment_commit"] != experiment_commit:
        raise ContractValidationError(
            "environment and run manifests use different experiment commits"
        )

    counts = FinalCountTable(
        tuple(rows), synthetic_fixture=bundle.dataset_binding.synthetic_fixture
    )
    return ValidatedStudyInput(
        study_id=result_manifest.study_id,
        result_manifest_sha256=result_manifest.result_manifest_sha256,
        dataset_manifest_sha256=result_manifest.dataset_manifest_sha256,
        execution_authorization_sha256=next(iter(authorization_ids)),
        experiment_commit=experiment_commit,
        final_counts=counts,
        correctness_evidence=bundle.correctness_evidence,
    )


__all__ = [
    "CompletedStudyArtifactBundle",
    "DatasetEpisodeBinding",
    "DomainEpisodeBinding",
    "EpisodeBinding",
    "RunArtifactBundle",
    "reconstruct_checkpoint_model_state_sha256",
    "validate_completed_study_artifacts",
]
