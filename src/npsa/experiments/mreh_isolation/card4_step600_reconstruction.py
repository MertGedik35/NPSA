"""Independently reconstructible Card 4 step-600 checkpoint identity evidence.

Status
------
* Structural reconstruction only under active contract ``0.1.3-draft``.
* Prospective evidence schema is **NOT ACTIVATED** as a production publication
  policy; durable bytes are software-testable only.
* Does **not** authorize Card 4 production PASS.
* A typed ``VERIFIED_STRUCTURAL`` object is never sufficient proof.
* Independent verification must reopen sealed run-manifest and checkpoint
  bundle bytes/files.

FAIL ≻ MISSING ≻ PASS. Structural VERIFIED is not scientific PASS.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from .analysis_validation import reconstruct_checkpoint_model_state_sha256
from .artifact_validation import (
    atomic_publish_directory,
    decode_canonical_json_line,
    normalized_relative_path,
    require_git_sha,
    require_sha256,
)
from .checkpoint import (
    CheckpointMetadata,
    deserialize_checkpoint_metadata,
    validate_checkpoint_bundle,
)
from .runner_config import (
    CONTRACT_VERSION,
    deserialize_wp4_run_manifest,
    parse_encoder_version_value,
    validate_encoder_version_value,
    validate_wp4_run_manifest,
)
from .run_provenance import RunManifest, serialize_run_manifest
from .schema import REGISTERED_PAIRED_RUN_SEEDS, ContractValidationError
from .serialization import canonical_json_bytes, canonical_json_line, sha256_hex


STEP600_RECONSTRUCTION_IMPLEMENTATION_ID = (
    "npsa-g0-mreh-card4-step600-reconstruction-v1"
)
STEP600_RECONSTRUCTION_SCOPE = "card4-step-600-checkpoint-identity-only"
STEP600_EVIDENCE_SCHEMA = (
    "npsa-g0-mreh-card4-step600-reconstruction-evidence-v1"
)
STEP600_EVIDENCE_STATUS = "PROSPECTIVE_NOT_ACTIVATED"
STEP600_EVIDENCE_FILENAME = "step600_reconstruction_evidence.jsonl"
STEP600_NORMATIVE_PUBLICATION_ACTIVE = False

MISSING_STEP600_PUBLICATION_REQUIREMENT = (
    "contract 0.1.3-draft does not define a normative Card 4 step-600 "
    "reconstruction publication/activation policy; durable evidence bytes are "
    "prospective and non-activating"
)


class Step600ReconstructionDisposition(str, Enum):
    VERIFIED_STRUCTURAL = "verified_structural"
    MISSING = "missing"
    FAIL = "fail"


@dataclass(frozen=True)
class Step600ReconstructionEvidence:
    """Sealed reconstructible step-600 identity. Structurally verified ≠ PASS."""

    disposition: Step600ReconstructionDisposition
    schema: str
    status: str
    arm: str
    paired_run_seed: int
    completed_step: int
    run_id: str
    result_id: str
    run_manifest_sha256: str
    checkpoint_metadata_sha256: str
    model_state_sha256: str
    model_configuration_sha256: str
    encoder_version: str
    experiment_source_commit: str
    environment_identity_sha256: str | None
    checkpoint_bundle_relative_directory: str | None
    reconstruction_implementation_id: str
    reconstruction_evidence_sha256: str
    synthetic_fixture: bool
    reasons: tuple[str, ...]
    notes: tuple[str, ...]

    def payload_without_hash(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "checkpoint_bundle_relative_directory": (
                self.checkpoint_bundle_relative_directory
            ),
            "checkpoint_metadata_sha256": self.checkpoint_metadata_sha256,
            "completed_step": self.completed_step,
            "disposition": self.disposition.value,
            "encoder_version": self.encoder_version,
            "environment_identity_sha256": self.environment_identity_sha256,
            "experiment_source_commit": self.experiment_source_commit,
            "model_configuration_sha256": self.model_configuration_sha256,
            "model_state_sha256": self.model_state_sha256,
            "notes": list(self.notes),
            "paired_run_seed": self.paired_run_seed,
            "reasons": list(self.reasons),
            "reconstruction_implementation_id": (
                self.reconstruction_implementation_id
            ),
            "result_id": self.result_id,
            "run_id": self.run_id,
            "run_manifest_sha256": self.run_manifest_sha256,
            "schema": self.schema,
            "scope": STEP600_RECONSTRUCTION_SCOPE,
            "status": self.status,
            "synthetic_fixture": self.synthetic_fixture,
        }

    def __post_init__(self) -> None:
        if not isinstance(self.disposition, Step600ReconstructionDisposition):
            raise ContractValidationError("invalid step-600 disposition")
        if self.schema != STEP600_EVIDENCE_SCHEMA:
            raise ContractValidationError("step-600 evidence schema mismatch")
        if self.status != STEP600_EVIDENCE_STATUS:
            raise ContractValidationError(
                "step-600 evidence status must remain PROSPECTIVE_NOT_ACTIVATED"
            )
        if self.arm not in {"A", "B", "C"}:
            raise ContractValidationError("arm must be A, B, or C")
        if (
            isinstance(self.paired_run_seed, bool)
            or not isinstance(self.paired_run_seed, int)
            or self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS
        ):
            raise ContractValidationError("paired_run_seed is not registered")
        if self.completed_step != 600:
            raise ContractValidationError("completed_step must be exactly 600")
        for name in (
            "run_manifest_sha256",
            "checkpoint_metadata_sha256",
            "model_state_sha256",
            "model_configuration_sha256",
            "reconstruction_evidence_sha256",
        ):
            require_sha256(name, getattr(self, name))
        if self.environment_identity_sha256 is not None:
            require_sha256(
                "environment_identity_sha256", self.environment_identity_sha256
            )
        require_git_sha("experiment_source_commit", self.experiment_source_commit)
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ContractValidationError("run_id must be nonempty")
        if not isinstance(self.result_id, str) or not self.result_id:
            raise ContractValidationError("result_id must be nonempty")
        if not isinstance(self.encoder_version, str) or not self.encoder_version:
            raise ContractValidationError("encoder_version must be nonempty")
        if (
            self.reconstruction_implementation_id
            != STEP600_RECONSTRUCTION_IMPLEMENTATION_ID
        ):
            raise ContractValidationError(
                "reconstruction_implementation_id mismatch"
            )
        if not isinstance(self.synthetic_fixture, bool):
            raise ContractValidationError("synthetic_fixture must be a boolean")
        if self.checkpoint_bundle_relative_directory is not None:
            normalized_relative_path(
                "checkpoint_bundle_relative_directory",
                self.checkpoint_bundle_relative_directory,
            )
        if self.disposition is Step600ReconstructionDisposition.VERIFIED_STRUCTURAL:
            if self.synthetic_fixture:
                raise ContractValidationError(
                    "synthetic fixtures cannot claim verified structural step-600 "
                    "evidence"
                )


def _environment_identity_sha256(environment: Mapping[str, Any]) -> str:
    return sha256_hex(canonical_json_bytes(dict(environment)))


def _seal_evidence_digest(payload: Mapping[str, Any]) -> str:
    return sha256_hex(canonical_json_bytes(dict(payload)))


def _placeholder_evidence(
    *,
    disposition: Step600ReconstructionDisposition,
    arm: str,
    paired_run_seed: int,
    reasons: tuple[str, ...],
    notes: tuple[str, ...] = (),
    synthetic_fixture: bool = False,
    run_manifest: RunManifest | None = None,
    checkpoint: CheckpointMetadata | None = None,
) -> Step600ReconstructionEvidence:
    placeholder = "0" * 64
    commit = "0" * 40
    run_id = "missing"
    result_id = "missing"
    run_digest = placeholder
    ckpt_digest = placeholder
    model_state = placeholder
    model_config = placeholder
    encoder = "missing"
    env_digest = None
    seed = (
        paired_run_seed
        if paired_run_seed in REGISTERED_PAIRED_RUN_SEEDS
        else REGISTERED_PAIRED_RUN_SEEDS[0]
    )
    arm_value = arm if arm in {"A", "B", "C"} else "A"
    if run_manifest is not None:
        run_id = run_manifest.run_id
        result_id = run_manifest.result_id
        run_digest = run_manifest.run_manifest_sha256
        try:
            commit = require_git_sha(
                "experiment_commit",
                run_manifest.execution_environment["experiment_commit"],
            )
            env_digest = _environment_identity_sha256(
                run_manifest.execution_environment
            )
        except (KeyError, ContractValidationError, TypeError):
            commit = "0" * 40
            env_digest = None
    if checkpoint is not None:
        ckpt_digest = checkpoint.checkpoint_metadata_sha256
        model_state = checkpoint.model_state_sha256
        model_config = checkpoint.model_configuration_sha256
        encoder = checkpoint.encoder_version
        arm_value = checkpoint.arm
        seed = checkpoint.paired_run_seed
        run_id = checkpoint.run_id
        result_id = checkpoint.result_id
    note_tuple = notes + (
        (
            "FAIL_outranks_MISSING"
            if disposition is Step600ReconstructionDisposition.FAIL
            else "MISSING_is_not_PASS"
        ),
        "structural_identity_is_not_scientific_PASS",
        MISSING_STEP600_PUBLICATION_REQUIREMENT,
    )
    provisional = Step600ReconstructionEvidence(
        disposition=disposition,
        schema=STEP600_EVIDENCE_SCHEMA,
        status=STEP600_EVIDENCE_STATUS,
        arm=arm_value,
        paired_run_seed=seed,
        completed_step=600,
        run_id=run_id,
        result_id=result_id,
        run_manifest_sha256=run_digest,
        checkpoint_metadata_sha256=ckpt_digest,
        model_state_sha256=model_state,
        model_configuration_sha256=model_config,
        encoder_version=encoder,
        experiment_source_commit=commit,
        environment_identity_sha256=env_digest,
        checkpoint_bundle_relative_directory=None,
        reconstruction_implementation_id=STEP600_RECONSTRUCTION_IMPLEMENTATION_ID,
        reconstruction_evidence_sha256="0" * 64,
        synthetic_fixture=synthetic_fixture,
        reasons=reasons,
        notes=note_tuple,
    )
    digest = _seal_evidence_digest(provisional.payload_without_hash())
    return Step600ReconstructionEvidence(
        disposition=provisional.disposition,
        schema=provisional.schema,
        status=provisional.status,
        arm=provisional.arm,
        paired_run_seed=provisional.paired_run_seed,
        completed_step=provisional.completed_step,
        run_id=provisional.run_id,
        result_id=provisional.result_id,
        run_manifest_sha256=provisional.run_manifest_sha256,
        checkpoint_metadata_sha256=provisional.checkpoint_metadata_sha256,
        model_state_sha256=provisional.model_state_sha256,
        model_configuration_sha256=provisional.model_configuration_sha256,
        encoder_version=provisional.encoder_version,
        experiment_source_commit=provisional.experiment_source_commit,
        environment_identity_sha256=provisional.environment_identity_sha256,
        checkpoint_bundle_relative_directory=(
            provisional.checkpoint_bundle_relative_directory
        ),
        reconstruction_implementation_id=(
            provisional.reconstruction_implementation_id
        ),
        reconstruction_evidence_sha256=digest,
        synthetic_fixture=provisional.synthetic_fixture,
        reasons=provisional.reasons,
        notes=provisional.notes,
    )


def _load_run_manifest(
    *,
    run_manifest: RunManifest | None,
    run_manifest_bytes: bytes | None,
) -> RunManifest:
    if run_manifest_bytes is None and run_manifest is None:
        raise ContractValidationError("sealed WP4 run manifest is missing")
    if run_manifest_bytes is not None:
        manifest = deserialize_wp4_run_manifest(bytes(run_manifest_bytes))
        if run_manifest is not None and run_manifest != manifest:
            raise ContractValidationError(
                "run_manifest object disagrees with sealed run_manifest_bytes"
            )
        return manifest
    assert run_manifest is not None
    validate_wp4_run_manifest(run_manifest)
    sealed = serialize_run_manifest(run_manifest)
    round_trip = deserialize_wp4_run_manifest(sealed)
    if round_trip != run_manifest:
        raise ContractValidationError(
            "run_manifest object failed canonical self-digest round-trip"
        )
    return round_trip


def reconstruct_registered_step600_checkpoint_identity(
    *,
    run_manifest: RunManifest | None = None,
    run_manifest_bytes: bytes | None = None,
    checkpoint_metadata_bytes: bytes | None = None,
    checkpoint_bundle_root: Path | None = None,
    checkpoint_tensor_allowlist: (
        Mapping[str, tuple[str, str, tuple[int, ...]]] | None
    ) = None,
    checkpoint_bundle_relative_directory: str | None = None,
    expected_experiment_commit: str | None = None,
    expected_environment_identity_sha256: str | None = None,
    claimed_model_state_sha256: str | None = None,
    synthetic_fixture: bool = False,
) -> Step600ReconstructionEvidence:
    """Independently reconstruct step-600 identity from sealed checkpoint sources."""

    if synthetic_fixture:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.MISSING,
            arm="A",
            paired_run_seed=REGISTERED_PAIRED_RUN_SEEDS[0],
            reasons=(
                "synthetic_fixture step-600 reconstruction is non-authoritative",
            ),
            synthetic_fixture=True,
        )

    manifest: RunManifest | None = None
    if run_manifest is not None or run_manifest_bytes is not None:
        try:
            manifest = _load_run_manifest(
                run_manifest=run_manifest,
                run_manifest_bytes=run_manifest_bytes,
            )
        except ContractValidationError as error:
            return _placeholder_evidence(
                disposition=Step600ReconstructionDisposition.FAIL,
                arm="A",
                paired_run_seed=REGISTERED_PAIRED_RUN_SEEDS[0],
                reasons=(f"WP4 run manifest validation failed: {error}",),
            )
    else:
        # FAIL ≻ MISSING: validate any supplied checkpoint metadata before
        # soft-missing on an absent run manifest.
        if checkpoint_metadata_bytes is not None:
            try:
                checkpoint = deserialize_checkpoint_metadata(
                    bytes(checkpoint_metadata_bytes)
                )
            except ContractValidationError as error:
                return _placeholder_evidence(
                    disposition=Step600ReconstructionDisposition.FAIL,
                    arm="A",
                    paired_run_seed=REGISTERED_PAIRED_RUN_SEEDS[0],
                    reasons=(f"checkpoint metadata validation failed: {error}",),
                )
            return _placeholder_evidence(
                disposition=Step600ReconstructionDisposition.MISSING,
                arm=checkpoint.arm,
                paired_run_seed=checkpoint.paired_run_seed,
                reasons=("sealed WP4 run manifest is missing",),
                checkpoint=checkpoint,
            )
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.MISSING,
            arm="A",
            paired_run_seed=REGISTERED_PAIRED_RUN_SEEDS[0],
            reasons=("sealed WP4 run manifest is missing",),
        )

    assert manifest is not None
    if checkpoint_metadata_bytes is None:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.MISSING,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=("sealed checkpoint metadata bytes are missing",),
            run_manifest=manifest,
        )

    try:
        checkpoint = deserialize_checkpoint_metadata(bytes(checkpoint_metadata_bytes))
    except ContractValidationError as error:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=(f"checkpoint metadata validation failed: {error}",),
            run_manifest=manifest,
        )

    # FAIL ≻ MISSING: compare already-available sealed identities before
    # soft-missing on unresolved bundle dependencies.
    if checkpoint.arm != manifest.arm_id or checkpoint.paired_run_seed != (
        manifest.paired_run_seed
    ):
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=("checkpoint arm/seed disagree with sealed run manifest",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )
    if checkpoint.run_id != manifest.run_id or checkpoint.result_id != (
        manifest.result_id
    ):
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=("checkpoint run/result identity disagrees with run manifest",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )
    if checkpoint.completed_step != 600:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=("checkpoint completed_step is not 600",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )

    try:
        sealed_commit = require_git_sha(
            "experiment_commit",
            manifest.execution_environment["experiment_commit"],
        )
        env_digest = _environment_identity_sha256(manifest.execution_environment)
    except (KeyError, ContractValidationError, TypeError) as error:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=(f"missing or invalid environment authority: {error}",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )
    if (
        expected_experiment_commit is not None
        and expected_experiment_commit != sealed_commit
    ):
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=("experiment_commit disagrees with sealed run environment",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )
    if (
        expected_environment_identity_sha256 is not None
        and expected_environment_identity_sha256 != env_digest
    ):
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=("environment identity disagrees with sealed run environment",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )

    try:
        validate_encoder_version_value(
            checkpoint.encoder_version,
            paired_run_seed=checkpoint.paired_run_seed,
            arm=checkpoint.arm,
            completed_updates=600,
        )
        _, _, step, encoder_state = parse_encoder_version_value(
            checkpoint.encoder_version
        )
    except ContractValidationError as error:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=(f"encoder version validation failed: {error}",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )
    if step != 600 or encoder_state != checkpoint.model_state_sha256:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=("encoder version disagrees with step-600 model state",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )
    if (
        claimed_model_state_sha256 is not None
        and claimed_model_state_sha256 != checkpoint.model_state_sha256
    ):
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=(
                "caller-supplied model-state digest disagrees with sealed checkpoint "
                "metadata",
            ),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )

    if checkpoint_bundle_root is None:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.MISSING,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=("checkpoint bundle root is missing",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )
    if checkpoint_tensor_allowlist is None:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.MISSING,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=("checkpoint tensor allowlist is missing",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )

    try:
        bundled = validate_checkpoint_bundle(
            root=checkpoint_bundle_root,
            metadata_bytes=bytes(checkpoint_metadata_bytes),
            allowlist=checkpoint_tensor_allowlist,
        )
    except ContractValidationError as error:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=(f"checkpoint bundle validation failed: {error}",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )
    if bundled != checkpoint:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=("checkpoint metadata disagrees with validated tensor bundle",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )

    try:
        reconstructed = reconstruct_checkpoint_model_state_sha256(checkpoint)
    except ContractValidationError as error:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=(f"model-state reconstruction failed: {error}",),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )
    if reconstructed != checkpoint.model_state_sha256:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=(
                "checkpoint model_state_sha256 disagrees with reconstructed "
                "tensor digest",
            ),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )
    if (
        claimed_model_state_sha256 is not None
        and claimed_model_state_sha256 != reconstructed
    ):
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=manifest.arm_id,
            paired_run_seed=manifest.paired_run_seed,
            reasons=(
                "caller-supplied model-state digest disagrees with independent "
                "reconstruction",
            ),
            run_manifest=manifest,
            checkpoint=checkpoint,
        )

    relative = checkpoint_bundle_relative_directory
    if relative is not None:
        normalized_relative_path("checkpoint_bundle_relative_directory", relative)

    notes = (
        "independent reconstruction reopened sealed checkpoint bundle",
        "typed VERIFIED_STRUCTURAL disposition is not standalone proof",
        "structural_VERIFIED_is_not_Card4_production_PASS",
        f"contract_version={CONTRACT_VERSION}",
        MISSING_STEP600_PUBLICATION_REQUIREMENT,
    )
    provisional = Step600ReconstructionEvidence(
        disposition=Step600ReconstructionDisposition.VERIFIED_STRUCTURAL,
        schema=STEP600_EVIDENCE_SCHEMA,
        status=STEP600_EVIDENCE_STATUS,
        arm=checkpoint.arm,
        paired_run_seed=checkpoint.paired_run_seed,
        completed_step=600,
        run_id=checkpoint.run_id,
        result_id=checkpoint.result_id,
        run_manifest_sha256=manifest.run_manifest_sha256,
        checkpoint_metadata_sha256=checkpoint.checkpoint_metadata_sha256,
        model_state_sha256=reconstructed,
        model_configuration_sha256=checkpoint.model_configuration_sha256,
        encoder_version=checkpoint.encoder_version,
        experiment_source_commit=sealed_commit,
        environment_identity_sha256=env_digest,
        checkpoint_bundle_relative_directory=relative,
        reconstruction_implementation_id=STEP600_RECONSTRUCTION_IMPLEMENTATION_ID,
        reconstruction_evidence_sha256="0" * 64,
        synthetic_fixture=False,
        reasons=(),
        notes=notes,
    )
    digest = _seal_evidence_digest(provisional.payload_without_hash())
    return Step600ReconstructionEvidence(
        disposition=provisional.disposition,
        schema=provisional.schema,
        status=provisional.status,
        arm=provisional.arm,
        paired_run_seed=provisional.paired_run_seed,
        completed_step=provisional.completed_step,
        run_id=provisional.run_id,
        result_id=provisional.result_id,
        run_manifest_sha256=provisional.run_manifest_sha256,
        checkpoint_metadata_sha256=provisional.checkpoint_metadata_sha256,
        model_state_sha256=provisional.model_state_sha256,
        model_configuration_sha256=provisional.model_configuration_sha256,
        encoder_version=provisional.encoder_version,
        experiment_source_commit=provisional.experiment_source_commit,
        environment_identity_sha256=provisional.environment_identity_sha256,
        checkpoint_bundle_relative_directory=(
            provisional.checkpoint_bundle_relative_directory
        ),
        reconstruction_implementation_id=(
            provisional.reconstruction_implementation_id
        ),
        reconstruction_evidence_sha256=digest,
        synthetic_fixture=False,
        reasons=(),
        notes=notes,
    )


def independently_verify_step600_reconstruction_evidence(
    evidence: Step600ReconstructionEvidence,
    *,
    run_manifest_bytes: bytes,
    checkpoint_metadata_bytes: bytes,
    checkpoint_bundle_root: Path,
    checkpoint_tensor_allowlist: Mapping[str, tuple[str, str, tuple[int, ...]]],
) -> Step600ReconstructionEvidence:
    """Reopen sealed artifacts and reproduce evidence; never trust typed disposition."""

    if not isinstance(evidence, Step600ReconstructionEvidence):
        raise ContractValidationError("step-600 reconstruction evidence type mismatch")
    if evidence.disposition is not Step600ReconstructionDisposition.VERIFIED_STRUCTURAL:
        raise ContractValidationError(
            "only VERIFIED_STRUCTURAL step-600 evidence can be independently verified"
        )
    fresh = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_manifest_bytes,
        checkpoint_metadata_bytes=checkpoint_metadata_bytes,
        checkpoint_bundle_root=checkpoint_bundle_root,
        checkpoint_tensor_allowlist=checkpoint_tensor_allowlist,
        checkpoint_bundle_relative_directory=(
            evidence.checkpoint_bundle_relative_directory
        ),
        expected_experiment_commit=evidence.experiment_source_commit,
        expected_environment_identity_sha256=evidence.environment_identity_sha256,
        claimed_model_state_sha256=evidence.model_state_sha256,
        synthetic_fixture=False,
    )
    if fresh.disposition is not Step600ReconstructionDisposition.VERIFIED_STRUCTURAL:
        return fresh
    mismatches: list[str] = []
    for name in (
        "arm",
        "paired_run_seed",
        "completed_step",
        "run_id",
        "result_id",
        "run_manifest_sha256",
        "checkpoint_metadata_sha256",
        "model_state_sha256",
        "model_configuration_sha256",
        "encoder_version",
        "experiment_source_commit",
        "environment_identity_sha256",
        "reconstruction_implementation_id",
        "reconstruction_evidence_sha256",
    ):
        if getattr(fresh, name) != getattr(evidence, name):
            mismatches.append(
                f"step-600 evidence field {name} disagrees with reproduction"
            )
    if mismatches:
        return _placeholder_evidence(
            disposition=Step600ReconstructionDisposition.FAIL,
            arm=evidence.arm,
            paired_run_seed=evidence.paired_run_seed,
            reasons=tuple(mismatches),
            notes=("typed VERIFIED_STRUCTURAL disposition is not standalone proof",),
        )
    return fresh


def serialize_step600_reconstruction_evidence(
    evidence: Step600ReconstructionEvidence,
) -> bytes:
    payload = dict(evidence.payload_without_hash())
    payload["reconstruction_evidence_sha256"] = evidence.reconstruction_evidence_sha256
    expected = _seal_evidence_digest(evidence.payload_without_hash())
    if evidence.reconstruction_evidence_sha256 != expected:
        raise ContractValidationError(
            "reconstruction_evidence_sha256 does not match payload digest"
        )
    return canonical_json_line(payload)


def deserialize_step600_reconstruction_evidence(
    data: bytes,
) -> Step600ReconstructionEvidence:
    value = decode_canonical_json_line(
        data, name="step-600 reconstruction evidence"
    )
    if not isinstance(value, Mapping):
        raise ContractValidationError("step-600 evidence must be a JSON object")
    evidence = Step600ReconstructionEvidence(
        disposition=Step600ReconstructionDisposition(value["disposition"]),
        schema=value["schema"],
        status=value["status"],
        arm=value["arm"],
        paired_run_seed=value["paired_run_seed"],
        completed_step=value["completed_step"],
        run_id=value["run_id"],
        result_id=value["result_id"],
        run_manifest_sha256=value["run_manifest_sha256"],
        checkpoint_metadata_sha256=value["checkpoint_metadata_sha256"],
        model_state_sha256=value["model_state_sha256"],
        model_configuration_sha256=value["model_configuration_sha256"],
        encoder_version=value["encoder_version"],
        experiment_source_commit=value["experiment_source_commit"],
        environment_identity_sha256=value["environment_identity_sha256"],
        checkpoint_bundle_relative_directory=value[
            "checkpoint_bundle_relative_directory"
        ],
        reconstruction_implementation_id=value["reconstruction_implementation_id"],
        reconstruction_evidence_sha256=value["reconstruction_evidence_sha256"],
        synthetic_fixture=value["synthetic_fixture"],
        reasons=tuple(value["reasons"]),
        notes=tuple(value["notes"]),
    )
    expected = _seal_evidence_digest(evidence.payload_without_hash())
    if evidence.reconstruction_evidence_sha256 != expected:
        raise ContractValidationError(
            "reconstruction_evidence_sha256 does not match reconstructed digest"
        )
    return evidence


def publish_step600_reconstruction_evidence_bundle(
    *,
    root: Path,
    relative_directory: str,
    evidence: Step600ReconstructionEvidence,
    run_manifest_bytes: bytes,
    checkpoint_metadata_bytes: bytes,
) -> Path:
    """Prospectively publish evidence + sealed source references (non-activating)."""

    if STEP600_NORMATIVE_PUBLICATION_ACTIVE:
        raise ContractValidationError(
            "normative step-600 publication must not be active under 0.1.3-draft"
        )
    if evidence.disposition is not Step600ReconstructionDisposition.VERIFIED_STRUCTURAL:
        raise ContractValidationError(
            "only VERIFIED_STRUCTURAL step-600 evidence may be published prospectively"
        )
    published = atomic_publish_directory(
        root=root,
        relative_directory=relative_directory,
        child_artifacts={
            "run_manifest.jsonl": run_manifest_bytes
            if run_manifest_bytes.endswith(b"\n")
            else run_manifest_bytes + b"\n",
            "checkpoint_metadata.jsonl": checkpoint_metadata_bytes,
        },
        final_manifest_name=STEP600_EVIDENCE_FILENAME,
        final_manifest_bytes=serialize_step600_reconstruction_evidence(evidence),
    )
    return published.final_directory


def verify_published_step600_reconstruction_evidence_bundle(
    directory: Path,
    *,
    checkpoint_bundle_root: Path,
    checkpoint_tensor_allowlist: Mapping[str, tuple[str, str, tuple[int, ...]]],
) -> Step600ReconstructionEvidence:
    """Independently reopen published bytes and re-verify against the checkpoint bundle."""

    evidence_path = directory / STEP600_EVIDENCE_FILENAME
    run_path = directory / "run_manifest.jsonl"
    ckpt_path = directory / "checkpoint_metadata.jsonl"
    if not evidence_path.is_file() or not run_path.is_file() or not ckpt_path.is_file():
        raise ContractValidationError("published step-600 evidence bundle is incomplete")
    evidence = deserialize_step600_reconstruction_evidence(evidence_path.read_bytes())
    return independently_verify_step600_reconstruction_evidence(
        evidence,
        run_manifest_bytes=run_path.read_bytes(),
        checkpoint_metadata_bytes=ckpt_path.read_bytes(),
        checkpoint_bundle_root=checkpoint_bundle_root,
        checkpoint_tensor_allowlist=checkpoint_tensor_allowlist,
    )


__all__ = [
    "MISSING_STEP600_PUBLICATION_REQUIREMENT",
    "STEP600_EVIDENCE_FILENAME",
    "STEP600_EVIDENCE_SCHEMA",
    "STEP600_EVIDENCE_STATUS",
    "STEP600_NORMATIVE_PUBLICATION_ACTIVE",
    "STEP600_RECONSTRUCTION_IMPLEMENTATION_ID",
    "STEP600_RECONSTRUCTION_SCOPE",
    "Step600ReconstructionDisposition",
    "Step600ReconstructionEvidence",
    "deserialize_step600_reconstruction_evidence",
    "independently_verify_step600_reconstruction_evidence",
    "publish_step600_reconstruction_evidence_bundle",
    "reconstruct_registered_step600_checkpoint_identity",
    "serialize_step600_reconstruction_evidence",
    "verify_published_step600_reconstruction_evidence_bundle",
]
