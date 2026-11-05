"""Independently reconstructible Card 4 step-0 model identity evidence.

Status
------
* Structural reconstruction only under active contract ``0.1.3-draft``.
* Does **not** authorize Card 4 production PASS.
* Does **not** treat ``step0_model_state_reconstructed=True`` as proof.
* Does **not** activate ``0.1.4-draft``.
* Arm A and C may share equal parameter-tensor digests while differing in
  effective graph-edge configuration; state equality never substitutes for
  configuration/intervention verification.

FAIL ≻ MISSING ≻ PASS. Structural VERIFIED is not scientific PASS.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from .arms import (
    ArmName,
    construct_registered_arms,
    fingerprint_model,
    model_configuration_sha256,
    model_state_sha256,
)
from .artifact_validation import require_git_sha, require_sha256
from .runner_config import (
    CONTRACT_VERSION,
    EncoderVersion,
    deserialize_wp4_run_manifest,
    validate_wp4_run_manifest,
)
from .run_provenance import RunManifest, serialize_run_manifest
from .schema import REGISTERED_PAIRED_RUN_SEEDS, ContractValidationError
from .serialization import canonical_json_bytes, sha256_hex


STEP0_RECONSTRUCTION_IMPLEMENTATION_ID = (
    "npsa-g0-mreh-card4-step0-reconstruction-v1"
)
STEP0_RECONSTRUCTION_SCOPE = "card4-step-0-model-identity-only"


class Step0ReconstructionDisposition(str, Enum):
    """Structural dispositions only; never a production PASS claim."""

    VERIFIED_STRUCTURAL = "verified_structural"
    MISSING = "missing"
    FAIL = "fail"


@dataclass(frozen=True)
class Step0ReconstructionEvidence:
    """Sealed reconstructible step-0 identity. Structurally verified ≠ PASS."""

    disposition: Step0ReconstructionDisposition
    arm: str
    paired_run_seed: int
    pre_intervention_state_sha256: str
    pre_intervention_configuration_sha256: str
    post_intervention_state_sha256: str
    post_intervention_configuration_sha256: str
    model_state_sha256: str
    model_configuration_sha256: str
    run_id: str
    result_id: str
    run_manifest_sha256: str
    encoder_version: str
    experiment_source_commit: str
    reconstruction_implementation_id: str
    reconstruction_evidence_sha256: str
    environment_identity_sha256: str | None
    synthetic_fixture: bool
    reasons: tuple[str, ...]
    notes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.disposition, Step0ReconstructionDisposition):
            raise ContractValidationError("disposition must be Step0ReconstructionDisposition")
        if self.arm not in {"A", "B", "C"}:
            raise ContractValidationError("arm must be A, B, or C")
        if (
            isinstance(self.paired_run_seed, bool)
            or not isinstance(self.paired_run_seed, int)
            or self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS
        ):
            raise ContractValidationError("paired_run_seed is not registered")
        for name in (
            "pre_intervention_state_sha256",
            "pre_intervention_configuration_sha256",
            "post_intervention_state_sha256",
            "post_intervention_configuration_sha256",
            "model_state_sha256",
            "model_configuration_sha256",
            "run_manifest_sha256",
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
        if self.reconstruction_implementation_id != STEP0_RECONSTRUCTION_IMPLEMENTATION_ID:
            raise ContractValidationError(
                "reconstruction_implementation_id mismatch"
            )
        if not isinstance(self.synthetic_fixture, bool):
            raise ContractValidationError("synthetic_fixture must be a boolean")
        if self.disposition is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL:
            if self.synthetic_fixture:
                raise ContractValidationError(
                    "synthetic fixtures cannot claim verified structural step-0 evidence"
                )
            # A and C may share state digests; configuration must still bind arm.
            if (
                self.post_intervention_state_sha256 != self.model_state_sha256
                or self.post_intervention_configuration_sha256
                != self.model_configuration_sha256
            ):
                raise ContractValidationError(
                    "verified evidence model digests disagree with post-intervention"
                )


def _arm_name(arm: str | ArmName) -> ArmName:
    if isinstance(arm, ArmName):
        return arm
    try:
        return ArmName(arm)
    except ValueError as error:
        raise ContractValidationError("arm must be registered A/B/C") from error


def _environment_identity_sha256(environment: Mapping[str, Any]) -> str:
    return sha256_hex(canonical_json_bytes(dict(environment)))


def _seal_evidence_digest(payload: Mapping[str, Any]) -> str:
    return sha256_hex(canonical_json_bytes(dict(payload)))


def _fail_evidence(
    *,
    arm: str,
    paired_run_seed: int,
    reasons: tuple[str, ...],
    notes: tuple[str, ...] = (),
    run_manifest: RunManifest | None = None,
    synthetic_fixture: bool = False,
) -> Step0ReconstructionEvidence:
    placeholder = "0" * 64
    commit = "0" * 40
    run_id = "missing"
    result_id = "missing"
    run_digest = placeholder
    encoder = "missing"
    env_digest = None
    if run_manifest is not None:
        run_id = run_manifest.run_id
        result_id = run_manifest.result_id
        run_digest = run_manifest.run_manifest_sha256
        try:
            commit = require_git_sha(
                "experiment_commit",
                run_manifest.execution_environment["experiment_commit"],
            )
            env_digest = _environment_identity_sha256(run_manifest.execution_environment)
        except (KeyError, ContractValidationError, TypeError):
            commit = "0" * 40
            env_digest = None
    payload = {
        "arm": arm,
        "disposition": Step0ReconstructionDisposition.FAIL.value,
        "paired_run_seed": paired_run_seed,
        "reasons": list(reasons),
        "reconstruction_implementation_id": STEP0_RECONSTRUCTION_IMPLEMENTATION_ID,
        "run_manifest_sha256": run_digest,
        "scope": STEP0_RECONSTRUCTION_SCOPE,
    }
    return Step0ReconstructionEvidence(
        disposition=Step0ReconstructionDisposition.FAIL,
        arm=arm if arm in {"A", "B", "C"} else "A",
        paired_run_seed=(
            paired_run_seed
            if paired_run_seed in REGISTERED_PAIRED_RUN_SEEDS
            else REGISTERED_PAIRED_RUN_SEEDS[0]
        ),
        pre_intervention_state_sha256=placeholder,
        pre_intervention_configuration_sha256=placeholder,
        post_intervention_state_sha256=placeholder,
        post_intervention_configuration_sha256=placeholder,
        model_state_sha256=placeholder,
        model_configuration_sha256=placeholder,
        run_id=run_id,
        result_id=result_id,
        run_manifest_sha256=run_digest,
        encoder_version=encoder,
        experiment_source_commit=commit,
        reconstruction_implementation_id=STEP0_RECONSTRUCTION_IMPLEMENTATION_ID,
        reconstruction_evidence_sha256=_seal_evidence_digest(payload),
        environment_identity_sha256=env_digest,
        synthetic_fixture=synthetic_fixture,
        reasons=reasons,
        notes=notes
        + (
            "FAIL_outranks_MISSING",
            "structural_identity_is_not_scientific_PASS",
        ),
    )


def _missing_evidence(
    *,
    arm: str,
    paired_run_seed: int,
    reasons: tuple[str, ...],
    notes: tuple[str, ...] = (),
    synthetic_fixture: bool = False,
) -> Step0ReconstructionEvidence:
    placeholder = "0" * 64
    payload = {
        "arm": arm,
        "disposition": Step0ReconstructionDisposition.MISSING.value,
        "paired_run_seed": paired_run_seed,
        "reasons": list(reasons),
        "reconstruction_implementation_id": STEP0_RECONSTRUCTION_IMPLEMENTATION_ID,
        "scope": STEP0_RECONSTRUCTION_SCOPE,
    }
    seed = (
        paired_run_seed
        if paired_run_seed in REGISTERED_PAIRED_RUN_SEEDS
        else REGISTERED_PAIRED_RUN_SEEDS[0]
    )
    return Step0ReconstructionEvidence(
        disposition=Step0ReconstructionDisposition.MISSING,
        arm=arm if arm in {"A", "B", "C"} else "A",
        paired_run_seed=seed,
        pre_intervention_state_sha256=placeholder,
        pre_intervention_configuration_sha256=placeholder,
        post_intervention_state_sha256=placeholder,
        post_intervention_configuration_sha256=placeholder,
        model_state_sha256=placeholder,
        model_configuration_sha256=placeholder,
        run_id="missing",
        result_id="missing",
        run_manifest_sha256=placeholder,
        encoder_version="missing",
        experiment_source_commit="0" * 40,
        reconstruction_implementation_id=STEP0_RECONSTRUCTION_IMPLEMENTATION_ID,
        reconstruction_evidence_sha256=_seal_evidence_digest(payload),
        environment_identity_sha256=None,
        synthetic_fixture=synthetic_fixture,
        reasons=reasons,
        notes=notes
        + (
            "MISSING_is_not_PASS",
            "structural_identity_is_not_scientific_PASS",
        ),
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
    # Object-only path must still prove self-digest integrity.
    sealed = serialize_run_manifest(run_manifest)
    round_trip = deserialize_wp4_run_manifest(sealed)
    if round_trip != run_manifest:
        raise ContractValidationError(
            "run_manifest object failed canonical self-digest round-trip"
        )
    return round_trip


def reconstruct_registered_step0_model_identity(
    *,
    arm: str | ArmName,
    paired_run_seed: int,
    run_manifest: RunManifest | None = None,
    run_manifest_bytes: bytes | None = None,
    claimed_model_state_sha256: str | None = None,
    claimed_reconstructed_flag: bool | None = None,
    expected_experiment_commit: str | None = None,
    expected_model_configuration_sha256: str | None = None,
    synthetic_fixture: bool = False,
) -> Step0ReconstructionEvidence:
    """Independently reconstruct registered step-0 identity for one arm/seed.

    Caller-supplied digests or ``claimed_reconstructed_flag=True`` are never
    sufficient proof. Digests are reproduced from ``construct_registered_arms``.
    """

    if synthetic_fixture:
        return _missing_evidence(
            arm=arm.value if isinstance(arm, ArmName) else str(arm),
            paired_run_seed=(
                paired_run_seed
                if isinstance(paired_run_seed, int)
                and not isinstance(paired_run_seed, bool)
                else REGISTERED_PAIRED_RUN_SEEDS[0]
            ),
            reasons=(
                "synthetic_fixture step-0 reconstruction is non-authoritative",
            ),
            synthetic_fixture=True,
        )

    if claimed_reconstructed_flag is True and claimed_model_state_sha256 is not None:
        # Explicitly record that a Boolean claim is ignored as standalone proof.
        boolean_note = (
            "caller-supplied step0_model_state_reconstructed=True is not "
            "standalone reconstruction proof"
        )
    else:
        boolean_note = "independent reconstruction required"

    try:
        arm_name = _arm_name(arm)
    except ContractValidationError as error:
        return _fail_evidence(
            arm="A",
            paired_run_seed=(
                paired_run_seed
                if paired_run_seed in REGISTERED_PAIRED_RUN_SEEDS
                else REGISTERED_PAIRED_RUN_SEEDS[0]
            ),
            reasons=(f"invalid arm: {error}",),
            notes=(boolean_note,),
        )

    if (
        isinstance(paired_run_seed, bool)
        or not isinstance(paired_run_seed, int)
        or paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS
    ):
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=REGISTERED_PAIRED_RUN_SEEDS[0],
            reasons=("paired_run_seed is not registered",),
            notes=(boolean_note,),
        )

    if run_manifest is None and run_manifest_bytes is None:
        return _missing_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=("sealed WP4 run manifest is missing",),
            notes=(boolean_note,),
        )

    try:
        manifest = _load_run_manifest(
            run_manifest=run_manifest,
            run_manifest_bytes=run_manifest_bytes,
        )
    except ContractValidationError as error:
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=(f"WP4 run manifest validation failed: {error}",),
            notes=(boolean_note,),
        )

    if manifest.arm_id != arm_name.value:
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=("requested arm disagrees with sealed run manifest arm_id",),
            notes=(boolean_note,),
            run_manifest=manifest,
        )
    if manifest.paired_run_seed != paired_run_seed:
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=("requested paired seed disagrees with sealed run manifest",),
            notes=(boolean_note,),
            run_manifest=manifest,
        )

    try:
        sealed_commit = require_git_sha(
            "experiment_commit",
            manifest.execution_environment["experiment_commit"],
        )
    except (KeyError, ContractValidationError, TypeError) as error:
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=(f"missing or invalid environment experiment_commit: {error}",),
            notes=(boolean_note,),
            run_manifest=manifest,
        )
    if (
        expected_experiment_commit is not None
        and expected_experiment_commit != sealed_commit
    ):
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=("experiment_commit disagrees with sealed run environment",),
            notes=(boolean_note,),
            run_manifest=manifest,
        )

    try:
        bundle = construct_registered_arms(paired_run_seed)
    except Exception as error:  # noqa: BLE001 - surface as FAIL evidence
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=(f"registered arm construction failed: {error}",),
            notes=(boolean_note,),
            run_manifest=manifest,
        )

    pre = bundle.pre_intervention[arm_name]
    post = bundle.post_intervention[arm_name]
    model = bundle.arm(arm_name).model
    live_post = fingerprint_model(model)
    if live_post != post:
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=("post-intervention fingerprint disagreed with live model",),
            notes=(boolean_note,),
            run_manifest=manifest,
        )

    # Cross-arm invariant: A and C may share state; configs must differ for C.
    arm_a = bundle.arm(ArmName.FULL)
    arm_c = bundle.arm(ArmName.RELATION_EDGES_DISABLED)
    state_a = model_state_sha256(arm_a.model)
    state_c = model_state_sha256(arm_c.model)
    config_a = model_configuration_sha256(arm_a.model)
    config_c = model_configuration_sha256(arm_c.model)
    if state_a != state_c:
        # Registered contract expects equal tensors; mismatch is FAIL.
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=("registered A/C model-state digests unexpectedly disagree",),
            notes=(boolean_note,),
            run_manifest=manifest,
        )
    if config_a == config_c:
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=(
                "arm A/C configuration digests are equal; edge intervention missing",
            ),
            notes=(boolean_note,),
            run_manifest=manifest,
        )

    model_state = post.state_sha256
    model_config = post.configuration_sha256
    if (
        expected_model_configuration_sha256 is not None
        and expected_model_configuration_sha256 != model_config
    ):
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=("model configuration fingerprint disagrees with expected value",),
            notes=(boolean_note,),
            run_manifest=manifest,
        )
    if (
        claimed_model_state_sha256 is not None
        and claimed_model_state_sha256 != model_state
    ):
        return _fail_evidence(
            arm=arm_name.value,
            paired_run_seed=paired_run_seed,
            reasons=(
                "caller-supplied model-state digest disagrees with independent "
                "reconstruction",
            ),
            notes=(boolean_note,),
            run_manifest=manifest,
        )

    encoder = EncoderVersion(
        paired_run_seed=paired_run_seed,
        arm=arm_name,
        completed_updates=0,
        model_state_sha256=model_state,
    ).value
    env_digest = _environment_identity_sha256(manifest.execution_environment)
    payload = {
        "arm": arm_name.value,
        "contract_version": CONTRACT_VERSION,
        "disposition": Step0ReconstructionDisposition.VERIFIED_STRUCTURAL.value,
        "encoder_version": encoder,
        "environment_identity_sha256": env_digest,
        "experiment_source_commit": sealed_commit,
        "model_configuration_sha256": model_config,
        "model_state_sha256": model_state,
        "paired_run_seed": paired_run_seed,
        "post_intervention_configuration_sha256": post.configuration_sha256,
        "post_intervention_state_sha256": post.state_sha256,
        "pre_intervention_configuration_sha256": pre.configuration_sha256,
        "pre_intervention_state_sha256": pre.state_sha256,
        "reconstruction_implementation_id": STEP0_RECONSTRUCTION_IMPLEMENTATION_ID,
        "result_id": manifest.result_id,
        "run_id": manifest.run_id,
        "run_manifest_sha256": manifest.run_manifest_sha256,
        "scope": STEP0_RECONSTRUCTION_SCOPE,
    }
    return Step0ReconstructionEvidence(
        disposition=Step0ReconstructionDisposition.VERIFIED_STRUCTURAL,
        arm=arm_name.value,
        paired_run_seed=paired_run_seed,
        pre_intervention_state_sha256=pre.state_sha256,
        pre_intervention_configuration_sha256=pre.configuration_sha256,
        post_intervention_state_sha256=post.state_sha256,
        post_intervention_configuration_sha256=post.configuration_sha256,
        model_state_sha256=model_state,
        model_configuration_sha256=model_config,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
        run_manifest_sha256=manifest.run_manifest_sha256,
        encoder_version=encoder,
        experiment_source_commit=sealed_commit,
        reconstruction_implementation_id=STEP0_RECONSTRUCTION_IMPLEMENTATION_ID,
        reconstruction_evidence_sha256=_seal_evidence_digest(payload),
        environment_identity_sha256=env_digest,
        synthetic_fixture=False,
        reasons=(),
        notes=(
            boolean_note,
            "A_and_C_may_share_state_digest_but_not_configuration",
            "structural_VERIFIED_is_not_Card4_production_PASS",
            f"contract_version={CONTRACT_VERSION}",
        ),
    )


def apply_step0_reconstruction_to_authoritative_fields(
    evidence: Step0ReconstructionEvidence,
) -> dict[str, Any]:
    """Adapter fields for Card4AuthoritativeSources. Boolean alone is omitted."""

    if evidence.disposition is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL:
        return {
            "step0_model_state_sha256": evidence.model_state_sha256,
            "step0_model_state_reconstructed": True,
            "step0_reconstruction_evidence": evidence,
            "synthetic_step0_compatibility": False,
            "encoder_version": evidence.encoder_version,
            "experiment_commit": evidence.experiment_source_commit,
        }
    return {
        "step0_model_state_sha256": None,
        "step0_model_state_reconstructed": False,
        "step0_reconstruction_evidence": evidence,
        "synthetic_step0_compatibility": False,
    }


def refuse_boolean_only_step0_claim(*, reconstructed_flag: bool) -> None:
    """Explicitly refuse Boolean-only reconstruction claims."""

    if reconstructed_flag:
        raise ContractValidationError(
            "step0_model_state_reconstructed=True is not standalone reconstruction proof"
        )


def independently_verify_step0_reconstruction_evidence(
    evidence: Step0ReconstructionEvidence,
    *,
    run_manifest_bytes: bytes,
) -> Step0ReconstructionEvidence:
    """Re-reproduce step-0 identity from sealed bytes; never trust typed disposition."""

    if not isinstance(evidence, Step0ReconstructionEvidence):
        raise ContractValidationError("step0 reconstruction evidence type mismatch")
    if evidence.disposition is not Step0ReconstructionDisposition.VERIFIED_STRUCTURAL:
        raise ContractValidationError(
            "only VERIFIED_STRUCTURAL step-0 evidence can be independently verified"
        )
    fresh = reconstruct_registered_step0_model_identity(
        arm=evidence.arm,
        paired_run_seed=evidence.paired_run_seed,
        run_manifest_bytes=run_manifest_bytes,
        claimed_model_state_sha256=evidence.model_state_sha256,
        expected_experiment_commit=evidence.experiment_source_commit,
        expected_model_configuration_sha256=evidence.model_configuration_sha256,
        synthetic_fixture=False,
    )
    if fresh.disposition is not Step0ReconstructionDisposition.VERIFIED_STRUCTURAL:
        return fresh
    mismatches: list[str] = []
    for name in (
        "arm",
        "paired_run_seed",
        "pre_intervention_state_sha256",
        "pre_intervention_configuration_sha256",
        "post_intervention_state_sha256",
        "post_intervention_configuration_sha256",
        "model_state_sha256",
        "model_configuration_sha256",
        "run_id",
        "result_id",
        "run_manifest_sha256",
        "encoder_version",
        "experiment_source_commit",
        "reconstruction_implementation_id",
        "reconstruction_evidence_sha256",
        "environment_identity_sha256",
    ):
        if getattr(fresh, name) != getattr(evidence, name):
            mismatches.append(f"step-0 evidence field {name} disagrees with reproduction")
    if mismatches:
        return _fail_evidence(
            arm=evidence.arm,
            paired_run_seed=evidence.paired_run_seed,
            reasons=tuple(mismatches),
            notes=("typed VERIFIED_STRUCTURAL disposition is not standalone proof",),
        )
    return fresh


__all__ = [
    "STEP0_RECONSTRUCTION_IMPLEMENTATION_ID",
    "STEP0_RECONSTRUCTION_SCOPE",
    "Step0ReconstructionDisposition",
    "Step0ReconstructionEvidence",
    "apply_step0_reconstruction_to_authoritative_fields",
    "independently_verify_step0_reconstruction_evidence",
    "reconstruct_registered_step0_model_identity",
    "refuse_boolean_only_step0_claim",
]
