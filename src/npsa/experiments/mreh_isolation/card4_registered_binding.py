"""Authoritative Card 4 run/manifest binding (prospective, non-activating).

A caller-supplied ``Card4IdentityAuthority`` or bare typed object is never
authoritative by itself. Bindings must be derived or verified from sealed WP4
source artifacts and digests. Missing sources yield MISSING, never fabricated
PASS.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping, Sequence

from .analysis_validation import reconstruct_checkpoint_model_state_sha256
from .artifact_validation import require_git_sha, require_sha256
from .batch_stream import TRAIN_EPISODE_COUNT
from .card4_encode_observation import (
    Card4EncodeObservation,
    reconstruct_card4_encode_observation,
)
from .card4_freeze_candidate import (
    CARD4_AUDITED_STEPS,
    CARD4_EXPECTED_BLOCKS_PER_SESSION,
    CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE,
    CARD4_REGISTERED_ARMS,
    CARD4_REQUIRED_STRATUM_COUNT,
    Card4DiagnosticSelection,
    Card4IdentityAuthority,
    select_card4_diagnostic_episodes,
)
from .card4_step0_reconstruction import (
    MISSING_STEP0_PRODUCTION_AUTHORITY,
    MISSING_STEP0_PUBLICATION_REQUIREMENT,
    Step0ReconstructionDisposition,
    Step0ReconstructionEvidence,
    independently_verify_step0_reconstruction_evidence,
    verify_published_step0_reconstruction_evidence_bundle,
)
from .card4_step600_reconstruction import (
    Step600ReconstructionDisposition,
    Step600ReconstructionEvidence,
    independently_verify_step600_reconstruction_evidence,
    reconstruct_registered_step600_checkpoint_identity,
)
from .card4_provisional_evidence import (
    Card4EvidenceState,
    Card4ProvisionalEvidence,
    refuse_correctness_evidence_production_pass_injection,
    reject_production_card4_pass,
)
from .checkpoint import (
    CheckpointMetadata,
    deserialize_checkpoint_metadata,
    validate_checkpoint_bundle,
)
from .manifests import (
    MemorizationSelection,
    build_fixture_manifest,
    deserialize_fixture_manifest,
    select_memorization_episodes,
)
from .runner_config import (
    parse_encoder_version_value,
    validate_encoder_version_value,
    validate_wp4_run_manifest,
)
from .run_provenance import (
    REGISTERED_ARMS,
    RunManifest,
    deserialize_run_manifest,
)
from .schema import (
    ContractValidationError,
    GeneratedEpisode,
    REGISTERED_PAIRED_RUN_SEEDS,
    Split,
)
from .serialization import canonical_json_bytes, sha256_hex
from .validation import DatasetValidationError, validate_episode_contract


REGISTERED_MEMORIZATION_PER_FAMILY = 256
REGISTERED_TRAIN_EPISODE_COUNT = TRAIN_EPISODE_COUNT


class Card4BindingState(str, Enum):
    VERIFIED = "verified"
    MISMATCH = "mismatch"
    MISSING = "missing"


@dataclass(frozen=True)
class Card4AuthoritativeSources:
    """Sealed source artifacts used to derive Card 4 authority values."""

    audited_step: int
    run_manifest: RunManifest | None = None
    run_manifest_bytes: bytes | None = None
    checkpoint: CheckpointMetadata | None = None
    checkpoint_metadata_bytes: bytes | None = None
    checkpoint_bundle_root: Path | None = None
    checkpoint_tensor_allowlist: (
        Mapping[str, tuple[str, str, tuple[int, ...]]] | None
    ) = None
    step0_model_state_sha256: str | None = None
    step0_model_state_reconstructed: bool = False
    step0_reconstruction_evidence: Step0ReconstructionEvidence | None = None
    step0_published_evidence_directory: Path | None = None
    synthetic_step0_compatibility: bool = False
    step600_reconstruction_evidence: Step600ReconstructionEvidence | None = None
    dataset_manifest_sha256: str | None = None
    dataset_manifest_bytes: bytes | None = None
    train_episodes: tuple[GeneratedEpisode, ...] | None = None
    memorization_selection: MemorizationSelection | None = None
    selected_episode: GeneratedEpisode | None = None
    encoder_version: str | None = None
    session_trace_block_ids: tuple[int, ...] | None = None
    provisional_evidence: Card4ProvisionalEvidence | None = None
    encode_observations: tuple[Card4EncodeObservation, ...] | None = None
    experiment_commit: str | None = None

    def __post_init__(self) -> None:
        if self.audited_step not in CARD4_AUDITED_STEPS:
            raise ContractValidationError("audited_step must be 0 or 600")
        if not isinstance(self.step0_model_state_reconstructed, bool):
            raise ContractValidationError(
                "step0_model_state_reconstructed must be a bool"
            )
        if not isinstance(self.synthetic_step0_compatibility, bool):
            raise ContractValidationError(
                "synthetic_step0_compatibility must be a bool"
            )
        if self.step0_reconstruction_evidence is not None and not isinstance(
            self.step0_reconstruction_evidence, Step0ReconstructionEvidence
        ):
            raise ContractValidationError(
                "step0_reconstruction_evidence must be Step0ReconstructionEvidence"
            )
        if self.step0_published_evidence_directory is not None and not isinstance(
            self.step0_published_evidence_directory, Path
        ):
            raise ContractValidationError(
                "step0_published_evidence_directory must be a Path"
            )
        if self.step600_reconstruction_evidence is not None and not isinstance(
            self.step600_reconstruction_evidence, Step600ReconstructionEvidence
        ):
            raise ContractValidationError(
                "step600_reconstruction_evidence must be Step600ReconstructionEvidence"
            )
        if self.step0_model_state_sha256 is not None:
            require_sha256("step0_model_state_sha256", self.step0_model_state_sha256)
        if self.dataset_manifest_sha256 is not None:
            require_sha256("dataset_manifest_sha256", self.dataset_manifest_sha256)
        if self.experiment_commit is not None:
            require_git_sha("experiment_commit", self.experiment_commit)
        if self.run_manifest_bytes is not None and not isinstance(
            self.run_manifest_bytes, (bytes, bytearray)
        ):
            raise ContractValidationError("run_manifest_bytes must be bytes")
        if self.dataset_manifest_bytes is not None and not isinstance(
            self.dataset_manifest_bytes, (bytes, bytearray)
        ):
            raise ContractValidationError("dataset_manifest_bytes must be bytes")
        if self.checkpoint_metadata_bytes is not None and not isinstance(
            self.checkpoint_metadata_bytes, (bytes, bytearray)
        ):
            raise ContractValidationError("checkpoint_metadata_bytes must be bytes")
        if self.checkpoint_bundle_root is not None and not isinstance(
            self.checkpoint_bundle_root, Path
        ):
            raise ContractValidationError("checkpoint_bundle_root must be a Path")
        if self.checkpoint_tensor_allowlist is not None and not isinstance(
            self.checkpoint_tensor_allowlist, Mapping
        ):
            raise ContractValidationError(
                "checkpoint_tensor_allowlist must be a mapping"
            )


@dataclass(frozen=True)
class Card4BindingResult:
    state: Card4BindingState
    reasons: tuple[str, ...]
    derived_authority: Card4IdentityAuthority | None = None
    census_selection: Card4DiagnosticSelection | None = None

    @property
    def evidence_state(self) -> Card4EvidenceState:
        if self.state is Card4BindingState.MISMATCH:
            return Card4EvidenceState.FAIL
        # Structural VERIFIED never unlocks production PASS under inactive contract.
        _ = CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE
        return Card4EvidenceState.MISSING


def assert_registered_card4_census_requirements(
    *,
    train_episodes: Sequence[GeneratedEpisode],
    memorization_selection: MemorizationSelection,
) -> Card4DiagnosticSelection:
    """Require the registered 2048/256×2 projection and report stratum completeness.

    Synthetic unit tests may call the non-registered selector with smaller
    fixtures. Missing strata must map to MISSING overall, never a reduced-census
    PASS on the registered path.
    """

    if len(train_episodes) != REGISTERED_TRAIN_EPISODE_COUNT:
        raise ContractValidationError(
            "registered Card 4 census requires exactly 2048 sealed train episodes"
        )
    if (
        len(memorization_selection.direct_episode_hashes)
        != REGISTERED_MEMORIZATION_PER_FAMILY
        or len(memorization_selection.composition_episode_hashes)
        != REGISTERED_MEMORIZATION_PER_FAMILY
    ):
        raise ContractValidationError(
            "registered Card 4 census requires 256 direct + 256 composition hashes"
        )
    expected = select_memorization_episodes(
        tuple(train_episodes),
        per_family=REGISTERED_MEMORIZATION_PER_FAMILY,
    )
    if memorization_selection != expected:
        raise ContractValidationError(
            "registered memorization selection is not the sealed train projection"
        )
    return select_card4_diagnostic_episodes(
        train_episodes=train_episodes,
        memorization_selection=memorization_selection,
        allow_incomplete_strata=True,
    )


def classify_registered_census_gate(
    selection: Card4DiagnosticSelection,
) -> Card4EvidenceState:
    """Overall registered census gate: incomplete ⇒ MISSING; PASS unreachable."""

    if (
        not selection.complete
        or len(selection.available_strata) != CARD4_REQUIRED_STRATUM_COUNT
        or selection.block_attestation_count != 720
    ):
        return Card4EvidenceState.MISSING
    return Card4EvidenceState.MISSING


def bind_card4_registered_sources(
    sources: Card4AuthoritativeSources,
    *,
    claimed_authority: Card4IdentityAuthority | None = None,
) -> Card4BindingResult:
    """Derive/verify Card 4 identity from sealed WP4 sources; never trust claims alone."""

    # FAIL outranks MISSING: an explicit observer FAIL is never soft-masked.
    if (
        sources.provisional_evidence is not None
        and sources.provisional_evidence.state is Card4EvidenceState.FAIL
    ):
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("provisional observer evidence reports FAIL",),
        )

    reasons: list[str] = []
    if sources.run_manifest_bytes is None:
        reasons.append("sealed run_manifest_bytes are missing")
    if sources.encoder_version is None:
        reasons.append("encoder_version source is missing")
    if sources.session_trace_block_ids is None:
        reasons.append("session_trace_block_ids source is missing")
    if sources.provisional_evidence is None:
        reasons.append("provisional_evidence source is missing")
    if sources.encode_observations is None or len(sources.encode_observations) == 0:
        reasons.append("encode_observations source is missing")
    if sources.dataset_manifest_sha256 is None:
        reasons.append("dataset_manifest_sha256 source is missing")
    if sources.audited_step == 0:
        published_step0: Step0ReconstructionEvidence | None = None
        if sources.step0_published_evidence_directory is not None:
            try:
                published_step0 = (
                    verify_published_step0_reconstruction_evidence_bundle(
                        sources.step0_published_evidence_directory
                    )
                )
            except ContractValidationError as error:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        f"step-0 published evidence verification failed: {error}",
                    ),
                )
            if (
                published_step0.disposition
                is not Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
            ):
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=tuple(published_step0.reasons)
                    or ("step-0 published evidence failed independent reconstruction",),
                )
        step0_evidence = sources.step0_reconstruction_evidence
        if step0_evidence is not None:
            if step0_evidence.disposition is Step0ReconstructionDisposition.FAIL:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=tuple(step0_evidence.reasons)
                    or ("step-0 reconstruction evidence reports FAIL",),
                )
            if step0_evidence.disposition is Step0ReconstructionDisposition.MISSING:
                # Do not let MISSING evidence mask a sealed publication FAIL;
                # publication already verified above when present.
                if published_step0 is None:
                    reasons.append("step-0 reconstruction evidence is MISSING")
            elif (
                step0_evidence.disposition
                is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
            ):
                if sources.step0_model_state_sha256 is None:
                    # Authoritative path may omit the legacy digest field when
                    # verified reconstruction evidence is present.
                    pass
                elif (
                    sources.step0_model_state_sha256
                    != step0_evidence.model_state_sha256
                ):
                    return Card4BindingResult(
                        state=Card4BindingState.MISMATCH,
                        reasons=(
                            "step0_model_state_sha256 disagrees with reconstruction "
                            "evidence",
                        ),
                    )
                if (
                    published_step0 is not None
                    and published_step0.reconstruction_evidence_sha256
                    != step0_evidence.reconstruction_evidence_sha256
                ):
                    return Card4BindingResult(
                        state=Card4BindingState.MISMATCH,
                        reasons=(
                            "step-0 reconstruction evidence disagrees with published "
                            "sealed artifact",
                        ),
                    )
            else:
                reasons.append("step-0 reconstruction evidence disposition is unknown")
        elif published_step0 is not None:
            # Sealed publication alone can supply structural identity for later
            # verification; production PASS remains blocked under 0.1.3-draft.
            pass
        elif sources.synthetic_step0_compatibility:
            # Explicit non-production compatibility path only.
            if sources.step0_model_state_sha256 is None:
                reasons.append("step-0 reconstructible model_state_sha256 is missing")
            elif not sources.step0_model_state_reconstructed:
                reasons.append(
                    "step-0 model_state_sha256 is caller-supplied without "
                    "reconstruction proof"
                )
        elif sources.step0_model_state_reconstructed:
            reasons.append(
                "step0_model_state_reconstructed=True is not standalone "
                "reconstruction proof; provide verified step0_reconstruction_evidence"
            )
        elif sources.step0_model_state_sha256 is not None:
            reasons.append(
                "step-0 model_state_sha256 is caller-supplied without reconstruction proof"
            )
        else:
            reasons.append("step-0 reconstructible model_state_sha256 is missing")
    if sources.audited_step == 600:
        step600_evidence = sources.step600_reconstruction_evidence
        if step600_evidence is not None:
            if (
                step600_evidence.disposition
                is Step600ReconstructionDisposition.FAIL
            ):
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=tuple(step600_evidence.reasons)
                    or ("step-600 reconstruction evidence reports FAIL",),
                )
            if (
                step600_evidence.disposition
                is Step600ReconstructionDisposition.VERIFIED_STRUCTURAL
            ):
                pass
            elif (
                step600_evidence.disposition
                is Step600ReconstructionDisposition.MISSING
            ):
                # Do not let a MISSING evidence object short-circuit sealed
                # checkpoint validation (FAIL ≻ MISSING). Fall through to the
                # raw checkpoint source checks and later bundle verification.
                pass
            else:
                reasons.append(
                    "step-600 reconstruction evidence disposition is unknown"
                )
        if sources.checkpoint_metadata_bytes is None:
            reasons.append("step-600 sealed checkpoint metadata bytes are missing")
        if sources.checkpoint_bundle_root is None:
            reasons.append("step-600 validated checkpoint bundle root is missing")
        if sources.checkpoint_tensor_allowlist is None:
            reasons.append("step-600 checkpoint tensor allowlist is missing")
    if sources.selected_episode is None:
        reasons.append("selected episode source is missing")
    if sources.train_episodes is None or sources.memorization_selection is None:
        reasons.append("sealed train/memorization sources are missing")
    if reasons:
        # FAIL ≻ MISSING: when sealed step-600 checkpoint sources are present,
        # validate them before soft-missing on unrelated incomplete fields.
        if sources.audited_step == 600 and sources.checkpoint_metadata_bytes is not None:
            try:
                _validated_checkpoint_metadata(
                    metadata=sources.checkpoint,
                    metadata_bytes=sources.checkpoint_metadata_bytes,
                )
            except ContractValidationError as error:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(f"checkpoint validation failed: {error}",),
                )
        if (
            sources.audited_step == 600
            and sources.run_manifest_bytes is not None
            and sources.checkpoint_metadata_bytes is not None
            and sources.checkpoint_bundle_root is not None
            and sources.checkpoint_tensor_allowlist is not None
        ):
            probe = reconstruct_registered_step600_checkpoint_identity(
                run_manifest_bytes=bytes(sources.run_manifest_bytes),
                checkpoint_metadata_bytes=bytes(sources.checkpoint_metadata_bytes),
                checkpoint_bundle_root=sources.checkpoint_bundle_root,
                checkpoint_tensor_allowlist=sources.checkpoint_tensor_allowlist,
            )
            if probe.disposition is Step600ReconstructionDisposition.FAIL:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=tuple(probe.reasons)
                    or ("step-600 sealed checkpoint sources failed validation",),
                )
            step600_evidence = sources.step600_reconstruction_evidence
            if (
                step600_evidence is not None
                and step600_evidence.disposition
                is Step600ReconstructionDisposition.VERIFIED_STRUCTURAL
            ):
                try:
                    verified = independently_verify_step600_reconstruction_evidence(
                        step600_evidence,
                        run_manifest_bytes=bytes(sources.run_manifest_bytes),
                        checkpoint_metadata_bytes=bytes(
                            sources.checkpoint_metadata_bytes
                        ),
                        checkpoint_bundle_root=sources.checkpoint_bundle_root,
                        checkpoint_tensor_allowlist=(
                            sources.checkpoint_tensor_allowlist
                        ),
                    )
                except ContractValidationError as error:
                    return Card4BindingResult(
                        state=Card4BindingState.MISMATCH,
                        reasons=(
                            f"step-600 independent verification failed: {error}",
                        ),
                    )
                if (
                    verified.disposition
                    is not Step600ReconstructionDisposition.VERIFIED_STRUCTURAL
                ):
                    return Card4BindingResult(
                        state=Card4BindingState.MISMATCH,
                        reasons=tuple(verified.reasons)
                        or (
                            "step-600 evidence failed independent reconstruction",
                        ),
                    )
        return Card4BindingResult(
            state=Card4BindingState.MISSING,
            reasons=tuple(reasons),
        )

    try:
        run = _validated_wp4_run_manifest(
            manifest=sources.run_manifest,
            manifest_bytes=sources.run_manifest_bytes,
        )
    except ContractValidationError as error:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(f"WP4 run manifest validation failed: {error}",),
        )

    environment = run.execution_environment
    try:
        sealed_commit = require_git_sha(
            "WP4 execution_environment experiment_commit",
            environment["experiment_commit"],
        )
        sealed_study_id = environment["study_id"]
    except (KeyError, ContractValidationError, TypeError) as error:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(f"WP4 execution_environment identity invalid: {error}",),
        )
    if not isinstance(sealed_study_id, str) or not sealed_study_id:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("WP4 execution_environment study_id is invalid",),
        )
    if sources.experiment_commit is not None and sources.experiment_commit != sealed_commit:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("experiment_commit disagrees with WP4 execution_environment",),
        )

    encoder_version = sources.encoder_version
    session_trace_block_ids = sources.session_trace_block_ids
    evidence = sources.provisional_evidence
    encode_observations = sources.encode_observations
    selected_episode = sources.selected_episode
    train_episodes = sources.train_episodes
    memorization_selection = sources.memorization_selection
    assert encoder_version is not None
    assert session_trace_block_ids is not None
    assert evidence is not None
    assert encode_observations is not None
    assert selected_episode is not None
    assert train_episodes is not None
    assert memorization_selection is not None
    assert sources.dataset_manifest_sha256 is not None

    if run.arm_id not in REGISTERED_ARMS or run.arm_id not in CARD4_REGISTERED_ARMS:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("arm is not a registered Card 4 arm",),
        )
    if run.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("paired_run_seed is not one of the ten registered seeds",),
        )
    if sources.dataset_manifest_sha256 != run.dataset_manifest_sha256:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("dataset_manifest_sha256 disagrees with run manifest",),
        )

    try:
        validate_encoder_version_value(
            encoder_version,
            paired_run_seed=run.paired_run_seed,
            arm=run.arm_id,
            completed_updates=sources.audited_step,
        )
        _, _, _, encoder_state = parse_encoder_version_value(encoder_version)
    except ContractValidationError as error:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(f"encoder version mismatch: {error}",),
        )

    if sources.audited_step == 0:
        step0_evidence = sources.step0_reconstruction_evidence
        verified: Step0ReconstructionEvidence | None = None
        if sources.step0_published_evidence_directory is not None:
            try:
                verified = verify_published_step0_reconstruction_evidence_bundle(
                    sources.step0_published_evidence_directory
                )
            except ContractValidationError as error:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        f"step-0 published evidence verification failed: {error}",
                    ),
                )
            if (
                verified.disposition
                is not Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
            ):
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=tuple(verified.reasons)
                    or ("step-0 published evidence failed independent reconstruction",),
                )
            if (
                step0_evidence is not None
                and step0_evidence.disposition
                is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
            ):
                if sources.run_manifest_bytes is None:
                    return Card4BindingResult(
                        state=Card4BindingState.MISSING,
                        reasons=(
                            "authoritative step-0 verification requires sealed "
                            "run_manifest_bytes",
                        ),
                    )
                try:
                    object_verified = independently_verify_step0_reconstruction_evidence(
                        step0_evidence,
                        run_manifest_bytes=bytes(sources.run_manifest_bytes),
                    )
                except ContractValidationError as error:
                    return Card4BindingResult(
                        state=Card4BindingState.MISMATCH,
                        reasons=(
                            f"step-0 independent verification failed: {error}",
                        ),
                    )
                if (
                    object_verified.disposition
                    is not Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
                    or object_verified.reconstruction_evidence_sha256
                    != verified.reconstruction_evidence_sha256
                ):
                    return Card4BindingResult(
                        state=Card4BindingState.MISMATCH,
                        reasons=(
                            "step-0 reconstruction evidence disagrees with published "
                            "sealed artifact",
                        ),
                    )
        elif (
            step0_evidence is not None
            and step0_evidence.disposition
            is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
        ):
            if sources.run_manifest_bytes is None:
                return Card4BindingResult(
                    state=Card4BindingState.MISSING,
                    reasons=(
                        "authoritative step-0 verification requires sealed "
                        "run_manifest_bytes",
                    ),
                )
            try:
                verified = independently_verify_step0_reconstruction_evidence(
                    step0_evidence,
                    run_manifest_bytes=bytes(sources.run_manifest_bytes),
                )
            except ContractValidationError as error:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(f"step-0 independent verification failed: {error}",),
                )
            if (
                verified.disposition
                is not Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
            ):
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=tuple(verified.reasons)
                    or ("step-0 evidence failed independent reconstruction",),
                )
        if verified is not None:
            model_state = verified.model_state_sha256
            if verified.arm != run.arm_id:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=("step-0 reconstruction arm disagrees with run manifest",),
                )
            if verified.paired_run_seed != run.paired_run_seed:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "step-0 reconstruction paired seed disagrees with run manifest",
                    ),
                )
            if verified.run_manifest_sha256 != run.run_manifest_sha256:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "step-0 reconstruction run_manifest_sha256 disagrees with "
                        "sealed run",
                    ),
                )
            if verified.experiment_source_commit != sealed_commit:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "step-0 reconstruction commit disagrees with sealed environment",
                    ),
                )
            if verified.encoder_version != encoder_version:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "step-0 reconstruction encoder_version disagrees with observed "
                        "encoder",
                    ),
                )
        else:
            assert sources.step0_model_state_sha256 is not None
            model_state = sources.step0_model_state_sha256
            if not sources.synthetic_step0_compatibility:
                return Card4BindingResult(
                    state=Card4BindingState.MISSING,
                    reasons=(
                        "authoritative step-0 path requires verified reconstruction "
                        "evidence",
                    ),
                )
        if encoder_state != model_state:
            return Card4BindingResult(
                state=Card4BindingState.MISMATCH,
                reasons=(
                    "step-0 encoder state disagrees with reconstructible model state",
                ),
            )
    else:
        assert sources.checkpoint_bundle_root is not None
        assert sources.checkpoint_tensor_allowlist is not None
        assert sources.checkpoint_metadata_bytes is not None
        try:
            sealed_checkpoint = _validated_checkpoint_metadata(
                metadata=sources.checkpoint,
                metadata_bytes=sources.checkpoint_metadata_bytes,
            )
        except ContractValidationError as error:
            return Card4BindingResult(
                state=Card4BindingState.MISMATCH,
                reasons=(f"checkpoint validation failed: {error}",),
            )
        step600_evidence = sources.step600_reconstruction_evidence
        if (
            step600_evidence is not None
            and step600_evidence.disposition
            is Step600ReconstructionDisposition.VERIFIED_STRUCTURAL
        ):
            if sources.run_manifest_bytes is None:
                return Card4BindingResult(
                    state=Card4BindingState.MISSING,
                    reasons=(
                        "authoritative step-600 verification requires sealed "
                        "run_manifest_bytes",
                    ),
                )
            try:
                verified = independently_verify_step600_reconstruction_evidence(
                    step600_evidence,
                    run_manifest_bytes=bytes(sources.run_manifest_bytes),
                    checkpoint_metadata_bytes=bytes(sources.checkpoint_metadata_bytes),
                    checkpoint_bundle_root=sources.checkpoint_bundle_root,
                    checkpoint_tensor_allowlist=sources.checkpoint_tensor_allowlist,
                )
            except ContractValidationError as error:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(f"step-600 independent verification failed: {error}",),
                )
            if (
                verified.disposition
                is not Step600ReconstructionDisposition.VERIFIED_STRUCTURAL
            ):
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=tuple(verified.reasons)
                    or ("step-600 evidence failed independent reconstruction",),
                )
            if (
                verified.arm != run.arm_id
                or verified.paired_run_seed != run.paired_run_seed
            ):
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "step-600 reconstruction arm/seed disagree with run manifest",
                    ),
                )
            if (
                verified.run_id != run.run_id
                or verified.result_id != run.result_id
                or verified.run_manifest_sha256 != run.run_manifest_sha256
            ):
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "step-600 reconstruction run identity disagrees with sealed run",
                    ),
                )
            if verified.experiment_source_commit != sealed_commit:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "step-600 reconstruction commit disagrees with sealed environment",
                    ),
                )
            if verified.encoder_version != encoder_version:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "step-600 reconstruction encoder_version disagrees with observed "
                        "encoder",
                    ),
                )
            if verified.model_state_sha256 != encoder_state:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "step-600 reconstructed model state disagrees with encoder "
                        "version",
                    ),
                )
            if (
                verified.model_state_sha256 != sealed_checkpoint.model_state_sha256
                or verified.encoder_version != sealed_checkpoint.encoder_version
                or verified.checkpoint_metadata_sha256
                != sealed_checkpoint.checkpoint_metadata_sha256
            ):
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "step-600 reconstruction disagrees with sealed checkpoint "
                        "metadata",
                    ),
                )
            model_state = verified.model_state_sha256
        else:
            checkpoint = sealed_checkpoint
            if (
                checkpoint.paired_run_seed != run.paired_run_seed
                or checkpoint.arm != run.arm_id
            ):
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=("checkpoint arm/seed disagree with run manifest",),
                )
            if checkpoint.run_id != run.run_id or checkpoint.result_id != run.result_id:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=("checkpoint run/result identity disagrees with run manifest",),
                )
            if checkpoint.model_state_sha256 != encoder_state:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=("checkpoint model state disagrees with encoder version",),
                )
            if checkpoint.encoder_version != encoder_version:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=("checkpoint encoder_version disagrees with observed encoder",),
                )
            try:
                bundled = validate_checkpoint_bundle(
                    root=sources.checkpoint_bundle_root,
                    metadata_bytes=bytes(sources.checkpoint_metadata_bytes),
                    allowlist=sources.checkpoint_tensor_allowlist,
                )
            except ContractValidationError as error:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(f"checkpoint bundle validation failed: {error}",),
                )
            if bundled != checkpoint:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "checkpoint metadata disagrees with validated tensor bundle",
                    ),
                )
            try:
                reconstructed_state = reconstruct_checkpoint_model_state_sha256(
                    checkpoint
                )
            except ContractValidationError as error:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(f"checkpoint model-state reconstruction failed: {error}",),
                )
            if reconstructed_state != checkpoint.model_state_sha256:
                return Card4BindingResult(
                    state=Card4BindingState.MISMATCH,
                    reasons=(
                        "checkpoint model_state_sha256 disagrees with reconstructed "
                        "tensor digest",
                    ),
                )
            model_state = reconstructed_state

    try:
        validate_episode_contract(selected_episode)
    except DatasetValidationError as error:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(f"selected episode failed sealed validation: {error}",),
        )
    if selected_episode.spec.split is not Split.TRAIN:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("selected episode source_split is not train",),
        )
    train_by_hash = {
        episode.hashes.episode_sha256: episode for episode in train_episodes
    }
    selected_hash = selected_episode.hashes.episode_sha256
    if selected_hash not in train_by_hash:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("selected episode is absent from sealed train episodes",),
        )
    if (
        train_by_hash[selected_hash].hashes != selected_episode.hashes
        or train_by_hash[selected_hash].spec != selected_episode.spec
    ):
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("selected episode disagrees with sealed train episode identity",),
        )
    if selected_hash not in memorization_selection.episode_hashes:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("selected episode is absent from sealed memorization selection",),
        )

    dataset_bind = _bind_train_corpus_to_dataset_manifest(
        train_episodes=train_episodes,
        dataset_manifest_sha256=sources.dataset_manifest_sha256,
        dataset_manifest_bytes=sources.dataset_manifest_bytes,
    )
    if dataset_bind is not None:
        return dataset_bind

    try:
        trace_blocks = _exact_trace_block_ids(session_trace_block_ids)
    except ContractValidationError as error:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(f"session trace block ids invalid: {error}",),
        )
    if trace_blocks != CARD4_EXPECTED_BLOCKS_PER_SESSION:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("session trace block ids are not the registered (0,1,2)",),
        )

    if evidence.state is Card4EvidenceState.MISSING:
        return Card4BindingResult(
            state=Card4BindingState.MISSING,
            reasons=("provisional observer evidence is MISSING",),
        )
    if evidence.study_id is None or not evidence.study_id:
        return Card4BindingResult(
            state=Card4BindingState.MISSING,
            reasons=("provisional evidence study_id is missing",),
        )
    if evidence.study_id != sealed_study_id:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("provisional evidence study_id disagrees with WP4 execution_environment",),
        )
    if evidence.encoder_version != encoder_version:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("provisional evidence encoder_version disagrees",),
        )
    if evidence.arm is None:
        return Card4BindingResult(
            state=Card4BindingState.MISSING,
            reasons=("provisional evidence arm is missing",),
        )
    if evidence.arm != run.arm_id:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("provisional evidence arm disagrees with run manifest",),
        )
    if evidence.paired_run_seed is None:
        return Card4BindingResult(
            state=Card4BindingState.MISSING,
            reasons=("provisional evidence paired_run_seed is missing",),
        )
    if evidence.paired_run_seed != run.paired_run_seed:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("provisional evidence seed disagrees with run manifest",),
        )
    if evidence.model_state_sha256 is None:
        return Card4BindingResult(
            state=Card4BindingState.MISSING,
            reasons=("provisional evidence model_state_sha256 is missing",),
        )
    if evidence.model_state_sha256 != model_state:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(
                "provisional evidence model_state disagrees with authoritative state",
            ),
        )
    try:
        reject_production_card4_pass(evidence)
    except ContractValidationError as error:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(f"production PASS firewall tripped: {error}",),
        )

    encode_result = _bind_encode_observations_to_attestations(
        encode_observations=encode_observations,
        evidence=evidence,
        encoder_version=encoder_version,
        model_state=model_state,
    )
    if encode_result is not None:
        return encode_result

    try:
        census = assert_registered_card4_census_requirements(
            train_episodes=train_episodes,
            memorization_selection=memorization_selection,
        )
    except ContractValidationError as error:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(f"registered census input invalid: {error}",),
        )
    if not census.complete:
        return Card4BindingResult(
            state=Card4BindingState.MISSING,
            reasons=("required Card 4 strata are incomplete; overall gate is MISSING",),
            census_selection=census,
        )
    census_hashes = {item.episode_sha256 for item in census.episodes}
    if selected_hash not in census_hashes:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("selected episode is not one of the Card 4 census strata winners",),
        )

    derived = Card4IdentityAuthority(
        study_id=sealed_study_id,
        session_id=evidence.session_id,
        encoder_version=encoder_version,
        model_state_sha256=model_state,
        experiment_commit=sealed_commit,
        expected_block_indices=CARD4_EXPECTED_BLOCKS_PER_SESSION,
    )

    if claimed_authority is not None and claimed_authority != derived:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("caller Card4IdentityAuthority disagrees with sealed sources",),
            derived_authority=derived,
            census_selection=census,
        )

    # Under 0.1.3-draft, independently verified step-0 structural identity still
    # does not unlock Card4BindingState.VERIFIED / production PASS.
    if sources.audited_step == 0:
        return Card4BindingResult(
            state=Card4BindingState.MISSING,
            reasons=(classify_step0_terminal_missing_reason(sources),),
            derived_authority=derived,
            census_selection=census,
        )

    return Card4BindingResult(
        state=Card4BindingState.VERIFIED,
        reasons=(),
        derived_authority=derived,
        census_selection=census,
    )


def classify_step0_terminal_missing_reason(sources: Card4AuthoritativeSources) -> str:
    """Behaviorally distinguish authoritative / synthetic / unsupported step-0 modes.

    Always returns a MISSING-class reason under 0.1.3-draft; never unlocks PASS.
    """

    if sources.audited_step != 0:
        raise ContractValidationError(
            "step-0 terminal reason classification requires audited_step=0"
        )
    published_verified = False
    if sources.step0_published_evidence_directory is not None:
        try:
            published = verify_published_step0_reconstruction_evidence_bundle(
                sources.step0_published_evidence_directory
            )
            published_verified = (
                published.disposition
                is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
            )
        except ContractValidationError:
            published_verified = False
    if published_verified and not sources.synthetic_step0_compatibility:
        return (
            "step-0 sealed reconstruction publication independently verified; "
            + MISSING_STEP0_PRODUCTION_AUTHORITY
        )
    if (
        sources.step0_reconstruction_evidence is not None
        and sources.step0_reconstruction_evidence.disposition
        is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
        and not sources.synthetic_step0_compatibility
    ):
        return (
            "step-0 structural model identity independently verified; "
            "Card4BindingState.VERIFIED remains unavailable under 0.1.3-draft "
            "pending sealed reconstruction publication artifact "
            f"({MISSING_STEP0_PUBLICATION_REQUIREMENT})"
        )
    if sources.synthetic_step0_compatibility:
        return (
            "synthetic step-0 compatibility path is non-authoritative under "
            "0.1.3-draft"
        )
    if sources.step0_model_state_reconstructed:
        return (
            "step0_model_state_reconstructed=True is not standalone "
            "reconstruction proof; provide verified step0_reconstruction_evidence"
        )
    return "step-0 authoritative binding remains MISSING under 0.1.3-draft"


def assert_production_pass_still_blocked() -> None:
    refuse_correctness_evidence_production_pass_injection()


def _validated_wp4_run_manifest(
    *,
    manifest: RunManifest | None,
    manifest_bytes: bytes | None,
) -> RunManifest:
    if manifest_bytes is None:
        raise ContractValidationError(
            "sealed run_manifest_bytes are required for authenticated WP4 binding"
        )
    sealed = deserialize_run_manifest(bytes(manifest_bytes))
    validate_wp4_run_manifest(sealed)
    if manifest is not None and manifest != sealed:
        raise ContractValidationError(
            "run_manifest object disagrees with sealed run_manifest_bytes"
        )
    return sealed


def _validated_checkpoint_metadata(
    *,
    metadata: CheckpointMetadata | None,
    metadata_bytes: bytes | None,
) -> CheckpointMetadata:
    if metadata_bytes is None:
        raise ContractValidationError(
            "checkpoint metadata bytes are required for authenticated step-600 binding"
        )
    sealed = deserialize_checkpoint_metadata(bytes(metadata_bytes))
    if metadata is not None and metadata != sealed:
        raise ContractValidationError(
            "checkpoint object disagrees with sealed checkpoint metadata bytes"
        )
    return sealed


def _bind_train_corpus_to_dataset_manifest(
    *,
    train_episodes: tuple[GeneratedEpisode, ...],
    dataset_manifest_sha256: str,
    dataset_manifest_bytes: bytes | None,
) -> Card4BindingResult | None:
    train_hashes = tuple(
        episode.hashes.episode_sha256 for episode in train_episodes
    )
    if dataset_manifest_bytes is not None:
        try:
            sealed = deserialize_fixture_manifest(bytes(dataset_manifest_bytes))
        except ContractValidationError as error:
            return Card4BindingResult(
                state=Card4BindingState.MISMATCH,
                reasons=(f"dataset manifest bytes failed verification: {error}",),
            )
        if sealed.dataset_manifest_sha256 != dataset_manifest_sha256:
            return Card4BindingResult(
                state=Card4BindingState.MISMATCH,
                reasons=(
                    "dataset_manifest_bytes digest disagrees with dataset_manifest_sha256",
                ),
            )
        sealed_train = tuple(
            episode.hashes.episode_sha256
            for episode in sealed.episodes
            if episode.spec.split is Split.TRAIN
        )
        if sealed_train != train_hashes:
            return Card4BindingResult(
                state=Card4BindingState.MISMATCH,
                reasons=(
                    "train episode hashes disagree with sealed dataset manifest projection",
                ),
            )
        return None
    try:
        rebuilt = build_fixture_manifest(train_episodes)
    except ContractValidationError:
        return Card4BindingResult(
            state=Card4BindingState.MISSING,
            reasons=(
                "sealed dataset_manifest_bytes are required for non-fixture train corpora",
            ),
        )
    if rebuilt.dataset_manifest_sha256 != dataset_manifest_sha256:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(
                "train corpus rebuild disagrees with claimed dataset_manifest_sha256",
            ),
        )
    return None


def _bind_encode_observations_to_attestations(
    *,
    encode_observations: tuple[Card4EncodeObservation, ...],
    evidence: Card4ProvisionalEvidence,
    encoder_version: str,
    model_state: str,
) -> Card4BindingResult | None:
    expected_blocks = CARD4_EXPECTED_BLOCKS_PER_SESSION
    if len(encode_observations) != len(expected_blocks):
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(
                "encode observation count disagrees with registered three-block session",
            ),
        )
    if len(evidence.blocks) != len(expected_blocks):
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=(
                "provisional evidence block count disagrees with registered three-block session",
            ),
        )
    attestation_by_index = {block.block_index: block for block in evidence.blocks}
    observed_indices = sorted(item.block_index for item in encode_observations)
    if tuple(observed_indices) != expected_blocks:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=("encode observation block indices are not exactly (0,1,2)",),
        )

    mismatch_reasons: list[str] = []
    missing_reasons: list[str] = []
    for observation in encode_observations:
        try:
            reconstruct_card4_encode_observation(observation.primitive())
        except ContractValidationError as error:
            mismatch_reasons.append(
                f"encode observation digest reconstruction failed: {error}"
            )
            continue
        block = attestation_by_index.get(observation.block_index)
        if block is None:
            mismatch_reasons.append(
                "encode observation block missing from provisional evidence"
            )
            continue
        if observation.session_id != evidence.session_id:
            mismatch_reasons.append(
                "encode observation session_id disagrees with evidence"
            )
        if observation.encoder_version != encoder_version:
            mismatch_reasons.append("encode observation encoder_version disagrees")
        if observation.encoder_version != evidence.encoder_version:
            mismatch_reasons.append(
                "encode observation encoder_version disagrees with provisional evidence"
            )
        if not (
            observation.encode_input_is_pre_fusion
            and observation.encode_input_is_not_fused
        ):
            mismatch_reasons.append(
                "encode observation is not sealed pre_fusion/not-fused"
            )
        expected_attestation = sha256_hex(canonical_json_bytes(block.primitive()))
        if observation.block_attestation_payload_sha256 != expected_attestation:
            mismatch_reasons.append(
                "encode observation attestation link disagrees with evidence block"
            )
        if (
            observation.prepare_snapshot_payload_sha256
            != block.prepare_snapshot_payload_sha256
        ):
            mismatch_reasons.append(
                "encode observation prepare digest disagrees with block attestation"
            )
        if observation.published_store_version != block.published_store_version:
            mismatch_reasons.append(
                "encode observation published_store_version disagrees with attestation"
            )
        if observation.model_state_sha256 is None:
            missing_reasons.append("encode observation model_state_sha256 is missing")
        elif observation.model_state_sha256 != model_state:
            mismatch_reasons.append(
                "encode observation model_state disagrees with authoritative state"
            )
    if mismatch_reasons:
        return Card4BindingResult(
            state=Card4BindingState.MISMATCH,
            reasons=tuple(dict.fromkeys(mismatch_reasons)),
        )
    if missing_reasons:
        return Card4BindingResult(
            state=Card4BindingState.MISSING,
            reasons=tuple(dict.fromkeys(missing_reasons)),
        )
    return None


def _exact_trace_block_ids(values: Sequence[object]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ContractValidationError(
            "session_trace_block_ids must be a sequence of exact integers"
        )
    result: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ContractValidationError(
                "session_trace_block_ids must contain exact nonnegative integers"
            )
        result.append(value)
    return tuple(result)


__all__ = [
    "REGISTERED_MEMORIZATION_PER_FAMILY",
    "REGISTERED_TRAIN_EPISODE_COUNT",
    "Card4AuthoritativeSources",
    "Card4BindingResult",
    "Card4BindingState",
    "assert_production_pass_still_blocked",
    "assert_registered_card4_census_requirements",
    "bind_card4_registered_sources",
    "classify_registered_census_gate",
    "classify_step0_terminal_missing_reason",
]
