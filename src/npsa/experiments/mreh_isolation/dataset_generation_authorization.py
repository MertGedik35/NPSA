"""Prospective registered-dataset-generation authorization candidate (NOT ACTIVATED).

Status
------
* PROSPECTIVE candidate schema under active contract ``0.1.3-draft``.
* Does **not** activate a dataset-generation authorization policy.
* Does **not** enable ``generate_and_publish_registered_dataset``.
* Does **not** promote ``ExecutionAuthorization.reviewed`` or caller machine roles
  into scientific dataset-generation authority.
* Cryptographic digest integrity is distinct from authorization authenticity.

Trust assumptions (explicit)
----------------------------
1. ``0.1.3-draft`` does not define a normative dataset-generation authorization
   schema or trusted approval procedure.
2. A self-consistent SHA-256 over candidate fields proves only byte integrity of
   that candidate object, not that a GO decision exists or was approved.
3. Official §7.2 preflight PASS evidence and a frozen experiment-environment
   identity must be cross-checked against sealed artifacts; a claimed PASS string
   or digest is not independent proof.
4. A trusted approval source / trust-anchor integration (for example an approved
   GO ledger binding) is **missing** and must be separately decided before any
   future activation.
5. Until that normative decision and activation occur,
   ``authorized_for_registered_generation`` remains permanently false here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from .artifact_validation import (
    decode_canonical_json,
    normalized_relative_path,
    require_git_sha,
    require_sha256,
)
from .manifests import REGISTERED_DATASET_SEED
from .runner_config import CONTRACT_VERSION, ExecutionAuthorization
from .schema import GENERATOR_VERSION, ContractValidationError
from .serialization import canonical_json_bytes, sha256_hex


DATASET_GENERATION_AUTHORIZATION_CANDIDATE_SCHEMA = (
    "npsa-g0-mreh-dataset-generation-authorization-candidate-v1"
)
DATASET_GENERATION_AUTHORIZATION_STATUS = "PROSPECTIVE_NOT_ACTIVATED"
DATASET_GENERATION_AUTHORIZATION_NORMATIVE_ACTIVE = False
DATASET_GENERATION_PERMITTED_OPERATION = (
    "registered-scientific-dataset-generation"
)
DATASET_GENERATION_SCIENTIFIC_POLICY_ID = (
    "g0-mreh-isolation-h1-conditional-card-a-c3-0.1.3-draft"
)
DATASET_GENERATION_GO_SCOPE = (
    "publish-registered-g0-mreh-dataset-bodies-and-identity-only"
)

MISSING_TRUSTED_APPROVAL_REQUIREMENT = (
    "trusted dataset-generation GO approval source / trust-anchor integration is "
    "not defined or activated under contract 0.1.3-draft; digest-valid candidates "
    "are not scientific authorizations"
)


class DatasetGenerationAuthorizationDisposition(str, Enum):
    """Fail-closed verification dispositions; none authorize generation."""

    STRUCTURALLY_VALID_NOT_AUTHORIZED = "structurally_valid_not_authorized"
    INVALID = "invalid"
    MISSING_AUTHORITY = "missing_authority"
    REJECTED = "rejected"


class DatasetGenerationMissingAuthorityReason(str, Enum):
    CONTRACT_SCHEMA_NOT_NORMATIVE = (
        "contract_0_1_3_draft_has_no_normative_dataset_generation_auth_schema"
    )
    NORMATIVE_ACTIVATION_FALSE = "normative_activation_false"
    TRUSTED_APPROVAL_SOURCE_NOT_INTEGRATED = (
        "trusted_approval_source_not_integrated"
    )
    GO_DECISION_UNVERIFIED = "go_decision_unverified_against_trust_anchor"
    PREFLIGHT_EVIDENCE_UNVERIFIED = "official_preflight_evidence_unverified"
    CLAIMED_PREFLIGHT_PASS_NOT_AUTHORITATIVE = (
        "claimed_preflight_pass_is_not_authoritative"
    )


class DatasetGenerationRejectionReason(str, Enum):
    MISSING_GO_DECISION = "missing_go_decision"
    WRONG_CONTRACT_VERSION = "wrong_contract_version"
    WRONG_EXPERIMENT_COMMIT = "wrong_experiment_commit"
    WRONG_DATASET_SEED = "wrong_dataset_seed"
    WRONG_GENERATOR_VERSION = "wrong_generator_version"
    MISSING_PREFLIGHT_EVIDENCE = "missing_preflight_evidence"
    FABRICATED_PREFLIGHT_PASS = "fabricated_preflight_pass"
    ENVIRONMENT_IDENTITY_MISMATCH = "environment_identity_mismatch"
    ARTIFACT_DESTINATION_MISMATCH = "artifact_destination_mismatch"
    MODIFIED_AUTHORIZATION_BYTES = "modified_authorization_bytes"
    REPLAY_FOR_DIFFERENT_DATASET = "replay_for_different_dataset"
    CONTRADICTORY_IDENTITY = "contradictory_identity"
    REPOSITORY_NOT_CLEAN = "repository_not_clean"
    REVOKED = "revoked"
    WRONG_PERMITTED_OPERATION = "wrong_permitted_operation"
    WRONG_SCHEMA_OR_STATUS = "wrong_schema_or_status"
    EXECUTION_AUTHORIZATION_NOT_SUFFICIENT = (
        "execution_authorization_not_dataset_generation_authority"
    )


@dataclass(frozen=True)
class DatasetGenerationAuthorizationCandidate:
    """Typed prospective authorization record. Structurally valid ≠ approved."""

    schema: str
    status: str
    contract_version: str
    scientific_policy_id: str
    go_decision_id: str
    go_decision_authority: str
    go_decision_provenance_sha256: str
    experiment_source_commit: str
    repository_clean: bool
    dataset_seed: int
    generator_version: str
    approved_artifact_destination: str
    official_preflight_evidence_sha256: str
    official_preflight_result_claimed: str
    experiment_environment_identity_sha256: str
    permitted_operation: str
    go_scope: str
    bound_dataset_plan_digest_sha256: str
    supersedes_authorization_sha256: str | None
    revoked: bool
    authorization_record_sha256: str

    def payload_without_hash(self) -> dict[str, object]:
        return {
            "approved_artifact_destination": self.approved_artifact_destination,
            "bound_dataset_plan_digest_sha256": self.bound_dataset_plan_digest_sha256,
            "contract_version": self.contract_version,
            "dataset_seed": self.dataset_seed,
            "experiment_environment_identity_sha256": (
                self.experiment_environment_identity_sha256
            ),
            "experiment_source_commit": self.experiment_source_commit,
            "generator_version": self.generator_version,
            "go_decision_authority": self.go_decision_authority,
            "go_decision_id": self.go_decision_id,
            "go_decision_provenance_sha256": self.go_decision_provenance_sha256,
            "go_scope": self.go_scope,
            "official_preflight_evidence_sha256": (
                self.official_preflight_evidence_sha256
            ),
            "official_preflight_result_claimed": (
                self.official_preflight_result_claimed
            ),
            "permitted_operation": self.permitted_operation,
            "repository_clean": self.repository_clean,
            "revoked": self.revoked,
            "schema": self.schema,
            "scientific_policy_id": self.scientific_policy_id,
            "status": self.status,
            "supersedes_authorization_sha256": self.supersedes_authorization_sha256,
        }

    def __post_init__(self) -> None:
        validate_dataset_generation_authorization_fields(self)


@dataclass(frozen=True)
class DatasetGenerationAuthorizationCrossRefs:
    """Expected bindings for cross-reference checks (never a trust anchor)."""

    expected_contract_version: str = CONTRACT_VERSION
    expected_scientific_policy_id: str = DATASET_GENERATION_SCIENTIFIC_POLICY_ID
    expected_experiment_source_commit: str | None = None
    expected_dataset_seed: int = REGISTERED_DATASET_SEED
    expected_generator_version: str = GENERATOR_VERSION
    expected_artifact_destination: str | None = None
    expected_environment_identity_sha256: str | None = None
    expected_bound_dataset_plan_digest_sha256: str | None = None
    verified_official_preflight_pass: bool = False
    trusted_approval_source_present: bool = False

    def __post_init__(self) -> None:
        if self.expected_experiment_source_commit is not None:
            require_git_sha(
                "expected_experiment_source_commit",
                self.expected_experiment_source_commit,
            )
        if self.expected_environment_identity_sha256 is not None:
            require_sha256(
                "expected_environment_identity_sha256",
                self.expected_environment_identity_sha256,
            )
        if self.expected_bound_dataset_plan_digest_sha256 is not None:
            require_sha256(
                "expected_bound_dataset_plan_digest_sha256",
                self.expected_bound_dataset_plan_digest_sha256,
            )
        if self.expected_artifact_destination is not None:
            normalized_relative_path(
                "expected_artifact_destination",
                self.expected_artifact_destination,
            )
        if not isinstance(self.verified_official_preflight_pass, bool):
            raise ContractValidationError(
                "verified_official_preflight_pass must be a boolean"
            )
        if not isinstance(self.trusted_approval_source_present, bool):
            raise ContractValidationError(
                "trusted_approval_source_present must be a boolean"
            )
        # Callers cannot self-assert trust under the inactive candidate.
        if self.trusted_approval_source_present:
            raise ContractValidationError(
                "trusted approval source cannot be asserted under 0.1.3-draft "
                "prospective candidate software"
            )
        if self.verified_official_preflight_pass:
            raise ContractValidationError(
                "official preflight PASS cannot be asserted as verified under "
                "0.1.3-draft prospective candidate software"
            )


@dataclass(frozen=True)
class DatasetGenerationAuthorizationVerification:
    disposition: DatasetGenerationAuthorizationDisposition
    authorized_for_registered_generation: bool
    digest_integrity_ok: bool
    structural_fields_ok: bool
    missing_authority_reasons: tuple[DatasetGenerationMissingAuthorityReason, ...]
    rejection_reasons: tuple[DatasetGenerationRejectionReason, ...]
    candidate_authorization_record_sha256: str | None
    notes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.authorized_for_registered_generation:
            raise ContractValidationError(
                "prospective dataset-generation authorization verification cannot "
                "claim registered generation is authorized under 0.1.3-draft"
            )
        if not isinstance(
            self.disposition, DatasetGenerationAuthorizationDisposition
        ):
            raise ContractValidationError("disposition enum required")
        if self.candidate_authorization_record_sha256 is not None:
            require_sha256(
                "candidate_authorization_record_sha256",
                self.candidate_authorization_record_sha256,
            )


def validate_dataset_generation_authorization_fields(
    candidate: DatasetGenerationAuthorizationCandidate,
) -> None:
    """Exact typed/format validation. Semantic GO matching is verify()'s job."""

    if not isinstance(candidate.schema, str) or not candidate.schema:
        raise ContractValidationError("schema must be a nonempty string")
    if not isinstance(candidate.status, str) or not candidate.status:
        raise ContractValidationError("status must be a nonempty string")
    if not isinstance(candidate.contract_version, str) or not candidate.contract_version:
        raise ContractValidationError("contract_version must be a nonempty string")
    if (
        not isinstance(candidate.scientific_policy_id, str)
        or not candidate.scientific_policy_id
    ):
        raise ContractValidationError("scientific_policy_id must be a nonempty string")
    if not isinstance(candidate.go_decision_id, str):
        raise ContractValidationError("go_decision_id must be a string")
    if not isinstance(candidate.go_decision_authority, str):
        raise ContractValidationError("go_decision_authority must be a string")
    require_sha256(
        "go_decision_provenance_sha256", candidate.go_decision_provenance_sha256
    )
    require_git_sha("experiment_source_commit", candidate.experiment_source_commit)
    if not isinstance(candidate.repository_clean, bool):
        raise ContractValidationError("repository_clean must be a boolean")
    if isinstance(candidate.dataset_seed, bool) or not isinstance(
        candidate.dataset_seed, int
    ):
        raise ContractValidationError("dataset_seed must be an int")
    if not isinstance(candidate.generator_version, str) or not candidate.generator_version:
        raise ContractValidationError("generator_version must be a nonempty string")
    normalized_relative_path(
        "approved_artifact_destination", candidate.approved_artifact_destination
    )
    require_sha256(
        "official_preflight_evidence_sha256",
        candidate.official_preflight_evidence_sha256,
    )
    if not isinstance(candidate.official_preflight_result_claimed, str):
        raise ContractValidationError(
            "official_preflight_result_claimed must be a string"
        )
    require_sha256(
        "experiment_environment_identity_sha256",
        candidate.experiment_environment_identity_sha256,
    )
    if (
        not isinstance(candidate.permitted_operation, str)
        or not candidate.permitted_operation
    ):
        raise ContractValidationError("permitted_operation must be a nonempty string")
    if not isinstance(candidate.go_scope, str) or not candidate.go_scope:
        raise ContractValidationError("go_scope must be a nonempty string")
    require_sha256(
        "bound_dataset_plan_digest_sha256",
        candidate.bound_dataset_plan_digest_sha256,
    )
    if candidate.supersedes_authorization_sha256 is not None:
        require_sha256(
            "supersedes_authorization_sha256",
            candidate.supersedes_authorization_sha256,
        )
    if not isinstance(candidate.revoked, bool):
        raise ContractValidationError("revoked must be a boolean")
    require_sha256(
        "authorization_record_sha256", candidate.authorization_record_sha256
    )


def serialize_dataset_generation_authorization_candidate(
    candidate: DatasetGenerationAuthorizationCandidate,
) -> bytes:
    validate_dataset_generation_authorization_fields(candidate)
    payload = dict(candidate.payload_without_hash())
    payload["authorization_record_sha256"] = candidate.authorization_record_sha256
    return canonical_json_bytes(payload)


def reconstruct_dataset_generation_authorization_digest(
    candidate: DatasetGenerationAuthorizationCandidate,
) -> str:
    return sha256_hex(canonical_json_bytes(candidate.payload_without_hash()))


def build_dataset_generation_authorization_candidate(
    *,
    go_decision_id: str,
    go_decision_authority: str,
    go_decision_provenance_sha256: str,
    experiment_source_commit: str,
    approved_artifact_destination: str,
    official_preflight_evidence_sha256: str,
    official_preflight_result_claimed: str,
    experiment_environment_identity_sha256: str,
    bound_dataset_plan_digest_sha256: str,
    repository_clean: bool = True,
    supersedes_authorization_sha256: str | None = None,
    revoked: bool = False,
    scientific_policy_id: str = DATASET_GENERATION_SCIENTIFIC_POLICY_ID,
    contract_version: str = CONTRACT_VERSION,
    dataset_seed: int = REGISTERED_DATASET_SEED,
    generator_version: str = GENERATOR_VERSION,
    permitted_operation: str = DATASET_GENERATION_PERMITTED_OPERATION,
    go_scope: str = DATASET_GENERATION_GO_SCOPE,
    schema: str = DATASET_GENERATION_AUTHORIZATION_CANDIDATE_SCHEMA,
    status: str = DATASET_GENERATION_AUTHORIZATION_STATUS,
) -> DatasetGenerationAuthorizationCandidate:
    """Build a digest-sealed candidate. Sealing ≠ scientific approval."""

    provisional = DatasetGenerationAuthorizationCandidate(
        schema=schema,
        status=status,
        contract_version=contract_version,
        scientific_policy_id=scientific_policy_id,
        go_decision_id=go_decision_id,
        go_decision_authority=go_decision_authority,
        go_decision_provenance_sha256=go_decision_provenance_sha256,
        experiment_source_commit=experiment_source_commit,
        repository_clean=repository_clean,
        dataset_seed=dataset_seed,
        generator_version=generator_version,
        approved_artifact_destination=approved_artifact_destination,
        official_preflight_evidence_sha256=official_preflight_evidence_sha256,
        official_preflight_result_claimed=official_preflight_result_claimed,
        experiment_environment_identity_sha256=experiment_environment_identity_sha256,
        permitted_operation=permitted_operation,
        go_scope=go_scope,
        bound_dataset_plan_digest_sha256=bound_dataset_plan_digest_sha256,
        supersedes_authorization_sha256=supersedes_authorization_sha256,
        revoked=revoked,
        authorization_record_sha256="0" * 64,
    )
    digest = reconstruct_dataset_generation_authorization_digest(provisional)
    return DatasetGenerationAuthorizationCandidate(
        schema=provisional.schema,
        status=provisional.status,
        contract_version=provisional.contract_version,
        scientific_policy_id=provisional.scientific_policy_id,
        go_decision_id=provisional.go_decision_id,
        go_decision_authority=provisional.go_decision_authority,
        go_decision_provenance_sha256=provisional.go_decision_provenance_sha256,
        experiment_source_commit=provisional.experiment_source_commit,
        repository_clean=provisional.repository_clean,
        dataset_seed=provisional.dataset_seed,
        generator_version=provisional.generator_version,
        approved_artifact_destination=provisional.approved_artifact_destination,
        official_preflight_evidence_sha256=(
            provisional.official_preflight_evidence_sha256
        ),
        official_preflight_result_claimed=(
            provisional.official_preflight_result_claimed
        ),
        experiment_environment_identity_sha256=(
            provisional.experiment_environment_identity_sha256
        ),
        permitted_operation=provisional.permitted_operation,
        go_scope=provisional.go_scope,
        bound_dataset_plan_digest_sha256=provisional.bound_dataset_plan_digest_sha256,
        supersedes_authorization_sha256=provisional.supersedes_authorization_sha256,
        revoked=provisional.revoked,
        authorization_record_sha256=digest,
    )


def deserialize_dataset_generation_authorization_candidate(
    data: bytes,
) -> DatasetGenerationAuthorizationCandidate:
    value = decode_canonical_json(data, name="dataset generation authorization candidate")
    if not isinstance(value, dict):
        raise ContractValidationError("authorization candidate must be a JSON object")
    expected_keys = {
        "approved_artifact_destination",
        "authorization_record_sha256",
        "bound_dataset_plan_digest_sha256",
        "contract_version",
        "dataset_seed",
        "experiment_environment_identity_sha256",
        "experiment_source_commit",
        "generator_version",
        "go_decision_authority",
        "go_decision_id",
        "go_decision_provenance_sha256",
        "go_scope",
        "official_preflight_evidence_sha256",
        "official_preflight_result_claimed",
        "permitted_operation",
        "repository_clean",
        "revoked",
        "schema",
        "scientific_policy_id",
        "status",
        "supersedes_authorization_sha256",
    }
    if set(value) != expected_keys:
        raise ContractValidationError("authorization candidate keys mismatch")
    candidate = DatasetGenerationAuthorizationCandidate(
        schema=value["schema"],
        status=value["status"],
        contract_version=value["contract_version"],
        scientific_policy_id=value["scientific_policy_id"],
        go_decision_id=value["go_decision_id"],
        go_decision_authority=value["go_decision_authority"],
        go_decision_provenance_sha256=value["go_decision_provenance_sha256"],
        experiment_source_commit=value["experiment_source_commit"],
        repository_clean=value["repository_clean"],
        dataset_seed=value["dataset_seed"],
        generator_version=value["generator_version"],
        approved_artifact_destination=value["approved_artifact_destination"],
        official_preflight_evidence_sha256=value[
            "official_preflight_evidence_sha256"
        ],
        official_preflight_result_claimed=value[
            "official_preflight_result_claimed"
        ],
        experiment_environment_identity_sha256=value[
            "experiment_environment_identity_sha256"
        ],
        permitted_operation=value["permitted_operation"],
        go_scope=value["go_scope"],
        bound_dataset_plan_digest_sha256=value["bound_dataset_plan_digest_sha256"],
        supersedes_authorization_sha256=value["supersedes_authorization_sha256"],
        revoked=value["revoked"],
        authorization_record_sha256=value["authorization_record_sha256"],
    )
    expected = reconstruct_dataset_generation_authorization_digest(candidate)
    if candidate.authorization_record_sha256 != expected:
        raise ContractValidationError(
            "authorization_record_sha256 does not match reconstructed digest"
        )
    return candidate


def _fail(
    *,
    disposition: DatasetGenerationAuthorizationDisposition,
    digest_integrity_ok: bool,
    structural_fields_ok: bool,
    missing: list[DatasetGenerationMissingAuthorityReason],
    rejected: list[DatasetGenerationRejectionReason],
    digest: str | None,
    notes: list[str],
) -> DatasetGenerationAuthorizationVerification:
    return DatasetGenerationAuthorizationVerification(
        disposition=disposition,
        authorized_for_registered_generation=False,
        digest_integrity_ok=digest_integrity_ok,
        structural_fields_ok=structural_fields_ok,
        missing_authority_reasons=tuple(dict.fromkeys(missing)),
        rejection_reasons=tuple(dict.fromkeys(rejected)),
        candidate_authorization_record_sha256=digest,
        notes=tuple(notes),
    )


def verify_dataset_generation_authorization_candidate(
    candidate: DatasetGenerationAuthorizationCandidate,
    *,
    cross_refs: DatasetGenerationAuthorizationCrossRefs | None = None,
    execution_authorization: ExecutionAuthorization | None = None,
) -> DatasetGenerationAuthorizationVerification:
    """Verify candidate integrity and classify missing authority. Never authorizes."""

    refs = cross_refs or DatasetGenerationAuthorizationCrossRefs()
    missing: list[DatasetGenerationMissingAuthorityReason] = [
        DatasetGenerationMissingAuthorityReason.CONTRACT_SCHEMA_NOT_NORMATIVE,
        DatasetGenerationMissingAuthorityReason.TRUSTED_APPROVAL_SOURCE_NOT_INTEGRATED,
        DatasetGenerationMissingAuthorityReason.GO_DECISION_UNVERIFIED,
        DatasetGenerationMissingAuthorityReason.PREFLIGHT_EVIDENCE_UNVERIFIED,
    ]
    if not DATASET_GENERATION_AUTHORIZATION_NORMATIVE_ACTIVE:
        missing.append(
            DatasetGenerationMissingAuthorityReason.NORMATIVE_ACTIVATION_FALSE
        )
    rejected: list[DatasetGenerationRejectionReason] = []
    notes = [
        MISSING_TRUSTED_APPROVAL_REQUIREMENT,
        "digest_integrity_is_not_authorization_authenticity",
        "cross_refs_cannot_supply_trusted_approval_or_verified_preflight_pass",
        f"DATASET_GENERATION_AUTHORIZATION_NORMATIVE_ACTIVE="
        f"{DATASET_GENERATION_AUTHORIZATION_NORMATIVE_ACTIVE}",
    ]

    try:
        validate_dataset_generation_authorization_fields(candidate)
    except ContractValidationError as error:
        rejected.append(DatasetGenerationRejectionReason.WRONG_SCHEMA_OR_STATUS)
        return _fail(
            disposition=DatasetGenerationAuthorizationDisposition.INVALID,
            digest_integrity_ok=False,
            structural_fields_ok=False,
            missing=missing,
            rejected=rejected,
            digest=None,
            notes=notes + [f"structural_validation_error={error}"],
        )

    reconstructed = reconstruct_dataset_generation_authorization_digest(candidate)
    digest_ok = reconstructed == candidate.authorization_record_sha256
    if not digest_ok:
        rejected.append(DatasetGenerationRejectionReason.MODIFIED_AUTHORIZATION_BYTES)
        return _fail(
            disposition=DatasetGenerationAuthorizationDisposition.REJECTED,
            digest_integrity_ok=False,
            structural_fields_ok=True,
            missing=missing,
            rejected=rejected,
            digest=candidate.authorization_record_sha256,
            notes=notes + ["authorization bytes digest mismatch"],
        )

    if (
        candidate.schema != DATASET_GENERATION_AUTHORIZATION_CANDIDATE_SCHEMA
        or candidate.status != DATASET_GENERATION_AUTHORIZATION_STATUS
    ):
        rejected.append(DatasetGenerationRejectionReason.WRONG_SCHEMA_OR_STATUS)
    if not candidate.go_decision_id.strip() or not candidate.go_decision_authority.strip():
        rejected.append(DatasetGenerationRejectionReason.MISSING_GO_DECISION)
    if candidate.contract_version != refs.expected_contract_version:
        rejected.append(DatasetGenerationRejectionReason.WRONG_CONTRACT_VERSION)
    if candidate.scientific_policy_id != refs.expected_scientific_policy_id:
        rejected.append(DatasetGenerationRejectionReason.CONTRADICTORY_IDENTITY)
    if (
        refs.expected_experiment_source_commit is not None
        and candidate.experiment_source_commit != refs.expected_experiment_source_commit
    ):
        rejected.append(DatasetGenerationRejectionReason.WRONG_EXPERIMENT_COMMIT)
    if candidate.dataset_seed != refs.expected_dataset_seed:
        rejected.append(DatasetGenerationRejectionReason.WRONG_DATASET_SEED)
    if candidate.generator_version != refs.expected_generator_version:
        rejected.append(DatasetGenerationRejectionReason.WRONG_GENERATOR_VERSION)
    if not candidate.official_preflight_evidence_sha256 or set(
        candidate.official_preflight_evidence_sha256
    ) == {"0"}:
        rejected.append(DatasetGenerationRejectionReason.MISSING_PREFLIGHT_EVIDENCE)
    claimed = candidate.official_preflight_result_claimed.strip().upper()
    if claimed in {"PASS", "PASSED", "OK", "SUCCESS"}:
        missing.append(
            DatasetGenerationMissingAuthorityReason.CLAIMED_PREFLIGHT_PASS_NOT_AUTHORITATIVE
        )
        # Never accept CrossRefs.verified_official_preflight_pass as authority.
        rejected.append(DatasetGenerationRejectionReason.FABRICATED_PREFLIGHT_PASS)
        notes.append(
            "claimed official preflight PASS without verified sealed evidence"
        )
    elif claimed in {"", "NONE", "MISSING"}:
        rejected.append(DatasetGenerationRejectionReason.MISSING_PREFLIGHT_EVIDENCE)
    if (
        refs.expected_environment_identity_sha256 is not None
        and candidate.experiment_environment_identity_sha256
        != refs.expected_environment_identity_sha256
    ):
        rejected.append(DatasetGenerationRejectionReason.ENVIRONMENT_IDENTITY_MISMATCH)
    if (
        refs.expected_artifact_destination is not None
        and candidate.approved_artifact_destination
        != refs.expected_artifact_destination
    ):
        rejected.append(DatasetGenerationRejectionReason.ARTIFACT_DESTINATION_MISMATCH)
    if (
        refs.expected_bound_dataset_plan_digest_sha256 is not None
        and candidate.bound_dataset_plan_digest_sha256
        != refs.expected_bound_dataset_plan_digest_sha256
    ):
        rejected.append(DatasetGenerationRejectionReason.REPLAY_FOR_DIFFERENT_DATASET)
    if not candidate.repository_clean:
        rejected.append(DatasetGenerationRejectionReason.REPOSITORY_NOT_CLEAN)
    if candidate.revoked:
        rejected.append(DatasetGenerationRejectionReason.REVOKED)
    if candidate.permitted_operation != DATASET_GENERATION_PERMITTED_OPERATION:
        rejected.append(DatasetGenerationRejectionReason.WRONG_PERMITTED_OPERATION)
    if candidate.go_scope != DATASET_GENERATION_GO_SCOPE:
        rejected.append(DatasetGenerationRejectionReason.CONTRADICTORY_IDENTITY)
    if (
        candidate.supersedes_authorization_sha256 is not None
        and candidate.supersedes_authorization_sha256
        == candidate.authorization_record_sha256
    ):
        rejected.append(DatasetGenerationRejectionReason.CONTRADICTORY_IDENTITY)
        notes.append("authorization cannot supersede its own record digest")

    if execution_authorization is not None:
        rejected.append(
            DatasetGenerationRejectionReason.EXECUTION_AUTHORIZATION_NOT_SUFFICIENT
        )
        notes.append(
            "ExecutionAuthorization.reviewed/test_only/digest is not dataset-"
            "generation authority"
        )

    notes.append("no trusted approval source present for GO authenticity")

    if rejected:
        return _fail(
            disposition=DatasetGenerationAuthorizationDisposition.REJECTED,
            digest_integrity_ok=True,
            structural_fields_ok=True,
            missing=missing,
            rejected=rejected,
            digest=candidate.authorization_record_sha256,
            notes=notes,
        )

    return _fail(
        disposition=(
            DatasetGenerationAuthorizationDisposition.STRUCTURALLY_VALID_NOT_AUTHORIZED
        ),
        digest_integrity_ok=True,
        structural_fields_ok=True,
        missing=missing,
        rejected=[],
        digest=candidate.authorization_record_sha256,
        notes=notes
        + [
            "structurally_valid_candidate_is_not_an_approved_authorization",
            "registered_scientific_generation_remains_fail_closed",
        ],
    )


def refuse_authorized_registered_dataset_generation(
    verification: DatasetGenerationAuthorizationVerification,
) -> None:
    """Hard refuse: verification results never unlock registered generation."""

    if verification.authorized_for_registered_generation:
        raise ContractValidationError(
            "verification object illegally claims generation authorization"
        )
    raise PermissionError(
        "registered scientific dataset generation remains prohibited: "
        + MISSING_TRUSTED_APPROVAL_REQUIREMENT
        + f"; disposition={verification.disposition.value}"
    )


def classify_execution_authorization_as_dataset_authority(
    authorization: ExecutionAuthorization | None,
) -> DatasetGenerationAuthorizationVerification:
    """Explicitly reject WP4/runtime ExecutionAuthorization as dataset GO proof."""

    notes = [
        MISSING_TRUSTED_APPROVAL_REQUIREMENT,
        "ExecutionAuthorization is not a dataset-generation GO record",
    ]
    rejected = [
        DatasetGenerationRejectionReason.EXECUTION_AUTHORIZATION_NOT_SUFFICIENT,
        DatasetGenerationRejectionReason.MISSING_GO_DECISION,
    ]
    digest = None if authorization is None else authorization.authorization_sha256
    return _fail(
        disposition=DatasetGenerationAuthorizationDisposition.MISSING_AUTHORITY,
        digest_integrity_ok=authorization is not None,
        structural_fields_ok=False,
        missing=[
            DatasetGenerationMissingAuthorityReason.CONTRACT_SCHEMA_NOT_NORMATIVE,
            DatasetGenerationMissingAuthorityReason.NORMATIVE_ACTIVATION_FALSE,
            DatasetGenerationMissingAuthorityReason.TRUSTED_APPROVAL_SOURCE_NOT_INTEGRATED,
            DatasetGenerationMissingAuthorityReason.GO_DECISION_UNVERIFIED,
        ],
        rejected=rejected,
        digest=digest,
        notes=notes,
    )


def candidate_primitive(
    candidate: DatasetGenerationAuthorizationCandidate,
) -> Mapping[str, object]:
    payload = dict(candidate.payload_without_hash())
    payload["authorization_record_sha256"] = candidate.authorization_record_sha256
    return payload


__all__ = [
    "DATASET_GENERATION_AUTHORIZATION_CANDIDATE_SCHEMA",
    "DATASET_GENERATION_AUTHORIZATION_NORMATIVE_ACTIVE",
    "DATASET_GENERATION_AUTHORIZATION_STATUS",
    "DATASET_GENERATION_GO_SCOPE",
    "DATASET_GENERATION_PERMITTED_OPERATION",
    "DATASET_GENERATION_SCIENTIFIC_POLICY_ID",
    "MISSING_TRUSTED_APPROVAL_REQUIREMENT",
    "DatasetGenerationAuthorizationCandidate",
    "DatasetGenerationAuthorizationCrossRefs",
    "DatasetGenerationAuthorizationDisposition",
    "DatasetGenerationAuthorizationVerification",
    "DatasetGenerationMissingAuthorityReason",
    "DatasetGenerationRejectionReason",
    "build_dataset_generation_authorization_candidate",
    "candidate_primitive",
    "classify_execution_authorization_as_dataset_authority",
    "deserialize_dataset_generation_authorization_candidate",
    "reconstruct_dataset_generation_authorization_digest",
    "refuse_authorized_registered_dataset_generation",
    "serialize_dataset_generation_authorization_candidate",
    "validate_dataset_generation_authorization_fields",
    "verify_dataset_generation_authorization_candidate",
]
