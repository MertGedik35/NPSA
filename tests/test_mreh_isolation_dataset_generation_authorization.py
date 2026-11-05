from __future__ import annotations

from pathlib import Path

import pytest

from npsa.experiments.mreh_isolation.dataset_generation_authorization import (
    DATASET_GENERATION_AUTHORIZATION_NORMATIVE_ACTIVE,
    DATASET_GENERATION_AUTHORIZATION_STATUS,
    DatasetGenerationAuthorizationCandidate,
    DatasetGenerationAuthorizationCrossRefs,
    DatasetGenerationAuthorizationDisposition,
    DatasetGenerationAuthorizationVerification,
    DatasetGenerationMissingAuthorityReason,
    DatasetGenerationRejectionReason,
    build_dataset_generation_authorization_candidate,
    classify_execution_authorization_as_dataset_authority,
    deserialize_dataset_generation_authorization_candidate,
    refuse_authorized_registered_dataset_generation,
    serialize_dataset_generation_authorization_candidate,
    verify_dataset_generation_authorization_candidate,
)
from npsa.experiments.mreh_isolation.generate import (
    generate_and_publish_registered_dataset,
    refuse_registered_scientific_dataset_generation,
)
from npsa.experiments.mreh_isolation.runner_config import (
    ExecutionAuthorization,
    ExecutionMode,
)
from npsa.experiments.mreh_isolation.schema import ContractValidationError
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    sha256_hex,
)
from mreh_isolation_helpers import SOURCE_COMMIT


def _digest(label: str) -> str:
    return sha256_hex(canonical_json_bytes({"label": label}))


def _candidate(**overrides: object) -> DatasetGenerationAuthorizationCandidate:
    values: dict[str, object] = {
        "go_decision_id": "synthetic-go-decision-fixture",
        "go_decision_authority": "prospective-unactivated-fixture-authority",
        "go_decision_provenance_sha256": _digest("go-provenance"),
        "experiment_source_commit": SOURCE_COMMIT,
        "approved_artifact_destination": "datasets/registered/g0-mreh",
        "official_preflight_evidence_sha256": _digest("preflight-evidence"),
        "official_preflight_result_claimed": "NOT_EXECUTED",
        "experiment_environment_identity_sha256": _digest("environment"),
        "bound_dataset_plan_digest_sha256": _digest("plan"),
    }
    values.update(overrides)
    return build_dataset_generation_authorization_candidate(**values)  # type: ignore[arg-type]


def test_structurally_valid_candidate_is_not_authorization() -> None:
    assert DATASET_GENERATION_AUTHORIZATION_NORMATIVE_ACTIVE is False
    assert DATASET_GENERATION_AUTHORIZATION_STATUS == "PROSPECTIVE_NOT_ACTIVATED"
    candidate = _candidate()
    payload = serialize_dataset_generation_authorization_candidate(candidate)
    restored = deserialize_dataset_generation_authorization_candidate(payload)
    assert restored == candidate
    verification = verify_dataset_generation_authorization_candidate(
        candidate,
        cross_refs=DatasetGenerationAuthorizationCrossRefs(
            expected_experiment_source_commit=SOURCE_COMMIT,
            expected_artifact_destination="datasets/registered/g0-mreh",
            expected_bound_dataset_plan_digest_sha256=_digest("plan"),
            expected_environment_identity_sha256=_digest("environment"),
        ),
    )
    assert (
        verification.disposition
        is DatasetGenerationAuthorizationDisposition.STRUCTURALLY_VALID_NOT_AUTHORIZED
    )
    assert verification.authorized_for_registered_generation is False
    assert verification.digest_integrity_ok is True
    assert (
        DatasetGenerationMissingAuthorityReason.TRUSTED_APPROVAL_SOURCE_NOT_INTEGRATED
        in verification.missing_authority_reasons
    )
    with pytest.raises(PermissionError, match="trusted dataset-generation GO"):
        refuse_authorized_registered_dataset_generation(verification)


def test_missing_go_decision_and_wrong_contract() -> None:
    missing_go = _candidate(go_decision_id="   ", go_decision_authority="")
    verification = verify_dataset_generation_authorization_candidate(missing_go)
    assert (
        DatasetGenerationRejectionReason.MISSING_GO_DECISION
        in verification.rejection_reasons
    )
    wrong_contract = _candidate(contract_version="0.1.4-draft")
    verification = verify_dataset_generation_authorization_candidate(wrong_contract)
    assert (
        DatasetGenerationRejectionReason.WRONG_CONTRACT_VERSION
        in verification.rejection_reasons
    )


def test_wrong_commit_seed_generator_and_destination() -> None:
    candidate = _candidate(
        experiment_source_commit="b" * 40,
        dataset_seed=1,
        generator_version="9.9",
        approved_artifact_destination="datasets/other",
    )
    verification = verify_dataset_generation_authorization_candidate(
        candidate,
        cross_refs=DatasetGenerationAuthorizationCrossRefs(
            expected_experiment_source_commit=SOURCE_COMMIT,
            expected_artifact_destination="datasets/registered/g0-mreh",
        ),
    )
    reasons = set(verification.rejection_reasons)
    assert DatasetGenerationRejectionReason.WRONG_EXPERIMENT_COMMIT in reasons
    assert DatasetGenerationRejectionReason.WRONG_DATASET_SEED in reasons
    assert DatasetGenerationRejectionReason.WRONG_GENERATOR_VERSION in reasons
    assert DatasetGenerationRejectionReason.ARTIFACT_DESTINATION_MISMATCH in reasons


def test_missing_and_fabricated_preflight_pass() -> None:
    missing = _candidate(
        official_preflight_evidence_sha256="0" * 64,
        official_preflight_result_claimed="MISSING",
    )
    verification = verify_dataset_generation_authorization_candidate(missing)
    assert (
        DatasetGenerationRejectionReason.MISSING_PREFLIGHT_EVIDENCE
        in verification.rejection_reasons
    )
    fabricated = _candidate(official_preflight_result_claimed="PASS")
    verification = verify_dataset_generation_authorization_candidate(fabricated)
    assert (
        DatasetGenerationRejectionReason.FABRICATED_PREFLIGHT_PASS
        in verification.rejection_reasons
    )
    assert (
        DatasetGenerationMissingAuthorityReason.CLAIMED_PREFLIGHT_PASS_NOT_AUTHORITATIVE
        in verification.missing_authority_reasons
    )
    with pytest.raises(ContractValidationError, match="cannot be asserted as verified"):
        DatasetGenerationAuthorizationCrossRefs(verified_official_preflight_pass=True)


def test_environment_mismatch_replay_and_modified_bytes() -> None:
    candidate = _candidate()
    verification = verify_dataset_generation_authorization_candidate(
        candidate,
        cross_refs=DatasetGenerationAuthorizationCrossRefs(
            expected_environment_identity_sha256=_digest("other-env"),
            expected_bound_dataset_plan_digest_sha256=_digest("other-plan"),
        ),
    )
    reasons = set(verification.rejection_reasons)
    assert DatasetGenerationRejectionReason.ENVIRONMENT_IDENTITY_MISMATCH in reasons
    assert DatasetGenerationRejectionReason.REPLAY_FOR_DIFFERENT_DATASET in reasons

    tampered = DatasetGenerationAuthorizationCandidate(
        schema=candidate.schema,
        status=candidate.status,
        contract_version=candidate.contract_version,
        scientific_policy_id=candidate.scientific_policy_id,
        go_decision_id=candidate.go_decision_id,
        go_decision_authority=candidate.go_decision_authority,
        go_decision_provenance_sha256=candidate.go_decision_provenance_sha256,
        experiment_source_commit=candidate.experiment_source_commit,
        repository_clean=candidate.repository_clean,
        dataset_seed=candidate.dataset_seed,
        generator_version=candidate.generator_version,
        approved_artifact_destination=candidate.approved_artifact_destination,
        official_preflight_evidence_sha256=candidate.official_preflight_evidence_sha256,
        official_preflight_result_claimed=candidate.official_preflight_result_claimed,
        experiment_environment_identity_sha256=(
            candidate.experiment_environment_identity_sha256
        ),
        permitted_operation=candidate.permitted_operation,
        go_scope=candidate.go_scope,
        bound_dataset_plan_digest_sha256=candidate.bound_dataset_plan_digest_sha256,
        supersedes_authorization_sha256=candidate.supersedes_authorization_sha256,
        revoked=candidate.revoked,
        authorization_record_sha256="a" * 64,
    )
    verification = verify_dataset_generation_authorization_candidate(tampered)
    assert (
        DatasetGenerationRejectionReason.MODIFIED_AUTHORIZATION_BYTES
        in verification.rejection_reasons
    )
    raw = bytearray(serialize_dataset_generation_authorization_candidate(candidate))
    # Flip one payload byte while keeping JSON syntactically plausible enough to
    # fail canonical digest reconstruction rather than JSON parse when possible.
    index = raw.find(b"synthetic-go-decision-fixture")
    assert index > 0
    raw[index] = ord("S") if raw[index] != ord("S") else ord("T")
    with pytest.raises(ContractValidationError):
        deserialize_dataset_generation_authorization_candidate(bytes(raw))


def test_claimed_authorization_without_trusted_source_and_execution_auth() -> None:
    candidate = _candidate()
    with pytest.raises(ContractValidationError, match="trusted approval source cannot"):
        DatasetGenerationAuthorizationCrossRefs(trusted_approval_source_present=True)
    execution = ExecutionAuthorization(
        mode=ExecutionMode.SCIENTIFIC,
        authorization_sha256=_digest("execution-auth"),
        reviewed=True,
        test_only=False,
    )
    classified = classify_execution_authorization_as_dataset_authority(execution)
    assert (
        classified.disposition
        is DatasetGenerationAuthorizationDisposition.MISSING_AUTHORITY
    )
    assert classified.authorized_for_registered_generation is False
    verification = verify_dataset_generation_authorization_candidate(
        candidate, execution_authorization=execution
    )
    assert (
        DatasetGenerationRejectionReason.EXECUTION_AUTHORIZATION_NOT_SUFFICIENT
        in verification.rejection_reasons
    )


def test_invalid_authorization_with_valid_manifest_path_still_blocks_generation(
    tmp_path: Path,
) -> None:
    candidate = _candidate(
        official_preflight_result_claimed="PASS",
        dataset_seed=999,
    )
    fake = ExecutionAuthorization(
        mode=ExecutionMode.SCIENTIFIC,
        authorization_sha256=_digest("reviewed-but-insufficient"),
        reviewed=True,
        test_only=False,
    )
    with pytest.raises(PermissionError):
        refuse_registered_scientific_dataset_generation(
            authorization=fake,
            reviewed=True,
            official_preflight_pass_claimed=True,
            dataset_authorization_candidate=candidate,
            dataset_authorization_cross_refs=DatasetGenerationAuthorizationCrossRefs(
                expected_experiment_source_commit=SOURCE_COMMIT,
                expected_artifact_destination="datasets/registered/g0-mreh",
            ),
        )
    with pytest.raises(PermissionError):
        generate_and_publish_registered_dataset(
            source_commit=SOURCE_COMMIT,
            root=tmp_path,
            relative_directory="datasets/registered/g0-mreh",
            authorization=fake,
            machine_role="registered-experiment-machine",
            official_preflight_pass_claimed=True,
            dataset_authorization_candidate=candidate,
        )
    assert not any(tmp_path.iterdir())


def test_activated_status_and_illegal_verification_flag() -> None:
    activated = _candidate(status="ACTIVATED")
    verification = verify_dataset_generation_authorization_candidate(activated)
    assert (
        DatasetGenerationRejectionReason.WRONG_SCHEMA_OR_STATUS
        in verification.rejection_reasons
    )
    assert verification.authorized_for_registered_generation is False
    wrong_op = _candidate(permitted_operation="train-models")
    verification = verify_dataset_generation_authorization_candidate(wrong_op)
    assert (
        DatasetGenerationRejectionReason.WRONG_PERMITTED_OPERATION
        in verification.rejection_reasons
    )
    with pytest.raises(ContractValidationError, match="cannot claim registered"):
        DatasetGenerationAuthorizationVerification(
            disposition=(
                DatasetGenerationAuthorizationDisposition.STRUCTURALLY_VALID_NOT_AUTHORIZED
            ),
            authorized_for_registered_generation=True,
            digest_integrity_ok=True,
            structural_fields_ok=True,
            missing_authority_reasons=(),
            rejection_reasons=(),
            candidate_authorization_record_sha256=_digest("x"),
            notes=(),
        )


def test_contradictory_identity_and_revocation() -> None:
    revoked = _candidate(
        revoked=True,
        supersedes_authorization_sha256=None,
        repository_clean=False,
    )
    verification = verify_dataset_generation_authorization_candidate(revoked)
    reasons = set(verification.rejection_reasons)
    assert DatasetGenerationRejectionReason.REVOKED in reasons
    assert DatasetGenerationRejectionReason.REPOSITORY_NOT_CLEAN in reasons

    contradictory = _candidate(
        scientific_policy_id="other-policy",
        go_scope="other-scope",
    )
    verification = verify_dataset_generation_authorization_candidate(contradictory)
    assert (
        DatasetGenerationRejectionReason.CONTRADICTORY_IDENTITY
        in verification.rejection_reasons
    )
