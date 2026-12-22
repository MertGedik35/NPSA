from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from npsa.experiments.mreh_isolation.arms import (
    ArmName,
    construct_registered_arms,
    model_configuration_sha256,
    model_state_sha256,
)
from npsa.experiments.mreh_isolation.artifact_validation import (
    PublicationInterrupted,
    atomic_publish_directory,
)
from npsa.experiments.mreh_isolation.card4_freeze_candidate import (
    CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE,
)
from npsa.experiments.mreh_isolation.card4_provisional_evidence import (
    refuse_correctness_evidence_production_pass_injection,
)
from npsa.experiments.mreh_isolation.card4_registered_binding import (
    Card4AuthoritativeSources,
    Card4BindingState,
    assert_production_pass_still_blocked,
    bind_card4_registered_sources,
    classify_step0_terminal_missing_reason,
)
from npsa.experiments.mreh_isolation.card4_step0_reconstruction import (
    MISSING_STEP0_PRODUCTION_AUTHORITY,
    STEP0_EVIDENCE_FILENAME,
    STEP0_EVIDENCE_STATUS,
    STEP0_NORMATIVE_PUBLICATION_ACTIVE,
    STEP0_RECONSTRUCTION_IMPLEMENTATION_ID,
    Step0ReconstructionDisposition,
    Step0ReconstructionEvidence,
    apply_step0_reconstruction_to_authoritative_fields,
    deserialize_step0_reconstruction_evidence,
    independently_verify_step0_reconstruction_evidence,
    publish_step0_reconstruction_evidence_bundle,
    reconstruct_registered_step0_model_identity,
    refuse_boolean_only_step0_claim,
    serialize_step0_reconstruction_evidence,
    verify_published_step0_reconstruction_evidence_bundle,
)
from npsa.experiments.mreh_isolation.card4_step600_reconstruction import (
    reconstruct_registered_step600_checkpoint_identity,
)
from npsa.experiments.mreh_isolation.runner_config import (
    CONTRACT_VERSION,
    ExecutionAuthorization,
    build_study_id,
    build_wp4_run_manifest,
    validate_wp4_run_manifest,
)
from npsa.experiments.mreh_isolation.run_provenance import serialize_run_manifest
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    REGISTERED_PAIRED_RUN_SEEDS,
)


COMMIT = "c" * 40
DATASET = "d" * 64
ENV = "e" * 64


@pytest.fixture
def workspace_tmp_path() -> Path:
    root = Path("tmp/card4-step0-publication-tests").resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="case-", dir=root))
    try:
        yield path
    finally:
        shutil.rmtree(path)


def _manifest(*, arm: str = "A", paired_run_seed: int = 101, commit: str = COMMIT):
    authorization = ExecutionAuthorization.synthetic_fixture("step0")
    study_id = build_study_id(
        dataset_manifest_sha256=DATASET,
        execution_authorization_sha256=authorization.authorization_sha256,
        experiment_commit=commit,
    )
    manifest = build_wp4_run_manifest(
        study_id=study_id,
        dataset_manifest_sha256=DATASET,
        environment_sha256=ENV,
        arm_manifest_sha256=ENV,
        batch_schedule_sha256=ENV,
        execution_authorization_sha256=authorization.authorization_sha256,
        experiment_commit=commit,
        paired_run_seed=paired_run_seed,
        arm=arm,
    )
    validate_wp4_run_manifest(manifest)
    return manifest, serialize_run_manifest(manifest)


def test_deterministic_step0_reconstruction_for_registered_arms() -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[0]
    for arm in ("A", "B", "C"):
        manifest, payload = _manifest(arm=arm, paired_run_seed=seed)
        first = reconstruct_registered_step0_model_identity(
            arm=arm,
            paired_run_seed=seed,
            run_manifest_bytes=payload,
        )
        second = reconstruct_registered_step0_model_identity(
            arm=arm,
            paired_run_seed=seed,
            run_manifest=manifest,
            run_manifest_bytes=payload,
        )
        assert first.disposition is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
        assert second == first
        assert first.reconstruction_implementation_id == (
            STEP0_RECONSTRUCTION_IMPLEMENTATION_ID
        )
        assert first.experiment_source_commit == COMMIT
        assert first.run_id == manifest.run_id
        assert "A_and_C_may_share_state" in " ".join(first.notes)
        fields = apply_step0_reconstruction_to_authoritative_fields(first)
        assert fields["step0_model_state_sha256"] == first.model_state_sha256
        assert fields["step0_reconstruction_evidence"] is first


def test_arm_interventions_and_ac_state_config_split() -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[1]
    evidence = {
        arm: reconstruct_registered_step0_model_identity(
            arm=arm,
            paired_run_seed=seed,
            run_manifest_bytes=_manifest(arm=arm, paired_run_seed=seed)[1],
        )
        for arm in ("A", "B", "C")
    }
    assert all(
        item.disposition is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
        for item in evidence.values()
    )
    assert (
        evidence["A"].model_state_sha256
        == evidence["C"].model_state_sha256
    )
    assert (
        evidence["A"].model_configuration_sha256
        != evidence["C"].model_configuration_sha256
    )
    assert (
        evidence["A"].model_configuration_sha256
        != evidence["B"].model_configuration_sha256
        or evidence["A"].model_state_sha256 != evidence["B"].model_state_sha256
    )
    bundle = construct_registered_arms(seed)
    assert evidence["A"].model_state_sha256 == model_state_sha256(
        bundle.arm(ArmName.FULL).model
    )
    assert evidence["C"].model_configuration_sha256 == model_configuration_sha256(
        bundle.arm(ArmName.RELATION_EDGES_DISABLED).model
    )


def test_wrong_seed_arm_config_commit_and_tampered_state() -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[2]
    manifest, payload = _manifest(arm="A", paired_run_seed=seed)
    ok = reconstruct_registered_step0_model_identity(
        arm="A", paired_run_seed=seed, run_manifest_bytes=payload
    )
    wrong_seed = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=REGISTERED_PAIRED_RUN_SEEDS[3],
        run_manifest_bytes=payload,
    )
    assert wrong_seed.disposition is Step0ReconstructionDisposition.FAIL
    assert any("paired seed" in reason for reason in wrong_seed.reasons)

    wrong_arm = reconstruct_registered_step0_model_identity(
        arm="B",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
    )
    assert wrong_arm.disposition is Step0ReconstructionDisposition.FAIL
    assert any("arm" in reason for reason in wrong_arm.reasons)

    wrong_config = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
        expected_model_configuration_sha256="a" * 64,
    )
    assert wrong_config.disposition is Step0ReconstructionDisposition.FAIL
    assert any("configuration" in reason for reason in wrong_config.reasons)

    wrong_commit = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
        expected_experiment_commit="b" * 40,
    )
    assert wrong_commit.disposition is Step0ReconstructionDisposition.FAIL
    assert any("experiment_commit" in reason for reason in wrong_commit.reasons)

    tampered = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
        claimed_model_state_sha256="f" * 64,
        claimed_reconstructed_flag=True,
    )
    assert tampered.disposition is Step0ReconstructionDisposition.FAIL
    assert any(
        "caller-supplied model-state digest" in reason for reason in tampered.reasons
    )
    assert ok.model_state_sha256 != "f" * 64
    _ = manifest


def test_boolean_without_proof_missing_manifest_and_environment() -> None:
    with pytest.raises(ContractValidationError, match="standalone"):
        refuse_boolean_only_step0_claim(reconstructed_flag=True)

    missing_manifest = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=REGISTERED_PAIRED_RUN_SEEDS[0],
        claimed_model_state_sha256="a" * 64,
        claimed_reconstructed_flag=True,
    )
    assert missing_manifest.disposition is Step0ReconstructionDisposition.MISSING
    assert any("run manifest is missing" in reason for reason in missing_manifest.reasons)

    synthetic = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=REGISTERED_PAIRED_RUN_SEEDS[0],
        run_manifest_bytes=_manifest()[1],
        synthetic_fixture=True,
    )
    assert synthetic.disposition is Step0ReconstructionDisposition.MISSING
    assert synthetic.synthetic_fixture is True


def test_fail_outranks_missing_and_production_pass_refused() -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[4]
    fail = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=_manifest(arm="B", paired_run_seed=seed)[1],
    )
    assert fail.disposition is Step0ReconstructionDisposition.FAIL
    assert CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE is False
    assert CONTRACT_VERSION == "0.1.3-draft"
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        assert_production_pass_still_blocked()
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        refuse_correctness_evidence_production_pass_injection()

    # Binding with FAIL evidence must be MISMATCH, not soft MISSING.
    result = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            step0_reconstruction_evidence=fail,
            dataset_manifest_sha256=DATASET,
        )
    )
    assert result.state is Card4BindingState.MISMATCH


def test_tampered_typed_evidence_fails_independent_verification() -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[0]
    _, payload = _manifest(arm="A", paired_run_seed=seed)
    ok = reconstruct_registered_step0_model_identity(
        arm="A", paired_run_seed=seed, run_manifest_bytes=payload
    )
    assert ok.disposition is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
    tampered = Step0ReconstructionEvidence(
        disposition=ok.disposition,
        schema=ok.schema,
        status=ok.status,
        contract_version=ok.contract_version,
        arm=ok.arm,
        paired_run_seed=ok.paired_run_seed,
        pre_intervention_state_sha256=ok.pre_intervention_state_sha256,
        pre_intervention_configuration_sha256=ok.pre_intervention_configuration_sha256,
        post_intervention_state_sha256="a" * 64,
        post_intervention_configuration_sha256="b" * 64,
        model_state_sha256="a" * 64,
        model_configuration_sha256="b" * 64,
        run_id=ok.run_id,
        result_id=ok.result_id,
        run_manifest_sha256=ok.run_manifest_sha256,
        encoder_version=ok.encoder_version,
        experiment_source_commit=ok.experiment_source_commit,
        reconstruction_implementation_id=ok.reconstruction_implementation_id,
        reconstruction_evidence_sha256=ok.reconstruction_evidence_sha256,
        environment_identity_sha256=ok.environment_identity_sha256,
        synthetic_fixture=False,
        reasons=(),
        notes=(),
    )
    verified = independently_verify_step0_reconstruction_evidence(
        tampered, run_manifest_bytes=payload
    )
    assert verified.disposition is Step0ReconstructionDisposition.FAIL
    assert any("disagrees" in reason for reason in verified.reasons)


def test_step0_authority_modes_are_behaviorally_distinct() -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[5]
    _, payload = _manifest(arm="A", paired_run_seed=seed)
    verified = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
    )
    assert verified.disposition is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
    authoritative = Card4AuthoritativeSources(
        audited_step=0,
        step0_reconstruction_evidence=verified,
        synthetic_step0_compatibility=False,
    )
    synthetic = Card4AuthoritativeSources(
        audited_step=0,
        step0_model_state_sha256=verified.model_state_sha256,
        step0_model_state_reconstructed=True,
        synthetic_step0_compatibility=True,
    )
    boolean_only = Card4AuthoritativeSources(
        audited_step=0,
        step0_model_state_sha256=verified.model_state_sha256,
        step0_model_state_reconstructed=True,
        synthetic_step0_compatibility=False,
    )
    auth_reason = classify_step0_terminal_missing_reason(authoritative)
    synth_reason = classify_step0_terminal_missing_reason(synthetic)
    bool_reason = classify_step0_terminal_missing_reason(boolean_only)
    assert "independently verified" in auth_reason
    assert "synthetic step-0 compatibility" in synth_reason
    assert "standalone" in bool_reason
    assert auth_reason != synth_reason != bool_reason
    assert "self-attested" not in auth_reason
    assert "self-attested" not in synth_reason
    assert "self-attested" not in bool_reason

    # Binding early-gate behavior: Boolean-only remains MISSING; independent
    # VERIFY path still cannot unlock production PASS.
    boolean_bind = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest_bytes=payload,
            step0_model_state_sha256=verified.model_state_sha256,
            step0_model_state_reconstructed=True,
            dataset_manifest_sha256=DATASET,
        )
    )
    assert boolean_bind.state is Card4BindingState.MISSING
    assert any("standalone" in reason for reason in boolean_bind.reasons)
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        assert_production_pass_still_blocked()


def test_step0_and_step600_paths_remain_distinct() -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[5]
    evidence = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=_manifest(arm="A", paired_run_seed=seed)[1],
    )
    assert evidence.disposition is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
    # Step-600 still requires checkpoint bundle fields even when step-0 evidence exists.
    step600 = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=600,
            step0_reconstruction_evidence=evidence,
            dataset_manifest_sha256=DATASET,
        )
    )
    assert step600.state is Card4BindingState.MISSING
    assert any("checkpoint" in reason for reason in step600.reasons)

    # Step-600 MISSING evidence cannot substitute for step-0 authority.
    step600_missing = reconstruct_registered_step600_checkpoint_identity(
        synthetic_fixture=True,
    )
    substituted = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            step600_reconstruction_evidence=step600_missing,
            dataset_manifest_sha256=DATASET,
        )
    )
    assert substituted.state is Card4BindingState.MISSING
    assert any("step-0" in reason.lower() for reason in substituted.reasons)


def test_boolean_claim_does_not_change_verified_digest() -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[0]
    _, payload = _manifest(arm="A", paired_run_seed=seed)
    plain = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
    )
    with_flag = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
        claimed_model_state_sha256=plain.model_state_sha256,
        claimed_reconstructed_flag=True,
    )
    assert plain.disposition is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
    assert with_flag == plain
    verified = independently_verify_step0_reconstruction_evidence(
        with_flag, run_manifest_bytes=payload
    )
    assert verified == plain


def test_canonical_step0_publication_round_trip_and_reopen(
    workspace_tmp_path: Path,
) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[6]
    _, payload = _manifest(arm="B", paired_run_seed=seed)
    first = reconstruct_registered_step0_model_identity(
        arm="B",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
    )
    second = reconstruct_registered_step0_model_identity(
        arm="B",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
    )
    assert first.disposition is Step0ReconstructionDisposition.VERIFIED_STRUCTURAL
    assert first == second
    assert first.reconstruction_evidence_sha256 == second.reconstruction_evidence_sha256
    assert first.contract_version == CONTRACT_VERSION
    assert first.status == STEP0_EVIDENCE_STATUS
    assert STEP0_NORMATIVE_PUBLICATION_ACTIVE is False

    raw = serialize_step0_reconstruction_evidence(first)
    assert deserialize_step0_reconstruction_evidence(raw) == first
    published = publish_step0_reconstruction_evidence_bundle(
        root=workspace_tmp_path,
        relative_directory="evidence/step0",
        evidence=first,
        run_manifest_bytes=payload,
    )
    reopened = verify_published_step0_reconstruction_evidence_bundle(published)
    assert reopened == first

    with pytest.raises(FileExistsError, match="already exists"):
        publish_step0_reconstruction_evidence_bundle(
            root=workspace_tmp_path,
            relative_directory="evidence/step0",
            evidence=first,
            run_manifest_bytes=payload,
        )


def test_step0_publication_tamper_and_path_safety(workspace_tmp_path: Path) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[7]
    _, payload = _manifest(arm="A", paired_run_seed=seed)
    ok = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
    )
    published = publish_step0_reconstruction_evidence_bundle(
        root=workspace_tmp_path,
        relative_directory="evidence/ok",
        evidence=ok,
        run_manifest_bytes=payload,
    )
    evidence_path = published / "step0_reconstruction_evidence.jsonl"
    original = evidence_path.read_bytes()
    evidence_path.write_bytes(original[:-2] + b'0"\n')
    with pytest.raises(ContractValidationError):
        verify_published_step0_reconstruction_evidence_bundle(published)

    evidence_path.write_bytes(b"{}\n")
    with pytest.raises(ContractValidationError, match="missing required fields"):
        verify_published_step0_reconstruction_evidence_bundle(published)

    # Restore a valid artifact then mutate only scope under the original digest.
    evidence_path.write_bytes(original)
    mutated = original.replace(
        b'"card4-step-0-model-identity-only"',
        b'"card4-step-0-model-identity-MUTATED"',
        1,
    )
    evidence_path.write_bytes(mutated)
    with pytest.raises(ContractValidationError, match="scope mismatch|digest"):
        verify_published_step0_reconstruction_evidence_bundle(published)

    with pytest.raises(ContractValidationError, match="normalized relative"):
        publish_step0_reconstruction_evidence_bundle(
            root=workspace_tmp_path,
            relative_directory="../escape",
            evidence=ok,
            run_manifest_bytes=payload,
        )


def test_step0_publication_interrupted_and_missing_manifest(
    workspace_tmp_path: Path,
) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[8]
    _, payload = _manifest(arm="C", paired_run_seed=seed)
    ok = reconstruct_registered_step0_model_identity(
        arm="C",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
    )
    with pytest.raises(PublicationInterrupted):
        atomic_publish_directory(
            root=workspace_tmp_path,
            relative_directory="evidence/interrupted",
            child_artifacts={"run_manifest.jsonl": payload},
            final_manifest_name=STEP0_EVIDENCE_FILENAME,
            final_manifest_bytes=serialize_step0_reconstruction_evidence(ok),
            inject_interruption=True,
            release_reservation_on_failure=True,
        )
    assert not (workspace_tmp_path / "evidence/interrupted").exists()
    # Prospective step-0 publication may retry the same relative path after interrupt.
    republished = publish_step0_reconstruction_evidence_bundle(
        root=workspace_tmp_path,
        relative_directory="evidence/interrupted",
        evidence=ok,
        run_manifest_bytes=payload,
    )
    assert (
        verify_published_step0_reconstruction_evidence_bundle(republished) == ok
    )

    missing = reconstruct_registered_step0_model_identity(
        arm="C",
        paired_run_seed=seed,
        run_manifest_bytes=None,
    )
    assert missing.disposition is Step0ReconstructionDisposition.MISSING
    malformed = reconstruct_registered_step0_model_identity(
        arm="C",
        paired_run_seed=seed,
        run_manifest_bytes=b"{}\n",
    )
    assert malformed.disposition is Step0ReconstructionDisposition.FAIL


def test_step0_publish_rejects_mismatched_run_manifest(
    workspace_tmp_path: Path,
) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[1]
    evidence = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=_manifest(arm="A", paired_run_seed=seed)[1],
    )
    wrong_manifest = _manifest(arm="B", paired_run_seed=seed)[1]
    with pytest.raises(ContractValidationError, match="disagrees with sealed run_manifest"):
        publish_step0_reconstruction_evidence_bundle(
            root=workspace_tmp_path,
            relative_directory="evidence/mismatch",
            evidence=evidence,
            run_manifest_bytes=wrong_manifest,
        )
    assert not (workspace_tmp_path / "evidence/mismatch").exists()


def test_sealed_publication_updates_terminal_missing_reason(
    workspace_tmp_path: Path,
) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[9]
    _, payload = _manifest(arm="A", paired_run_seed=seed)
    verified = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=payload,
    )
    published = publish_step0_reconstruction_evidence_bundle(
        root=workspace_tmp_path,
        relative_directory="evidence/pub",
        evidence=verified,
        run_manifest_bytes=payload,
    )
    reason = classify_step0_terminal_missing_reason(
        Card4AuthoritativeSources(
            audited_step=0,
            step0_reconstruction_evidence=verified,
            step0_published_evidence_directory=published,
            synthetic_step0_compatibility=False,
        )
    )
    assert "sealed reconstruction publication independently verified" in reason
    assert MISSING_STEP0_PRODUCTION_AUTHORITY in reason

    # Synthetic compatibility must not leak into authoritative publication reason.
    synth = classify_step0_terminal_missing_reason(
        Card4AuthoritativeSources(
            audited_step=0,
            step0_model_state_sha256=verified.model_state_sha256,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            step0_published_evidence_directory=published,
        )
    )
    assert "synthetic step-0 compatibility" in synth

    fail_bind = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            step0_published_evidence_directory=workspace_tmp_path / "missing-dir",
            dataset_manifest_sha256=DATASET,
        )
    )
    assert fail_bind.state is Card4BindingState.MISMATCH
