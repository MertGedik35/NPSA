from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest
import torch

from npsa.experiments.mreh_isolation.analysis_validation import (
    reconstruct_checkpoint_model_state_sha256,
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
)
from npsa.experiments.mreh_isolation.card4_step0_reconstruction import (
    reconstruct_registered_step0_model_identity,
)
from npsa.experiments.mreh_isolation.card4_step600_reconstruction import (
    MISSING_STEP600_PUBLICATION_REQUIREMENT,
    STEP600_EVIDENCE_STATUS,
    STEP600_NORMATIVE_PUBLICATION_ACTIVE,
    Step600ReconstructionDisposition,
    Step600ReconstructionEvidence,
    deserialize_step600_reconstruction_evidence,
    independently_verify_step600_reconstruction_evidence,
    publish_step600_reconstruction_evidence_bundle,
    reconstruct_registered_step600_checkpoint_identity,
    serialize_step600_reconstruction_evidence,
    verify_published_step600_reconstruction_evidence_bundle,
)
from npsa.experiments.mreh_isolation.checkpoint import encode_diagnostic_checkpoint
from npsa.experiments.mreh_isolation.runner_config import (
    CONTRACT_VERSION,
    ExecutionAuthorization,
    ExecutionMode,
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
    root = Path("tmp/card4-step600-tests").resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="case-", dir=root))
    try:
        yield path
    finally:
        shutil.rmtree(path)


def _manifest(*, arm: str = "A", paired_run_seed: int = 101, commit: str = COMMIT):
    authorization = ExecutionAuthorization.synthetic_fixture("step600")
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


def _fixture_encode_authorization() -> ExecutionAuthorization:
    # Software-only fixture encoding against WP4 run identities. This is not a
    # scientific GO; reconstruct_* still treats evidence as non-activating.
    return ExecutionAuthorization(
        mode=ExecutionMode.SCIENTIFIC,
        authorization_sha256="a" * 64,
        reviewed=True,
        test_only=False,
    )


def _build_synthetic_checkpoint_bundle(
    root: Path,
    *,
    arm: str,
    paired_run_seed: int,
    run_id: str,
    result_id: str,
):
    tensors = {
        "model.weight": ("model", torch.tensor([[1.0, 2.0]], dtype=torch.float64)),
        "optimizer.step": ("optimizer", torch.tensor(1, dtype=torch.int64)),
    }
    auth = _fixture_encode_authorization()
    # Provisional encode to discover reconstructed model-state digest.
    provisional = encode_diagnostic_checkpoint(
        authorization=auth,
        run_id=run_id,
        result_id=result_id,
        paired_run_seed=paired_run_seed,
        arm=arm,
        encoder_version=(
            f"g0-mreh-iso/encoder-v1/seed-{paired_run_seed}/arm-{arm}/step-600/"
            f"state-{'a' * 64}"
        ),
        model_state_sha256="a" * 64,
        model_configuration_sha256="b" * 64,
        optimizer_configuration_sha256="c" * 64,
        tensors=tensors,
    )
    model_state = reconstruct_checkpoint_model_state_sha256(provisional.metadata)
    encoder = (
        f"g0-mreh-iso/encoder-v1/seed-{paired_run_seed}/arm-{arm}/step-600/"
        f"state-{model_state}"
    )
    encoded = encode_diagnostic_checkpoint(
        authorization=auth,
        run_id=run_id,
        result_id=result_id,
        paired_run_seed=paired_run_seed,
        arm=arm,
        encoder_version=encoder,
        model_state_sha256=model_state,
        model_configuration_sha256="b" * 64,
        optimizer_configuration_sha256="c" * 64,
        tensors=tensors,
    )
    (root / "metadata.json").write_bytes(encoded.metadata_bytes)
    for relative, data in encoded.tensor_bytes.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    allowlist = {
        "model.weight": ("model", "float64", (1, 2)),
        "optimizer.step": ("optimizer", "int64", ()),
    }
    return encoded, allowlist


def test_valid_synthetic_step600_reconstruction_and_digest(
    workspace_tmp_path: Path,
) -> None:
    assert STEP600_NORMATIVE_PUBLICATION_ACTIVE is False
    assert STEP600_EVIDENCE_STATUS == "PROSPECTIVE_NOT_ACTIVATED"
    assert CONTRACT_VERSION == "0.1.3-draft"
    seed = REGISTERED_PAIRED_RUN_SEEDS[0]
    manifest, run_bytes = _manifest(arm="A", paired_run_seed=seed)
    bundle = workspace_tmp_path / "ckpt"
    bundle.mkdir()
    encoded, allowlist = _build_synthetic_checkpoint_bundle(
        bundle,
        arm="A",
        paired_run_seed=seed,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
    )
    first = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist,
        checkpoint_bundle_relative_directory="ckpt",
    )
    second = reconstruct_registered_step600_checkpoint_identity(
        run_manifest=manifest,
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist,
        checkpoint_bundle_relative_directory="ckpt",
    )
    assert first.disposition is Step600ReconstructionDisposition.VERIFIED_STRUCTURAL
    assert second == first
    assert first.completed_step == 600
    assert first.model_state_sha256 == encoded.metadata.model_state_sha256
    assert MISSING_STEP600_PUBLICATION_REQUIREMENT in first.notes

    raw = serialize_step600_reconstruction_evidence(first)
    assert deserialize_step600_reconstruction_evidence(raw) == first
    published = publish_step600_reconstruction_evidence_bundle(
        root=workspace_tmp_path,
        relative_directory="evidence/step600",
        evidence=first,
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded.metadata_bytes,
    )
    reopened = verify_published_step600_reconstruction_evidence_bundle(
        published,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist,
    )
    assert reopened.disposition is Step600ReconstructionDisposition.VERIFIED_STRUCTURAL
    assert reopened.reconstruction_evidence_sha256 == first.reconstruction_evidence_sha256


def test_tamper_and_identity_mismatches(workspace_tmp_path: Path) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[1]
    manifest, run_bytes = _manifest(arm="A", paired_run_seed=seed)
    bundle = workspace_tmp_path / "ckpt"
    bundle.mkdir()
    encoded, allowlist = _build_synthetic_checkpoint_bundle(
        bundle,
        arm="A",
        paired_run_seed=seed,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
    )
    ok = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist,
    )
    assert ok.disposition is Step600ReconstructionDisposition.VERIFIED_STRUCTURAL

    tensor_path = bundle / "tensors/model.weight.bin"
    tensor_path.write_bytes(tensor_path.read_bytes() + b"x")
    tampered_tensor = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist,
    )
    assert tampered_tensor.disposition is Step600ReconstructionDisposition.FAIL

    shutil.rmtree(bundle)
    bundle.mkdir()
    encoded2, allowlist2 = _build_synthetic_checkpoint_bundle(
        bundle,
        arm="A",
        paired_run_seed=seed,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
    )
    (bundle / "metadata.json").write_bytes(b"{}\n")
    bad_meta = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded2.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist2,
    )
    assert bad_meta.disposition is Step600ReconstructionDisposition.FAIL

    missing_file_root = workspace_tmp_path / "missing-child"
    missing_file_root.mkdir()
    (missing_file_root / "metadata.json").write_bytes(encoded2.metadata_bytes)
    missing_child = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded2.metadata_bytes,
        checkpoint_bundle_root=missing_file_root,
        checkpoint_tensor_allowlist=allowlist2,
    )
    assert missing_child.disposition is Step600ReconstructionDisposition.FAIL

    missing_manifest = reconstruct_registered_step600_checkpoint_identity(
        checkpoint_metadata_bytes=encoded2.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist2,
    )
    assert missing_manifest.disposition is Step600ReconstructionDisposition.MISSING

    wrong_arm_manifest, wrong_arm_bytes = _manifest(arm="B", paired_run_seed=seed)
    shutil.rmtree(bundle)
    bundle.mkdir()
    encoded3, allowlist3 = _build_synthetic_checkpoint_bundle(
        bundle,
        arm="A",
        paired_run_seed=seed,
        run_id=wrong_arm_manifest.run_id,
        result_id=wrong_arm_manifest.result_id,
    )
    wrong_arm = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=wrong_arm_bytes,
        checkpoint_metadata_bytes=encoded3.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist3,
    )
    assert wrong_arm.disposition is Step600ReconstructionDisposition.FAIL

    wrong_commit = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist3,
        expected_experiment_commit="b" * 40,
    )
    # bundle was rebuilt for wrong_arm; rebuild aligned bundle for commit check
    shutil.rmtree(bundle)
    bundle.mkdir()
    encoded4, allowlist4 = _build_synthetic_checkpoint_bundle(
        bundle,
        arm="A",
        paired_run_seed=seed,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
    )
    wrong_commit = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded4.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist4,
        expected_experiment_commit="b" * 40,
    )
    assert wrong_commit.disposition is Step600ReconstructionDisposition.FAIL
    assert any("experiment_commit" in reason for reason in wrong_commit.reasons)

    wrong_env = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded4.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist4,
        expected_environment_identity_sha256="f" * 64,
    )
    assert wrong_env.disposition is Step600ReconstructionDisposition.FAIL

    wrong_state = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded4.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist4,
        claimed_model_state_sha256="1" * 64,
    )
    assert wrong_state.disposition is Step600ReconstructionDisposition.FAIL
    _ = allowlist


def test_fabricated_verified_object_and_step0_substitution(
    workspace_tmp_path: Path,
) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[2]
    manifest, run_bytes = _manifest(arm="A", paired_run_seed=seed)
    bundle = workspace_tmp_path / "ckpt"
    bundle.mkdir()
    encoded, allowlist = _build_synthetic_checkpoint_bundle(
        bundle,
        arm="A",
        paired_run_seed=seed,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
    )
    ok = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist,
    )
    fabricated = Step600ReconstructionEvidence(
        disposition=Step600ReconstructionDisposition.VERIFIED_STRUCTURAL,
        schema=ok.schema,
        status=ok.status,
        arm=ok.arm,
        paired_run_seed=ok.paired_run_seed,
        completed_step=600,
        run_id=ok.run_id,
        result_id=ok.result_id,
        run_manifest_sha256=ok.run_manifest_sha256,
        checkpoint_metadata_sha256=ok.checkpoint_metadata_sha256,
        model_state_sha256="a" * 64,
        model_configuration_sha256="b" * 64,
        encoder_version=ok.encoder_version,
        experiment_source_commit=ok.experiment_source_commit,
        environment_identity_sha256=ok.environment_identity_sha256,
        checkpoint_bundle_relative_directory=None,
        reconstruction_implementation_id=ok.reconstruction_implementation_id,
        reconstruction_evidence_sha256=ok.reconstruction_evidence_sha256,
        synthetic_fixture=False,
        reasons=(),
        notes=(),
    )
    verified = independently_verify_step600_reconstruction_evidence(
        fabricated,
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist,
    )
    assert verified.disposition is Step600ReconstructionDisposition.FAIL

    with pytest.raises(ContractValidationError):
        deserialize_step600_reconstruction_evidence(
            serialize_step600_reconstruction_evidence(ok)[:-2] + b'0"\n'
        )

    # Step-0 evidence on a step-600 bind cannot replace checkpoint authority.
    step0 = reconstruct_registered_step0_model_identity(
        arm="A",
        paired_run_seed=seed,
        run_manifest_bytes=run_bytes,
    )
    substituted = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=600,
            run_manifest_bytes=run_bytes,
            step0_reconstruction_evidence=step0,
            dataset_manifest_sha256=DATASET,
        )
    )
    assert substituted.state is Card4BindingState.MISSING
    assert any("checkpoint" in reason for reason in substituted.reasons)

    fail_bind = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=600,
            step600_reconstruction_evidence=verified,
            dataset_manifest_sha256=DATASET,
        )
    )
    assert fail_bind.state is Card4BindingState.MISMATCH


def test_fabricated_verified_evidence_fails_before_unrelated_missing(
    workspace_tmp_path: Path,
) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[8]
    manifest, run_bytes = _manifest(arm="C", paired_run_seed=seed)
    bundle = workspace_tmp_path / "ckpt"
    bundle.mkdir()
    encoded, allowlist = _build_synthetic_checkpoint_bundle(
        bundle,
        arm="C",
        paired_run_seed=seed,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
    )
    ok = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist,
    )
    fabricated = Step600ReconstructionEvidence(
        disposition=Step600ReconstructionDisposition.VERIFIED_STRUCTURAL,
        schema=ok.schema,
        status=ok.status,
        arm=ok.arm,
        paired_run_seed=ok.paired_run_seed,
        completed_step=600,
        run_id=ok.run_id,
        result_id=ok.result_id,
        run_manifest_sha256=ok.run_manifest_sha256,
        checkpoint_metadata_sha256=ok.checkpoint_metadata_sha256,
        model_state_sha256="a" * 64,
        model_configuration_sha256="b" * 64,
        encoder_version=ok.encoder_version,
        experiment_source_commit=ok.experiment_source_commit,
        environment_identity_sha256=ok.environment_identity_sha256,
        checkpoint_bundle_relative_directory=None,
        reconstruction_implementation_id=ok.reconstruction_implementation_id,
        reconstruction_evidence_sha256=ok.reconstruction_evidence_sha256,
        synthetic_fixture=False,
        reasons=(),
        notes=(),
    )
    bound = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=600,
            run_manifest_bytes=run_bytes,
            checkpoint_metadata_bytes=encoded.metadata_bytes,
            checkpoint_bundle_root=bundle,
            checkpoint_tensor_allowlist=allowlist,
            step600_reconstruction_evidence=fabricated,
            dataset_manifest_sha256=DATASET,
        )
    )
    assert bound.state is Card4BindingState.MISMATCH


def test_fail_outranks_missing_when_checkpoint_sources_are_present(
    workspace_tmp_path: Path,
) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[4]
    manifest, run_bytes = _manifest(arm="B", paired_run_seed=seed)
    bundle = workspace_tmp_path / "ckpt"
    bundle.mkdir()
    encoded, allowlist = _build_synthetic_checkpoint_bundle(
        bundle,
        arm="B",
        paired_run_seed=seed,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
    )
    tensor_path = bundle / "tensors" / "model.weight.bin"
    tensor_path.write_bytes(tensor_path.read_bytes() + b"x")

    missing_evidence = reconstruct_registered_step600_checkpoint_identity(
        synthetic_fixture=True,
    )
    assert missing_evidence.disposition is Step600ReconstructionDisposition.MISSING

    # Incomplete Card 4 census sources would otherwise soft-MISSING, but sealed
    # checkpoint failure must outrank that disposition.
    bound = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=600,
            run_manifest_bytes=run_bytes,
            checkpoint_metadata_bytes=encoded.metadata_bytes,
            checkpoint_bundle_root=bundle,
            checkpoint_tensor_allowlist=allowlist,
            step600_reconstruction_evidence=missing_evidence,
            dataset_manifest_sha256=DATASET,
        )
    )
    assert bound.state is Card4BindingState.MISMATCH
    assert any(
        "tensor" in reason.lower() or "checkpoint" in reason.lower()
        for reason in bound.reasons
    )


def test_available_manifest_fails_before_unrelated_missing_inputs() -> None:
    bad = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=b"{}\n",
        checkpoint_metadata_bytes=None,
        checkpoint_bundle_root=None,
        checkpoint_tensor_allowlist=None,
    )
    assert bad.disposition is Step600ReconstructionDisposition.FAIL
    assert any("run manifest" in reason.lower() for reason in bad.reasons)


def test_malformed_checkpoint_fails_even_without_run_manifest() -> None:
    bad = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=None,
        checkpoint_metadata_bytes=b"{}\n",
    )
    assert bad.disposition is Step600ReconstructionDisposition.FAIL
    assert any("checkpoint metadata" in reason.lower() for reason in bad.reasons)


def test_available_checkpoint_metadata_fails_before_unrelated_missing_inputs() -> None:
    _, run_bytes = _manifest(arm="C", paired_run_seed=REGISTERED_PAIRED_RUN_SEEDS[5])
    bad = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=b"{}\n",
        checkpoint_bundle_root=None,
        checkpoint_tensor_allowlist=None,
    )
    assert bad.disposition is Step600ReconstructionDisposition.FAIL
    assert any("checkpoint metadata" in reason.lower() for reason in bad.reasons)


def test_source_identity_mismatch_fails_before_missing_bundle(
    workspace_tmp_path: Path,
) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[7]
    manifest_b, run_bytes_b = _manifest(arm="B", paired_run_seed=seed)
    bundle = workspace_tmp_path / "ckpt-a"
    bundle.mkdir()
    encoded_a, _ = _build_synthetic_checkpoint_bundle(
        bundle,
        arm="A",
        paired_run_seed=seed,
        run_id=manifest_b.run_id,
        result_id=manifest_b.result_id,
    )
    mismatched = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes_b,
        checkpoint_metadata_bytes=encoded_a.metadata_bytes,
        checkpoint_bundle_root=None,
        checkpoint_tensor_allowlist=None,
    )
    assert mismatched.disposition is Step600ReconstructionDisposition.FAIL
    assert any("arm/seed" in reason.lower() for reason in mismatched.reasons)


def test_checkpoint_object_disagreement_outranks_missing(
    workspace_tmp_path: Path,
) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[6]
    manifest, run_bytes = _manifest(arm="A", paired_run_seed=seed)
    first = workspace_tmp_path / "first"
    first.mkdir()
    encoded_a, _ = _build_synthetic_checkpoint_bundle(
        first,
        arm="A",
        paired_run_seed=seed,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
    )
    tensors = {
        "model.weight": ("model", torch.tensor([[3.0, 4.0]], dtype=torch.float64)),
        "optimizer.step": ("optimizer", torch.tensor(2, dtype=torch.int64)),
    }
    auth = _fixture_encode_authorization()
    provisional = encode_diagnostic_checkpoint(
        authorization=auth,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
        paired_run_seed=seed,
        arm="A",
        encoder_version=(
            f"g0-mreh-iso/encoder-v1/seed-{seed}/arm-A/step-600/state-{'a' * 64}"
        ),
        model_state_sha256="a" * 64,
        model_configuration_sha256="b" * 64,
        optimizer_configuration_sha256="c" * 64,
        tensors=tensors,
    )
    model_state = reconstruct_checkpoint_model_state_sha256(provisional.metadata)
    alt = encode_diagnostic_checkpoint(
        authorization=auth,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
        paired_run_seed=seed,
        arm="A",
        encoder_version=(
            f"g0-mreh-iso/encoder-v1/seed-{seed}/arm-A/step-600/state-{model_state}"
        ),
        model_state_sha256=model_state,
        model_configuration_sha256="b" * 64,
        optimizer_configuration_sha256="c" * 64,
        tensors=tensors,
    )
    assert alt.metadata != encoded_a.metadata
    bound = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=600,
            run_manifest_bytes=run_bytes,
            checkpoint=alt.metadata,
            checkpoint_metadata_bytes=encoded_a.metadata_bytes,
            dataset_manifest_sha256=DATASET,
        )
    )
    assert bound.state is Card4BindingState.MISMATCH
    assert any("checkpoint" in reason.lower() for reason in bound.reasons)


def test_placeholder_evidence_round_trips_through_durable_api() -> None:
    missing = reconstruct_registered_step600_checkpoint_identity(
        synthetic_fixture=True,
    )
    assert missing.disposition is Step600ReconstructionDisposition.MISSING
    raw = serialize_step600_reconstruction_evidence(missing)
    assert deserialize_step600_reconstruction_evidence(raw) == missing

    failed = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=b"{}\n",
    )
    assert failed.disposition is Step600ReconstructionDisposition.FAIL
    failed_raw = serialize_step600_reconstruction_evidence(failed)
    assert deserialize_step600_reconstruction_evidence(failed_raw) == failed


def test_fail_precedence_and_production_pass_firewall() -> None:
    assert CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE is False
    assert STEP600_NORMATIVE_PUBLICATION_ACTIVE is False
    assert MISSING_STEP600_PUBLICATION_REQUIREMENT
    assert STEP600_EVIDENCE_STATUS == "PROSPECTIVE_NOT_ACTIVATED"
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        assert_production_pass_still_blocked()
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        refuse_correctness_evidence_production_pass_injection()


def test_unsafe_publication_path_rejected(workspace_tmp_path: Path) -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[3]
    manifest, run_bytes = _manifest(arm="A", paired_run_seed=seed)
    bundle = workspace_tmp_path / "ckpt"
    bundle.mkdir()
    encoded, allowlist = _build_synthetic_checkpoint_bundle(
        bundle,
        arm="A",
        paired_run_seed=seed,
        run_id=manifest.run_id,
        result_id=manifest.result_id,
    )
    evidence = reconstruct_registered_step600_checkpoint_identity(
        run_manifest_bytes=run_bytes,
        checkpoint_metadata_bytes=encoded.metadata_bytes,
        checkpoint_bundle_root=bundle,
        checkpoint_tensor_allowlist=allowlist,
    )
    with pytest.raises(ContractValidationError, match="normalized relative"):
        publish_step600_reconstruction_evidence_bundle(
            root=workspace_tmp_path,
            relative_directory="../escape",
            evidence=evidence,
            run_manifest_bytes=run_bytes,
            checkpoint_metadata_bytes=encoded.metadata_bytes,
        )
