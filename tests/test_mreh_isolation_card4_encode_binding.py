from __future__ import annotations

import pytest
import torch

from npsa.experiments.mreh_isolation.analysis_schema import (
    CorrectnessEvidence,
    EvidenceState,
    GateEvidence,
)
from npsa.experiments.mreh_isolation.arms import ArmName, model_state_sha256
from npsa.experiments.mreh_isolation.card4_encode_observation import (
    build_card4_encode_observation,
    reconstruct_card4_encode_observation,
)
from npsa.experiments.mreh_isolation.card4_freeze_candidate import (
    CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE,
    Card4DiagnosticSelection,
    Card4EpisodeRef,
    Card4IdentityAuthority,
    Card4Stratum,
    select_card4_diagnostic_episodes,
)
from npsa.experiments.mreh_isolation.card4_observer_bound_evidence import (
    Card4IntegratedEvidenceObserver,
    expected_block_indices_from_session_trace,
)
from npsa.experiments.mreh_isolation.card4_provisional_evidence import Card4EvidenceState
from npsa.experiments.mreh_isolation.card4_registered_binding import (
    REGISTERED_MEMORIZATION_PER_FAMILY,
    REGISTERED_TRAIN_EPISODE_COUNT,
    Card4AuthoritativeSources,
    Card4BindingState,
    assert_production_pass_still_blocked,
    assert_registered_card4_census_requirements,
    bind_card4_registered_sources,
    classify_registered_census_gate,
)
from npsa.experiments.mreh_isolation.checkpoint import CheckpointMetadata, TensorDescriptor
from npsa.experiments.mreh_isolation.manifests import (
    MemorizationSelection,
    build_fixture_manifest,
    select_memorization_episodes,
)
from npsa.experiments.mreh_isolation.run_provenance import build_run_manifest
from npsa.experiments.mreh_isolation.runner_config import EncoderVersion
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    LayoutTemplate,
    QueryFamily,
    Split,
)
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    sha256_hex,
)
from integrated_helpers import make_integrated_model
from mreh_isolation_helpers import sealed_episode


def _run_observer(*, model_state: str | None = None):
    model = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    model.eval()
    state = model_state_sha256(model) if model_state is None else model_state
    encoder = EncoderVersion(
        paired_run_seed=101,
        arm=ArmName.FULL,
        completed_updates=0,
        model_state_sha256=state,
    ).value
    tokens = torch.arange(8, dtype=torch.int64).unsqueeze(0) % 17
    store = model.create_store(session_id="session-a", encoder_version=encoder)
    observer = Card4IntegratedEvidenceObserver(
        routing_block_size=model.config.routing_block_size,
        synthetic_fixture=True,
        arm="A",
        paired_run_seed=101,
        model_state_sha256=state,
        study_id="study-card4",
    )
    with torch.no_grad():
        output = model(
            tokens,
            encoder_version=encoder,
            session_ids=("session-a",),
            stores=(store,),
            block_evidence_observer=observer,
        )
    return model, observer, output, encoder, state


def test_encode_observation_serialization_and_reconstruction() -> None:
    _, observer, output, _, state = _run_observer()
    expected = expected_block_indices_from_session_trace(len(output.session_traces[0].blocks))
    evidence = observer.materialize_provisional_evidence(expected_block_indices=expected)
    assert evidence.state is Card4EvidenceState.PASS
    sealed = observer.sealed_encode_observations()
    assert len(sealed) == len(expected)
    for item in sealed:
        rebuilt = reconstruct_card4_encode_observation(item.primitive())
        assert rebuilt == item
        assert "encode_input_tensor_id" not in item.primitive()
        assert item.encode_input_is_pre_fusion is True
        assert item.encode_input_is_not_fused is True
        assert item.model_state_sha256 == state
        assert item.published_store_version == item.block_index + 1
        assert item.block_attestation_payload_sha256 is not None


def test_encode_observation_digest_substitution_fails() -> None:
    observation = build_card4_encode_observation(
        session_id="session-a",
        block_index=0,
        encoder_version="encoder-v1",
        encode_input_digest="a" * 64,
        encode_input_is_pre_fusion=True,
        encode_input_is_not_fused=True,
        prepare_snapshot_payload_sha256="b" * 64,
        published_store_version=1,
    )
    tampered = dict(observation.primitive())
    tampered["encode_input_digest"] = "c" * 64
    with pytest.raises(ContractValidationError, match="payload_sha256"):
        reconstruct_card4_encode_observation(tampered)
    coerced = dict(observation.primitive())
    coerced["encode_input_is_pre_fusion"] = "false"
    with pytest.raises(ContractValidationError, match="exact bool"):
        reconstruct_card4_encode_observation(coerced)
    coerced_int = dict(observation.primitive())
    coerced_int["block_index"] = False
    with pytest.raises(ContractValidationError, match="exact integer"):
        reconstruct_card4_encode_observation(coerced_int)


def test_observer_disabled_output_equivalence_preserved() -> None:
    model_a = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    model_a.eval()
    tokens = torch.arange(8, dtype=torch.int64).unsqueeze(0) % 17
    store_a = model_a.create_store(session_id="session-a", encoder_version="encoder-v1")
    with torch.no_grad():
        out_a = model_a(
            tokens,
            encoder_version="encoder-v1",
            session_ids=("session-a",),
            stores=(store_a,),
            block_evidence_observer=None,
        )
    model_b = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    model_b.eval()
    store_b = model_b.create_store(session_id="session-a", encoder_version="encoder-v1")
    observer = Card4IntegratedEvidenceObserver(
        routing_block_size=model_b.config.routing_block_size,
        synthetic_fixture=True,
    )
    with torch.no_grad():
        out_b = model_b(
            tokens,
            encoder_version="encoder-v1",
            session_ids=("session-a",),
            stores=(store_b,),
            block_evidence_observer=observer,
        )
    assert torch.equal(out_a.logits, out_b.logits)


def test_registered_census_rejects_wrong_counts_and_incomplete_is_missing() -> None:
    assert REGISTERED_TRAIN_EPISODE_COUNT == 2048
    assert REGISTERED_MEMORIZATION_PER_FAMILY == 256
    train = (
        sealed_episode(
            episode_id=1, template=LayoutTemplate.T0, query_family=QueryFamily.DIRECT
        ),
        sealed_episode(
            episode_id=2,
            template=LayoutTemplate.T0,
            query_family=QueryFamily.COMPOSITION,
        ),
    )
    memorization = select_memorization_episodes(train, per_family=1)
    with pytest.raises(ContractValidationError, match="2048"):
        assert_registered_card4_census_requirements(
            train_episodes=train,
            memorization_selection=memorization,
        )
    incomplete = Card4DiagnosticSelection(
        episodes=(
            Card4EpisodeRef(
                template_id="T0",
                query_family="direct",
                episode_id="1",
                episode_sha256="a" * 64,
                source_split="train",
            ),
        ),
        available_strata=(Card4Stratum("T0", "direct"),),
        missing_strata=(
            Card4Stratum("T0", "composition"),
            Card4Stratum("T1", "direct"),
            Card4Stratum("T1", "composition"),
        ),
    )
    assert classify_registered_census_gate(incomplete) is Card4EvidenceState.MISSING
    assert CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE is False


def _balanced_train_pair() -> tuple:
    return (
        sealed_episode(
            episode_id=7, template=LayoutTemplate.T0, query_family=QueryFamily.DIRECT
        ),
        sealed_episode(
            episode_id=8,
            template=LayoutTemplate.T0,
            query_family=QueryFamily.COMPOSITION,
        ),
    )


def test_binding_missing_sources_and_forged_authority() -> None:
    model, observer, output, encoder, state = _run_observer()
    expected = expected_block_indices_from_session_trace(len(output.session_traces[0].blocks))
    evidence = observer.materialize_provisional_evidence(expected_block_indices=expected)
    sealed = observer.sealed_encode_observations()
    train = _balanced_train_pair()
    episode = train[0]
    dataset = build_fixture_manifest(train)
    commit = "d" * 40
    run = build_run_manifest(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        paired_run_seed=101,
        arm_id="A",
        execution_environment={"device": "cpu"},
        training_configuration={
            "dtype": "float64",
            "steps": 600,
            "experiment_commit": commit,
        },
        run_id="run-101-A",
        result_id="result-101-A",
    )
    missing = bind_card4_registered_sources(
        Card4AuthoritativeSources(audited_step=0)
    )
    assert missing.state is Card4BindingState.MISSING
    empty_encode = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=run,
            step0_model_state_sha256=state,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=episode,
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=(),
            experiment_commit=commit,
        )
    )
    assert empty_encode.state is Card4BindingState.MISSING

    # Wrong seed/arm binding.
    wrong_run = build_run_manifest(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        paired_run_seed=211,
        arm_id="B",
        execution_environment={"device": "cpu"},
        training_configuration={"dtype": "float64", "experiment_commit": commit},
        run_id="run-211-B",
        result_id="result-211-B",
    )
    sources = Card4AuthoritativeSources(
        audited_step=0,
        run_manifest=wrong_run,
        step0_model_state_sha256=state,
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        train_episodes=train,
        memorization_selection=select_memorization_episodes(train, per_family=1),
        selected_episode=episode,
        encoder_version=encoder,
        session_trace_block_ids=(0, 1, 2),
        provisional_evidence=evidence,
        encode_observations=sealed,
        experiment_commit=commit,
    )
    mismatched = bind_card4_registered_sources(sources)
    assert mismatched.state is Card4BindingState.MISMATCH

    # Forged caller authority against incomplete registered census sources.
    forged = Card4IdentityAuthority(
        study_id="forged",
        session_id="session-a",
        encoder_version=encoder,
        model_state_sha256=state,
        experiment_commit=commit,
        expected_block_indices=(0, 1, 2),
    )
    # Still MISSING/MISMATCH because registered 2048 census cannot be satisfied by fixture.
    result = bind_card4_registered_sources(sources, claimed_authority=forged)
    assert result.state in {Card4BindingState.MISMATCH, Card4BindingState.MISSING}
    _ = model


def test_wrong_checkpoint_and_incomplete_trace_binding() -> None:
    model, observer, output, encoder, state = _run_observer()
    expected = expected_block_indices_from_session_trace(len(output.session_traces[0].blocks))
    evidence = observer.materialize_provisional_evidence(expected_block_indices=expected)
    sealed = observer.sealed_encode_observations()
    train = _balanced_train_pair()
    episode = train[0]
    dataset = build_fixture_manifest(train)
    commit = "f" * 40
    run = build_run_manifest(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        paired_run_seed=101,
        arm_id="A",
        execution_environment={"device": "cpu"},
        training_configuration={"dtype": "float64", "experiment_commit": commit},
        run_id="run-101-A",
        result_id="result-101-A",
    )
    tensor = torch.zeros(2, 2, dtype=torch.float64)
    raw = tensor.numpy().tobytes(order="C")
    descriptor = TensorDescriptor(
        name="model.weight",
        role="model",
        dtype="float64",
        shape=(2, 2),
        byte_count=len(raw),
        relative_path="tensors/model.weight.bin",
        sha256=sha256_hex(raw),
    )
    wrong_state = "e" * 64
    encoder_600 = EncoderVersion(
        paired_run_seed=101,
        arm=ArmName.FULL,
        completed_updates=600,
        model_state_sha256=wrong_state,
    ).value
    payload = {
        "arm": "A",
        "completed_step": 600,
        "encoder_version": encoder_600,
        "model_configuration_sha256": "1" * 64,
        "model_state_sha256": wrong_state,
        "optimizer_configuration_sha256": "2" * 64,
        "paired_run_seed": 101,
        "result_id": "result-101-A",
        "run_id": "run-101-A",
        "schema": "npsa-g0-mreh-checkpoint-v1",
        "tensors": [descriptor.primitive()],
    }
    checkpoint = CheckpointMetadata(
        run_id="run-101-A",
        result_id="result-101-A",
        paired_run_seed=101,
        arm="A",
        encoder_version=encoder_600,
        model_state_sha256=wrong_state,
        model_configuration_sha256="1" * 64,
        optimizer_configuration_sha256="2" * 64,
        tensors=(descriptor,),
        checkpoint_metadata_sha256=sha256_hex(canonical_json_bytes(payload)),
    )
    mem = select_memorization_episodes(train, per_family=1)
    bad_checkpoint = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=600,
            run_manifest=run,
            checkpoint=checkpoint,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=mem,
            selected_episode=episode,
            encoder_version=encoder,  # step-0 encoder vs step-600 audit
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=sealed,
            experiment_commit=commit,
        )
    )
    assert bad_checkpoint.state is Card4BindingState.MISMATCH

    incomplete_trace = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=run,
            step0_model_state_sha256=state,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=mem,
            selected_episode=episode,
            encoder_version=encoder,
            session_trace_block_ids=(0, 1),
            provisional_evidence=evidence,
            encode_observations=sealed,
            experiment_commit=commit,
        )
    )
    assert incomplete_trace.state is Card4BindingState.MISMATCH
    _ = model


def test_synthetic_production_confusion_and_wp5_firewall() -> None:
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        assert_production_pass_still_blocked()
    with pytest.raises(ContractValidationError, match="production PASS evidence is blocked"):
        CorrectnessEvidence(
            gates=tuple(
                GateEvidence(item.gate, EvidenceState.PASS, "a" * 64)
                for item in CorrectnessEvidence.missing().gates
            ),
            synthetic_fixture=False,
        )


def test_invalid_memorization_projection_rejected_by_selector_path() -> None:
    train = (
        sealed_episode(
            episode_id=1, template=LayoutTemplate.T0, query_family=QueryFamily.DIRECT
        ),
        sealed_episode(
            episode_id=2,
            template=LayoutTemplate.T0,
            query_family=QueryFamily.COMPOSITION,
        ),
    )
    canonical = select_memorization_episodes(train, per_family=1)
    invented = MemorizationSelection(
        direct_episode_hashes=canonical.composition_episode_hashes,
        composition_episode_hashes=canonical.direct_episode_hashes,
    )
    with pytest.raises(ContractValidationError, match="sealed deterministic projection"):
        select_card4_diagnostic_episodes(
            train_episodes=train,
            memorization_selection=invented,
        )
