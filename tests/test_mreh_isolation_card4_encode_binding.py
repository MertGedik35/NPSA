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
from npsa.experiments.mreh_isolation.card4_provisional_evidence import (
    Card4EvidenceState,
    build_card4_provisional_evidence,
)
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
from npsa.experiments.mreh_isolation.manifests import (
    MemorizationSelection,
    build_fixture_manifest,
    select_memorization_episodes,
)
from npsa.experiments.mreh_isolation.run_provenance import serialize_run_manifest
from npsa.experiments.mreh_isolation.runner_config import (
    CONTRACT_VERSION,
    EncoderVersion,
    ExecutionAuthorization,
    build_study_id,
    build_wp4_run_manifest,
    validate_wp4_run_manifest,
)
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    LayoutTemplate,
    QueryFamily,
)
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    sha256_hex,
)
from integrated_helpers import make_integrated_model
from mreh_isolation_helpers import sealed_episode


COMMIT = "a" * 40
H64 = "b" * 64


def _run_observer(*, study_id: str | None = "study-card4"):
    model = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    model.eval()
    state = model_state_sha256(model)
    encoder = EncoderVersion(
        paired_run_seed=101,
        arm=ArmName.FULL,
        completed_updates=0,
        model_state_sha256=state,
    ).value
    # Three routing blocks (registered Card 4 session geometry).
    tokens = torch.arange(6, dtype=torch.int64).unsqueeze(0) % 17
    store = model.create_store(session_id="session-a", encoder_version=encoder)
    observer = Card4IntegratedEvidenceObserver(
        routing_block_size=model.config.routing_block_size,
        synthetic_fixture=True,
        arm="A",
        paired_run_seed=101,
        model_state_sha256=state,
        study_id=study_id,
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


def _balanced_train_pair():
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


def _wp4_manifest(*, dataset_manifest_sha256: str, experiment_commit: str = COMMIT):
    authorization = ExecutionAuthorization.synthetic_fixture()
    study_id = build_study_id(
        dataset_manifest_sha256=dataset_manifest_sha256,
        execution_authorization_sha256=authorization.authorization_sha256,
        experiment_commit=experiment_commit,
    )
    manifest = build_wp4_run_manifest(
        study_id=study_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        environment_sha256=H64,
        arm_manifest_sha256=H64,
        batch_schedule_sha256=H64,
        execution_authorization_sha256=authorization.authorization_sha256,
        experiment_commit=experiment_commit,
        paired_run_seed=101,
        arm="A",
    )
    validate_wp4_run_manifest(manifest)
    return manifest, study_id, authorization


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


def test_encode_observation_digest_substitution_and_coercion_fail() -> None:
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


def test_observer_disabled_output_equivalence_preserved() -> None:
    model_a = make_integrated_model(seed=9101, block_size=2, width=3, k=2)
    model_a.eval()
    tokens = torch.arange(6, dtype=torch.int64).unsqueeze(0) % 17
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
    train = _balanced_train_pair()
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


def test_wp4_manifest_field_placement_is_authoritative() -> None:
    train = _balanced_train_pair()
    dataset = build_fixture_manifest(train)
    manifest, study_id, _ = _wp4_manifest(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256
    )
    assert "experiment_commit" in manifest.execution_environment
    assert "study_id" in manifest.execution_environment
    assert "experiment_commit" not in manifest.training_configuration
    assert manifest.training_configuration["contract_version"] == CONTRACT_VERSION
    assert manifest.execution_environment["study_id"] == study_id
    assert manifest.execution_environment["experiment_commit"] == COMMIT

    model, observer, output, encoder, state = _run_observer(study_id=study_id)
    expected = expected_block_indices_from_session_trace(len(output.session_traces[0].blocks))
    evidence = observer.materialize_provisional_evidence(expected_block_indices=expected)
    sealed = observer.sealed_encode_observations()
    result = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=sealed,
            experiment_commit=COMMIT,
        )
    )
    # Must not miss solely because binder looked in training_configuration.
    assert not any("training_configuration" in reason for reason in result.reasons)
    assert result.state in {Card4BindingState.MISSING, Card4BindingState.MISMATCH}
    _ = model


def test_wrong_study_id_and_wrong_experiment_commit() -> None:
    train = _balanced_train_pair()
    dataset = build_fixture_manifest(train)
    manifest, study_id, _ = _wp4_manifest(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256
    )
    model, observer, output, encoder, state = _run_observer(study_id="wrong-study")
    expected = expected_block_indices_from_session_trace(len(output.session_traces[0].blocks))
    evidence = observer.materialize_provisional_evidence(expected_block_indices=expected)
    sealed = observer.sealed_encode_observations()
    base = dict(
        audited_step=0,
        run_manifest=manifest,
        run_manifest_bytes=serialize_run_manifest(manifest),
        step0_model_state_sha256=state,
        step0_model_state_reconstructed=True,
        synthetic_step0_compatibility=True,
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        train_episodes=train,
        memorization_selection=select_memorization_episodes(train, per_family=1),
        selected_episode=train[0],
        encoder_version=encoder,
        session_trace_block_ids=(0, 1, 2),
        provisional_evidence=evidence,
        encode_observations=sealed,
        experiment_commit=COMMIT,
    )
    wrong_study = bind_card4_registered_sources(Card4AuthoritativeSources(**base))
    assert wrong_study.state is Card4BindingState.MISMATCH
    assert any("study_id" in reason for reason in wrong_study.reasons)

    model2, observer2, output2, encoder2, state2 = _run_observer(study_id=study_id)
    expected2 = expected_block_indices_from_session_trace(
        len(output2.session_traces[0].blocks)
    )
    evidence2 = observer2.materialize_provisional_evidence(expected_block_indices=expected2)
    sealed2 = observer2.sealed_encode_observations()
    wrong_commit = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state2,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder2,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence2,
            encode_observations=sealed2,
            experiment_commit="c" * 40,
        )
    )
    assert wrong_commit.state is Card4BindingState.MISMATCH
    assert any("experiment_commit" in reason for reason in wrong_commit.reasons)
    _ = model


def test_encode_prepare_digest_mismatch_is_rejected() -> None:
    train = _balanced_train_pair()
    dataset = build_fixture_manifest(train)
    manifest, study_id, _ = _wp4_manifest(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256
    )
    _, observer, output, encoder, state = _run_observer(study_id=study_id)
    expected = expected_block_indices_from_session_trace(len(output.session_traces[0].blocks))
    evidence = observer.materialize_provisional_evidence(expected_block_indices=expected)
    sealed = list(observer.sealed_encode_observations())
    # Keep individually valid digests but break prepare↔attestation consistency.
    broken = build_card4_encode_observation(
        session_id=sealed[0].session_id,
        block_index=sealed[0].block_index,
        encoder_version=sealed[0].encoder_version,
        encode_input_digest=sealed[0].encode_input_digest,
        encode_input_is_pre_fusion=True,
        encode_input_is_not_fused=True,
        prepare_snapshot_payload_sha256="d" * 64,
        published_store_version=sealed[0].published_store_version,
        model_state_sha256=sealed[0].model_state_sha256,
        block_attestation_payload_sha256=sealed[0].block_attestation_payload_sha256,
    )
    sealed[0] = broken
    result = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=tuple(sealed),
            experiment_commit=COMMIT,
        )
    )
    assert result.state is Card4BindingState.MISMATCH
    assert any("prepare digest" in reason for reason in result.reasons)


def test_observer_fail_and_missing_override_matching_identities() -> None:
    train = _balanced_train_pair()
    dataset = build_fixture_manifest(train)
    manifest, study_id, _ = _wp4_manifest(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256
    )
    model, observer, output, encoder, state = _run_observer(study_id=study_id)
    expected = expected_block_indices_from_session_trace(len(output.session_traces[0].blocks))
    evidence = observer.materialize_provisional_evidence(expected_block_indices=expected)
    sealed = observer.sealed_encode_observations()
    failed = build_card4_provisional_evidence(
        state=Card4EvidenceState.FAIL,
        synthetic_fixture=True,
        session_id=evidence.session_id,
        encoder_version=evidence.encoder_version,
        blocks=evidence.blocks,
        failure_reasons=("protocol violated",),
        arm=evidence.arm,
        paired_run_seed=evidence.paired_run_seed,
        model_state_sha256=evidence.model_state_sha256,
        study_id=study_id,
    )
    fail_result = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=failed,
            encode_observations=sealed,
            experiment_commit=COMMIT,
        )
    )
    assert fail_result.state is Card4BindingState.MISMATCH
    assert any("FAIL" in reason for reason in fail_result.reasons)

    # FAIL still outranks incomplete companion sources.
    fail_without_encode = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=failed,
            encode_observations=(),
            experiment_commit=COMMIT,
        )
    )
    assert fail_without_encode.state is Card4BindingState.MISMATCH

    missing_result = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=(),
            experiment_commit=COMMIT,
        )
    )
    assert missing_result.state is Card4BindingState.MISSING
    _ = model


def test_missing_model_state_authority_and_unreconstructed_step0() -> None:
    train = _balanced_train_pair()
    dataset = build_fixture_manifest(train)
    manifest, study_id, _ = _wp4_manifest(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256
    )
    _, observer, output, encoder, state = _run_observer(study_id=study_id)
    expected = expected_block_indices_from_session_trace(len(output.session_traces[0].blocks))
    evidence = observer.materialize_provisional_evidence(expected_block_indices=expected)
    sealed = observer.sealed_encode_observations()
    missing_state = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=sealed,
            experiment_commit=COMMIT,
        )
    )
    assert missing_state.state is Card4BindingState.MISSING
    caller_only = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=False,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=sealed,
            experiment_commit=COMMIT,
        )
    )
    assert caller_only.state is Card4BindingState.MISSING
    assert any("reconstruction" in reason for reason in caller_only.reasons)

    boolean_only = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=sealed,
            experiment_commit=COMMIT,
        )
    )
    assert boolean_only.state is Card4BindingState.MISSING
    assert any("standalone" in reason for reason in boolean_only.reasons)

    # Individually sealed encode rows without model-state identity remain MISSING.
    no_state_rows = []
    for item in sealed:
        no_state_rows.append(
            build_card4_encode_observation(
                session_id=item.session_id,
                block_index=item.block_index,
                encoder_version=item.encoder_version,
                encode_input_digest=item.encode_input_digest,
                encode_input_is_pre_fusion=True,
                encode_input_is_not_fused=True,
                prepare_snapshot_payload_sha256=item.prepare_snapshot_payload_sha256,
                published_store_version=item.published_store_version,
                model_state_sha256=None,
                block_attestation_payload_sha256=item.block_attestation_payload_sha256,
            )
        )
    missing_encode_state = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=tuple(no_state_rows),
            experiment_commit=COMMIT,
        )
    )
    assert missing_encode_state.state is Card4BindingState.MISSING
    assert any("model_state_sha256 is missing" in reason for reason in missing_encode_state.reasons)

    object_only = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=sealed,
            experiment_commit=COMMIT,
        )
    )
    assert object_only.state is Card4BindingState.MISSING
    assert any("run_manifest_bytes" in reason for reason in object_only.reasons)

    # Missing model-state on one row plus encoder mismatch on another → MISMATCH.
    mixed = list(no_state_rows)
    mixed[1] = build_card4_encode_observation(
        session_id=sealed[1].session_id,
        block_index=sealed[1].block_index,
        encoder_version="stale-encoder",
        encode_input_digest=sealed[1].encode_input_digest,
        encode_input_is_pre_fusion=True,
        encode_input_is_not_fused=True,
        prepare_snapshot_payload_sha256=sealed[1].prepare_snapshot_payload_sha256,
        published_store_version=sealed[1].published_store_version,
        model_state_sha256=sealed[1].model_state_sha256,
        block_attestation_payload_sha256=sealed[1].block_attestation_payload_sha256,
    )
    mixed_result = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=tuple(mixed),
            experiment_commit=COMMIT,
        )
    )
    assert mixed_result.state is Card4BindingState.MISMATCH

    other = (
        sealed_episode(
            episode_id=17, template=LayoutTemplate.T0, query_family=QueryFamily.DIRECT
        ),
        sealed_episode(
            episode_id=18,
            template=LayoutTemplate.T0,
            query_family=QueryFamily.COMPOSITION,
        ),
    )
    swapped = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=other,
            memorization_selection=select_memorization_episodes(other, per_family=1),
            selected_episode=other[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=sealed,
            experiment_commit=COMMIT,
        )
    )
    assert swapped.state is Card4BindingState.MISMATCH
    assert any("train corpus rebuild" in reason for reason in swapped.reasons)


def test_tampered_wp4_manifest_and_checkpoint_bytes_rejected() -> None:
    train = _balanced_train_pair()
    dataset = build_fixture_manifest(train)
    manifest, study_id, _ = _wp4_manifest(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256
    )
    encoded = bytearray(serialize_run_manifest(manifest))
    encoded[-2] ^= 0x01
    _, observer, output, encoder, state = _run_observer(study_id=study_id)
    expected = expected_block_indices_from_session_trace(len(output.session_traces[0].blocks))
    evidence = observer.materialize_provisional_evidence(expected_block_indices=expected)
    sealed = observer.sealed_encode_observations()
    tampered = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=0,
            run_manifest_bytes=bytes(encoded),
            step0_model_state_sha256=state,
            step0_model_state_reconstructed=True,
            synthetic_step0_compatibility=True,
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=sealed,
            experiment_commit=COMMIT,
        )
    )
    assert tampered.state is Card4BindingState.MISMATCH

    # Step-600 without authenticated checkpoint bytes is MISSING.
    missing_ckpt = bind_card4_registered_sources(
        Card4AuthoritativeSources(
            audited_step=600,
            run_manifest=manifest,
            run_manifest_bytes=serialize_run_manifest(manifest),
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            train_episodes=train,
            memorization_selection=select_memorization_episodes(train, per_family=1),
            selected_episode=train[0],
            encoder_version=encoder,
            session_trace_block_ids=(0, 1, 2),
            provisional_evidence=evidence,
            encode_observations=sealed,
            experiment_commit=COMMIT,
        )
    )
    assert missing_ckpt.state is Card4BindingState.MISSING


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
    train = _balanced_train_pair()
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
