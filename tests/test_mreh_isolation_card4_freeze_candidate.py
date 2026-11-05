from __future__ import annotations

from dataclasses import replace

import pytest

from npsa.experiments.mreh_isolation.analysis_schema import (
    CorrectnessEvidence,
    EvidenceState,
    GateEvidence,
)
from npsa.experiments.mreh_isolation.card4_freeze_candidate import (
    CARD4_BLOCK_ATTESTATION_COUNT,
    CARD4_EXPECTED_BLOCKS_PER_SESSION,
    CARD4_FREEZE_CANDIDATE_STATUS,
    CARD4_MAX_BLOCK_ATTESTATION_COUNT,
    CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE,
    CARD4_REGISTERED_ARMS,
    CARD4_SELECTION_ALGORITHM_ID,
    CARD4_SELECTION_POOL,
    CARD4_SESSION_ENVELOPE_COUNT,
    CARD4_SOURCE_SPLIT,
    Card4CellBinding,
    Card4IdentityAuthority,
    Card4IdentityCell,
    IdentityVerificationState,
    assert_card4_episode_geometry,
    assert_production_pass_still_blocked,
    bind_expected_blocks_to_session_trace,
    card4_census_counts,
    card4_registered_strata,
    classify_card4_cell_outcome,
    aggregate_card4_freeze_outcomes,
    expected_block_indices_for_registered_episode,
    select_card4_diagnostic_episodes,
    select_card4_memorization_episodes,
)
from npsa.experiments.mreh_isolation.card4_provisional_evidence import Card4EvidenceState
from npsa.experiments.mreh_isolation.manifests import (
    MemorizationSelection,
    select_memorization_episodes,
)
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    GeneratedEpisode,
    LayoutTemplate,
    QueryFamily,
    REGISTERED_PAIRED_RUN_SEEDS,
    Split,
)
from npsa.experiments.mreh_isolation.serialization import compute_episode_hashes, seal_episode
from tests.mreh_isolation_helpers import episode_spec, sealed_episode


def _train(
    *,
    episode_id: int,
    template: LayoutTemplate,
    query_family: QueryFamily,
) -> GeneratedEpisode:
    return sealed_episode(
        episode_id=episode_id,
        template=template,
        query_family=query_family,
        split=Split.TRAIN,
    )


def _complete_train_pool() -> tuple[GeneratedEpisode, ...]:
    # Two T0/direct episodes exercise deterministic (sha256, episode_id) ranking.
    return (
        _train(episode_id=10, template=LayoutTemplate.T0, query_family=QueryFamily.DIRECT),
        _train(episode_id=11, template=LayoutTemplate.T0, query_family=QueryFamily.DIRECT),
        _train(
            episode_id=20, template=LayoutTemplate.T0, query_family=QueryFamily.COMPOSITION
        ),
        _train(episode_id=30, template=LayoutTemplate.T1, query_family=QueryFamily.DIRECT),
        _train(
            episode_id=40, template=LayoutTemplate.T1, query_family=QueryFamily.COMPOSITION
        ),
        # Extra train-only direct episode outside the per_family=2 memorization window
        # when lower hashes already fill the projection.
        _train(episode_id=99, template=LayoutTemplate.T0, query_family=QueryFamily.DIRECT),
    )


def _sealed_memorization(
    train: tuple[GeneratedEpisode, ...], *, per_family: int
) -> MemorizationSelection:
    return select_memorization_episodes(train, per_family=per_family)


def test_freeze_candidate_counts_and_geometry() -> None:
    assert CARD4_FREEZE_CANDIDATE_STATUS == "PROSPECTIVE_NOT_ACTIVATED"
    assert CARD4_SELECTION_ALGORITHM_ID == "card4-kia-exact-record-v1"
    assert CARD4_SELECTION_POOL == "memorization_projection"
    assert CARD4_SOURCE_SPLIT == "train"
    assert CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE is False
    assert CARD4_REGISTERED_ARMS == ("A", "B", "C")
    assert REGISTERED_PAIRED_RUN_SEEDS == (101, 211, 307, 401, 503, 601, 701, 809, 907, 1009)
    assert CARD4_EXPECTED_BLOCKS_PER_SESSION == (0, 1, 2)
    assert len(card4_registered_strata()) == 4
    assert CARD4_SESSION_ENVELOPE_COUNT == 240
    assert CARD4_BLOCK_ATTESTATION_COUNT == 720
    assert CARD4_MAX_BLOCK_ATTESTATION_COUNT == 720
    assert card4_census_counts(available_strata=4) == (240, 720)
    assert card4_census_counts(available_strata=3) == (180, 540)
    assert_card4_episode_geometry()
    assert expected_block_indices_for_registered_episode() == (0, 1, 2)


def test_diagnostic_selection_preserves_train_identity_and_ranking() -> None:
    train = _complete_train_pool()
    memorization = _sealed_memorization(train, per_family=2)
    selected = select_card4_diagnostic_episodes(
        train_episodes=train,
        memorization_selection=memorization,
    )
    assert selected.complete is True
    assert selected.session_envelope_count == 240
    assert selected.block_attestation_count == 720
    for item in selected.episodes:
        assert item.source_split == "train"
        assert item.selection_pool == "memorization_projection"

    t0_direct = [
        episode
        for episode in train
        if episode.spec.template is LayoutTemplate.T0
        and episode.spec.query_family is QueryFamily.DIRECT
        and episode.hashes.episode_sha256 in memorization.episode_hashes
    ]
    t0_direct.sort(key=lambda item: (item.hashes.episode_sha256, str(item.spec.episode_id)))
    assert selected.episodes[0].episode_sha256 == t0_direct[0].hashes.episode_sha256
    assert selected.episodes[0].episode_id == str(t0_direct[0].spec.episode_id)
    assert {item.template_id for item in selected.episodes} == {"T0", "T1"}
    assert {item.query_family for item in selected.episodes} == {"direct", "composition"}


def test_selection_rejects_non_train_and_unsealed_inputs() -> None:
    train = _complete_train_pool()
    memorization = _sealed_memorization(train, per_family=2)
    non_train = seal_episode(
        episode_spec(
            episode_id=77,
            split=Split.SEEN_COMPOSITION,
            query_family=QueryFamily.COMPOSITION,
            template=LayoutTemplate.T0,
        )
    )
    with pytest.raises(ContractValidationError, match="train-split source episodes only"):
        select_card4_diagnostic_episodes(
            train_episodes=train + (non_train,),
            memorization_selection=memorization,
        )
    with pytest.raises(ContractValidationError, match="GeneratedEpisode"):
        select_card4_diagnostic_episodes(
            train_episodes=[{"split": "train", "episode_sha256": "a" * 64}],  # type: ignore[list-item]
            memorization_selection=memorization,
        )
    with pytest.raises(ContractValidationError, match="MemorizationSelection"):
        select_card4_diagnostic_episodes(
            train_episodes=train,
            memorization_selection=["a" * 64],  # type: ignore[arg-type]
        )


def test_selection_rejects_corrupted_hashes_and_invented_subsets() -> None:
    train = _complete_train_pool()
    memorization = _sealed_memorization(train, per_family=2)
    corrupted_spec = train[0].spec
    corrupted = GeneratedEpisode(
        spec=corrupted_spec,
        hashes=replace(
            compute_episode_hashes(corrupted_spec),
            episode_sha256="0" * 64,
        ),
    )
    with pytest.raises(ContractValidationError, match="sealed contract validation"):
        select_card4_diagnostic_episodes(
            train_episodes=(corrupted,) + train[1:],
            memorization_selection=memorization,
        )

    # Caller-invented balanced subset: highest hashes rather than sealed lowest.
    high_direct = sorted(
        (
            episode.hashes.episode_sha256
            for episode in train
            if episode.spec.query_family is QueryFamily.DIRECT
        ),
        reverse=True,
    )[:2]
    high_composition = sorted(
        (
            episode.hashes.episode_sha256
            for episode in train
            if episode.spec.query_family is QueryFamily.COMPOSITION
        ),
        reverse=True,
    )[:2]
    invented = MemorizationSelection(
        direct_episode_hashes=tuple(sorted(high_direct)),
        composition_episode_hashes=tuple(sorted(high_composition)),
    )
    assert invented != memorization
    with pytest.raises(ContractValidationError, match="sealed deterministic projection"):
        select_card4_diagnostic_episodes(
            train_episodes=train,
            memorization_selection=invented,
        )


def test_missing_stratum_is_not_substituted() -> None:
    # Cover T0/T1×direct and only T0×composition so T1×composition is unavailable.
    train = (
        _train(episode_id=1, template=LayoutTemplate.T0, query_family=QueryFamily.DIRECT),
        _train(episode_id=2, template=LayoutTemplate.T1, query_family=QueryFamily.DIRECT),
        _train(
            episode_id=3, template=LayoutTemplate.T0, query_family=QueryFamily.COMPOSITION
        ),
        _train(
            episode_id=4, template=LayoutTemplate.T0, query_family=QueryFamily.COMPOSITION
        ),
    )
    memorization = _sealed_memorization(train, per_family=2)
    with pytest.raises(ContractValidationError, match="stratum unavailable"):
        select_card4_diagnostic_episodes(
            train_episodes=train,
            memorization_selection=memorization,
            allow_incomplete_strata=False,
        )
    incomplete = select_card4_diagnostic_episodes(
        train_episodes=train,
        memorization_selection=memorization,
        allow_incomplete_strata=True,
    )
    assert incomplete.complete is False
    assert len(incomplete.available_strata) == 3
    assert len(incomplete.missing_strata) == 1
    assert incomplete.missing_strata[0].template_id == "T1"
    assert incomplete.missing_strata[0].query_family == "composition"
    assert incomplete.block_attestation_count == 540


def test_wrapper_requires_explicit_memorization_manifest() -> None:
    with pytest.raises(ContractValidationError, match="explicit"):
        select_card4_memorization_episodes(_complete_train_pool())


def test_expected_blocks_must_bind_to_trace() -> None:
    bound = bind_expected_blocks_to_session_trace(
        trace_chunk_ids=(0, 1, 2),
        declared_expected_block_indices=(0, 1, 2),
    )
    assert bound == (0, 1, 2)
    with pytest.raises(ContractValidationError, match="not bound to the session trace"):
        bind_expected_blocks_to_session_trace(
            trace_chunk_ids=(0, 1, 2),
            declared_expected_block_indices=(0, 1),
        )
    with pytest.raises(ContractValidationError, match="exact nonnegative integers"):
        bind_expected_blocks_to_session_trace(
            trace_chunk_ids=(False, 1, 2),  # type: ignore[arg-type]
            declared_expected_block_indices=(False, 1, 2),  # type: ignore[arg-type]
        )
    with pytest.raises(ContractValidationError, match="exact nonnegative integers"):
        bind_expected_blocks_to_session_trace(
            trace_chunk_ids=("0", "1", "2"),  # type: ignore[arg-type]
            declared_expected_block_indices=("0", "1", "2"),  # type: ignore[arg-type]
        )


def test_identity_cell_rejects_bool_coercion_and_unknown_strata() -> None:
    with pytest.raises(ContractValidationError, match="audited_step"):
        Card4IdentityCell(
            arm="A",
            paired_run_seed=101,
            audited_step=False,  # type: ignore[arg-type]
            template_id="T0",
            query_family="direct",
            episode_id="1",
            episode_sha256="a" * 64,
            block_index=0,
        )
    with pytest.raises(ContractValidationError, match="template_id"):
        Card4IdentityCell(
            arm="A",
            paired_run_seed=101,
            audited_step=0,
            template_id="T9",
            query_family="direct",
            episode_id="1",
            episode_sha256="a" * 64,
            block_index=0,
        )


def test_identity_binding_requires_authority_and_hex_format() -> None:
    with pytest.raises(ContractValidationError, match="lowercase SHA-256"):
        Card4CellBinding(
            study_id="study-1",
            session_id="session-a",
            encoder_version="encoder-v1",
            model_state_sha256="z" * 64,
            experiment_commit="b" * 40,
            expected_block_indices=(0, 1, 2),
            encode_pre_fusion_artifact_sha256="c" * 64,
        )
    binding = Card4CellBinding(
        study_id="study-1",
        session_id="session-a",
        encoder_version="encoder-v1",
        model_state_sha256="a" * 64,
        experiment_commit="b" * 40,
        expected_block_indices=(0, 1, 2),
        encode_pre_fusion_artifact_sha256="c" * 64,
    )
    assert binding.required_fields_present() is True
    assert binding.verify_against_authority(None) is IdentityVerificationState.INCOMPLETE
    assert binding.identities_verified(None) is False
    assert binding.identities_bound() is False
    authority = Card4IdentityAuthority(
        study_id="study-1",
        session_id="session-a",
        encoder_version="encoder-v1",
        model_state_sha256="a" * 64,
        experiment_commit="b" * 40,
        expected_block_indices=(0, 1, 2),
    )
    assert (
        binding.verify_against_authority(authority)
        is IdentityVerificationState.VERIFIED_AGAINST_AUTHORITY
    )


def test_classify_rejects_non_bool_and_blocks_production_pass() -> None:
    with pytest.raises(ContractValidationError, match="synthetic_fixture must be a bool"):
        classify_card4_cell_outcome(
            protocol_violation=False,
            required_artifacts_present=True,
            digest_mismatch=False,
            encode_pre_fusion_serialized=True,
            identity_verification=IdentityVerificationState.VERIFIED_AGAINST_AUTHORITY,
            synthetic_fixture="production",  # type: ignore[arg-type]
            production_eligibility_authorized=False,
        )
    assert (
        classify_card4_cell_outcome(
            protocol_violation=True,
            required_artifacts_present=True,
            digest_mismatch=False,
            encode_pre_fusion_serialized=True,
            identity_verification=IdentityVerificationState.VERIFIED_AGAINST_AUTHORITY,
            synthetic_fixture=True,
            production_eligibility_authorized=False,
        )
        is Card4EvidenceState.FAIL
    )
    assert (
        classify_card4_cell_outcome(
            protocol_violation=False,
            required_artifacts_present=True,
            digest_mismatch=False,
            encode_pre_fusion_serialized=True,
            identity_verification=IdentityVerificationState.VERIFIED_AGAINST_AUTHORITY,
            synthetic_fixture=True,
            production_eligibility_authorized=False,
        )
        is Card4EvidenceState.PASS
    )
    assert (
        classify_card4_cell_outcome(
            protocol_violation=False,
            required_artifacts_present=True,
            digest_mismatch=False,
            encode_pre_fusion_serialized=True,
            identity_verification=IdentityVerificationState.VERIFIED_AGAINST_AUTHORITY,
            synthetic_fixture=False,
            production_eligibility_authorized=True,
        )
        is Card4EvidenceState.MISSING
    )
    assert aggregate_card4_freeze_outcomes(
        (Card4EvidenceState.PASS, Card4EvidenceState.MISSING, Card4EvidenceState.FAIL)
    ) is Card4EvidenceState.FAIL


def test_production_pass_firewall_untouched() -> None:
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
