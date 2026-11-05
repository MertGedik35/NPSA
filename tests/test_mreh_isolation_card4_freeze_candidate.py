from __future__ import annotations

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
from npsa.experiments.mreh_isolation.manifests import MemorizationSelection
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    REGISTERED_PAIRED_RUN_SEEDS,
)


def _train_episode(
    *,
    template_id: str,
    query_family: str,
    episode_id: str,
    episode_sha256: str,
    split: str = "train",
) -> dict[str, str]:
    return {
        "template_id": template_id,
        "query_family": query_family,
        "episode_id": episode_id,
        "episode_sha256": episode_sha256,
        "split": split,
    }


def _complete_train_pool() -> list[dict[str, str]]:
    return [
        _train_episode(
            template_id="T0",
            query_family="direct",
            episode_id="t0-d-b",
            episode_sha256="b" * 64,
        ),
        _train_episode(
            template_id="T0",
            query_family="direct",
            episode_id="t0-d-a",
            episode_sha256="a" * 64,
        ),
        _train_episode(
            template_id="T0",
            query_family="composition",
            episode_id="t0-c",
            episode_sha256="c" * 64,
        ),
        _train_episode(
            template_id="T1",
            query_family="direct",
            episode_id="t1-d",
            episode_sha256="d" * 64,
        ),
        _train_episode(
            template_id="T1",
            query_family="composition",
            episode_id="t1-c",
            episode_sha256="e" * 64,
        ),
        # Train-only episode not in memorization projection.
        _train_episode(
            template_id="T0",
            query_family="direct",
            episode_id="train-only",
            episode_sha256="f" * 64,
        ),
    ]


def _memorization_from_hashes(*hashes: str) -> MemorizationSelection:
    direct = tuple(sorted(value for value in hashes if value in {"a" * 64, "b" * 64, "d" * 64}))
    composition = tuple(
        sorted(value for value in hashes if value in {"c" * 64, "e" * 64})
    )
    # MemorizationSelection requires equal non-empty family counts. Pad with
    # unused valid hashes when tests need asymmetric projections via raw tuples.
    if len(direct) != len(composition) or not direct:
        raise AssertionError("test helper requires balanced family hashes")
    return MemorizationSelection(
        direct_episode_hashes=direct,
        composition_episode_hashes=composition,
    )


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


def test_diagnostic_selection_preserves_train_identity() -> None:
    train = _complete_train_pool()
    memorization = _memorization_from_hashes("a" * 64, "c" * 64, "d" * 64, "e" * 64)
    selected = select_card4_diagnostic_episodes(
        train_episodes=train,
        memorization_selection=memorization,
    )
    assert selected.complete is True
    assert selected.session_envelope_count == 240
    assert selected.block_attestation_count == 720
    assert [item.episode_id for item in selected.episodes] == [
        "t0-d-a",
        "t0-c",
        "t1-d",
        "t1-c",
    ]
    for item in selected.episodes:
        assert item.source_split == "train"
        assert item.selection_pool == "memorization_projection"
    # Lower-ranked T0/direct ("b"*64) and train-only ("f"*64) stay out.
    assert {item.episode_sha256 for item in selected.episodes} == {
        "a" * 64,
        "c" * 64,
        "d" * 64,
        "e" * 64,
    }


def test_selection_rejects_relabeled_memorization_split() -> None:
    episodes = [
        _train_episode(
            template_id="T0",
            query_family="direct",
            episode_id="bad",
            episode_sha256="a" * 64,
            split="memorization",
        )
    ]
    with pytest.raises(ContractValidationError, match="train-split source episodes only"):
        select_card4_diagnostic_episodes(
            train_episodes=episodes,
            memorization_selection=["a" * 64],
        )
    with pytest.raises(ContractValidationError, match="relabeled memorization-split"):
        select_card4_memorization_episodes(
            episodes,
            memorization_selection=["a" * 64],
        )


def test_selection_rejects_unbound_or_duplicate_hashes() -> None:
    train = _complete_train_pool()
    with pytest.raises(ContractValidationError, match="absent from sealed train"):
        select_card4_diagnostic_episodes(
            train_episodes=train,
            memorization_selection=["1" * 64],
        )
    with pytest.raises(ContractValidationError, match="duplicate hashes"):
        select_card4_diagnostic_episodes(
            train_episodes=train,
            memorization_selection=["a" * 64, "a" * 64],
        )
    corrupted = list(train)
    corrupted.append(
        _train_episode(
            template_id="T0",
            query_family="direct",
            episode_id="dup",
            episode_sha256="a" * 64,
        )
    )
    with pytest.raises(ContractValidationError, match="unique train episode_sha256"):
        select_card4_diagnostic_episodes(
            train_episodes=corrupted,
            memorization_selection=["a" * 64, "c" * 64, "d" * 64, "e" * 64],
        )
    # Hash listed under the wrong MemorizationSelection family must fail closed.
    mismatched = MemorizationSelection(
        direct_episode_hashes=("c" * 64, "e" * 64),
        composition_episode_hashes=("a" * 64, "d" * 64),
    )
    with pytest.raises(ContractValidationError, match="family binding disagrees"):
        select_card4_diagnostic_episodes(
            train_episodes=train,
            memorization_selection=mismatched,
        )


def test_missing_stratum_is_not_substituted() -> None:
    train = _complete_train_pool()
    # Omit all T1/composition hashes from the projection.
    hashes = ["a" * 64, "c" * 64, "d" * 64]
    with pytest.raises(ContractValidationError, match="stratum unavailable"):
        select_card4_diagnostic_episodes(
            train_episodes=train,
            memorization_selection=hashes,
            allow_incomplete_strata=False,
        )
    incomplete = select_card4_diagnostic_episodes(
        train_episodes=train,
        memorization_selection=hashes,
        allow_incomplete_strata=True,
    )
    assert incomplete.complete is False
    assert len(incomplete.available_strata) == 3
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


def test_identity_binding_requires_authority_not_field_presence() -> None:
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
    # Nonempty fields alone must never look like verified binding.
    assert binding.identities_bound() is False
    assert binding.identities_bound(None) is False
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
    mismatched = Card4IdentityAuthority(
        study_id="other-study",
        session_id="session-a",
        encoder_version="encoder-v1",
        model_state_sha256="a" * 64,
        experiment_commit="b" * 40,
        expected_block_indices=(0, 1, 2),
    )
    assert binding.verify_against_authority(mismatched) is IdentityVerificationState.MISMATCH


def test_classify_fail_missing_pass_and_production_boolean_cannot_grant_pass() -> None:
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
            identity_verification=IdentityVerificationState.INCOMPLETE,
            synthetic_fixture=True,
            production_eligibility_authorized=True,
        )
        is Card4EvidenceState.MISSING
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
    # Complete-looking production inputs + caller Boolean still cannot PASS.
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
    assert (
        classify_card4_cell_outcome(
            protocol_violation=False,
            required_artifacts_present=True,
            digest_mismatch=False,
            encode_pre_fusion_serialized=True,
            identity_verification=IdentityVerificationState.MISMATCH,
            synthetic_fixture=False,
            production_eligibility_authorized=True,
        )
        is Card4EvidenceState.FAIL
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
