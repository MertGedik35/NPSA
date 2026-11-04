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
    CARD4_REGISTERED_ARMS,
    CARD4_SELECTION_ALGORITHM_ID,
    CARD4_SESSION_ENVELOPE_COUNT,
    Card4CellBinding,
    assert_card4_episode_geometry,
    assert_production_pass_still_blocked,
    bind_expected_blocks_to_session_trace,
    card4_registered_strata,
    classify_card4_cell_outcome,
    aggregate_card4_freeze_outcomes,
    expected_block_indices_for_registered_episode,
    select_card4_memorization_episodes,
)
from npsa.experiments.mreh_isolation.card4_provisional_evidence import Card4EvidenceState
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    REGISTERED_PAIRED_RUN_SEEDS,
)


def _episode(
    *,
    template_id: str,
    query_family: str,
    episode_id: str,
    episode_sha256: str,
    split: str = "memorization",
) -> dict[str, str]:
    return {
        "template_id": template_id,
        "query_family": query_family,
        "episode_id": episode_id,
        "episode_sha256": episode_sha256,
        "split": split,
    }


def test_freeze_candidate_counts_and_geometry() -> None:
    assert CARD4_FREEZE_CANDIDATE_STATUS == "PROSPECTIVE_NOT_ACTIVATED"
    assert CARD4_SELECTION_ALGORITHM_ID == "card4-kia-exact-record-v1"
    assert CARD4_REGISTERED_ARMS == ("A", "B", "C")
    assert REGISTERED_PAIRED_RUN_SEEDS == (101, 211, 307, 401, 503, 601, 701, 809, 907, 1009)
    assert CARD4_EXPECTED_BLOCKS_PER_SESSION == (0, 1, 2)
    assert len(card4_registered_strata()) == 4
    assert CARD4_SESSION_ENVELOPE_COUNT == 240
    assert CARD4_BLOCK_ATTESTATION_COUNT == 720
    assert_card4_episode_geometry()
    assert expected_block_indices_for_registered_episode() == (0, 1, 2)


def test_deterministic_memorization_episode_selection() -> None:
    episodes = [
        _episode(
            template_id="T0",
            query_family="direct",
            episode_id="t0-d-b",
            episode_sha256="b" * 64,
        ),
        _episode(
            template_id="T0",
            query_family="direct",
            episode_id="t0-d-a",
            episode_sha256="a" * 64,
        ),
        _episode(
            template_id="T0",
            query_family="composition",
            episode_id="t0-c",
            episode_sha256="c" * 64,
        ),
        _episode(
            template_id="T1",
            query_family="direct",
            episode_id="t1-d",
            episode_sha256="d" * 64,
        ),
        _episode(
            template_id="T1",
            query_family="composition",
            episode_id="t1-c",
            episode_sha256="e" * 64,
        ),
    ]
    selected = select_card4_memorization_episodes(episodes)
    assert [item.episode_id for item in selected] == [
        "t0-d-a",
        "t0-c",
        "t1-d",
        "t1-c",
    ]
    again = select_card4_memorization_episodes(list(reversed(episodes)))
    assert again == selected


def test_selection_rejects_non_memorization_split() -> None:
    episodes = [
        _episode(
            template_id="T0",
            query_family="direct",
            episode_id="bad",
            episode_sha256="a" * 64,
            split="train",
        )
    ]
    with pytest.raises(ContractValidationError, match="non-memorization split"):
        select_card4_memorization_episodes(episodes)


def test_missing_stratum_fails_closed() -> None:
    episodes = [
        _episode(
            template_id="T0",
            query_family="direct",
            episode_id="only",
            episode_sha256="a" * 64,
        )
    ]
    with pytest.raises(ContractValidationError, match="no memorization episode"):
        select_card4_memorization_episodes(episodes)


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


def test_cell_binding_requires_provenance_fields() -> None:
    binding = Card4CellBinding(
        study_id="study-1",
        session_id="session-a",
        encoder_version="encoder-v1",
        model_state_sha256="a" * 64,
        experiment_commit="b" * 40,
        expected_block_indices=(0, 1, 2),
        encode_pre_fusion_artifact_sha256="c" * 64,
    )
    assert binding.identities_bound() is True
    assert binding.encode_pre_fusion_serialized() is True
    missing_encode = Card4CellBinding(
        study_id="study-1",
        session_id="session-a",
        encoder_version="encoder-v1",
        model_state_sha256="a" * 64,
        experiment_commit="b" * 40,
        expected_block_indices=(0, 1, 2),
        encode_pre_fusion_artifact_sha256=None,
    )
    assert missing_encode.encode_pre_fusion_serialized() is False


def test_classify_fail_missing_pass_and_precedence() -> None:
    assert (
        classify_card4_cell_outcome(
            protocol_violation=True,
            required_artifacts_present=True,
            digest_mismatch=False,
            encode_pre_fusion_serialized=True,
            identities_bound=True,
            synthetic_fixture=True,
            production_eligibility_authorized=False,
        )
        is Card4EvidenceState.FAIL
    )
    assert (
        classify_card4_cell_outcome(
            protocol_violation=False,
            required_artifacts_present=True,
            digest_mismatch=True,
            encode_pre_fusion_serialized=True,
            identities_bound=True,
            synthetic_fixture=True,
            production_eligibility_authorized=False,
        )
        is Card4EvidenceState.FAIL
    )
    assert (
        classify_card4_cell_outcome(
            protocol_violation=False,
            required_artifacts_present=False,
            digest_mismatch=False,
            encode_pre_fusion_serialized=True,
            identities_bound=True,
            synthetic_fixture=False,
            production_eligibility_authorized=False,
        )
        is Card4EvidenceState.MISSING
    )
    assert (
        classify_card4_cell_outcome(
            protocol_violation=False,
            required_artifacts_present=True,
            digest_mismatch=False,
            encode_pre_fusion_serialized=False,
            identities_bound=True,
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
            identities_bound=False,
            synthetic_fixture=True,
            production_eligibility_authorized=False,
        )
        is Card4EvidenceState.MISSING
    )
    assert (
        classify_card4_cell_outcome(
            protocol_violation=False,
            required_artifacts_present=True,
            digest_mismatch=False,
            encode_pre_fusion_serialized=True,
            identities_bound=True,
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
            identities_bound=True,
            synthetic_fixture=False,
            production_eligibility_authorized=False,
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
