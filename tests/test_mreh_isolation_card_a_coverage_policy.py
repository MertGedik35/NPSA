from __future__ import annotations

import pytest

from npsa.experiments.mreh_isolation.card_a_coverage_policy import (
    CARD_A_AUDITED_MODEL_STATES,
    CARD_A_COVERAGE_STRATEGY,
    CARD_A_DOMAIN_EPISODE_COUNTS,
    CARD_A_EVALUATION_EPISODE_COUNT,
    CARD_A_FORWARDS_PER_EPISODE_STATE,
    CARD_A_INDEPENDENT_CARD4_MAX_BLOCKS,
    CARD_A_INDEPENDENT_CARD4_MAX_SESSIONS,
    CARD_A_MUTATION_CUTS,
    CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE,
    CARD_A_PLANNED_FORWARD_COUNT,
    CARD_A_REGISTERED_ARMS,
    CARD_A_REGISTERED_RUN_COUNT,
    CARD_A_REGISTERED_SEEDS,
    CardAEvidenceState,
    aggregate_card_a_states,
    assert_card_a_model_coverage,
    assert_card_a_mutation_operator_unchanged,
    assert_card_a_population_complete,
    assert_memorization_is_train_projection,
    assert_no_card_a_sampling,
    card_a_policy_freeze_record,
    classify_card_a_cell,
    planned_card_a_forward_count,
    reject_card_a_production_pass_injection,
)
from npsa.experiments.mreh_isolation.card4_freeze_candidate import (
    CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE,
)
from npsa.experiments.mreh_isolation.manifests import (
    MemorizationSelection,
    select_memorization_episodes,
)
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    LayoutTemplate,
    QueryFamily,
)
from mreh_isolation_helpers import sealed_episode


def test_c3_population_and_workload_constants() -> None:
    assert CARD_A_COVERAGE_STRATEGY == "C3"
    assert CARD_A_EVALUATION_EPISODE_COUNT == 2048
    assert CARD_A_DOMAIN_EPISODE_COUNTS == {
        "memorization": 512,
        "seen_composition": 512,
        "unseen_binding": 512,
        "heldout_composition": 512,
    }
    assert CARD_A_REGISTERED_ARMS == ("A", "B", "C")
    assert len(CARD_A_REGISTERED_SEEDS) == 10
    assert CARD_A_REGISTERED_RUN_COUNT == 30
    assert CARD_A_AUDITED_MODEL_STATES == (0, 600)
    assert CARD_A_FORWARDS_PER_EPISODE_STATE == 4
    assert CARD_A_PLANNED_FORWARD_COUNT == 491_520
    assert planned_card_a_forward_count() == 2048 * 30 * 2 * 4
    assert CARD_A_MUTATION_CUTS == (21, 8, 16)
    assert CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE is False
    assert CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE is False
    assert CARD_A_INDEPENDENT_CARD4_MAX_SESSIONS == 240
    assert CARD_A_INDEPENDENT_CARD4_MAX_BLOCKS == 720

    record = card_a_policy_freeze_record()
    assert record.population.include_full_train_split is False
    assert record.population.sampling_allowed is False
    assert record.population.memorization_is_train_projection is True
    assert record.card4_independent is True
    assert record.workload.planned_forwards == 491_520


def test_population_completeness_and_no_sampling() -> None:
    assert_card_a_population_complete(domain_episode_counts=CARD_A_DOMAIN_EPISODE_COUNTS)
    assert_no_card_a_sampling(selected_count=2048)
    with pytest.raises(ContractValidationError, match="exactly 512"):
        assert_card_a_population_complete(
            domain_episode_counts={
                **CARD_A_DOMAIN_EPISODE_COUNTS,
                "memorization": 511,
            }
        )
    with pytest.raises(ContractValidationError, match="forbids within-domain sampling"):
        assert_no_card_a_sampling(selected_count=32)
    with pytest.raises(ContractValidationError, match="incomplete or extended"):
        assert_card_a_population_complete(
            domain_episode_counts={
                "memorization": 512,
                "seen_composition": 512,
                "unseen_binding": 512,
            }
        )


def test_memorization_projection_identity() -> None:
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
    selection = select_memorization_episodes(train, per_family=1)
    with pytest.raises(ContractValidationError, match="exactly 512"):
        assert_memorization_is_train_projection(
            train_episodes=train,
            memorization_selection=selection,
        )
    invented = select_memorization_episodes(train, per_family=1)
    # Flip families to break the sealed projection identity.
    broken = MemorizationSelection(
        direct_episode_hashes=invented.composition_episode_hashes,
        composition_episode_hashes=invented.direct_episode_hashes,
    )
    with pytest.raises(ContractValidationError, match="sealed train projection"):
        assert_memorization_is_train_projection(
            train_episodes=train,
            memorization_selection=broken,
        )


def test_model_coverage_and_mutation_operator_guards() -> None:
    assert_card_a_model_coverage(
        arms=CARD_A_REGISTERED_ARMS,
        seeds=CARD_A_REGISTERED_SEEDS,
        model_states=CARD_A_AUDITED_MODEL_STATES,
    )
    assert_card_a_mutation_operator_unchanged(
        cuts=CARD_A_MUTATION_CUTS,
        operator="(token + 1) % vocab_size",
        forwards_per_episode_state=4,
    )
    with pytest.raises(ContractValidationError, match="arms A, B, C"):
        assert_card_a_model_coverage(
            arms=("A", "B"),
            seeds=CARD_A_REGISTERED_SEEDS,
            model_states=CARD_A_AUDITED_MODEL_STATES,
        )
    with pytest.raises(ContractValidationError, match="cut-points"):
        assert_card_a_mutation_operator_unchanged(
            cuts=(21, 8),
            operator="(token + 1) % vocab_size",
            forwards_per_episode_state=4,
        )


def test_fail_missing_pass_semantics_and_production_firewall() -> None:
    assert (
        aggregate_card_a_states(
            (CardAEvidenceState.PASS, CardAEvidenceState.MISSING, CardAEvidenceState.FAIL)
        )
        is CardAEvidenceState.FAIL
    )
    assert (
        aggregate_card_a_states((CardAEvidenceState.PASS, CardAEvidenceState.MISSING))
        is CardAEvidenceState.MISSING
    )
    assert aggregate_card_a_states(()) is CardAEvidenceState.MISSING
    assert (
        classify_card_a_cell(
            verified_violation=True,
            evidence_complete=True,
            identities_consistent=True,
            digests_valid=True,
            protocol_ok=True,
        )
        is CardAEvidenceState.FAIL
    )
    assert (
        classify_card_a_cell(
            verified_violation=False,
            evidence_complete=False,
            identities_consistent=True,
            digests_valid=True,
            protocol_ok=True,
        )
        is CardAEvidenceState.MISSING
    )
    # Even a complete clean cell cannot become production PASS under inactive policy.
    assert (
        classify_card_a_cell(
            verified_violation=False,
            evidence_complete=True,
            identities_consistent=True,
            digests_valid=True,
            protocol_ok=True,
        )
        is CardAEvidenceState.MISSING
    )
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        reject_card_a_production_pass_injection()
