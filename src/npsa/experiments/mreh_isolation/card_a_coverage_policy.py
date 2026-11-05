"""Decision Card A C3 scientific coverage policy (preregistered, not activated).

Status
------
* SCIENTIFIC POLICY SELECTED: C3 — Full Registered Evaluation-Domain Census.
* Production PASS / ``0.1.4-draft`` activation: **NOT AUTHORIZED**.
* Does not execute audits, generate datasets, or weaken WP5 firewalls.
* Companion to ``docs/proposals/NPSA_G0_MREH_CARD_A_C3_SCIENTIFIC_COVERAGE_POLICY_FREEZE.md``.

Not MREH mechanism benefit. Not wall-clock feasibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence

from .analysis_schema import CORRECTNESS_GATES
from .card4_freeze_candidate import (
    CARD4_MAX_BLOCK_ATTESTATION_COUNT,
    CARD4_MAX_SESSION_ENVELOPE_COUNT,
    CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE,
)
from .card4_provisional_evidence import (
    refuse_correctness_evidence_production_pass_injection,
)
from .manifests import MemorizationSelection, select_memorization_episodes
from .run_provenance import REGISTERED_ARMS
from .runner_config import REGISTERED_EVALUATION_DOMAINS
from .schema import (
    ANSWER_POSITION,
    ContractValidationError,
    GeneratedEpisode,
    REGISTERED_PAIRED_RUN_SEEDS,
    ROUTING_BLOCK_SIZE,
    TARGET_POSITION,
    Split,
)


CARD_A_POLICY_ID = "npsa-g0-mreh-card-a-c3-coverage-policy-v1"
CARD_A_POLICY_STATUS = "SCIENTIFIC_POLICY_SELECTED_NOT_ACTIVATED"
CARD_A_GATE = "prefix_invariance_future_token_leakage"
CARD_A_COVERAGE_STRATEGY = "C3"
CARD_A_COVERAGE_STRATEGY_NAME = "full_registered_evaluation_domain_census"

CARD_A_REGISTERED_ARMS = tuple(REGISTERED_ARMS)
CARD_A_REGISTERED_SEEDS = tuple(REGISTERED_PAIRED_RUN_SEEDS)
CARD_A_AUDITED_MODEL_STATES = (0, 600)
CARD_A_FORWARDS_PER_EPISODE_STATE = 4

CARD_A_DOMAIN_EPISODE_COUNTS: Mapping[str, int] = {
    "memorization": 512,
    "seen_composition": 512,
    "unseen_binding": 512,
    "heldout_composition": 512,
}
CARD_A_EVALUATION_EPISODE_COUNT = sum(CARD_A_DOMAIN_EPISODE_COUNTS.values())
CARD_A_REGISTERED_RUN_COUNT = len(CARD_A_REGISTERED_ARMS) * len(CARD_A_REGISTERED_SEEDS)
CARD_A_MODEL_STATE_COUNT = len(CARD_A_AUDITED_MODEL_STATES)
CARD_A_PLANNED_FORWARD_COUNT = (
    CARD_A_EVALUATION_EPISODE_COUNT
    * CARD_A_REGISTERED_RUN_COUNT
    * CARD_A_MODEL_STATE_COUNT
    * CARD_A_FORWARDS_PER_EPISODE_STATE
)

# Existing audit_integrated_causality mutation cut-points (unchanged).
CARD_A_MUTATION_CUTS = (
    TARGET_POSITION,
    ROUTING_BLOCK_SIZE,
    2 * ROUTING_BLOCK_SIZE,
)
CARD_A_MUTATION_OPERATOR = "(token + 1) % vocab_size"
CARD_A_ANSWER_PREFIX_STOP = ANSWER_POSITION + 1

# Production activation remains closed under 0.1.3-draft.
CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE = False

# Independent Card 4 diagnostic census (not part of Card A episode density).
CARD_A_INDEPENDENT_CARD4_MAX_SESSIONS = CARD4_MAX_SESSION_ENVELOPE_COUNT
CARD_A_INDEPENDENT_CARD4_MAX_BLOCKS = CARD4_MAX_BLOCK_ATTESTATION_COUNT


class CardAEvidenceState(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    MISSING = "missing"


class CardAClaimScope(str, Enum):
    FINITE_REGISTERED_EVAL_CENSUS = "finite_registered_evaluation_domain_census"
    # Explicitly not claimed under this policy:
    # UNIVERSAL_CAUSALITY / OPEN_VOCAB_PROOF / MECHANISM_BENEFIT / WALL_CLOCK_FEASIBILITY


@dataclass(frozen=True)
class CardAPopulationSpec:
    domains: tuple[str, ...]
    domain_episode_counts: Mapping[str, int]
    total_episodes: int
    include_full_train_split: bool
    memorization_is_train_projection: bool
    sampling_allowed: bool


@dataclass(frozen=True)
class CardAWorkloadSpec:
    episodes: int
    runs: int
    model_states: int
    forwards_per_episode_state: int
    planned_forwards: int


@dataclass(frozen=True)
class CardAPolicyFreezeRecord:
    policy_id: str
    status: str
    strategy: str
    gate: str
    population: CardAPopulationSpec
    workload: CardAWorkloadSpec
    audited_model_states: tuple[int, ...]
    mutation_cuts: tuple[int, ...]
    mutation_operator: str
    claim_scope: CardAClaimScope
    production_pass_active: bool
    card4_independent: bool
    card4_max_sessions: int
    card4_max_blocks: int


def card_a_population_spec() -> CardAPopulationSpec:
    if tuple(REGISTERED_EVALUATION_DOMAINS) != tuple(CARD_A_DOMAIN_EPISODE_COUNTS):
        raise ContractValidationError(
            "Card A domains disagree with REGISTERED_EVALUATION_DOMAINS"
        )
    return CardAPopulationSpec(
        domains=tuple(REGISTERED_EVALUATION_DOMAINS),
        domain_episode_counts=dict(CARD_A_DOMAIN_EPISODE_COUNTS),
        total_episodes=CARD_A_EVALUATION_EPISODE_COUNT,
        include_full_train_split=False,
        memorization_is_train_projection=True,
        sampling_allowed=False,
    )


def card_a_workload_spec() -> CardAWorkloadSpec:
    return CardAWorkloadSpec(
        episodes=CARD_A_EVALUATION_EPISODE_COUNT,
        runs=CARD_A_REGISTERED_RUN_COUNT,
        model_states=CARD_A_MODEL_STATE_COUNT,
        forwards_per_episode_state=CARD_A_FORWARDS_PER_EPISODE_STATE,
        planned_forwards=CARD_A_PLANNED_FORWARD_COUNT,
    )


def card_a_policy_freeze_record() -> CardAPolicyFreezeRecord:
    return CardAPolicyFreezeRecord(
        policy_id=CARD_A_POLICY_ID,
        status=CARD_A_POLICY_STATUS,
        strategy=CARD_A_COVERAGE_STRATEGY,
        gate=CARD_A_GATE,
        population=card_a_population_spec(),
        workload=card_a_workload_spec(),
        audited_model_states=CARD_A_AUDITED_MODEL_STATES,
        mutation_cuts=CARD_A_MUTATION_CUTS,
        mutation_operator=CARD_A_MUTATION_OPERATOR,
        claim_scope=CardAClaimScope.FINITE_REGISTERED_EVAL_CENSUS,
        production_pass_active=CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE,
        card4_independent=True,
        card4_max_sessions=CARD_A_INDEPENDENT_CARD4_MAX_SESSIONS,
        card4_max_blocks=CARD_A_INDEPENDENT_CARD4_MAX_BLOCKS,
    )


def assert_card_a_population_complete(
    *,
    domain_episode_counts: Mapping[str, int],
) -> None:
    """Fail closed unless every registered evaluation domain has exactly 512 entries."""

    if set(domain_episode_counts) != set(CARD_A_DOMAIN_EPISODE_COUNTS):
        raise ContractValidationError("Card A domain set is incomplete or extended")
    for domain, expected in CARD_A_DOMAIN_EPISODE_COUNTS.items():
        actual = domain_episode_counts[domain]
        if actual != expected:
            raise ContractValidationError(
                f"Card A domain {domain} requires exactly {expected} episodes"
            )
    if sum(domain_episode_counts.values()) != CARD_A_EVALUATION_EPISODE_COUNT:
        raise ContractValidationError("Card A population total must be 2048")


def assert_no_card_a_sampling(
    *,
    selected_count: int,
    population_count: int = CARD_A_EVALUATION_EPISODE_COUNT,
) -> None:
    if selected_count != population_count:
        raise ContractValidationError(
            "Card A C3 forbids within-domain sampling, substitution, or dropping"
        )


def assert_memorization_is_train_projection(
    *,
    train_episodes: Sequence[GeneratedEpisode],
    memorization_selection: MemorizationSelection,
) -> None:
    if any(episode.spec.split is not Split.TRAIN for episode in train_episodes):
        raise ContractValidationError("memorization projection source must be train")
    expected = select_memorization_episodes(
        tuple(train_episodes),
        per_family=len(memorization_selection.direct_episode_hashes),
    )
    if memorization_selection != expected:
        raise ContractValidationError(
            "Card A memorization must equal the sealed train projection"
        )
    if len(memorization_selection.episode_hashes) != CARD_A_DOMAIN_EPISODE_COUNTS[
        "memorization"
    ]:
        raise ContractValidationError(
            "Card A memorization domain requires exactly 512 projected episodes"
        )


def assert_card_a_model_coverage(
    *,
    arms: Sequence[str],
    seeds: Sequence[int],
    model_states: Sequence[int],
) -> None:
    if tuple(arms) != CARD_A_REGISTERED_ARMS:
        raise ContractValidationError("Card A requires arms A, B, C exactly")
    if tuple(seeds) != CARD_A_REGISTERED_SEEDS:
        raise ContractValidationError("Card A requires all ten registered paired seeds")
    if tuple(model_states) != CARD_A_AUDITED_MODEL_STATES:
        raise ContractValidationError(
            "Card A model states are exactly reconstructed step-0 and sealed step-600"
        )


def assert_card_a_mutation_operator_unchanged(
    *,
    cuts: Sequence[int],
    operator: str,
    forwards_per_episode_state: int,
) -> None:
    if tuple(cuts) != CARD_A_MUTATION_CUTS:
        raise ContractValidationError("Card A mutation cut-points must remain unchanged")
    if operator != CARD_A_MUTATION_OPERATOR:
        raise ContractValidationError("Card A mutation operator must remain unchanged")
    if forwards_per_episode_state != CARD_A_FORWARDS_PER_EPISODE_STATE:
        raise ContractValidationError(
            "Card A requires baseline + three mutation forwards per episode/state"
        )


def planned_card_a_forward_count(
    *,
    episodes: int = CARD_A_EVALUATION_EPISODE_COUNT,
    runs: int = CARD_A_REGISTERED_RUN_COUNT,
    model_states: int = CARD_A_MODEL_STATE_COUNT,
    forwards_per_episode_state: int = CARD_A_FORWARDS_PER_EPISODE_STATE,
) -> int:
    if episodes != CARD_A_EVALUATION_EPISODE_COUNT:
        raise ContractValidationError("Card A planned episodes must remain 2048")
    if runs != CARD_A_REGISTERED_RUN_COUNT:
        raise ContractValidationError("Card A planned runs must remain 30")
    if model_states != CARD_A_MODEL_STATE_COUNT:
        raise ContractValidationError("Card A planned model states must remain 2")
    if forwards_per_episode_state != CARD_A_FORWARDS_PER_EPISODE_STATE:
        raise ContractValidationError("Card A planned forwards/episode/state must remain 4")
    return (
        episodes * runs * model_states * forwards_per_episode_state
    )


def aggregate_card_a_states(states: Sequence[CardAEvidenceState]) -> CardAEvidenceState:
    """Preserve FAIL > MISSING > PASS; missing cells stay in the denominator."""

    values = tuple(states)
    if not values:
        return CardAEvidenceState.MISSING
    if any(state is CardAEvidenceState.FAIL for state in values):
        return CardAEvidenceState.FAIL
    if any(state is CardAEvidenceState.MISSING for state in values):
        return CardAEvidenceState.MISSING
    if all(state is CardAEvidenceState.PASS for state in values):
        return CardAEvidenceState.PASS
    return CardAEvidenceState.MISSING


def reject_card_a_production_pass_injection() -> None:
    if CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE:
        raise ContractValidationError("Card A production PASS activation is unauthorized")
    if CARD_A_GATE not in CORRECTNESS_GATES:
        raise ContractValidationError("Card A gate is not a registered correctness gate")
    # Card 4 firewall remains independently closed.
    if CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE:
        raise ContractValidationError("Card 4 production PASS firewall unexpectedly open")
    # WP5 CorrectnessEvidence production PASS injection remains refuse-closed.
    refuse_correctness_evidence_production_pass_injection()


def classify_card_a_cell(
    *,
    verified_violation: bool,
    evidence_complete: bool,
    identities_consistent: bool,
    digests_valid: bool,
    protocol_ok: bool,
) -> CardAEvidenceState:
    """Machine-checkable cell classifier (fail-closed)."""

    if verified_violation or not identities_consistent or not digests_valid or not protocol_ok:
        return CardAEvidenceState.FAIL
    if not evidence_complete:
        return CardAEvidenceState.MISSING
    if CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE:
        return CardAEvidenceState.PASS
    # Scientific policy is selected, but production PASS remains unavailable.
    return CardAEvidenceState.MISSING


__all__ = [
    "CARD_A_ANSWER_PREFIX_STOP",
    "CARD_A_AUDITED_MODEL_STATES",
    "CARD_A_COVERAGE_STRATEGY",
    "CARD_A_COVERAGE_STRATEGY_NAME",
    "CARD_A_DOMAIN_EPISODE_COUNTS",
    "CARD_A_EVALUATION_EPISODE_COUNT",
    "CARD_A_FORWARDS_PER_EPISODE_STATE",
    "CARD_A_GATE",
    "CARD_A_INDEPENDENT_CARD4_MAX_BLOCKS",
    "CARD_A_INDEPENDENT_CARD4_MAX_SESSIONS",
    "CARD_A_MODEL_STATE_COUNT",
    "CARD_A_MUTATION_CUTS",
    "CARD_A_MUTATION_OPERATOR",
    "CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE",
    "CARD_A_PLANNED_FORWARD_COUNT",
    "CARD_A_POLICY_ID",
    "CARD_A_POLICY_STATUS",
    "CARD_A_REGISTERED_ARMS",
    "CARD_A_REGISTERED_RUN_COUNT",
    "CARD_A_REGISTERED_SEEDS",
    "CardAClaimScope",
    "CardAEvidenceState",
    "CardAPolicyFreezeRecord",
    "CardAPopulationSpec",
    "CardAWorkloadSpec",
    "aggregate_card_a_states",
    "assert_card_a_model_coverage",
    "assert_card_a_mutation_operator_unchanged",
    "assert_card_a_population_complete",
    "assert_memorization_is_train_projection",
    "assert_no_card_a_sampling",
    "card_a_policy_freeze_record",
    "card_a_population_spec",
    "card_a_workload_spec",
    "classify_card_a_cell",
    "planned_card_a_forward_count",
    "reject_card_a_production_pass_injection",
]
