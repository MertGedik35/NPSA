"""Card A C3 audit-plan materialization (planning only; non-executing).

Builds a deterministic, reconstructible census of required causal-audit cells
from sealed evaluation-domain membership. Does not run audits, generate
datasets, or unlock production PASS.

A complete plan is never evidence that 491520 forwards were observed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Iterator, Mapping, Sequence

from .artifact_validation import require_sha256
from .card_a_coverage_policy import (
    CARD_A_AUDITED_MODEL_STATES,
    CARD_A_COVERAGE_STRATEGY,
    CARD_A_DOMAIN_EPISODE_COUNTS,
    CARD_A_EVALUATION_EPISODE_COUNT,
    CARD_A_FORWARDS_PER_EPISODE_STATE,
    CARD_A_GATE,
    CARD_A_MUTATION_CUTS,
    CARD_A_MUTATION_OPERATOR,
    CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE,
    CARD_A_PLANNED_FORWARD_COUNT,
    CARD_A_POLICY_ID,
    CARD_A_REGISTERED_ARMS,
    CARD_A_REGISTERED_RUN_COUNT,
    CARD_A_REGISTERED_SEEDS,
    CardAEvidenceState,
    assert_card_a_model_coverage,
    assert_card_a_mutation_operator_unchanged,
    assert_card_a_population_complete,
    assert_no_card_a_sampling,
    reject_card_a_production_pass_injection,
)
from .manifests import (
    FixtureManifest,
    MemorizationSelection,
    deserialize_fixture_manifest,
    select_memorization_episodes,
)
from .registered_dataset import (
    RegisteredDatasetIdentity,
    deserialize_registered_dataset_identity,
)
from .schema import ContractValidationError, GeneratedEpisode, Split
from .serialization import canonical_json_bytes, compute_episode_hashes, sha256_hex


CARD_A_AUDIT_PLAN_SCHEMA = "npsa-g0-mreh-card-a-c3-audit-plan-v1"
CARD_A_AUDIT_CELL_COUNT = (
    CARD_A_EVALUATION_EPISODE_COUNT
    * CARD_A_REGISTERED_RUN_COUNT
    * len(CARD_A_AUDITED_MODEL_STATES)
)
CARD_A_DOMAIN_ORDER = tuple(CARD_A_DOMAIN_EPISODE_COUNTS)


class CardAPlanCellStatus(str, Enum):
    """Lifecycle of one audit cell relative to the frozen plan."""

    PLANNED = "planned"
    OBSERVED = "observed"
    VERIFIED = "verified"


@dataclass(frozen=True)
class CardAAuditCellRef:
    """Compact identity of one planned audit cell (no activations/traces)."""

    cell_index: int
    domain: str
    episode_sha256: str
    arm: str
    paired_run_seed: int
    audited_step: int
    required_model_authority_sha256: str | None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.cell_index, int)
            or isinstance(self.cell_index, bool)
            or self.cell_index < 0
        ):
            raise ContractValidationError("cell_index must be a nonnegative int")
        require_sha256("episode_sha256", self.episode_sha256)
        if self.domain not in CARD_A_DOMAIN_EPISODE_COUNTS:
            raise ContractValidationError("audit cell domain is not registered")
        if self.arm not in CARD_A_REGISTERED_ARMS:
            raise ContractValidationError("audit cell arm is not registered")
        if self.paired_run_seed not in CARD_A_REGISTERED_SEEDS:
            raise ContractValidationError("audit cell seed is not registered")
        if self.audited_step not in CARD_A_AUDITED_MODEL_STATES:
            raise ContractValidationError("audit cell audited_step must be 0 or 600")
        if self.required_model_authority_sha256 is not None:
            require_sha256(
                "required_model_authority_sha256",
                self.required_model_authority_sha256,
            )


@dataclass(frozen=True)
class CardAAuditPlan:
    """Digest-bound C3 plan. Stores membership indexes, not cell expansions."""

    schema: str
    policy_id: str
    coverage_strategy: str
    gate: str
    dataset_manifest_sha256: str
    domain_episode_hashes: Mapping[str, tuple[str, ...]]
    arms: tuple[str, ...]
    paired_run_seeds: tuple[int, ...]
    audited_model_states: tuple[int, ...]
    mutation_cuts: tuple[int, ...]
    mutation_operator: str
    forwards_per_episode_state: int
    cell_count: int
    forward_count: int
    plan_sha256: str
    synthetic_fixture: bool
    registered_population_complete: bool
    authoritative_registered_source: bool
    model_authority_by_run_step: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.schema != CARD_A_AUDIT_PLAN_SCHEMA:
            raise ContractValidationError("Card A audit plan schema mismatch")
        if self.policy_id != CARD_A_POLICY_ID:
            raise ContractValidationError("Card A audit plan policy_id mismatch")
        if self.coverage_strategy != CARD_A_COVERAGE_STRATEGY:
            raise ContractValidationError("Card A audit plan must remain C3")
        if self.gate != CARD_A_GATE:
            raise ContractValidationError("Card A audit plan gate mismatch")
        require_sha256("dataset_manifest_sha256", self.dataset_manifest_sha256)
        require_sha256("plan_sha256", self.plan_sha256)
        if not isinstance(self.synthetic_fixture, bool):
            raise ContractValidationError("synthetic_fixture must be a bool")
        if not isinstance(self.registered_population_complete, bool):
            raise ContractValidationError(
                "registered_population_complete must be a bool"
            )
        if not isinstance(self.authoritative_registered_source, bool):
            raise ContractValidationError(
                "authoritative_registered_source must be a bool"
            )
        if self.registered_population_complete and not self.authoritative_registered_source:
            raise ContractValidationError(
                "registered_population_complete requires authoritative sealed source"
            )
        if self.authoritative_registered_source and self.synthetic_fixture:
            raise ContractValidationError(
                "authoritative registered source cannot be a synthetic fixture"
            )
        sealed_domains = MappingProxyType(
            _normalize_domain_episode_hashes(self.domain_episode_hashes)
        )
        object.__setattr__(self, "domain_episode_hashes", sealed_domains)
        object.__setattr__(self, "arms", tuple(self.arms))
        object.__setattr__(self, "paired_run_seeds", tuple(self.paired_run_seeds))
        object.__setattr__(self, "audited_model_states", tuple(self.audited_model_states))
        object.__setattr__(self, "mutation_cuts", tuple(self.mutation_cuts))
        sealed_authority = MappingProxyType(
            _normalize_model_authority_by_run_step(
                self.model_authority_by_run_step,
                arms=self.arms,
                paired_run_seeds=self.paired_run_seeds,
                audited_model_states=self.audited_model_states,
            )
        )
        object.__setattr__(self, "model_authority_by_run_step", sealed_authority)
        expected_cells = (
            sum(len(hashes) for hashes in sealed_domains.values())
            * len(self.arms)
            * len(self.paired_run_seeds)
            * len(self.audited_model_states)
        )
        expected_forwards = expected_cells * self.forwards_per_episode_state
        if self.cell_count != expected_cells:
            raise ContractValidationError(
                "cell_count must equal domain×arm×seed×state membership product"
            )
        if self.forward_count != expected_forwards:
            raise ContractValidationError(
                "forward_count must equal cell_count × forwards_per_episode_state"
            )
        expected = _plan_digest_payload(
            dataset_manifest_sha256=self.dataset_manifest_sha256,
            domain_episode_hashes=sealed_domains,
            arms=self.arms,
            paired_run_seeds=self.paired_run_seeds,
            audited_model_states=self.audited_model_states,
            mutation_cuts=self.mutation_cuts,
            mutation_operator=self.mutation_operator,
            forwards_per_episode_state=self.forwards_per_episode_state,
            cell_count=self.cell_count,
            forward_count=self.forward_count,
            synthetic_fixture=self.synthetic_fixture,
            registered_population_complete=self.registered_population_complete,
            authoritative_registered_source=self.authoritative_registered_source,
            model_authority_by_run_step=sealed_authority,
        )
        if self.plan_sha256 != sha256_hex(canonical_json_bytes(expected)):
            raise ContractValidationError("plan_sha256 disagrees with sealed plan payload")
        if self.registered_population_complete:
            if self.synthetic_fixture:
                raise ContractValidationError(
                    "registered-complete Card A plans cannot be synthetic fixtures"
                )
            if not self.authoritative_registered_source:
                raise ContractValidationError(
                    "registered-complete Card A plans require authoritative source"
                )
            assert_card_a_population_complete(
                domain_episode_counts={
                    domain: len(hashes) for domain, hashes in sealed_domains.items()
                }
            )
            assert_card_a_model_coverage(
                arms=self.arms,
                seeds=self.paired_run_seeds,
                model_states=self.audited_model_states,
            )
            assert_card_a_mutation_operator_unchanged(
                cuts=self.mutation_cuts,
                operator=self.mutation_operator,
                forwards_per_episode_state=self.forwards_per_episode_state,
            )
            if self.cell_count != CARD_A_AUDIT_CELL_COUNT:
                raise ContractValidationError(
                    "registered Card A plan must contain exactly 122880 audit cells"
                )
            if self.forward_count != CARD_A_PLANNED_FORWARD_COUNT:
                raise ContractValidationError(
                    "registered Card A plan must require exactly 491520 forwards"
                )


@dataclass(frozen=True)
class CardAAuditEvidenceLedger:
    """Observed/verified cell indexes against a frozen plan digest."""

    plan_sha256: str
    observed_cell_indexes: frozenset[int]
    verified_cell_indexes: frozenset[int]
    failed_cell_indexes: frozenset[int]

    def __post_init__(self) -> None:
        require_sha256("plan_sha256", self.plan_sha256)
        for name, values in (
            ("observed_cell_indexes", self.observed_cell_indexes),
            ("verified_cell_indexes", self.verified_cell_indexes),
            ("failed_cell_indexes", self.failed_cell_indexes),
        ):
            if any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in values
            ):
                raise ContractValidationError(f"{name} must contain nonnegative ints")
        if not self.verified_cell_indexes.issubset(self.observed_cell_indexes):
            raise ContractValidationError("verified cells must be a subset of observed")
        if self.failed_cell_indexes & self.verified_cell_indexes:
            raise ContractValidationError("failed and verified cell indexes overlap")


def materialize_card_a_c3_audit_plan(
    *,
    dataset_manifest_sha256: str,
    domain_episode_hashes: Mapping[str, Sequence[str]],
    train_episodes: Sequence[GeneratedEpisode],
    memorization_selection: MemorizationSelection,
    dataset_manifest_bytes: bytes | None = None,
    registered_dataset_identity_bytes: bytes | None = None,
    model_authority_by_run_step: Mapping[str, str] | None = None,
    arms: Sequence[str] = CARD_A_REGISTERED_ARMS,
    paired_run_seeds: Sequence[int] = CARD_A_REGISTERED_SEEDS,
    audited_model_states: Sequence[int] = CARD_A_AUDITED_MODEL_STATES,
    mutation_cuts: Sequence[int] = CARD_A_MUTATION_CUTS,
    mutation_operator: str = CARD_A_MUTATION_OPERATOR,
    forwards_per_episode_state: int = CARD_A_FORWARDS_PER_EPISODE_STATE,
    synthetic_fixture: bool = False,
) -> CardAAuditPlan:
    """Build a reconstructible C3 plan from sealed membership inputs."""

    require_sha256("dataset_manifest_sha256", dataset_manifest_sha256)
    assert_card_a_model_coverage(
        arms=arms, seeds=paired_run_seeds, model_states=audited_model_states
    )
    assert_card_a_mutation_operator_unchanged(
        cuts=mutation_cuts,
        operator=mutation_operator,
        forwards_per_episode_state=forwards_per_episode_state,
    )
    if mutation_operator != CARD_A_MUTATION_OPERATOR or tuple(
        mutation_cuts
    ) != CARD_A_MUTATION_CUTS:
        raise ContractValidationError("unregistered Card A mutation operator")
    if (
        registered_dataset_identity_bytes is not None
        and dataset_manifest_bytes is not None
    ):
        raise ContractValidationError(
            "provide either fixture bytes or registered identity bytes, not both"
        )

    normalized = _normalize_domain_episode_hashes(domain_episode_hashes)
    authoritative = False
    if registered_dataset_identity_bytes is not None:
        if synthetic_fixture:
            raise ContractValidationError(
                "registered identity bytes cannot authorize a synthetic fixture plan"
            )
        _bind_plan_membership_to_registered_identity(
            dataset_manifest_sha256=dataset_manifest_sha256,
            registered_dataset_identity_bytes=registered_dataset_identity_bytes,
            train_episodes=train_episodes,
            memorization_selection=memorization_selection,
            domain_episode_hashes=normalized,
        )
        authoritative = True
    elif dataset_manifest_bytes is not None:
        if not synthetic_fixture:
            raise ContractValidationError(
                "fixture manifests cannot authorize registered Card A C3 completeness"
            )
        _bind_plan_membership_to_dataset_manifest(
            dataset_manifest_sha256=dataset_manifest_sha256,
            dataset_manifest_bytes=dataset_manifest_bytes,
            train_episodes=train_episodes,
            domain_episode_hashes=normalized,
        )
    counts = {domain: len(hashes) for domain, hashes in normalized.items()}
    if synthetic_fixture:
        _validate_synthetic_population(
            counts=counts,
            train_episodes=train_episodes,
            memorization_selection=memorization_selection,
            memorization_hashes=normalized["memorization"],
        )
        registered_complete = False
    elif authoritative:
        assert_card_a_population_complete(domain_episode_counts=counts)
        assert_no_card_a_sampling(selected_count=sum(counts.values()))
        registered_complete = True
    else:
        # Full C3 shape without sealed registered identity remains non-authoritative.
        assert_card_a_population_complete(domain_episode_counts=counts)
        assert_no_card_a_sampling(selected_count=sum(counts.values()))
        registered_complete = False

    episode_total = sum(counts.values())
    cell_count = (
        episode_total
        * len(tuple(arms))
        * len(tuple(paired_run_seeds))
        * len(tuple(audited_model_states))
    )
    forward_count = cell_count * forwards_per_episode_state
    if registered_complete:
        if cell_count != CARD_A_AUDIT_CELL_COUNT:
            raise ContractValidationError("registered Card A cell census mismatch")
        if forward_count != CARD_A_PLANNED_FORWARD_COUNT:
            raise ContractValidationError("registered Card A forward census mismatch")

    authority = _normalize_model_authority_by_run_step(
        model_authority_by_run_step or {},
        arms=tuple(arms),
        paired_run_seeds=tuple(paired_run_seeds),
        audited_model_states=tuple(audited_model_states),
    )

    payload = _plan_digest_payload(
        dataset_manifest_sha256=dataset_manifest_sha256,
        domain_episode_hashes=normalized,
        arms=tuple(arms),
        paired_run_seeds=tuple(paired_run_seeds),
        audited_model_states=tuple(audited_model_states),
        mutation_cuts=tuple(mutation_cuts),
        mutation_operator=mutation_operator,
        forwards_per_episode_state=forwards_per_episode_state,
        cell_count=cell_count,
        forward_count=forward_count,
        synthetic_fixture=synthetic_fixture,
        registered_population_complete=registered_complete,
        authoritative_registered_source=authoritative,
        model_authority_by_run_step=authority,
    )
    digest = sha256_hex(canonical_json_bytes(payload))
    return CardAAuditPlan(
        schema=CARD_A_AUDIT_PLAN_SCHEMA,
        policy_id=CARD_A_POLICY_ID,
        coverage_strategy=CARD_A_COVERAGE_STRATEGY,
        gate=CARD_A_GATE,
        dataset_manifest_sha256=dataset_manifest_sha256,
        domain_episode_hashes=normalized,
        arms=tuple(arms),
        paired_run_seeds=tuple(paired_run_seeds),
        audited_model_states=tuple(audited_model_states),
        mutation_cuts=tuple(mutation_cuts),
        mutation_operator=mutation_operator,
        forwards_per_episode_state=forwards_per_episode_state,
        cell_count=cell_count,
        forward_count=forward_count,
        plan_sha256=digest,
        synthetic_fixture=synthetic_fixture,
        registered_population_complete=registered_complete,
        authoritative_registered_source=authoritative,
        model_authority_by_run_step=authority,
    )


def model_authority_key(arm: str, paired_run_seed: int, audited_step: int) -> str:
    """Canonical arm×seed×step authority map key."""

    if arm not in CARD_A_REGISTERED_ARMS:
        raise ContractValidationError("authority key arm is not registered")
    if paired_run_seed not in CARD_A_REGISTERED_SEEDS:
        raise ContractValidationError("authority key seed is not registered")
    if audited_step not in CARD_A_AUDITED_MODEL_STATES:
        raise ContractValidationError("authority key audited_step must be 0 or 600")
    return f"{arm}:{paired_run_seed}:{audited_step}"


def required_model_authority_for_cell(
    plan: CardAAuditPlan,
    *,
    arm: str,
    paired_run_seed: int,
    audited_step: int,
) -> str | None:
    """Resolve planned authority for one run/state; never invent digests."""

    return plan.model_authority_by_run_step.get(
        model_authority_key(arm, paired_run_seed, audited_step)
    )


def iter_card_a_audit_cells(plan: CardAAuditPlan) -> Iterator[CardAAuditCellRef]:
    """Stream all planned cells in deterministic lexicographic order."""

    index = 0
    for domain in CARD_A_DOMAIN_ORDER:
        for episode_sha256 in plan.domain_episode_hashes[domain]:
            for arm in plan.arms:
                for seed in plan.paired_run_seeds:
                    for step in plan.audited_model_states:
                        yield CardAAuditCellRef(
                            cell_index=index,
                            domain=domain,
                            episode_sha256=episode_sha256,
                            arm=arm,
                            paired_run_seed=seed,
                            audited_step=step,
                            required_model_authority_sha256=required_model_authority_for_cell(
                                plan,
                                arm=arm,
                                paired_run_seed=seed,
                                audited_step=step,
                            ),
                        )
                        index += 1
    if index != plan.cell_count:
        raise ContractValidationError("streamed cell count disagrees with plan census")


def classify_plan_authority(plan: CardAAuditPlan) -> CardAEvidenceState:
    """Authority for executing planned cells; missing refs stay MISSING.

    Present arm×seed×step references are planning readiness only. This helper
    never returns production PASS.
    """

    expected_keys = {
        model_authority_key(arm, seed, step)
        for arm in plan.arms
        for seed in plan.paired_run_seeds
        for step in plan.audited_model_states
    }
    if set(plan.model_authority_by_run_step) != expected_keys:
        return CardAEvidenceState.MISSING
    return CardAEvidenceState.MISSING


def detect_audit_cell_coverage_gaps(
    plan: CardAAuditPlan,
    claimed_cell_indexes: Sequence[int],
) -> tuple[frozenset[int], frozenset[int]]:
    """Return (missing, duplicated) indexes relative to the frozen plan census."""

    expected = frozenset(range(plan.cell_count))
    counts: dict[int, int] = {}
    for index in claimed_cell_indexes:
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ContractValidationError("claimed cell indexes must be nonnegative ints")
        counts[index] = counts.get(index, 0) + 1
    claimed = frozenset(counts)
    missing = expected - claimed
    duplicated = frozenset(index for index, count in counts.items() if count > 1)
    extras = claimed - expected
    if extras:
        raise ContractValidationError("claimed audit cells include indexes outside the plan")
    return missing, duplicated


def aggregate_plan_execution_state(
    plan: CardAAuditPlan,
    ledger: CardAAuditEvidenceLedger,
) -> CardAEvidenceState:
    """Separate planned census from observed/verified evidence."""

    if ledger.plan_sha256 != plan.plan_sha256:
        return CardAEvidenceState.FAIL
    if ledger.failed_cell_indexes:
        return CardAEvidenceState.FAIL
    expected = frozenset(range(plan.cell_count))
    if ledger.observed_cell_indexes - expected or ledger.verified_cell_indexes - expected:
        return CardAEvidenceState.FAIL
    if expected - ledger.observed_cell_indexes or expected - ledger.verified_cell_indexes:
        return CardAEvidenceState.MISSING
    # Full observation/verification still cannot unlock production PASS.
    if CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE:
        reject_card_a_production_pass_injection()
        return CardAEvidenceState.PASS
    return CardAEvidenceState.MISSING


def assert_memorization_projection_registered(
    *,
    train_episodes: Sequence[GeneratedEpisode],
    memorization_selection: MemorizationSelection,
    memorization_hashes: Sequence[str],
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
    if tuple(memorization_hashes) != tuple(sorted(expected.episode_hashes)):
        raise ContractValidationError(
            "memorization domain hashes disagree with sealed train projection"
        )
    if len(memorization_hashes) != CARD_A_DOMAIN_EPISODE_COUNTS["memorization"]:
        raise ContractValidationError(
            "Card A memorization domain requires exactly 512 projected episodes"
        )


def _validate_synthetic_population(
    *,
    counts: Mapping[str, int],
    train_episodes: Sequence[GeneratedEpisode],
    memorization_selection: MemorizationSelection,
    memorization_hashes: Sequence[str],
) -> None:
    if set(counts) != set(CARD_A_DOMAIN_EPISODE_COUNTS):
        raise ContractValidationError("synthetic Card A domain set is incomplete")
    if any(count <= 0 for count in counts.values()):
        raise ContractValidationError("synthetic Card A domains must be nonempty")
    if any(episode.spec.split is not Split.TRAIN for episode in train_episodes):
        raise ContractValidationError("memorization projection source must be train")
    expected = select_memorization_episodes(
        tuple(train_episodes),
        per_family=len(memorization_selection.direct_episode_hashes),
    )
    if memorization_selection != expected:
        raise ContractValidationError(
            "synthetic memorization must equal the sealed train projection"
        )
    if tuple(memorization_hashes) != tuple(sorted(expected.episode_hashes)):
        raise ContractValidationError(
            "synthetic memorization hashes disagree with train projection"
        )
    # Explicitly forbid presenting reduced fixtures as registered C3.
    if counts == dict(CARD_A_DOMAIN_EPISODE_COUNTS):
        raise ContractValidationError(
            "synthetic_fixture=True cannot claim the registered 512-episode census"
        )


def _normalize_domain_episode_hashes(
    domain_episode_hashes: Mapping[str, Sequence[str]],
) -> dict[str, tuple[str, ...]]:
    if set(domain_episode_hashes) != set(CARD_A_DOMAIN_EPISODE_COUNTS):
        raise ContractValidationError("Card A domain set is incomplete or extended")
    normalized: dict[str, tuple[str, ...]] = {}
    seen: set[str] = set()
    for domain in CARD_A_DOMAIN_ORDER:
        hashes = tuple(domain_episode_hashes[domain])
        if tuple(sorted(hashes)) != hashes:
            raise ContractValidationError(
                f"domain {domain} episode hashes must be sorted"
            )
        if len(set(hashes)) != len(hashes):
            raise ContractValidationError(
                f"domain {domain} contains duplicate episode hashes"
            )
        for value in hashes:
            require_sha256(f"{domain} episode hash", value)
            if value in seen:
                raise ContractValidationError(
                    "episode hash duplicated across Card A domains"
                )
            seen.add(value)
        normalized[domain] = hashes
    return normalized


_DOMAIN_SPLIT = {
    "memorization": Split.MEMORIZATION,
    "seen_composition": Split.SEEN_COMPOSITION,
    "unseen_binding": Split.UNSEEN_BINDING,
    "heldout_composition": Split.HELDOUT_COMPOSITION,
}


def _bind_plan_membership_to_dataset_manifest(
    *,
    dataset_manifest_sha256: str,
    dataset_manifest_bytes: bytes | None,
    train_episodes: Sequence[GeneratedEpisode],
    domain_episode_hashes: Mapping[str, tuple[str, ...]],
) -> None:
    """Bind plan membership to sealed fixture bytes when provided."""

    if dataset_manifest_bytes is None:
        return
    sealed = deserialize_fixture_manifest(bytes(dataset_manifest_bytes))
    if sealed.dataset_manifest_sha256 != dataset_manifest_sha256:
        raise ContractValidationError(
            "dataset_manifest_bytes digest disagrees with dataset_manifest_sha256"
        )
    _assert_train_and_domain_membership_match_sealed(
        sealed=sealed,
        train_episodes=train_episodes,
        domain_episode_hashes=domain_episode_hashes,
    )


def _bind_plan_membership_to_registered_identity(
    *,
    dataset_manifest_sha256: str,
    registered_dataset_identity_bytes: bytes,
    train_episodes: Sequence[GeneratedEpisode],
    memorization_selection: MemorizationSelection,
    domain_episode_hashes: Mapping[str, tuple[str, ...]],
) -> RegisteredDatasetIdentity:
    """Require cryptographically verified registered identity before C3 completeness."""

    identity = deserialize_registered_dataset_identity(
        bytes(registered_dataset_identity_bytes)
    )
    if identity.dataset_manifest_sha256 != dataset_manifest_sha256:
        raise ContractValidationError(
            "registered identity digest disagrees with dataset_manifest_sha256"
        )
    expected_domains = identity.domain_episode_hashes()
    for domain, hashes in expected_domains.items():
        if tuple(domain_episode_hashes[domain]) != hashes:
            raise ContractValidationError(
                f"{domain} membership disagrees with sealed registered identity"
            )
    if memorization_selection != identity.memorization_selection:
        raise ContractValidationError(
            "memorization selection disagrees with sealed registered identity"
        )
    # Authoritative C3 completeness requires sealed train bodies so the
    # algorithmic 256+256 projection can be recomputed, not merely asserted.
    if len(train_episodes) != len(identity.train_episode_hashes()):
        raise ContractValidationError(
            "authoritative registered Card A requires the full sealed train episode set"
        )
    if any(episode.spec.split is not Split.TRAIN for episode in train_episodes):
        raise ContractValidationError("memorization projection source must be train")
    for episode in train_episodes:
        if episode.hashes != compute_episode_hashes(episode.spec):
            raise ContractValidationError(
                "train episode hashes disagree with recomputed token/metadata digests"
            )
        if episode.spec.dataset_seed != identity.dataset_seed:
            raise ContractValidationError(
                "train episode dataset_seed disagrees with sealed registered identity"
            )
        if episode.spec.source_commit != identity.source_commit:
            raise ContractValidationError(
                "train episode source_commit disagrees with sealed registered identity"
            )
        if episode.spec.generator_version != identity.generator_version:
            raise ContractValidationError(
                "train episode generator_version disagrees with sealed registered identity"
            )
    train_hashes = tuple(
        sorted(episode.hashes.episode_sha256 for episode in train_episodes)
    )
    if train_hashes != identity.train_episode_hashes():
        raise ContractValidationError(
            "train episode hashes disagree with sealed registered identity"
        )
    assert_memorization_projection_registered(
        train_episodes=train_episodes,
        memorization_selection=memorization_selection,
        memorization_hashes=domain_episode_hashes["memorization"],
    )
    return identity


def _assert_train_and_domain_membership_match_sealed(
    *,
    sealed: FixtureManifest,
    train_episodes: Sequence[GeneratedEpisode],
    domain_episode_hashes: Mapping[str, tuple[str, ...]],
) -> None:
    sealed_train = tuple(
        episode.hashes.episode_sha256
        for episode in sealed.episodes
        if episode.spec.split is Split.TRAIN
    )
    claimed_train = tuple(episode.hashes.episode_sha256 for episode in train_episodes)
    if claimed_train != sealed_train:
        raise ContractValidationError(
            "train episode hashes disagree with sealed dataset manifest projection"
        )
    sealed_by_split: dict[Split, tuple[str, ...]] = {}
    for split_manifest in sealed.split_manifests:
        sealed_by_split[split_manifest.split] = split_manifest.episode_hashes
    for domain, split in _DOMAIN_SPLIT.items():
        if split not in sealed_by_split:
            continue
        if tuple(domain_episode_hashes[domain]) != sealed_by_split[split]:
            raise ContractValidationError(
                f"{domain} membership disagrees with sealed dataset manifest split"
            )


def _normalize_model_authority_by_run_step(
    model_authority_by_run_step: Mapping[str, str] | None,
    *,
    arms: Sequence[str],
    paired_run_seeds: Sequence[int],
    audited_model_states: Sequence[int],
) -> dict[str, str]:
    allowed = {
        model_authority_key(arm, seed, step)
        for arm in arms
        for seed in paired_run_seeds
        for step in audited_model_states
    }
    normalized: dict[str, str] = {}
    for key, digest in (model_authority_by_run_step or {}).items():
        if key not in allowed:
            raise ContractValidationError(
                "model authority key is outside the plan arm×seed×step census"
            )
        require_sha256(f"model_authority_by_run_step[{key}]", digest)
        if key in normalized:
            raise ContractValidationError("duplicate model authority key")
        normalized[key] = digest
    return {key: normalized[key] for key in sorted(normalized)}


def _plan_digest_payload(
    *,
    dataset_manifest_sha256: str,
    domain_episode_hashes: Mapping[str, tuple[str, ...]],
    arms: Sequence[str],
    paired_run_seeds: Sequence[int],
    audited_model_states: Sequence[int],
    mutation_cuts: Sequence[int],
    mutation_operator: str,
    forwards_per_episode_state: int,
    cell_count: int,
    forward_count: int,
    synthetic_fixture: bool,
    registered_population_complete: bool,
    authoritative_registered_source: bool,
    model_authority_by_run_step: Mapping[str, str],
) -> dict[str, object]:
    return {
        "arms": list(arms),
        "audited_model_states": list(audited_model_states),
        "authoritative_registered_source": authoritative_registered_source,
        "cell_count": cell_count,
        "coverage_strategy": CARD_A_COVERAGE_STRATEGY,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "domain_episode_hashes": {
            domain: list(domain_episode_hashes[domain]) for domain in CARD_A_DOMAIN_ORDER
        },
        "forward_count": forward_count,
        "forwards_per_episode_state": forwards_per_episode_state,
        "gate": CARD_A_GATE,
        "model_authority_by_run_step": {
            key: model_authority_by_run_step[key]
            for key in sorted(model_authority_by_run_step)
        },
        "mutation_cuts": list(mutation_cuts),
        "mutation_operator": mutation_operator,
        "paired_run_seeds": list(paired_run_seeds),
        "policy_id": CARD_A_POLICY_ID,
        "registered_population_complete": registered_population_complete,
        "schema": CARD_A_AUDIT_PLAN_SCHEMA,
        "synthetic_fixture": synthetic_fixture,
    }


def reconstruct_card_a_c3_audit_plan_from_sealed_fields(
    plan: CardAAuditPlan,
    *,
    train_episodes: Sequence[GeneratedEpisode] | None = None,
    memorization_selection: MemorizationSelection | None = None,
    dataset_manifest_bytes: bytes | None = None,
    registered_dataset_identity_bytes: bytes | None = None,
) -> CardAAuditPlan:
    """Rebuild a plan and verify digest equality against sealed inputs."""

    if train_episodes is None or memorization_selection is None:
        raise ContractValidationError(
            "plan reconstruction requires sealed train projection sources"
        )
    if plan.authoritative_registered_source or plan.registered_population_complete:
        if registered_dataset_identity_bytes is None:
            raise ContractValidationError(
                "authoritative registered plan reconstruction requires sealed identity bytes"
            )
        rebuilt = materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=plan.dataset_manifest_sha256,
            registered_dataset_identity_bytes=registered_dataset_identity_bytes,
            domain_episode_hashes=plan.domain_episode_hashes,
            train_episodes=train_episodes,
            memorization_selection=memorization_selection,
            model_authority_by_run_step=plan.model_authority_by_run_step,
            arms=plan.arms,
            paired_run_seeds=plan.paired_run_seeds,
            audited_model_states=plan.audited_model_states,
            mutation_cuts=plan.mutation_cuts,
            mutation_operator=plan.mutation_operator,
            forwards_per_episode_state=plan.forwards_per_episode_state,
            synthetic_fixture=False,
        )
    else:
        rebuilt = materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=plan.dataset_manifest_sha256,
            dataset_manifest_bytes=dataset_manifest_bytes,
            domain_episode_hashes=plan.domain_episode_hashes,
            train_episodes=train_episodes,
            memorization_selection=memorization_selection,
            model_authority_by_run_step=plan.model_authority_by_run_step,
            arms=plan.arms,
            paired_run_seeds=plan.paired_run_seeds,
            audited_model_states=plan.audited_model_states,
            mutation_cuts=plan.mutation_cuts,
            mutation_operator=plan.mutation_operator,
            forwards_per_episode_state=plan.forwards_per_episode_state,
            synthetic_fixture=plan.synthetic_fixture,
        )
    if rebuilt.plan_sha256 != plan.plan_sha256:
        raise ContractValidationError("tampered or non-reconstructible Card A audit plan")
    return rebuilt


__all__ = [
    "CARD_A_AUDIT_CELL_COUNT",
    "CARD_A_AUDIT_PLAN_SCHEMA",
    "CARD_A_DOMAIN_ORDER",
    "CardAAuditCellRef",
    "CardAAuditEvidenceLedger",
    "CardAAuditPlan",
    "CardAPlanCellStatus",
    "aggregate_plan_execution_state",
    "assert_memorization_projection_registered",
    "classify_plan_authority",
    "detect_audit_cell_coverage_gaps",
    "iter_card_a_audit_cells",
    "materialize_card_a_c3_audit_plan",
    "model_authority_key",
    "reconstruct_card_a_c3_audit_plan_from_sealed_fields",
    "required_model_authority_for_cell",
]
