"""Card 4 scientific freeze-candidate constants and machine-checkable rules.

Status
------
* DECISION-READY CANDIDATE — **NOT ADOPTED — NOT ACTIVATED**.
* Does **not** enable production Card 4 PASS.
* Does **not** mutate WP5 ``CorrectnessEvidence`` production firewalls.
* Does **not** activate ``0.1.4-draft``.
* Companion to
  ``docs/proposals/NPSA_G0_MREH_CARD4_SCIENTIFIC_FREEZE_CANDIDATE.md``.

Not MREH mechanism benefit.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from .artifact_validation import require_git_sha, require_sha256
from .card4_provisional_evidence import (
    CARD4_GATE,
    Card4EvidenceState,
    aggregate_card4_states,
    refuse_correctness_evidence_production_pass_injection,
    reject_production_card4_pass,
)
from .manifests import MemorizationSelection, select_memorization_episodes
from .schema import (
    ContractValidationError,
    EPISODE_LENGTH,
    GeneratedEpisode,
    LayoutTemplate,
    QueryFamily,
    REGISTERED_PAIRED_RUN_SEEDS,
    ROUTING_BLOCK_SIZE,
    SOURCE_BLOCK_COUNT,
    Split,
)
from .validation import DatasetValidationError, validate_episode_contract


CARD4_FREEZE_CANDIDATE_ID = "npsa-g0-mreh-card4-freeze-candidate-v1"
CARD4_FREEZE_CANDIDATE_STATUS = "PROSPECTIVE_NOT_ACTIVATED"
CARD4_SELECTION_ALGORITHM_ID = "card4-kia-exact-record-v1"
# Memorization is a deterministic projection of train episodes; source episodes
# retain Split.TRAIN. This label names the selection pool, not a generated split.
CARD4_SELECTION_POOL = "memorization_projection"
CARD4_SOURCE_SPLIT = Split.TRAIN.value
CARD4_REGISTERED_ARMS = ("A", "B", "C")
CARD4_AUDITED_STEPS = (0, 600)
CARD4_EXPECTED_BLOCKS_PER_SESSION = tuple(range(SOURCE_BLOCK_COUNT))
CARD4_REQUIRED_STRATUM_COUNT = len(LayoutTemplate) * len(QueryFamily)

# Maximum census when all four strata are available from the sealed projection.
CARD4_MAX_SESSION_ENVELOPE_COUNT = (
    len(CARD4_REGISTERED_ARMS)
    * len(REGISTERED_PAIRED_RUN_SEEDS)
    * len(CARD4_AUDITED_STEPS)
    * CARD4_REQUIRED_STRATUM_COUNT
)
CARD4_MAX_BLOCK_ATTESTATION_COUNT = (
    CARD4_MAX_SESSION_ENVELOPE_COUNT * len(CARD4_EXPECTED_BLOCKS_PER_SESSION)
)

# Compatibility aliases for the *maximum* complete-census counts only.
# Realized counts come from Card4DiagnosticSelection / card4_census_counts
# and shrink when strata are missing; do not treat these aliases as proof that
# a sealed selection actually supports all four strata.
CARD4_SESSION_ENVELOPE_COUNT = CARD4_MAX_SESSION_ENVELOPE_COUNT
CARD4_BLOCK_ATTESTATION_COUNT = CARD4_MAX_BLOCK_ATTESTATION_COUNT

# Permanently false in this inactive candidate module. A separate normative GO
# must change contract/schema activation before production PASS is possible.
CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE = False


class Card4FreezeClaimScope(str, Enum):
    """What a PASS under this candidate would claim if activated."""

    FROZEN_IDENTITY_CENSUS = "frozen_identity_census"
    # Explicitly not claimed:
    # UNOBSERVED_SESSIONS / UNIVERSAL_CAUSALITY / MECHANISM_BENEFIT


class IdentityVerificationState(str, Enum):
    """Separates format validity, field presence, and verified authority equality."""

    FORMAT_VALID = "format_valid"
    FIELDS_PRESENT = "fields_present"
    VERIFIED_AGAINST_AUTHORITY = "verified_against_authority"
    MISMATCH = "mismatch"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True)
class Card4Stratum:
    template_id: str
    query_family: str

    def __post_init__(self) -> None:
        if self.template_id not in {item.value for item in LayoutTemplate}:
            raise ContractValidationError("unknown Card 4 template_id")
        if self.query_family not in {item.value for item in QueryFamily}:
            raise ContractValidationError("unknown Card 4 query_family")


@dataclass(frozen=True)
class Card4IdentityCell:
    """Structural census axes only; provenance bindings live in Card4CellBinding."""

    arm: str
    paired_run_seed: int
    audited_step: int
    template_id: str
    query_family: str
    episode_id: str
    episode_sha256: str
    block_index: int

    def __post_init__(self) -> None:
        if self.arm not in CARD4_REGISTERED_ARMS:
            raise ContractValidationError("Card 4 arm is not registered")
        if (
            isinstance(self.paired_run_seed, bool)
            or not isinstance(self.paired_run_seed, int)
            or self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS
        ):
            raise ContractValidationError("Card 4 paired_run_seed is not registered")
        if (
            isinstance(self.audited_step, bool)
            or not isinstance(self.audited_step, int)
            or self.audited_step not in CARD4_AUDITED_STEPS
        ):
            raise ContractValidationError("Card 4 audited_step must be 0 or 600")
        if (
            isinstance(self.block_index, bool)
            or not isinstance(self.block_index, int)
            or self.block_index not in CARD4_EXPECTED_BLOCKS_PER_SESSION
        ):
            raise ContractValidationError("Card 4 block_index outside expected blocks")
        if self.template_id not in {item.value for item in LayoutTemplate}:
            raise ContractValidationError("Card 4 template_id is not registered")
        if self.query_family not in {item.value for item in QueryFamily}:
            raise ContractValidationError("Card 4 query_family is not registered")
        if not isinstance(self.episode_id, str) or not self.episode_id:
            raise ContractValidationError("Card 4 episode identity must be nonempty")
        require_sha256("Card 4 episode_sha256", self.episode_sha256)


@dataclass(frozen=True)
class Card4IdentityAuthority:
    """Authoritative sealed values against which binding fields may be verified."""

    study_id: str
    session_id: str
    encoder_version: str
    model_state_sha256: str
    experiment_commit: str
    expected_block_indices: tuple[int, ...]


@dataclass(frozen=True)
class Card4CellBinding:
    """Required provenance links for one structural identity cell.

    Nonempty fields prove only schema/format validity and field presence.
    Verified identity binding requires ``verify_against_authority``.
    """

    study_id: str
    session_id: str
    encoder_version: str
    model_state_sha256: str
    experiment_commit: str
    expected_block_indices: tuple[int, ...]
    encode_pre_fusion_artifact_sha256: str | None

    def __post_init__(self) -> None:
        for name in ("study_id", "session_id", "encoder_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ContractValidationError(f"Card 4 binding {name} must be nonempty")
        require_sha256("model_state_sha256", self.model_state_sha256)
        require_git_sha("experiment_commit", self.experiment_commit)
        if self.expected_block_indices != CARD4_EXPECTED_BLOCKS_PER_SESSION:
            raise ContractValidationError(
                "binding expected_block_indices must equal registered (0,1,2)"
            )
        if self.encode_pre_fusion_artifact_sha256 is not None:
            require_sha256(
                "encode_pre_fusion_artifact_sha256",
                self.encode_pre_fusion_artifact_sha256,
            )

    def required_fields_present(self) -> bool:
        return True

    def encode_pre_fusion_serialized(self) -> bool:
        return self.encode_pre_fusion_artifact_sha256 is not None

    def verify_against_authority(
        self, authority: Card4IdentityAuthority | None
    ) -> IdentityVerificationState:
        """Compare binding fields to sealed authority, or report incomplete."""

        if authority is None:
            return IdentityVerificationState.INCOMPLETE
        comparisons = (
            (self.study_id, authority.study_id),
            (self.session_id, authority.session_id),
            (self.encoder_version, authority.encoder_version),
            (self.model_state_sha256, authority.model_state_sha256),
            (self.experiment_commit, authority.experiment_commit),
            (self.expected_block_indices, authority.expected_block_indices),
        )
        if any(left != right for left, right in comparisons):
            return IdentityVerificationState.MISMATCH
        return IdentityVerificationState.VERIFIED_AGAINST_AUTHORITY

    def identities_verified(self, authority: Card4IdentityAuthority | None) -> bool:
        return (
            self.verify_against_authority(authority)
            is IdentityVerificationState.VERIFIED_AGAINST_AUTHORITY
        )

    def identities_bound(self, authority: Card4IdentityAuthority | None = None) -> bool:
        """Deprecated name retained only as a non-authorizing trap.

        Nonempty binding fields never imply verified identity. Without an
        authority argument this returns False (incomplete), never True.
        Prefer ``verify_against_authority`` / ``identities_verified``.
        """

        return self.identities_verified(authority)


@dataclass(frozen=True)
class Card4EpisodeRef:
    """One Card 4 diagnostic episode drawn from the memorization projection."""

    template_id: str
    query_family: str
    episode_id: str
    episode_sha256: str
    source_split: str
    selection_pool: str = CARD4_SELECTION_POOL

    def __post_init__(self) -> None:
        if self.source_split != CARD4_SOURCE_SPLIT:
            raise ContractValidationError(
                "Card 4 episode source_split must remain train"
            )
        if self.selection_pool != CARD4_SELECTION_POOL:
            raise ContractValidationError(
                "Card 4 episode selection_pool must be memorization_projection"
            )


@dataclass(frozen=True)
class Card4DiagnosticSelection:
    """Result of Card 4 stratum selection from a verified memorization projection."""

    episodes: tuple[Card4EpisodeRef, ...]
    available_strata: tuple[Card4Stratum, ...]
    missing_strata: tuple[Card4Stratum, ...]

    @property
    def complete(self) -> bool:
        return not self.missing_strata and len(self.episodes) == CARD4_REQUIRED_STRATUM_COUNT

    @property
    def session_envelope_count(self) -> int:
        return (
            len(CARD4_REGISTERED_ARMS)
            * len(REGISTERED_PAIRED_RUN_SEEDS)
            * len(CARD4_AUDITED_STEPS)
            * len(self.available_strata)
        )

    @property
    def block_attestation_count(self) -> int:
        return self.session_envelope_count * len(CARD4_EXPECTED_BLOCKS_PER_SESSION)


def card4_registered_strata() -> tuple[Card4Stratum, ...]:
    """All memorization layout×family strata required by the freeze candidate."""

    return tuple(
        Card4Stratum(template.value, family.value)
        for template in LayoutTemplate
        for family in QueryFamily
    )


def assert_card4_episode_geometry() -> None:
    if EPISODE_LENGTH != ROUTING_BLOCK_SIZE * SOURCE_BLOCK_COUNT:
        raise ContractValidationError(
            "Card 4 freeze candidate requires episode_length == block_size * source_blocks"
        )
    if CARD4_EXPECTED_BLOCKS_PER_SESSION != (0, 1, 2):
        raise ContractValidationError("Card 4 expected blocks must be (0, 1, 2)")


def card4_census_counts(*, available_strata: int) -> tuple[int, int]:
    """Return (session_envelopes, block_attestations) for available strata."""

    if (
        isinstance(available_strata, bool)
        or not isinstance(available_strata, int)
        or available_strata < 0
        or available_strata > CARD4_REQUIRED_STRATUM_COUNT
    ):
        raise ContractValidationError(
            "available_strata must be an integer in 0..4"
        )
    sessions = (
        len(CARD4_REGISTERED_ARMS)
        * len(REGISTERED_PAIRED_RUN_SEEDS)
        * len(CARD4_AUDITED_STEPS)
        * available_strata
    )
    return sessions, sessions * len(CARD4_EXPECTED_BLOCKS_PER_SESSION)


def select_card4_diagnostic_episodes(
    *,
    train_episodes: Sequence[GeneratedEpisode],
    memorization_selection: MemorizationSelection,
    allow_incomplete_strata: bool = False,
) -> Card4DiagnosticSelection:
    """Select Card 4 episodes from a sealed memorization projection of train.

    Source episodes must be contract-validated ``GeneratedEpisode`` values that
    retain ``split=train``. ``memorization_selection`` must equal the
    deterministic ``select_memorization_episodes`` projection of that sealed
    train set (same ``per_family`` width). Raw hash lists and caller-invented
    subsets are rejected.
    """

    assert_card4_episode_geometry()
    if not isinstance(memorization_selection, MemorizationSelection):
        raise ContractValidationError(
            "Card 4 requires an explicit MemorizationSelection manifest; "
            "raw hash sequences are not sealed selection provenance"
        )

    sealed_train = _sealed_train_episodes(train_episodes)
    expected_selection = select_memorization_episodes(
        sealed_train,
        per_family=len(memorization_selection.direct_episode_hashes),
    )
    if memorization_selection != expected_selection:
        raise ContractValidationError(
            "memorization selection is not the sealed deterministic projection "
            "of the provided train episodes"
        )

    selected_hashes, family_by_hash = _memorization_projection(memorization_selection)
    train_by_hash = {
        episode.hashes.episode_sha256: _episode_ref(episode) for episode in sealed_train
    }
    for episode_sha256, expected_family in family_by_hash.items():
        actual_family = train_by_hash[episode_sha256].query_family
        if actual_family != expected_family:
            raise ContractValidationError(
                "memorization selection family binding disagrees with sealed train "
                f"episode {episode_sha256}: expected {expected_family}, found {actual_family}"
            )

    projected = [train_by_hash[value] for value in selected_hashes]
    selected: list[Card4EpisodeRef] = []
    available: list[Card4Stratum] = []
    missing: list[Card4Stratum] = []
    for stratum in card4_registered_strata():
        matches = [
            item
            for item in projected
            if item.template_id == stratum.template_id
            and item.query_family == stratum.query_family
        ]
        if not matches:
            missing.append(stratum)
            continue
        matches.sort(key=lambda item: (item.episode_sha256, item.episode_id))
        selected.append(matches[0])
        available.append(stratum)

    if missing and not allow_incomplete_strata:
        labels = ", ".join(
            f"{item.template_id}/{item.query_family}" for item in missing
        )
        raise ContractValidationError(
            "Card 4 stratum unavailable in memorization projection: " + labels
        )
    if len(selected) != len(available):
        raise ContractValidationError("Card 4 episode/stratum selection count mismatch")
    return Card4DiagnosticSelection(
        episodes=tuple(selected),
        available_strata=tuple(available),
        missing_strata=tuple(missing),
    )


# Backward-compatible name used by earlier candidate drafts; delegates to the
# train+memorization-projection API.
def select_card4_memorization_episodes(
    episodes: Sequence[GeneratedEpisode],
    *,
    memorization_selection: MemorizationSelection | None = None,
) -> tuple[Card4EpisodeRef, ...]:
    """Deprecated wrapper: prefer ``select_card4_diagnostic_episodes``."""

    if memorization_selection is None:
        raise ContractValidationError(
            "select_card4_memorization_episodes requires an explicit "
            "memorization_selection manifest; train episodes alone are insufficient"
        )
    result = select_card4_diagnostic_episodes(
        train_episodes=episodes,
        memorization_selection=memorization_selection,
        allow_incomplete_strata=False,
    )
    return result.episodes


def expected_block_indices_for_registered_episode() -> tuple[int, ...]:
    assert_card4_episode_geometry()
    return CARD4_EXPECTED_BLOCKS_PER_SESSION


def bind_expected_blocks_to_session_trace(
    *,
    trace_chunk_ids: Sequence[int],
    declared_expected_block_indices: Sequence[int],
) -> tuple[int, ...]:
    """Accept declared expected blocks only when identical to the executed trace."""

    trace = _exact_nonneg_int_tuple("trace_chunk_ids", trace_chunk_ids)
    declared = _exact_nonneg_int_tuple(
        "declared_expected_block_indices", declared_expected_block_indices
    )
    if trace != declared:
        raise ContractValidationError(
            "declared expected_block_indices are not bound to the session trace"
        )
    if declared != CARD4_EXPECTED_BLOCKS_PER_SESSION:
        raise ContractValidationError(
            "Card 4 session trace does not match registered expected blocks (0,1,2)"
        )
    return declared


def _exact_nonneg_int_tuple(name: str, values: Sequence[object]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ContractValidationError(f"{name} must be a sequence of exact integers")
    result: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ContractValidationError(
                f"{name} must contain exact nonnegative integers"
            )
        result.append(value)
    return tuple(result)


def classify_card4_cell_outcome(
    *,
    protocol_violation: bool,
    required_artifacts_present: bool,
    digest_mismatch: bool,
    encode_pre_fusion_serialized: bool,
    identity_verification: IdentityVerificationState,
    synthetic_fixture: bool,
    production_eligibility_authorized: bool = False,
) -> Card4EvidenceState:
    """Machine-checkable cell classifier for the freeze candidate.

    Semantics
    ---------
    * ``protocol_violation`` / ``digest_mismatch`` /
      ``identity_verification=MISMATCH`` → FAIL
    * Missing sealed bytes / encode side-artifact / incomplete identity
      verification → MISSING
    * Synthetic diagnostic PASS may succeed when all checks pass
    * Production PASS is unreachable while
      ``CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE`` is false; a caller Boolean
      cannot authorize production PASS
    """

    protocol_violation = _require_bool("protocol_violation", protocol_violation)
    required_artifacts_present = _require_bool(
        "required_artifacts_present", required_artifacts_present
    )
    digest_mismatch = _require_bool("digest_mismatch", digest_mismatch)
    encode_pre_fusion_serialized = _require_bool(
        "encode_pre_fusion_serialized", encode_pre_fusion_serialized
    )
    synthetic_fixture = _require_bool("synthetic_fixture", synthetic_fixture)
    production_eligibility_authorized = _require_bool(
        "production_eligibility_authorized", production_eligibility_authorized
    )
    if not isinstance(identity_verification, IdentityVerificationState):
        raise ContractValidationError(
            "identity_verification must be an IdentityVerificationState"
        )

    if protocol_violation or digest_mismatch:
        return Card4EvidenceState.FAIL
    if identity_verification is IdentityVerificationState.MISMATCH:
        return Card4EvidenceState.FAIL
    if (
        not required_artifacts_present
        or not encode_pre_fusion_serialized
        or identity_verification
        in {
            IdentityVerificationState.INCOMPLETE,
            IdentityVerificationState.FORMAT_VALID,
            IdentityVerificationState.FIELDS_PRESENT,
        }
    ):
        return Card4EvidenceState.MISSING
    if identity_verification is not IdentityVerificationState.VERIFIED_AGAINST_AUTHORITY:
        return Card4EvidenceState.MISSING
    if synthetic_fixture:
        return Card4EvidenceState.PASS
    # Production path: Boolean eligibility is never sufficient under the inactive
    # candidate contract.
    if (
        production_eligibility_authorized
        and not CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE
    ):
        return Card4EvidenceState.MISSING
    if not CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE:
        return Card4EvidenceState.MISSING
    return Card4EvidenceState.MISSING


def aggregate_card4_freeze_outcomes(
    states: Sequence[Card4EvidenceState],
) -> Card4EvidenceState:
    return aggregate_card4_states(states)


def assert_production_pass_still_blocked() -> None:
    refuse_correctness_evidence_production_pass_injection()


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ContractValidationError(f"{name} must be a bool")
    return value


def _sealed_train_episodes(
    train_episodes: Sequence[GeneratedEpisode],
) -> tuple[GeneratedEpisode, ...]:
    if not train_episodes:
        raise ContractValidationError("Card 4 sealed train episodes are required")
    sealed: list[GeneratedEpisode] = []
    seen_hashes: set[str] = set()
    for episode in train_episodes:
        if not isinstance(episode, GeneratedEpisode):
            raise ContractValidationError(
                "Card 4 diagnostic selection accepts sealed GeneratedEpisode "
                "train episodes only"
            )
        try:
            validate_episode_contract(episode)
        except DatasetValidationError as error:
            raise ContractValidationError(
                "Card 4 train episode failed sealed contract validation"
            ) from error
        if episode.spec.split is not Split.TRAIN:
            raise ContractValidationError(
                "Card 4 diagnostic selection accepts train-split source episodes only"
            )
        episode_sha256 = episode.hashes.episode_sha256
        if episode_sha256 in seen_hashes:
            raise ContractValidationError(
                "Card 4 selection requires unique train episode_sha256 values"
            )
        seen_hashes.add(episode_sha256)
        sealed.append(episode)
    return tuple(sealed)


def _episode_ref(episode: GeneratedEpisode) -> Card4EpisodeRef:
    return Card4EpisodeRef(
        template_id=episode.spec.template.value,
        query_family=episode.spec.query_family.value,
        episode_id=str(episode.spec.episode_id),
        episode_sha256=episode.hashes.episode_sha256,
        source_split=episode.spec.split.value,
        selection_pool=CARD4_SELECTION_POOL,
    )


def _memorization_projection(
    memorization_selection: MemorizationSelection,
) -> tuple[set[str], dict[str, str]]:
    """Return hash set and family-by-hash bindings from MemorizationSelection."""

    family_by_hash: dict[str, str] = {}
    hashes = memorization_selection.episode_hashes
    for value in memorization_selection.direct_episode_hashes:
        require_sha256("memorization direct hash", value)
        family_by_hash[value] = QueryFamily.DIRECT.value
    for value in memorization_selection.composition_episode_hashes:
        require_sha256("memorization composition hash", value)
        if value in family_by_hash:
            raise ContractValidationError(
                "memorization selection lists the same hash under both families"
            )
        family_by_hash[value] = QueryFamily.COMPOSITION.value
    if len(set(hashes)) != len(hashes):
        raise ContractValidationError("memorization selection contains duplicate hashes")
    return set(hashes), family_by_hash


__all__ = [
    "CARD4_AUDITED_STEPS",
    "CARD4_BLOCK_ATTESTATION_COUNT",
    "CARD4_EXPECTED_BLOCKS_PER_SESSION",
    "CARD4_FREEZE_CANDIDATE_ID",
    "CARD4_FREEZE_CANDIDATE_STATUS",
    "CARD4_GATE",
    "CARD4_MAX_BLOCK_ATTESTATION_COUNT",
    "CARD4_MAX_SESSION_ENVELOPE_COUNT",
    "CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE",
    "CARD4_REGISTERED_ARMS",
    "CARD4_REQUIRED_STRATUM_COUNT",
    "CARD4_SELECTION_ALGORITHM_ID",
    "CARD4_SELECTION_POOL",
    "CARD4_SESSION_ENVELOPE_COUNT",
    "CARD4_SOURCE_SPLIT",
    "Card4CellBinding",
    "Card4DiagnosticSelection",
    "Card4EpisodeRef",
    "Card4FreezeClaimScope",
    "Card4IdentityAuthority",
    "Card4IdentityCell",
    "Card4Stratum",
    "IdentityVerificationState",
    "aggregate_card4_freeze_outcomes",
    "assert_card4_episode_geometry",
    "assert_production_pass_still_blocked",
    "bind_expected_blocks_to_session_trace",
    "card4_census_counts",
    "card4_registered_strata",
    "classify_card4_cell_outcome",
    "expected_block_indices_for_registered_episode",
    "reject_production_card4_pass",
    "select_card4_diagnostic_episodes",
    "select_card4_memorization_episodes",
]
