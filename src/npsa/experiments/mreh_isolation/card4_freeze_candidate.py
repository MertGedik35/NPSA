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

from .card4_provisional_evidence import (
    CARD4_GATE,
    Card4EvidenceState,
    aggregate_card4_states,
    refuse_correctness_evidence_production_pass_injection,
    reject_production_card4_pass,
)
from .schema import (
    ContractValidationError,
    EPISODE_LENGTH,
    LayoutTemplate,
    QueryFamily,
    REGISTERED_PAIRED_RUN_SEEDS,
    ROUTING_BLOCK_SIZE,
    SOURCE_BLOCK_COUNT,
)


CARD4_FREEZE_CANDIDATE_ID = "npsa-g0-mreh-card4-freeze-candidate-v1"
CARD4_FREEZE_CANDIDATE_STATUS = "PROSPECTIVE_NOT_ACTIVATED"
CARD4_SELECTION_ALGORITHM_ID = "card4-kia-exact-record-v1"
CARD4_SELECTION_SPLIT = "memorization"
CARD4_REGISTERED_ARMS = ("A", "B", "C")
CARD4_AUDITED_STEPS = (0, 600)
CARD4_EXPECTED_BLOCKS_PER_SESSION = tuple(range(SOURCE_BLOCK_COUNT))

# 3 arms × 10 seeds × 2 states × 4 strata × 3 blocks
CARD4_SESSION_ENVELOPE_COUNT = (
    len(CARD4_REGISTERED_ARMS)
    * len(REGISTERED_PAIRED_RUN_SEEDS)
    * len(CARD4_AUDITED_STEPS)
    * (len(LayoutTemplate) * len(QueryFamily))
)
CARD4_BLOCK_ATTESTATION_COUNT = (
    CARD4_SESSION_ENVELOPE_COUNT * len(CARD4_EXPECTED_BLOCKS_PER_SESSION)
)


class Card4FreezeClaimScope(str, Enum):
    """What a PASS under this candidate would claim if activated."""

    FROZEN_IDENTITY_CENSUS = "frozen_identity_census"
    # Explicitly not claimed:
    # UNOBSERVED_SESSIONS / UNIVERSAL_CAUSALITY / MECHANISM_BENEFIT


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
        if self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
            raise ContractValidationError("Card 4 paired_run_seed is not registered")
        if self.audited_step not in CARD4_AUDITED_STEPS:
            raise ContractValidationError("Card 4 audited_step must be 0 or 600")
        if self.block_index not in CARD4_EXPECTED_BLOCKS_PER_SESSION:
            raise ContractValidationError("Card 4 block_index outside expected blocks")
        if not self.episode_id or not self.episode_sha256:
            raise ContractValidationError("Card 4 episode identity must be nonempty")
        if len(self.episode_sha256) != 64:
            raise ContractValidationError("Card 4 episode_sha256 must be 64 hex chars")


@dataclass(frozen=True)
class Card4CellBinding:
    """Required provenance links for one structural identity cell."""

    study_id: str
    session_id: str
    encoder_version: str
    model_state_sha256: str
    experiment_commit: str
    expected_block_indices: tuple[int, ...]
    encode_pre_fusion_artifact_sha256: str | None

    def __post_init__(self) -> None:
        for name in (
            "study_id",
            "session_id",
            "encoder_version",
            "model_state_sha256",
            "experiment_commit",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ContractValidationError(f"Card 4 binding {name} must be nonempty")
        if len(self.model_state_sha256) != 64:
            raise ContractValidationError("model_state_sha256 must be 64 hex chars")
        if len(self.experiment_commit) != 40:
            raise ContractValidationError("experiment_commit must be a 40-hex commit")
        if self.expected_block_indices != CARD4_EXPECTED_BLOCKS_PER_SESSION:
            raise ContractValidationError(
                "binding expected_block_indices must equal registered (0,1,2)"
            )
        if self.encode_pre_fusion_artifact_sha256 is not None and (
            len(self.encode_pre_fusion_artifact_sha256) != 64
        ):
            raise ContractValidationError(
                "encode_pre_fusion_artifact_sha256 must be 64 hex chars when present"
            )

    def identities_bound(self) -> bool:
        return True

    def encode_pre_fusion_serialized(self) -> bool:
        return self.encode_pre_fusion_artifact_sha256 is not None


@dataclass(frozen=True)
class Card4EpisodeRef:
    template_id: str
    query_family: str
    episode_id: str
    episode_sha256: str
    split: str = CARD4_SELECTION_SPLIT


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


def select_card4_memorization_episodes(
    episodes: Sequence[object],
) -> tuple[Card4EpisodeRef, ...]:
    """Deterministically select one memorization episode per stratum.

    Each episode object must expose ``template_id``, ``query_family``,
    ``episode_id``, ``episode_sha256``, and ``split`` attributes or mapping keys.
    The input list must be the sealed memorization split only.

    Selection: filter stratum → sort by
    ``(episode_sha256 ascending, episode_id ascending)`` → first.
    Sealed datasets must already enforce unique ``episode_sha256``; ``episode_id``
    is retained only as a deterministic tie-break.
    """

    assert_card4_episode_geometry()
    seen_sha: set[str] = set()
    normalized: list[Card4EpisodeRef] = []
    for episode in episodes:
        split = str(_field(episode, "split"))
        if split != CARD4_SELECTION_SPLIT:
            raise ContractValidationError(
                "Card 4 episode selection rejects non-memorization split inputs"
            )
        episode_sha256 = str(_field(episode, "episode_sha256"))
        if episode_sha256 in seen_sha:
            raise ContractValidationError(
                "Card 4 selection requires unique episode_sha256 values"
            )
        seen_sha.add(episode_sha256)
        normalized.append(
            Card4EpisodeRef(
                template_id=str(_field(episode, "template_id")),
                query_family=str(_field(episode, "query_family")),
                episode_id=str(_field(episode, "episode_id")),
                episode_sha256=episode_sha256,
                split=split,
            )
        )

    selected: list[Card4EpisodeRef] = []
    for stratum in card4_registered_strata():
        matches = [
            item
            for item in normalized
            if item.template_id == stratum.template_id
            and item.query_family == stratum.query_family
        ]
        if not matches:
            raise ContractValidationError(
                "Card 4 stratum has no memorization episode: "
                f"{stratum.template_id}/{stratum.query_family}"
            )
        matches.sort(key=lambda item: (item.episode_sha256, item.episode_id))
        selected.append(matches[0])
    if len(selected) != len(card4_registered_strata()):
        raise ContractValidationError("Card 4 episode selection count mismatch")
    return tuple(selected)


def expected_block_indices_for_registered_episode() -> tuple[int, ...]:
    assert_card4_episode_geometry()
    return CARD4_EXPECTED_BLOCKS_PER_SESSION


def bind_expected_blocks_to_session_trace(
    *,
    trace_chunk_ids: Sequence[int],
    declared_expected_block_indices: Sequence[int],
) -> tuple[int, ...]:
    """Accept declared expected blocks only when identical to the executed trace."""

    trace = tuple(int(value) for value in trace_chunk_ids)
    declared = tuple(int(value) for value in declared_expected_block_indices)
    if trace != declared:
        raise ContractValidationError(
            "declared expected_block_indices are not bound to the session trace"
        )
    if declared != CARD4_EXPECTED_BLOCKS_PER_SESSION:
        raise ContractValidationError(
            "Card 4 session trace does not match registered expected blocks (0,1,2)"
        )
    return declared


def classify_card4_cell_outcome(
    *,
    protocol_violation: bool,
    required_artifacts_present: bool,
    digest_mismatch: bool,
    encode_pre_fusion_serialized: bool,
    identities_bound: bool,
    synthetic_fixture: bool,
    production_eligibility_authorized: bool,
) -> Card4EvidenceState:
    """Machine-checkable cell classifier for the freeze candidate.

    Semantics
    ---------
    * ``protocol_violation`` / ``digest_mismatch`` → FAIL
      (verified disagreement or protocol breach).
    * Missing sealed bytes / bindings / encode side-artifact → MISSING
      (``required_artifacts_present``, ``identities_bound``,
      ``encode_pre_fusion_serialized``).
    * Production PASS requires a separate normative GO
      (``production_eligibility_authorized=True``). This helper never bypasses
      the WP5 firewall.
    """

    if protocol_violation or digest_mismatch:
        return Card4EvidenceState.FAIL
    if (
        not required_artifacts_present
        or not encode_pre_fusion_serialized
        or not identities_bound
    ):
        return Card4EvidenceState.MISSING
    if synthetic_fixture:
        # Diagnostic-only positive path; not production.
        return Card4EvidenceState.PASS
    if not production_eligibility_authorized:
        # Incomplete production path without eligibility ⇒ MISSING, not PASS.
        return Card4EvidenceState.MISSING
    return Card4EvidenceState.PASS


def aggregate_card4_freeze_outcomes(
    states: Sequence[Card4EvidenceState],
) -> Card4EvidenceState:
    return aggregate_card4_states(states)


def assert_production_pass_still_blocked() -> None:
    refuse_correctness_evidence_production_pass_injection()


def _field(episode: object, name: str) -> object:
    if isinstance(episode, dict):
        if name not in episode:
            raise ContractValidationError(f"episode mapping missing {name}")
        return episode[name]
    if not hasattr(episode, name):
        raise ContractValidationError(f"episode object missing {name}")
    return getattr(episode, name)


__all__ = [
    "CARD4_AUDITED_STEPS",
    "CARD4_BLOCK_ATTESTATION_COUNT",
    "CARD4_EXPECTED_BLOCKS_PER_SESSION",
    "CARD4_FREEZE_CANDIDATE_ID",
    "CARD4_FREEZE_CANDIDATE_STATUS",
    "CARD4_GATE",
    "CARD4_REGISTERED_ARMS",
    "CARD4_SELECTION_ALGORITHM_ID",
    "CARD4_SELECTION_SPLIT",
    "CARD4_SESSION_ENVELOPE_COUNT",
    "Card4CellBinding",
    "Card4EpisodeRef",
    "Card4FreezeClaimScope",
    "Card4IdentityCell",
    "Card4Stratum",
    "aggregate_card4_freeze_outcomes",
    "assert_card4_episode_geometry",
    "assert_production_pass_still_blocked",
    "bind_expected_blocks_to_session_trace",
    "card4_registered_strata",
    "classify_card4_cell_outcome",
    "expected_block_indices_for_registered_episode",
    "reject_production_card4_pass",
    "select_card4_memorization_episodes",
]
