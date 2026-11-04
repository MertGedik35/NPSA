"""Strict WP5 analysis schemas for the preregistered paired study.

The objects in this module contain no execution entry point.  They describe
validated, read-only analysis inputs and make synthetic test provenance
impossible to confuse with a genuine completed scientific study.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Mapping

from .artifact_validation import require_git_sha, require_sha256
from .runner_config import (
    CONTRACT_VERSION,
    REGISTERED_EVALUATION_DOMAINS,
    build_study_id,
)
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS


ANALYSIS_SCHEMA = "npsa-g0-mreh-analysis-summary-v1"
ANALYSIS_IMPLEMENTATION_VERSION = "wp5-statistical-reference-v1"
REGISTERED_ARMS = ("A", "B", "C")
PRIMARY_DOMAINS = ("unseen_binding", "heldout_composition")


@dataclass(frozen=True)
class ContrastSpec:
    name: str
    control_arm: str
    domain: str

    def __post_init__(self) -> None:
        if self.control_arm not in ("B", "C"):
            raise ContractValidationError("contrast control arm must be B or C")
        if self.domain not in PRIMARY_DOMAINS:
            raise ContractValidationError("contrast domain is not primary")


REGISTERED_CONTRASTS = (
    ContrastSpec("A-B/unseen_binding", "B", "unseen_binding"),
    ContrastSpec("A-C/unseen_binding", "C", "unseen_binding"),
    ContrastSpec("A-B/heldout_composition", "B", "heldout_composition"),
    ContrastSpec("A-C/heldout_composition", "C", "heldout_composition"),
)


CORRECTNESS_GATES = (
    "repository_test_suite",
    "dataset_determinism_balance_disjointness",
    "prefix_invariance_future_token_leakage",
    "kia_current_block_exact_record_encoder_version",
    "abc_intervention_integrity",
    "graph_output_disabled_integrity",
    "relation_edges_disabled_integrity",
    "ordinary_chunkwise_reference_equivalence",
    "numerical_finiteness",
    "registered_budget_and_evaluation_completion",
    "artifact_and_provenance_integrity",
    "training_evaluation_contamination_absence",
)


class EvidenceState(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    MISSING = "missing"


@dataclass(frozen=True)
class GateEvidence:
    gate: str
    state: EvidenceState
    artifact_sha256: str | None

    def __post_init__(self) -> None:
        if self.gate not in CORRECTNESS_GATES:
            raise ContractValidationError("unknown Section 9 correctness gate")
        if not isinstance(self.state, EvidenceState):
            raise ContractValidationError("correctness evidence state is invalid")
        if self.state is EvidenceState.MISSING:
            if self.artifact_sha256 is not None:
                raise ContractValidationError(
                    "missing correctness evidence cannot claim an artifact digest"
                )
        elif self.artifact_sha256 is None:
            raise ContractValidationError(
                "pass/fail correctness evidence requires an artifact digest"
            )
        else:
            require_sha256("correctness evidence digest", self.artifact_sha256)


@dataclass(frozen=True)
class CorrectnessEvidence:
    """Digest-bound Section 9 evidence with explicit synthetic provenance.

    The normative contract does not yet define the production audit-artifact
    schema that would construct PASS entries.  Consequently the public
    production default is all-missing.  Synthetic tests may use the explicit
    synthetic constructor, and every downstream artifact retains that flag.
    """

    gates: tuple[GateEvidence, ...]
    synthetic_fixture: bool = False

    def __post_init__(self) -> None:
        if tuple(item.gate for item in self.gates) != CORRECTNESS_GATES:
            raise ContractValidationError(
                "correctness evidence must cover every Section 9 gate in order"
            )
        if not isinstance(self.synthetic_fixture, bool):
            raise ContractValidationError("synthetic_fixture must be boolean")
        if not self.synthetic_fixture and any(
            item.state is EvidenceState.PASS for item in self.gates
        ):
            raise ContractValidationError(
                "production PASS evidence is blocked until its artifact schema is normative"
            )

    @property
    def all_pass(self) -> bool:
        return all(item.state is EvidenceState.PASS for item in self.gates)

    @property
    def any_fail(self) -> bool:
        return any(item.state is EvidenceState.FAIL for item in self.gates)

    @property
    def any_missing(self) -> bool:
        return any(item.state is EvidenceState.MISSING for item in self.gates)

    @classmethod
    def missing(
        cls, *, synthetic_fixture: bool = False
    ) -> "CorrectnessEvidence":
        return cls(
            tuple(
                GateEvidence(gate, EvidenceState.MISSING, None)
                for gate in CORRECTNESS_GATES
            ),
            synthetic_fixture=synthetic_fixture,
        )

    @classmethod
    def synthetic_all_pass(cls) -> "CorrectnessEvidence":
        return cls(
            tuple(
                GateEvidence(gate, EvidenceState.PASS, "a" * 64)
                for gate in CORRECTNESS_GATES
            ),
            synthetic_fixture=True,
        )


@dataclass(frozen=True)
class FinalRunCounts:
    paired_run_seed: int
    arm: str
    counts: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        if self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
            raise ContractValidationError("final-count seed is not preregistered")
        if self.arm not in REGISTERED_ARMS:
            raise ContractValidationError("final-count arm must be A, B, or C")
        if tuple(name for name, _ in self.counts) != REGISTERED_EVALUATION_DOMAINS:
            raise ContractValidationError(
                "final counts must follow the registered evaluation-domain order"
            )
        for name, count in self.counts:
            if name not in REGISTERED_EVALUATION_DOMAINS:
                raise ContractValidationError("unknown final-count domain")
            if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 512:
                raise ContractValidationError("correct count must be an integer in 0..512")

    def count(self, domain: str) -> int:
        for name, value in self.counts:
            if name == domain:
                return value
        raise ContractValidationError("requested evaluation domain is absent")


@dataclass(frozen=True)
class FinalCountTable:
    rows: tuple[FinalRunCounts, ...]
    synthetic_fixture: bool = False

    def __post_init__(self) -> None:
        expected = tuple(
            (seed, arm)
            for seed in REGISTERED_PAIRED_RUN_SEEDS
            for arm in REGISTERED_ARMS
        )
        actual = tuple((row.paired_run_seed, row.arm) for row in self.rows)
        if actual != expected:
            raise ContractValidationError(
                "final-count rows must contain exactly 30 runs in seed/A-B-C order"
            )
        if not isinstance(self.synthetic_fixture, bool):
            raise ContractValidationError("synthetic_fixture must be boolean")

    def count(self, seed: int, arm: str, domain: str) -> int:
        for row in self.rows:
            if (row.paired_run_seed, row.arm) == (seed, arm):
                return row.count(domain)
        raise ContractValidationError("registered seed/arm count is absent")

    @classmethod
    def synthetic(
        cls, values: Mapping[tuple[int, str, str], int]
    ) -> "FinalCountTable":
        rows = []
        expected_keys = {
            (seed, arm, domain)
            for seed in REGISTERED_PAIRED_RUN_SEEDS
            for arm in REGISTERED_ARMS
            for domain in REGISTERED_EVALUATION_DOMAINS
        }
        if set(values) != expected_keys:
            raise ContractValidationError(
                "synthetic count fixture must define every seed/arm/domain"
            )
        for seed in REGISTERED_PAIRED_RUN_SEEDS:
            for arm in REGISTERED_ARMS:
                rows.append(
                    FinalRunCounts(
                        seed,
                        arm,
                        tuple(
                            (domain, values[(seed, arm, domain)])
                            for domain in REGISTERED_EVALUATION_DOMAINS
                        ),
                    )
                )
        return cls(tuple(rows), synthetic_fixture=True)


@dataclass(frozen=True)
class SignFlipResult:
    qualifying_assignments: int
    total_assignments: int = 1024

    def __post_init__(self) -> None:
        if self.total_assignments != 1024:
            raise ContractValidationError("sign-flip denominator must equal 1024")
        if not 0 <= self.qualifying_assignments <= self.total_assignments:
            raise ContractValidationError("sign-flip numerator is out of range")

    @property
    def p_value(self) -> Fraction:
        return Fraction(self.qualifying_assignments, self.total_assignments)


@dataclass(frozen=True)
class ContrastStatistics:
    spec: ContrastSpec
    difference_counts: tuple[int, ...]
    difference_proportions: tuple[float, ...]
    mean: float
    median: float
    sample_standard_deviation: float
    bootstrap_lower: float
    bootstrap_upper: float
    bootstrap_matrix_sha256: str
    bootstrap_first_row: tuple[int, ...]
    sign_flip: SignFlipResult
    holm_adjusted_p: Fraction | None = None

    def __post_init__(self) -> None:
        if len(self.difference_counts) != 10 or len(self.difference_proportions) != 10:
            raise ContractValidationError("each contrast requires exactly ten paired seeds")
        if len(self.bootstrap_first_row) != 10:
            raise ContractValidationError("bootstrap first row must contain ten indices")
        require_sha256("bootstrap matrix digest", self.bootstrap_matrix_sha256)
        if self.holm_adjusted_p is not None and not (
            Fraction(0) <= self.holm_adjusted_p <= Fraction(1)
        ):
            raise ContractValidationError("Holm-adjusted p-value is out of range")


@dataclass(frozen=True)
class ContrastClassification:
    evidence_against_ten_point_benefit: bool
    evidence_of_harm: bool

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_against_ten_point_benefit, bool) or not isinstance(
            self.evidence_of_harm, bool
        ):
            raise ContractValidationError("contrast classification flags must be boolean")


class OverallClassification(str, Enum):
    BLOCKED_MISSING_CORRECTNESS_EVIDENCE = "blocked_missing_correctness_evidence"
    FAILED_CORRECTNESS = "failed_correctness"
    INCONCLUSIVE_UNEQUAL_OR_INSUFFICIENT_FIT = (
        "inconclusive_due_to_unequal_or_insufficient_fit"
    )
    EVIDENCE_SUPPORTING_PREREGISTERED_BENEFIT = (
        "evidence_supporting_preregistered_mreh_benefit"
    )
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class InterpretabilityResult:
    passed: bool
    failing_seeds: tuple[int, ...]


@dataclass(frozen=True)
class ScientificClassification:
    overall: OverallClassification
    interpretability: InterpretabilityResult | None
    contrast_labels: tuple[tuple[str, ContrastClassification], ...]
    synthetic_fixture: bool

    def __post_init__(self) -> None:
        expected = tuple(spec.name for spec in REGISTERED_CONTRASTS)
        if tuple(name for name, _ in self.contrast_labels) != expected:
            raise ContractValidationError("contrast labels are missing or out of order")
        if not isinstance(self.synthetic_fixture, bool):
            raise ContractValidationError("synthetic_fixture must be boolean")


@dataclass(frozen=True)
class ValidatedStudyInput:
    study_id: str
    result_manifest_sha256: str
    dataset_manifest_sha256: str
    execution_authorization_sha256: str
    experiment_commit: str
    final_counts: FinalCountTable
    correctness_evidence: CorrectnessEvidence
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if not self.study_id.startswith("g0-mreh-iso/study-v1/"):
            raise ContractValidationError("study identity is invalid")
        require_sha256("result manifest digest", self.result_manifest_sha256)
        require_sha256("dataset manifest digest", self.dataset_manifest_sha256)
        require_sha256(
            "execution authorization digest", self.execution_authorization_sha256
        )
        require_git_sha("experiment_commit", self.experiment_commit)
        if self.contract_version != CONTRACT_VERSION:
            raise ContractValidationError("analysis input contract version is stale")
        expected_study_id = build_study_id(
            dataset_manifest_sha256=self.dataset_manifest_sha256,
            execution_authorization_sha256=self.execution_authorization_sha256,
            experiment_commit=self.experiment_commit,
        )
        if self.study_id != expected_study_id:
            raise ContractValidationError(
                "study identity does not match dataset/authorization/commit provenance"
            )
        if self.final_counts.synthetic_fixture != self.correctness_evidence.synthetic_fixture:
            raise ContractValidationError(
                "count and correctness evidence synthetic provenance disagree"
            )


__all__ = [
    "ANALYSIS_IMPLEMENTATION_VERSION",
    "ANALYSIS_SCHEMA",
    "CORRECTNESS_GATES",
    "ContrastClassification",
    "ContrastSpec",
    "ContrastStatistics",
    "CorrectnessEvidence",
    "EvidenceState",
    "FinalCountTable",
    "FinalRunCounts",
    "GateEvidence",
    "InterpretabilityResult",
    "OverallClassification",
    "PRIMARY_DOMAINS",
    "REGISTERED_ARMS",
    "REGISTERED_CONTRASTS",
    "ScientificClassification",
    "SignFlipResult",
    "ValidatedStudyInput",
]
