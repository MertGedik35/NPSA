"""WP5 correctness, interpretability and scientific classification gates."""

from __future__ import annotations

from fractions import Fraction

from .analysis_schema import (
    ContrastClassification,
    ContrastStatistics,
    CorrectnessEvidence,
    FinalCountTable,
    InterpretabilityResult,
    OverallClassification,
    REGISTERED_ARMS,
    REGISTERED_CONTRASTS,
    ScientificClassification,
)
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS


MEMORIZATION_PASS_COUNT = 461
MAX_FIT_DIFFERENCE_COUNT = 25


def evaluate_interpretability(counts: FinalCountTable) -> InterpretabilityResult:
    """Apply exact integer forms of the 0.90 and 0.05 fit gates."""

    failing = []
    for seed in REGISTERED_PAIRED_RUN_SEEDS:
        values = tuple(
            counts.count(seed, arm, "memorization") for arm in REGISTERED_ARMS
        )
        if min(values) < MEMORIZATION_PASS_COUNT or (
            max(values) - min(values) > MAX_FIT_DIFFERENCE_COUNT
        ):
            failing.append(seed)
    return InterpretabilityResult(not failing, tuple(failing))


def _empty_contrast_labels() -> tuple[tuple[str, ContrastClassification], ...]:
    return tuple(
        (spec.name, ContrastClassification(False, False))
        for spec in REGISTERED_CONTRASTS
    )


def classify_registered_study(
    statistics: tuple[ContrastStatistics, ...],
    *,
    counts: FinalCountTable,
    correctness_evidence: CorrectnessEvidence,
) -> ScientificClassification:
    if tuple(item.spec for item in statistics) != REGISTERED_CONTRASTS:
        raise ContractValidationError(
            "classification requires all four contrasts in registered order"
        )
    if counts.synthetic_fixture != correctness_evidence.synthetic_fixture:
        raise ContractValidationError(
            "count and correctness evidence synthetic provenance disagree"
        )
    if any(item.holm_adjusted_p is None for item in statistics):
        raise ContractValidationError("classification requires Holm-adjusted p-values")

    if correctness_evidence.any_fail:
        return ScientificClassification(
            OverallClassification.FAILED_CORRECTNESS,
            None,
            _empty_contrast_labels(),
            correctness_evidence.synthetic_fixture,
        )
    if correctness_evidence.any_missing or not correctness_evidence.all_pass:
        return ScientificClassification(
            OverallClassification.BLOCKED_MISSING_CORRECTNESS_EVIDENCE,
            None,
            _empty_contrast_labels(),
            correctness_evidence.synthetic_fixture,
        )

    labels = []
    for item in statistics:
        adjusted = item.holm_adjusted_p
        assert adjusted is not None
        labels.append(
            (
                item.spec.name,
                ContrastClassification(
                    evidence_against_ten_point_benefit=item.bootstrap_upper < 0.10,
                    evidence_of_harm=(
                        sum(item.difference_counts) < 0
                        and item.bootstrap_upper < 0.0
                        and adjusted < Fraction(1, 20)
                    ),
                ),
            )
        )

    interpretability = evaluate_interpretability(counts)
    if not interpretability.passed:
        overall = (
            OverallClassification.INCONCLUSIVE_UNEQUAL_OR_INSUFFICIENT_FIT
        )
    else:
        positive = all(
            Fraction(sum(item.difference_counts), 10 * 512) >= Fraction(1, 10)
            and item.bootstrap_lower > 0.0
            and item.holm_adjusted_p is not None
            and item.holm_adjusted_p < Fraction(1, 20)
            for item in statistics
        )
        overall = (
            OverallClassification.EVIDENCE_SUPPORTING_PREREGISTERED_BENEFIT
            if positive
            else OverallClassification.INCONCLUSIVE
        )
    return ScientificClassification(
        overall,
        interpretability,
        tuple(labels),
        correctness_evidence.synthetic_fixture,
    )


__all__ = [
    "MAX_FIT_DIFFERENCE_COUNT",
    "MEMORIZATION_PASS_COUNT",
    "classify_registered_study",
    "evaluate_interpretability",
]
