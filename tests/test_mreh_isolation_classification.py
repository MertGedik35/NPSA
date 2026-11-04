from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

from npsa.experiments.mreh_isolation.analysis_schema import (
    CorrectnessEvidence,
    EvidenceState,
    FinalCountTable,
    GateEvidence,
    OverallClassification,
)
from npsa.experiments.mreh_isolation.classification import (
    classify_registered_study,
    evaluate_interpretability,
)
from npsa.experiments.mreh_isolation.paired_statistics import analyze_paired_counts
from npsa.experiments.mreh_isolation.runner_config import (
    REGISTERED_EVALUATION_DOMAINS,
)
from npsa.experiments.mreh_isolation.schema import REGISTERED_PAIRED_RUN_SEEDS


def _counts(
    differences: tuple[int, ...] = (64,) * 10,
    *,
    memorization: dict[tuple[int, str], int] | None = None,
) -> FinalCountTable:
    values = {}
    for seed_index, seed in enumerate(REGISTERED_PAIRED_RUN_SEEDS):
        for arm in ("A", "B", "C"):
            for domain in REGISTERED_EVALUATION_DOMAINS:
                if domain == "memorization":
                    value = 461
                    if memorization is not None:
                        value = memorization.get((seed, arm), value)
                else:
                    value = 300
                    if arm == "A" and domain in (
                        "unseen_binding",
                        "heldout_composition",
                    ):
                        value += differences[seed_index]
                values[(seed, arm, domain)] = value
    return FinalCountTable.synthetic(values)


def test_interpretability_uses_exact_integer_threshold_boundaries() -> None:
    assert evaluate_interpretability(_counts()).passed

    seed = REGISTERED_PAIRED_RUN_SEEDS[0]
    insufficient = _counts(memorization={(seed, "A"): 460})
    result = evaluate_interpretability(insufficient)
    assert not result.passed and result.failing_seeds == (seed,)

    spread_25 = _counts(
        memorization={(seed, "A"): 486, (seed, "B"): 461, (seed, "C"): 470}
    )
    assert evaluate_interpretability(spread_25).passed
    spread_26 = _counts(
        memorization={(seed, "A"): 487, (seed, "B"): 461, (seed, "C"): 470}
    )
    assert not evaluate_interpretability(spread_26).passed


def test_positive_classification_requires_all_four_conjunctive_gates() -> None:
    counts = _counts()
    statistics = analyze_paired_counts(counts)
    result = classify_registered_study(
        statistics,
        counts=counts,
        correctness_evidence=CorrectnessEvidence.synthetic_all_pass(),
    )
    assert result.overall is (
        OverallClassification.EVIDENCE_SUPPORTING_PREREGISTERED_BENEFIT
    )
    assert result.interpretability is not None and result.interpretability.passed

    boundary = tuple([52, 52] + [51] * 8)  # sum=512, exact mean=0.10
    boundary_counts = _counts(boundary)
    boundary_result = classify_registered_study(
        analyze_paired_counts(boundary_counts),
        counts=boundary_counts,
        correctness_evidence=CorrectnessEvidence.synthetic_all_pass(),
    )
    assert boundary_result.overall is (
        OverallClassification.EVIDENCE_SUPPORTING_PREREGISTERED_BENEFIT
    )

    below_counts = _counts(tuple([52] + [51] * 9))  # sum=511
    below_result = classify_registered_study(
        analyze_paired_counts(below_counts),
        counts=below_counts,
        correctness_evidence=CorrectnessEvidence.synthetic_all_pass(),
    )
    assert below_result.overall is OverallClassification.INCONCLUSIVE


def test_strict_interval_and_adjusted_p_boundaries_are_not_positive() -> None:
    counts = _counts()
    statistics = list(analyze_paired_counts(counts))
    statistics[0] = replace(statistics[0], bootstrap_lower=0.0)
    result = classify_registered_study(
        tuple(statistics),
        counts=counts,
        correctness_evidence=CorrectnessEvidence.synthetic_all_pass(),
    )
    assert result.overall is OverallClassification.INCONCLUSIVE

    statistics = list(analyze_paired_counts(counts))
    statistics[0] = replace(statistics[0], holm_adjusted_p=Fraction(1, 20))
    result = classify_registered_study(
        tuple(statistics),
        counts=counts,
        correctness_evidence=CorrectnessEvidence.synthetic_all_pass(),
    )
    assert result.overall is OverallClassification.INCONCLUSIVE


def test_missing_or_failed_correctness_never_becomes_ordinary_inconclusive() -> None:
    counts = _counts()
    statistics = analyze_paired_counts(counts)
    missing = classify_registered_study(
        statistics,
        counts=counts,
        correctness_evidence=CorrectnessEvidence.missing(synthetic_fixture=True),
    )
    assert missing.overall is (
        OverallClassification.BLOCKED_MISSING_CORRECTNESS_EVIDENCE
    )
    assert missing.interpretability is None

    evidence = CorrectnessEvidence.synthetic_all_pass()
    gates = list(evidence.gates)
    gates[0] = GateEvidence(gates[0].gate, EvidenceState.FAIL, "b" * 64)
    failed = classify_registered_study(
        statistics,
        counts=counts,
        correctness_evidence=CorrectnessEvidence(
            tuple(gates), synthetic_fixture=True
        ),
    )
    assert failed.overall is OverallClassification.FAILED_CORRECTNESS

    mixed_gates = list(evidence.gates)
    mixed_gates[0] = GateEvidence(mixed_gates[0].gate, EvidenceState.FAIL, "b" * 64)
    mixed_gates[1] = GateEvidence(mixed_gates[1].gate, EvidenceState.MISSING, None)
    mixed = classify_registered_study(
        statistics,
        counts=counts,
        correctness_evidence=CorrectnessEvidence(
            tuple(mixed_gates), synthetic_fixture=True
        ),
    )
    assert mixed.overall is OverallClassification.FAILED_CORRECTNESS


def test_fit_failure_is_scoped_inconclusive_without_budget_extension() -> None:
    seed = REGISTERED_PAIRED_RUN_SEEDS[-1]
    counts = _counts(memorization={(seed, "C"): 460})
    result = classify_registered_study(
        analyze_paired_counts(counts),
        counts=counts,
        correctness_evidence=CorrectnessEvidence.synthetic_all_pass(),
    )
    assert result.overall is (
        OverallClassification.INCONCLUSIVE_UNEQUAL_OR_INSUFFICIENT_FIT
    )
    assert result.interpretability is not None
    assert result.interpretability.failing_seeds == (seed,)


def test_evidence_against_and_harm_are_per_contrast_additional_labels() -> None:
    counts = _counts((-64,) * 10)
    result = classify_registered_study(
        analyze_paired_counts(counts),
        counts=counts,
        correctness_evidence=CorrectnessEvidence.synthetic_all_pass(),
    )
    assert result.overall is OverallClassification.INCONCLUSIVE
    for _, label in result.contrast_labels:
        assert label.evidence_against_ten_point_benefit
        assert label.evidence_of_harm

    statistics = list(analyze_paired_counts(counts))
    statistics[0] = replace(statistics[0], bootstrap_upper=0.10)
    boundary = classify_registered_study(
        tuple(statistics),
        counts=counts,
        correctness_evidence=CorrectnessEvidence.synthetic_all_pass(),
    )
    assert not boundary.contrast_labels[0][1].evidence_against_ten_point_benefit
    assert not boundary.contrast_labels[0][1].evidence_of_harm
