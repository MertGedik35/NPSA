from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import itertools

import numpy as np
import pytest

from npsa.experiments.mreh_isolation.analysis_schema import (
    FinalCountTable,
    FinalRunCounts,
)
from npsa.experiments.mreh_isolation.paired_statistics import (
    BOOTSTRAP_BYTE_COUNT,
    BOOTSTRAP_FIRST_ROWS,
    BOOTSTRAP_SHA256,
    analyze_paired_counts,
    descriptive_sample_standard_deviation,
    exact_sign_flip,
    holm_adjust_exact,
    registered_bootstrap_references,
    validate_bootstrap_reference,
)
from npsa.experiments.mreh_isolation.runner_config import (
    REGISTERED_EVALUATION_DOMAINS,
)
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    REGISTERED_PAIRED_RUN_SEEDS,
)


def _synthetic_table(
    *, unseen_difference: int = 0, heldout_difference: int = 0
) -> FinalCountTable:
    values = {}
    for seed in REGISTERED_PAIRED_RUN_SEEDS:
        for arm in ("A", "B", "C"):
            for domain in REGISTERED_EVALUATION_DOMAINS:
                value = 480 if domain == "memorization" else 300
                if arm == "A" and domain == "unseen_binding":
                    value += unseen_difference
                if arm == "A" and domain == "heldout_composition":
                    value += heldout_difference
                values[(seed, arm, domain)] = value
    return FinalCountTable.synthetic(values)


def test_ddof1_normative_regression_and_ddof0_substitution_difference() -> None:
    values = np.asarray(
        [-5, -3, -1, 0, 1, 2, 4, 6, 8, 10], dtype=np.float64
    ) / np.float64(512)
    assert descriptive_sample_standard_deviation(values).hex() == (
        "0x1.3360b2acd9f15p-7"
    )
    assert np.std(values, ddof=0, dtype=np.float64).hex() == (
        "0x1.239aa74b276b2p-7"
    )
    with pytest.raises(ContractValidationError, match="ten finite"):
        descriptive_sample_standard_deviation(values[:-1])


def test_four_sequential_bootstrap_matrices_match_frozen_bytes() -> None:
    references = registered_bootstrap_references()
    assert tuple(item.first_row for item in references) == BOOTSTRAP_FIRST_ROWS
    assert tuple(item.matrix_sha256 for item in references) == BOOTSTRAP_SHA256
    for item in references:
        assert item.indices.shape == (10000, 10)
        assert item.indices.dtype == np.dtype(np.int64)
        assert item.indices.nbytes == BOOTSTRAP_BYTE_COUNT
        assert not item.indices.flags.writeable


def test_bootstrap_corruption_wrong_dtype_and_wrong_order_fail_closed() -> None:
    references = registered_bootstrap_references()
    corrupted = references[0].indices.copy()
    corrupted[0, 0] = (int(corrupted[0, 0]) + 1) % 10
    with pytest.raises(ContractValidationError, match="SHA-256"):
        validate_bootstrap_reference(0, corrupted)
    with pytest.raises(ContractValidationError, match="shape.*dtype"):
        validate_bootstrap_reference(0, references[0].indices.astype(np.int32))
    with pytest.raises(ContractValidationError, match="SHA-256"):
        validate_bootstrap_reference(1, references[0].indices)


def test_paired_counts_use_seed_as_unit_and_registered_contrast_order() -> None:
    statistics = analyze_paired_counts(
        _synthetic_table(unseen_difference=64, heldout_difference=32)
    )
    assert tuple(item.spec.name for item in statistics) == (
        "A-B/unseen_binding",
        "A-C/unseen_binding",
        "A-B/heldout_composition",
        "A-C/heldout_composition",
    )
    assert statistics[0].difference_counts == (64,) * 10
    assert statistics[0].difference_proportions == (0.125,) * 10
    assert statistics[2].difference_counts == (32,) * 10
    assert all(item.holm_adjusted_p is not None for item in statistics)

    rows = list(_synthetic_table().rows)
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ContractValidationError, match="seed/A-B-C order"):
        FinalCountTable(tuple(rows), synthetic_fixture=True)


def test_exact_sign_flip_enumerates_all_1024_assignments_and_keeps_zeros() -> None:
    positive = exact_sign_flip((1,) * 10)
    assert positive.qualifying_assignments == 2
    assert positive.p_value == Fraction(1, 512)
    zeros = exact_sign_flip((0,) * 10)
    assert zeros.qualifying_assignments == 1024
    assert zeros.p_value == 1

    assignments = list(itertools.product((-1, 1), repeat=10))
    with pytest.raises(ContractValidationError, match="every unique"):
        exact_sign_flip((1,) * 10, assignments=assignments[:-1])
    assignments[-1] = assignments[0]
    with pytest.raises(ContractValidationError, match="every unique"):
        exact_sign_flip((1,) * 10, assignments=assignments)


def test_holm_is_exact_monotone_tie_stable_and_boundary_preserving() -> None:
    adjusted = holm_adjust_exact(
        (Fraction(1, 100), Fraction(1, 100), Fraction(1, 40), Fraction(1, 20))
    )
    assert adjusted == (
        Fraction(1, 25),
        Fraction(1, 25),
        Fraction(1, 20),
        Fraction(1, 20),
    )
    assert adjusted[2] == Fraction(1, 20)
    with pytest.raises(ContractValidationError, match="exactly four"):
        holm_adjust_exact((Fraction(1, 2),))


def test_final_count_rows_reject_wrong_denominator_range_and_domain_order() -> None:
    row = _synthetic_table().rows[0]
    bad_counts = list(row.counts)
    bad_counts[0], bad_counts[1] = bad_counts[1], bad_counts[0]
    with pytest.raises(ContractValidationError, match="domain order"):
        replace(row, counts=tuple(bad_counts))
    bad_counts = list(row.counts)
    bad_counts[0] = (bad_counts[0][0], 513)
    with pytest.raises(ContractValidationError, match="0..512"):
        replace(row, counts=tuple(bad_counts))
