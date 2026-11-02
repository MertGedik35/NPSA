from __future__ import annotations

import math

import pytest

from npsa.experiments.mreh_isolation import (
    DatasetValidationError,
    FEATURE_NAMES,
    LayoutTemplate,
    QueryFamily,
    Split,
    conditional_mode_oof_predictions,
    empirical_mutual_information,
    fold_assignment,
    holm_adjust,
    permutation_statistics,
    registered_feature_values,
    run_registered_shortcut_audit,
    validate_binding_threshold,
)

from mreh_isolation_helpers import sealed_episode


def test_fold_assignment_has_known_sha256_big_endian_values() -> None:
    assert [fold_assignment(Split.UNSEEN_BINDING, index) for index in range(5)] == [
        1,
        4,
        0,
        0,
        1,
    ]
    assert fold_assignment(Split.UNSEEN_BINDING, 7) == fold_assignment(
        Split.UNSEEN_BINDING, 7
    )
    assert fold_assignment(Split.UNSEEN_BINDING, 1) != fold_assignment(
        Split.HELDOUT_COMPOSITION, 1
    )


def test_conditional_mode_uses_lowest_tie_and_global_fallback() -> None:
    targets = (18, 18, 19, 19, 20)
    folds = (0, 1, 2, 3, 4)
    assert conditional_mode_oof_predictions(("x",) * 5, targets, folds) == (
        19,
        19,
        18,
        18,
        18,
    )
    assert conditional_mode_oof_predictions(
        ("a", "b", "c", "d", "e"), targets, folds
    ) == (19, 19, 18, 18, 18)


def test_registered_feature_order_and_template_semantics_are_exact() -> None:
    t0 = registered_feature_values(sealed_episode())
    t1 = registered_feature_values(
        sealed_episode(
            episode_id=65,
            template=LayoutTemplate.T1,
            query_family=QueryFamily.COMPOSITION,
        )
    )
    assert FEATURE_NAMES == (
        "template_id",
        "query_family",
        "chain_fact_block_order",
        "within_block_chain_slot_pattern",
        "distractor_relation_pair",
        "episode_id_bin_64",
        "joint",
    )
    assert t0[:6] == ("T0", "direct", (0, 1), (0, 0), (12, 13), 0)
    assert t1[:6] == ("T1", "composition", (1, 0), (1, 1), (12, 13), 1)
    assert t0[6] == t0[:6]
    assert t1[6] == t1[:6]


def test_permutation_statistics_use_higher_percentile_and_plus_one_p_value() -> None:
    features = ("x", "x", "y", "y", "z")
    targets = (18, 18, 19, 19, 20)
    folds = (0, 1, 2, 3, 4)
    permutations = (
        (20, 19, 19, 18, 18),
        (18, 19, 19, 20, 18),
    )
    first = permutation_statistics(features, targets, folds, permutations)
    second = permutation_statistics(features, targets, folds, permutations)
    assert first == second
    assert first.correct_p95_higher == max(first.permuted_correct)
    expected_p = (1 + sum(value >= first.observed_mi for value in first.permuted_mi)) / 3
    assert first.mi_plus_one_p == expected_p


def test_empirical_mi_uses_natural_logarithms_and_holm_is_registered() -> None:
    mi = empirical_mutual_information(("a", "a", "b", "b"), (18, 18, 19, 19))
    assert mi == pytest.approx(math.log(2.0), rel=0, abs=1e-15)
    assert holm_adjust((0.01, 0.04, 0.03)) == pytest.approx(
        (0.03, 0.06, 0.06), rel=0, abs=1e-15
    )


def test_binding_threshold_accepts_20_and_rejects_21() -> None:
    validate_binding_threshold((0, 20, 4, 19, 1, 2, 3))
    with pytest.raises(DatasetValidationError, match="exceeds 20/512"):
        validate_binding_threshold((20, 21))


def test_full_registered_shortcut_audit_cannot_run_without_explicit_gate() -> None:
    with pytest.raises(DatasetValidationError, match="not authorized"):
        run_registered_shortcut_audit((sealed_episode(),))
    with pytest.raises(DatasetValidationError, match="exactly 512"):
        run_registered_shortcut_audit(
            (sealed_episode(),), explicitly_authorized=True
        )
