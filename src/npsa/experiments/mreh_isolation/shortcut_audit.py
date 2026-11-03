"""Frozen metadata-shortcut audit specified by contract Section 5.4."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
import hashlib
import math

import numpy as np

from .schema import ENTITY_MAX, ENTITY_MIN, GeneratedEpisode, LayoutTemplate, Split
from .validation import DatasetValidationError, validate_episode_contract


FEATURE_NAMES = (
    "template_id",
    "query_family",
    "chain_fact_block_order",
    "within_block_chain_slot_pattern",
    "distractor_relation_pair",
    "episode_id_bin_64",
    "joint",
)
PRIMARY_DOMAIN_INDEX = {
    Split.UNSEEN_BINDING: 0,
    Split.HELDOUT_COMPOSITION: 1,
}
REGISTERED_FOLD_COUNT = 5
REGISTERED_PERMUTATION_COUNT = 10_000
REGISTERED_CORRECT_LIMIT = 20
REGISTERED_DOMAIN_SIZE = 512
REGISTERED_MI_ALPHA = 0.05


@dataclass(frozen=True)
class PermutationStatistics:
    observed_correct: int
    permuted_correct: tuple[int, ...]
    correct_p95_higher: int
    observed_mi: float
    permuted_mi: tuple[float, ...]
    mi_plus_one_p: float


@dataclass(frozen=True)
class FeatureAuditResult:
    feature_name: str
    statistics: PermutationStatistics
    holm_adjusted_mi_p: float | None = None


@dataclass(frozen=True)
class DomainShortcutAudit:
    split: Split
    results: tuple[FeatureAuditResult, ...]
    permutation_count: int


def fold_assignment(split: Split, episode_id: int) -> int:
    if split not in PRIMARY_DOMAIN_INDEX:
        raise DatasetValidationError("shortcut folds exist only for primary domains")
    if isinstance(episode_id, bool) or not isinstance(episode_id, int) or episode_id < 0:
        raise DatasetValidationError("episode_id must be a nonnegative integer")
    preimage = f"audit-fold/{split.value}/{episode_id}".encode("utf-8")
    prefix = hashlib.sha256(preimage).digest()[:8]
    return int.from_bytes(prefix, byteorder="big", signed=False) % REGISTERED_FOLD_COUNT


def registered_feature_values(
    episode: GeneratedEpisode,
) -> tuple[Hashable, Hashable, Hashable, Hashable, Hashable, Hashable, Hashable]:
    validate_episode_contract(episode)
    spec = episode.spec
    if spec.template is LayoutTemplate.T0:
        chain_order: Hashable = (0, 1)
        chain_slots: Hashable = (0, 0)
    else:
        chain_order = (1, 0)
        chain_slots = (1, 1)
    base: tuple[Hashable, ...] = (
        spec.template.value,
        spec.query_family.value,
        chain_order,
        chain_slots,
        (spec.rd0, spec.rd2),
        spec.episode_id // 64,
    )
    return (*base, base)


def _mode_lowest(values: Sequence[int]) -> int:
    if not values:
        raise DatasetValidationError("categorical mode requires training labels")
    counts = Counter(values)
    maximum = max(counts.values())
    return min(value for value, count in counts.items() if count == maximum)


def conditional_mode_oof_predictions(
    feature_values: Sequence[Hashable],
    targets: Sequence[int],
    folds: Sequence[int],
) -> tuple[int, ...]:
    """Five-fold categorical mode with lowest-ID ties and global fallback."""

    if not (len(feature_values) == len(targets) == len(folds)) or not targets:
        raise DatasetValidationError("shortcut predictor inputs must be non-empty/equal")
    if any(fold not in range(REGISTERED_FOLD_COUNT) for fold in folds):
        raise DatasetValidationError("fold IDs must be in 0..4")
    if any(
        isinstance(target, bool)
        or not isinstance(target, (int, np.integer))
        or not ENTITY_MIN <= int(target) <= ENTITY_MAX
        for target in targets
    ):
        raise DatasetValidationError("shortcut targets must be entity IDs")

    predictions = [0] * len(targets)
    for heldout_fold in range(REGISTERED_FOLD_COUNT):
        train_indices = [index for index, fold in enumerate(folds) if fold != heldout_fold]
        heldout_indices = [index for index, fold in enumerate(folds) if fold == heldout_fold]
        if not heldout_indices:
            continue
        if not train_indices:
            raise DatasetValidationError("held-out fold has no training complement")
        global_mode = _mode_lowest([int(targets[index]) for index in train_indices])
        grouped: dict[Hashable, list[int]] = defaultdict(list)
        for index in train_indices:
            grouped[feature_values[index]].append(int(targets[index]))
        feature_modes = {key: _mode_lowest(values) for key, values in grouped.items()}
        for index in heldout_indices:
            predictions[index] = feature_modes.get(feature_values[index], global_mode)
    return tuple(predictions)


def correct_count(predictions: Sequence[int], targets: Sequence[int]) -> int:
    if len(predictions) != len(targets):
        raise DatasetValidationError("prediction/target lengths differ")
    return sum(int(prediction) == int(target) for prediction, target in zip(predictions, targets))


def empirical_mutual_information(
    feature_values: Sequence[Hashable], targets: Sequence[int]
) -> float:
    """Plug-in empirical MI using natural logarithms."""

    if len(feature_values) != len(targets) or not targets:
        raise DatasetValidationError("MI inputs must be non-empty and equal length")
    n = len(targets)
    feature_counts = Counter(feature_values)
    target_counts = Counter(int(target) for target in targets)
    joint_counts = Counter(zip(feature_values, (int(target) for target in targets)))
    result = 0.0
    for (feature, target), joint_count in joint_counts.items():
        p_joint = joint_count / n
        p_feature = feature_counts[feature] / n
        p_target = target_counts[target] / n
        result += p_joint * math.log(p_joint / (p_feature * p_target))
    return result


def permutation_statistics(
    feature_values: Sequence[Hashable],
    targets: Sequence[int],
    folds: Sequence[int],
    target_permutations: Sequence[Sequence[int]],
) -> PermutationStatistics:
    observed_predictions = conditional_mode_oof_predictions(feature_values, targets, folds)
    observed_correct = correct_count(observed_predictions, targets)
    observed_mi = empirical_mutual_information(feature_values, targets)
    permuted_correct: list[int] = []
    permuted_mi: list[float] = []
    for permutation in target_permutations:
        if len(permutation) != len(targets):
            raise DatasetValidationError("target permutation length differs")
        permuted_targets = tuple(int(target) for target in permutation)
        predictions = conditional_mode_oof_predictions(
            feature_values, permuted_targets, folds
        )
        permuted_correct.append(correct_count(predictions, permuted_targets))
        permuted_mi.append(empirical_mutual_information(feature_values, permuted_targets))
    if not permuted_correct:
        raise DatasetValidationError("permutation statistics require permutations")
    p95 = int(np.percentile(permuted_correct, 95, method="higher"))
    p_value = (1 + sum(value >= observed_mi for value in permuted_mi)) / (
        len(permuted_mi) + 1
    )
    return PermutationStatistics(
        observed_correct=observed_correct,
        permuted_correct=tuple(permuted_correct),
        correct_p95_higher=p95,
        observed_mi=observed_mi,
        permuted_mi=tuple(permuted_mi),
        mi_plus_one_p=p_value,
    )


def holm_adjust(p_values: Sequence[float]) -> tuple[float, ...]:
    if not p_values:
        raise DatasetValidationError("Holm adjustment requires p-values")
    if any(not 0.0 <= value <= 1.0 for value in p_values):
        raise DatasetValidationError("p-values must be within [0, 1]")
    ordered = sorted(enumerate(p_values), key=lambda item: (item[1], item[0]))
    adjusted = [0.0] * len(p_values)
    running = 0.0
    total = len(p_values)
    for rank, (original_index, value) in enumerate(ordered):
        running = max(running, min(1.0, (total - rank) * value))
        adjusted[original_index] = running
    return tuple(adjusted)


def validate_binding_threshold(correct_counts: Sequence[int]) -> None:
    if not correct_counts:
        raise DatasetValidationError("binding threshold requires feature scores")
    if max(correct_counts) > REGISTERED_CORRECT_LIMIT:
        raise DatasetValidationError("metadata shortcut score exceeds 20/512")


def run_registered_shortcut_audit(
    episodes: tuple[GeneratedEpisode, ...],
    *,
    explicitly_authorized: bool = False,
) -> DomainShortcutAudit:
    """Run the frozen 10,000-permutation audit only after explicit authorization."""

    if not explicitly_authorized:
        raise DatasetValidationError(
            "full 10,000-permutation outcome-manifest audit is not authorized"
        )
    if len(episodes) != REGISTERED_DOMAIN_SIZE:
        raise DatasetValidationError("registered shortcut audit requires exactly 512 episodes")
    split = episodes[0].spec.split
    if split not in PRIMARY_DOMAIN_INDEX or any(
        episode.spec.split is not split for episode in episodes
    ):
        raise DatasetValidationError("shortcut audit requires one primary domain")
    if len({episode.spec.episode_id for episode in episodes}) != len(episodes):
        raise DatasetValidationError("shortcut audit episode IDs must be unique")
    for episode in episodes:
        validate_episode_contract(episode)

    targets = tuple(episode.spec.target for episode in episodes)
    folds = tuple(fold_assignment(split, episode.spec.episode_id) for episode in episodes)
    feature_rows = tuple(registered_feature_values(episode) for episode in episodes)
    features = tuple(
        tuple(row[index] for row in feature_rows) for index in range(len(FEATURE_NAMES))
    )
    rng = np.random.Generator(
        np.random.PCG64(20261102 + PRIMARY_DOMAIN_INDEX[split])
    )
    target_array = np.asarray(targets, dtype=np.int64)
    permutations = tuple(
        tuple(int(value) for value in rng.permutation(target_array))
        for _ in range(REGISTERED_PERMUTATION_COUNT)
    )
    results = tuple(
        FeatureAuditResult(
            feature_name=name,
            statistics=permutation_statistics(values, targets, folds, permutations),
        )
        for name, values in zip(FEATURE_NAMES, features, strict=True)
    )
    validate_binding_threshold(
        [result.statistics.observed_correct for result in results]
    )
    if any(
        result.statistics.correct_p95_higher > REGISTERED_CORRECT_LIMIT
        for result in results
    ):
        raise DatasetValidationError("permuted shortcut 95th percentile exceeds 20")
    return DomainShortcutAudit(
        split=split,
        results=results,
        permutation_count=REGISTERED_PERMUTATION_COUNT,
    )


def apply_registered_holm(
    unseen: DomainShortcutAudit,
    heldout: DomainShortcutAudit,
) -> tuple[DomainShortcutAudit, DomainShortcutAudit]:
    if unseen.split is not Split.UNSEEN_BINDING:
        raise DatasetValidationError("first Holm domain must be unseen_binding")
    if heldout.split is not Split.HELDOUT_COMPOSITION:
        raise DatasetValidationError("second Holm domain must be heldout_composition")
    if tuple(result.feature_name for result in unseen.results) != FEATURE_NAMES or tuple(
        result.feature_name for result in heldout.results
    ) != FEATURE_NAMES:
        raise DatasetValidationError("shortcut feature order differs from registration")
    raw = tuple(
        result.statistics.mi_plus_one_p
        for audit in (unseen, heldout)
        for result in audit.results
    )
    adjusted = holm_adjust(raw)
    updated: list[DomainShortcutAudit] = []
    offset = 0
    for audit in (unseen, heldout):
        results = tuple(
            replace(result, holm_adjusted_mi_p=adjusted[offset + index])
            for index, result in enumerate(audit.results)
        )
        offset += len(results)
        if any(
            result.holm_adjusted_mi_p is not None
            and result.holm_adjusted_mi_p < REGISTERED_MI_ALPHA
            for result in results
        ):
            raise DatasetValidationError("Holm-adjusted MI shortcut test failed")
        updated.append(replace(audit, results=results))
    return updated[0], updated[1]
