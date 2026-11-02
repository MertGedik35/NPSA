"""Fixture summaries and full registered balance gates for WP2."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from .manifests import (
    REGISTERED_SPLIT_SPECS,
    MemorizationSelection,
    RelationPairAllocation,
)
from .schema import ENTITY_MAX, ENTITY_MIN, GeneratedEpisode, LayoutTemplate, QueryFamily, Split
from .validation import DatasetValidationError, validate_episode_contract


@dataclass(frozen=True)
class SplitCountSummary:
    split: Split
    episode_count: int
    direct_count: int
    composition_count: int


@dataclass(frozen=True)
class FixtureBalanceReport:
    split_counts: tuple[SplitCountSummary, ...]
    target_counts: tuple[tuple[Split, tuple[tuple[int, int], ...]], ...]
    template_counts: tuple[tuple[Split, tuple[tuple[LayoutTemplate, int], ...]], ...]
    scope: str = "fixture-only-not-full-acceptance"


def _spread(values: list[int]) -> int:
    return max(values) - min(values) if values else 0


def _require_uniform_up_to_one(values: list[int], name: str) -> None:
    if _spread(values) > 1:
        raise DatasetValidationError(f"{name} is not uniform up to one count")


def validate_registered_count_plan(
    summaries: Mapping[Split, SplitCountSummary],
    *,
    memorization: MemorizationSelection,
) -> None:
    """Validate count metadata without requiring or generating episode payloads."""

    expected_splits = {spec.split for spec in REGISTERED_SPLIT_SPECS}
    if set(summaries) != expected_splits:
        raise DatasetValidationError("registered split count summary is incomplete")
    for spec in REGISTERED_SPLIT_SPECS:
        summary = summaries[spec.split]
        if summary.split is not spec.split:
            raise DatasetValidationError("split count summary key/value mismatch")
        actual = (
            summary.episode_count,
            summary.direct_count,
            summary.composition_count,
        )
        expected = (spec.episode_count, spec.direct_count, spec.composition_count)
        if actual != expected:
            raise DatasetValidationError(
                f"registered counts differ for {spec.split.value}: {actual} != {expected}"
            )
    if len(memorization.direct_episode_hashes) != 256 or len(
        memorization.composition_episode_hashes
    ) != 256:
        raise DatasetValidationError("memorization allocation must be exactly 256/256")


def validate_fixture_balance(
    episodes: tuple[GeneratedEpisode, ...],
    *,
    allocation: RelationPairAllocation,
) -> FixtureBalanceReport:
    """Check fixture structure/pools and report counts without full-dataset claims."""

    if not episodes:
        raise DatasetValidationError("balance fixture must be non-empty")
    by_split: dict[Split, list[GeneratedEpisode]] = {}
    for episode in episodes:
        validate_episode_contract(episode)
        by_split.setdefault(episode.spec.split, []).append(episode)
        expected_pool = (
            allocation.heldout_pairs
            if episode.spec.split is Split.HELDOUT_COMPOSITION
            else allocation.training_pairs
        )
        if episode.spec.relation_pair not in expected_pool:
            raise DatasetValidationError("episode uses the wrong relation-pair pool")

    summaries: list[SplitCountSummary] = []
    target_rows: list[tuple[Split, tuple[tuple[int, int], ...]]] = []
    template_rows: list[
        tuple[Split, tuple[tuple[LayoutTemplate, int], ...]]
    ] = []
    for split in sorted(by_split, key=lambda value: value.value):
        split_episodes = by_split[split]
        families = Counter(episode.spec.query_family for episode in split_episodes)
        summaries.append(
            SplitCountSummary(
                split=split,
                episode_count=len(split_episodes),
                direct_count=families[QueryFamily.DIRECT],
                composition_count=families[QueryFamily.COMPOSITION],
            )
        )
        targets = Counter(episode.spec.target for episode in split_episodes)
        templates = Counter(episode.spec.template for episode in split_episodes)
        target_rows.append((split, tuple(sorted(targets.items()))))
        template_rows.append(
            (split, tuple(sorted(templates.items(), key=lambda item: item[0].value)))
        )
    return FixtureBalanceReport(
        split_counts=tuple(summaries),
        target_counts=tuple(target_rows),
        template_counts=tuple(template_rows),
    )


def validate_registered_dataset_balance(
    episodes_by_split: Mapping[Split, tuple[GeneratedEpisode, ...]],
    *,
    allocation: RelationPairAllocation,
    memorization: MemorizationSelection,
) -> None:
    """Apply full acceptance gates; tiny fixtures necessarily fail this function."""

    if Split.MEMORIZATION in episodes_by_split:
        raise DatasetValidationError("memorization is a hash selection, not generated data")
    generated_specs = tuple(spec for spec in REGISTERED_SPLIT_SPECS if spec.generated)
    expected_generated = {spec.split for spec in generated_specs}
    if set(episodes_by_split) != expected_generated:
        raise DatasetValidationError("full dataset split set is incomplete")

    summaries: dict[Split, SplitCountSummary] = {}
    for spec in generated_specs:
        episodes = tuple(episodes_by_split[spec.split])
        families = Counter(episode.spec.query_family for episode in episodes)
        summaries[spec.split] = SplitCountSummary(
            spec.split,
            len(episodes),
            families[QueryFamily.DIRECT],
            families[QueryFamily.COMPOSITION],
        )
        for episode in episodes:
            validate_episode_contract(episode)
            if episode.spec.split is not spec.split:
                raise DatasetValidationError("episode split/container mismatch")

        targets = Counter(episode.spec.target for episode in episodes)
        _require_uniform_up_to_one(
            [targets[entity] for entity in range(ENTITY_MIN, ENTITY_MAX + 1)],
            f"{spec.split.value} target distribution",
        )
        templates = Counter(episode.spec.template for episode in episodes)
        _require_uniform_up_to_one(
            [templates[LayoutTemplate.T0], templates[LayoutTemplate.T1]],
            f"{spec.split.value} template distribution",
        )
        for template in LayoutTemplate:
            template_targets = Counter(
                episode.spec.target
                for episode in episodes
                if episode.spec.template is template
            )
            _require_uniform_up_to_one(
                [
                    template_targets[entity]
                    for entity in range(ENTITY_MIN, ENTITY_MAX + 1)
                ],
                f"{spec.split.value}/{template.value} target distribution",
            )

        pool = (
            allocation.heldout_pairs
            if spec.split is Split.HELDOUT_COMPOSITION
            else allocation.training_pairs
        )
        pair_counts = Counter(episode.spec.relation_pair for episode in episodes)
        if any(pair not in pool for pair in pair_counts):
            raise DatasetValidationError(f"{spec.split.value} uses a forbidden relation pair")
        _require_uniform_up_to_one(
            [pair_counts[pair] for pair in pool],
            f"{spec.split.value} relation-pair distribution",
        )
        relation_counts = Counter(
            relation
            for episode in episodes
            for relation in (
                episode.spec.r1,
                episode.spec.r2,
                episode.spec.rd0,
                episode.spec.rd2,
            )
        )
        _require_uniform_up_to_one(
            [relation_counts[relation] for relation in range(10, 18)],
            f"{spec.split.value} relation-label distribution",
        )

    summaries[Split.MEMORIZATION] = SplitCountSummary(
        Split.MEMORIZATION,
        len(memorization.episode_hashes),
        len(memorization.direct_episode_hashes),
        len(memorization.composition_episode_hashes),
    )
    validate_registered_count_plan(summaries, memorization=memorization)
