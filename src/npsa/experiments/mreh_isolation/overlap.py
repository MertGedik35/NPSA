"""Preregistered semantic-overlap matrix validation for WP2."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Hashable

from .manifests import MemorizationSelection, select_memorization_episodes
from .schema import GeneratedEpisode, QueryFamily, Split
from .validation import DatasetValidationError, validate_episode_contract


_SEMANTIC_SPLITS = (
    Split.TRAIN,
    Split.SEEN_COMPOSITION,
    Split.UNSEEN_BINDING,
    Split.HELDOUT_COMPOSITION,
)


@dataclass(frozen=True)
class OverlapValidationReport:
    split_episode_counts: tuple[tuple[Split, int], ...]
    pairwise_comparisons: int
    memorization_count: int


def _identity_sets(
    episodes: tuple[GeneratedEpisode, ...],
) -> tuple[set[Hashable], set[Hashable], set[Hashable]]:
    fact_triples: set[Hashable] = set()
    answer_bindings: set[Hashable] = set()
    signatures: set[Hashable] = set()
    for episode in episodes:
        fact_triples.update(episode.spec.fact_triple_keys)
        answer_bindings.add(episode.spec.answer_binding_key)
        signatures.add(episode.spec.canonical_episode_signature)
    return fact_triples, answer_bindings, signatures


def _reject_intersection(
    left: set[Hashable],
    right: set[Hashable],
    *,
    name: str,
    left_split: Split,
    right_split: Split,
) -> None:
    overlap = left & right
    if overlap:
        example = min(overlap, key=repr)
        raise DatasetValidationError(
            f"forbidden {name} overlap between {left_split.value} and "
            f"{right_split.value}: {example!r}"
        )


def validate_semantic_overlap(
    episodes_by_split: Mapping[Split, tuple[GeneratedEpisode, ...]],
    *,
    memorization: MemorizationSelection,
) -> OverlapValidationReport:
    """Validate all semantic keys independently; hashes serve memorization only."""

    provided_splits = set(episodes_by_split)
    expected_splits = set(_SEMANTIC_SPLITS)
    if provided_splits != expected_splits:
        raise DatasetValidationError(
            "semantic overlap validation requires the complete non-memorization matrix"
        )

    normalized: dict[Split, tuple[GeneratedEpisode, ...]] = {}
    for split in _SEMANTIC_SPLITS:
        episodes = tuple(episodes_by_split.get(split, ()))
        normalized[split] = episodes
        episode_ids: set[int] = set()
        episode_hashes: set[str] = set()
        answer_bindings: set[Hashable] = set()
        signatures: set[Hashable] = set()
        for episode in episodes:
            validate_episode_contract(episode)
            if episode.spec.split is not split:
                raise DatasetValidationError("episode split does not match its split container")
            if episode.spec.episode_id in episode_ids:
                raise DatasetValidationError("split contains a duplicate episode ID")
            if episode.hashes.episode_sha256 in episode_hashes:
                raise DatasetValidationError("split contains a duplicate episode hash")
            if episode.spec.answer_binding_key in answer_bindings:
                raise DatasetValidationError("split contains a duplicate answer binding")
            if episode.spec.canonical_episode_signature in signatures:
                raise DatasetValidationError("split contains a duplicate episode signature")
            episode_ids.add(episode.spec.episode_id)
            episode_hashes.add(episode.hashes.episode_sha256)
            answer_bindings.add(episode.spec.answer_binding_key)
            signatures.add(episode.spec.canonical_episode_signature)

    train = normalized[Split.TRAIN]
    train_by_hash = {episode.hashes.episode_sha256: episode for episode in train}
    if len(train_by_hash) != len(train):
        raise DatasetValidationError("training contains duplicate episode hashes")
    selected_hashes = memorization.episode_hashes
    if len(set(selected_hashes)) != len(selected_hashes):
        raise DatasetValidationError("memorization selection contains duplicate hashes")
    if any(value not in train_by_hash for value in selected_hashes):
        raise DatasetValidationError("memorization is not an exact training subset")
    if any(
        train_by_hash[value].spec.query_family is not QueryFamily.DIRECT
        for value in memorization.direct_episode_hashes
    ):
        raise DatasetValidationError("memorization direct label is incorrect")
    if any(
        train_by_hash[value].spec.query_family is not QueryFamily.COMPOSITION
        for value in memorization.composition_episode_hashes
    ):
        raise DatasetValidationError("memorization composition label is incorrect")
    expected_memorization = select_memorization_episodes(
        train,
        per_family=len(memorization.direct_episode_hashes),
    )
    if memorization != expected_memorization:
        raise DatasetValidationError("memorization is not the deterministic hash selection")

    identities = {split: _identity_sets(episodes) for split, episodes in normalized.items()}
    comparisons = 0
    for left_split, right_split in combinations(_SEMANTIC_SPLITS, 2):
        left_sets = identities[left_split]
        right_sets = identities[right_split]
        for index, name in enumerate(
            ("directed fact triple", "answer binding", "canonical episode signature")
        ):
            _reject_intersection(
                left_sets[index],
                right_sets[index],
                name=name,
                left_split=left_split,
                right_split=right_split,
            )
        comparisons += 1

    return OverlapValidationReport(
        split_episode_counts=tuple(
            (split, len(normalized[split])) for split in _SEMANTIC_SPLITS
        ),
        pairwise_comparisons=comparisons,
        memorization_count=len(selected_hashes),
    )
