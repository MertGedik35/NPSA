"""Single-episode deterministic WP1 generator; no bulk dataset entry point."""

from __future__ import annotations

import hashlib

from .manifests import allocate_relation_pairs
from .schema import (
    ENTITY_MAX,
    ENTITY_MIN,
    RELATION_MAX,
    RELATION_MIN,
    ContractValidationError,
    EpisodeSpec,
    GeneratedEpisode,
    LayoutTemplate,
    QueryFamily,
    Split,
)
from .serialization import seal_episode


def _ranked_values(
    values: range,
    *,
    dataset_seed: int,
    split: Split,
    episode_id: int,
    namespace: str,
) -> tuple[int, ...]:
    prefix = (
        f"npsa-g0-mreh-iso/{dataset_seed}/{split.value}/"
        f"{episode_id}/{namespace}/"
    )
    return tuple(
        sorted(
            values,
            key=lambda value: (
                hashlib.sha256(f"{prefix}{value}".encode("utf-8")).digest(),
                value,
            ),
        )
    )


def generate_fixture_episode(
    *,
    source_commit: str,
    split: Split,
    dataset_seed: int,
    episode_id: int,
    query_family: QueryFamily,
    template: LayoutTemplate | None = None,
) -> GeneratedEpisode:
    """Generate one deterministic, contract-shaped synthetic fixture episode.

    This function deliberately has no bulk or registered-dataset mode. WP2 must
    later validate global balance, overlap, shortcut and causal properties.
    Run provenance is deliberately absent from dataset episode generation.
    """

    if split is Split.MEMORIZATION:
        raise ContractValidationError(
            "memorization is selected from train and cannot be generated"
        )
    if isinstance(dataset_seed, bool) or not isinstance(dataset_seed, int) or dataset_seed < 0:
        raise ContractValidationError("dataset_seed must be a nonnegative integer")
    if isinstance(episode_id, bool) or not isinstance(episode_id, int) or episode_id < 0:
        raise ContractValidationError("episode_id must be a nonnegative integer")
    if template is None:
        template = LayoutTemplate.T0 if episode_id % 2 == 0 else LayoutTemplate.T1

    allocation = allocate_relation_pairs(dataset_seed)
    relation_pool = (
        allocation.heldout_pairs
        if split is Split.HELDOUT_COMPOSITION
        else allocation.training_pairs
    )
    r1, r2 = relation_pool[episode_id % len(relation_pool)]

    entities = _ranked_values(
        range(ENTITY_MIN, ENTITY_MAX + 1),
        dataset_seed=dataset_seed,
        split=split,
        episode_id=episode_id,
        namespace="entities",
    )[:7]
    distractor_relations = _ranked_values(
        range(RELATION_MIN, RELATION_MAX + 1),
        dataset_seed=dataset_seed,
        split=split,
        episode_id=episode_id,
        namespace="distractor-relations",
    )[:2]
    spec = EpisodeSpec(
        source_commit=source_commit,
        split=split,
        dataset_seed=dataset_seed,
        episode_id=episode_id,
        template=template,
        query_family=query_family,
        s=entities[0],
        m=entities[1],
        t=entities[2],
        d0=entities[3],
        d1=entities[4],
        d2=entities[5],
        d3=entities[6],
        r1=r1,
        r2=r2,
        rd0=distractor_relations[0],
        rd2=distractor_relations[1],
    )
    return seal_episode(spec)
