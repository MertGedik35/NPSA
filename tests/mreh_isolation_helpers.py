from __future__ import annotations

from npsa.experiments.mreh_isolation import (
    EpisodeSpec,
    LayoutTemplate,
    QueryFamily,
    Split,
    seal_episode,
)


SOURCE_COMMIT = "a" * 40


def episode_spec(
    *,
    episode_id: int = 0,
    split: Split = Split.TRAIN,
    query_family: QueryFamily = QueryFamily.DIRECT,
    template: LayoutTemplate = LayoutTemplate.T0,
    dataset_seed: int = 20261102,
) -> EpisodeSpec:
    return EpisodeSpec(
        source_commit=SOURCE_COMMIT,
        split=split,
        dataset_seed=dataset_seed,
        episode_id=episode_id,
        template=template,
        query_family=query_family,
        s=18,
        m=19,
        t=20,
        d0=21,
        d1=22,
        d2=23,
        d3=24,
        r1=10,
        r2=11,
        rd0=12,
        rd2=13,
    )


def sealed_episode(**kwargs: object):
    return seal_episode(episode_spec(**kwargs))
