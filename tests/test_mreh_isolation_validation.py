from __future__ import annotations

from dataclasses import replace

import pytest

from npsa.experiments.mreh_isolation import (
    REGISTERED_SPLIT_SPECS,
    DatasetValidationError,
    MemorizationSelection,
    QueryFamily,
    Split,
    SplitCountSummary,
    allocate_relation_pairs,
    generate_fixture_episode,
    validate_episode_contract,
    validate_fixture_balance,
    validate_fixture_dataset,
    validate_registered_count_plan,
    validate_registered_dataset_balance,
)

from mreh_isolation_helpers import SOURCE_COMMIT, sealed_episode


def _registered_memorization() -> MemorizationSelection:
    return MemorizationSelection(
        direct_episode_hashes=tuple(f"{index:064x}" for index in range(256)),
        composition_episode_hashes=tuple(
            f"{index:064x}" for index in range(256, 512)
        ),
    )


def test_episode_and_fixture_structure_accept_valid_records() -> None:
    direct = sealed_episode()
    composition = sealed_episode(episode_id=1, query_family=QueryFamily.COMPOSITION)
    validate_episode_contract(direct)
    report = validate_fixture_dataset((direct, composition))
    assert report.episode_count == 2
    assert report.scope == "fixture-only"
    assert report.split_counts == ((Split.TRAIN, 2),)


def test_episode_and_fixture_structure_reject_hash_corruption_and_duplicates() -> None:
    episode = sealed_episode()
    corrupt = replace(
        episode,
        hashes=replace(episode.hashes, episode_sha256="0" * 64),
    )
    with pytest.raises(DatasetValidationError, match="hashes"):
        validate_episode_contract(corrupt)
    with pytest.raises(DatasetValidationError, match="identity"):
        validate_fixture_dataset((episode, episode))


def test_fixture_balance_reports_scope_and_relation_pools() -> None:
    allocation = allocate_relation_pairs(20261102)
    train = generate_fixture_episode(
        source_commit=SOURCE_COMMIT,
        split=Split.TRAIN,
        dataset_seed=20261102,
        episode_id=0,
        query_family=QueryFamily.DIRECT,
    )
    heldout = generate_fixture_episode(
        source_commit=SOURCE_COMMIT,
        split=Split.HELDOUT_COMPOSITION,
        dataset_seed=20261102,
        episode_id=1,
        query_family=QueryFamily.COMPOSITION,
    )
    report = validate_fixture_balance((train, heldout), allocation=allocation)
    assert report.scope == "fixture-only-not-full-acceptance"
    assert tuple(summary.episode_count for summary in report.split_counts) == (1, 1)

    wrong_pool = sealed_episode(
        split=Split.HELDOUT_COMPOSITION,
        query_family=QueryFamily.COMPOSITION,
    )
    with pytest.raises(DatasetValidationError, match="wrong relation-pair pool"):
        validate_fixture_balance((wrong_pool,), allocation=allocation)


def test_registered_count_plan_accepts_exact_metadata_and_rejects_2047_train() -> None:
    summaries = {
        spec.split: SplitCountSummary(
            split=spec.split,
            episode_count=spec.episode_count,
            direct_count=spec.direct_count,
            composition_count=spec.composition_count,
        )
        for spec in REGISTERED_SPLIT_SPECS
    }
    memorization = _registered_memorization()
    validate_registered_count_plan(summaries, memorization=memorization)

    train = summaries[Split.TRAIN]
    broken = dict(summaries)
    broken[Split.TRAIN] = replace(
        train,
        episode_count=2047,
        direct_count=1023,
    )
    with pytest.raises(DatasetValidationError, match="registered counts differ"):
        validate_registered_count_plan(broken, memorization=memorization)


def test_small_fixture_cannot_claim_full_registered_balance() -> None:
    allocation = allocate_relation_pairs(20261102)
    with pytest.raises(DatasetValidationError, match="split set is incomplete"):
        validate_registered_dataset_balance(
            {Split.TRAIN: (sealed_episode(),)},
            allocation=allocation,
            memorization=_registered_memorization(),
        )
