from __future__ import annotations

import pytest

from npsa.experiments.mreh_isolation import (
    ContractValidationError,
    LayoutTemplate,
    QueryFamily,
    Split,
    allocate_relation_pairs,
    generate_fixture_episode,
)

from mreh_isolation_helpers import SOURCE_COMMIT


def test_single_episode_generation_is_deterministic() -> None:
    kwargs = {
        "source_commit": SOURCE_COMMIT,
        "split": Split.TRAIN,
        "dataset_seed": 20261102,
        "episode_id": 3,
        "query_family": QueryFamily.COMPOSITION,
    }
    first = generate_fixture_episode(**kwargs)
    second = generate_fixture_episode(**kwargs)
    assert first == second
    assert first.spec.template is LayoutTemplate.T1


def test_split_uses_registered_relation_pool() -> None:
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
        episode_id=0,
        query_family=QueryFamily.COMPOSITION,
    )
    assert train.spec.relation_pair in allocation.training_pairs
    assert heldout.spec.relation_pair in allocation.heldout_pairs


def test_split_is_part_of_deterministic_content_namespace() -> None:
    common = {
        "source_commit": SOURCE_COMMIT,
        "dataset_seed": 20261102,
        "episode_id": 4,
        "query_family": QueryFamily.DIRECT,
    }
    train = generate_fixture_episode(**common, split=Split.TRAIN)
    unseen = generate_fixture_episode(**common, split=Split.UNSEEN_BINDING)
    assert train.token_ids != unseen.token_ids
    assert train.spec.canonical_episode_signature != unseen.spec.canonical_episode_signature
    assert train.hashes.semantic_signature_sha256 != (
        unseen.hashes.semantic_signature_sha256
    )


def test_fixture_generator_rejects_memorization_and_invalid_seed() -> None:
    with pytest.raises(ContractValidationError, match="cannot be generated"):
        generate_fixture_episode(
            source_commit=SOURCE_COMMIT,
            split=Split.MEMORIZATION,
            dataset_seed=20261102,
            episode_id=0,
            query_family=QueryFamily.DIRECT,
        )
    with pytest.raises(ContractValidationError, match="nonnegative integer"):
        generate_fixture_episode(
            source_commit=SOURCE_COMMIT,
            split=Split.TRAIN,
            dataset_seed=-1,
            episode_id=0,
            query_family=QueryFamily.DIRECT,
        )
