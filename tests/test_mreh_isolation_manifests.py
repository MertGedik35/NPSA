from __future__ import annotations

from collections import Counter
import json

import pytest

from npsa.experiments.mreh_isolation import (
    MAX_FIXTURE_MANIFEST_EPISODES,
    REGISTERED_SPLIT_SPECS,
    ContractValidationError,
    MemorizationSelection,
    QueryFamily,
    Split,
    allocate_relation_pairs,
    build_fixture_manifest,
    deserialize_fixture_manifest,
    registered_dataset_plan,
    select_memorization_episodes,
    serialize_fixture_manifest,
    canonical_json_bytes,
    sha256_hex,
)

from mreh_isolation_helpers import sealed_episode


def test_registered_split_plan_is_definition_only_and_exact() -> None:
    plan = registered_dataset_plan()
    assert plan.split_specs == REGISTERED_SPLIT_SPECS
    assert [(spec.split, spec.episode_count) for spec in plan.split_specs] == [
        (Split.TRAIN, 2048),
        (Split.MEMORIZATION, 512),
        (Split.SEEN_COMPOSITION, 512),
        (Split.UNSEEN_BINDING, 512),
        (Split.HELDOUT_COMPOSITION, 512),
    ]
    assert plan.memorization_per_family == 256
    assert not hasattr(plan, "episodes")


def test_relation_allocation_is_seed_bound_balanced_and_exhaustive() -> None:
    first = allocate_relation_pairs(20261102)
    second = allocate_relation_pairs(20261102)
    other = allocate_relation_pairs(20261103)
    assert first == second
    assert first != other
    assert len(first.training_pairs) == 40
    assert len(first.heldout_pairs) == 16
    assert len(set(first.training_pairs + first.heldout_pairs)) == 56
    assert Counter(left for left, _ in first.training_pairs) == {
        relation: 5 for relation in range(10, 18)
    }
    assert Counter(right for _, right in first.training_pairs) == {
        relation: 5 for relation in range(10, 18)
    }
    assert Counter(left for left, _ in first.heldout_pairs) == {
        relation: 2 for relation in range(10, 18)
    }
    assert Counter(right for _, right in first.heldout_pairs) == {
        relation: 2 for relation in range(10, 18)
    }


def test_relation_allocation_has_stable_known_order() -> None:
    allocation = allocate_relation_pairs(20261102)
    assert allocation.relation_order == (12, 10, 13, 17, 11, 16, 14, 15)
    assert allocation.training_pairs[:4] == (
        (12, 10),
        (10, 13),
        (13, 17),
        (17, 11),
    )


def test_fixture_manifest_round_trip_and_split_hashes_are_stable() -> None:
    episodes = (
        sealed_episode(episode_id=1, query_family=QueryFamily.COMPOSITION),
        sealed_episode(episode_id=0, query_family=QueryFamily.DIRECT),
    )
    manifest = build_fixture_manifest(episodes)
    encoded = serialize_fixture_manifest(manifest)
    decoded = deserialize_fixture_manifest(encoded)
    assert decoded == manifest
    assert serialize_fixture_manifest(decoded) == encoded
    assert [episode.spec.episode_id for episode in manifest.episodes] == [0, 1]
    assert len(manifest.split_manifests) == 1
    assert manifest.split_manifests[0].split is Split.TRAIN
    assert manifest.dataset_manifest_sha256 == (
        "8d9564a19e5ca4f65e13436c2bf71e372f5530782c71437169a74e7b3c2118ae"
    )
    assert manifest.split_manifests[0].split_manifest_sha256 == (
        "0a6ce72e297cdccc4c0a7da3905a0110b8025fdd5d628fa8a887dac76e26fdd8"
    )


def test_manifest_hash_hierarchy_is_acyclic() -> None:
    manifest = build_fixture_manifest((sealed_episode(),))
    dataset_payload = manifest.payload_without_hash()
    split_manifest = manifest.split_manifests[0]

    assert "dataset_manifest_sha256" not in dataset_payload
    assert "episodes" not in dataset_payload
    assert "split_manifests" not in dataset_payload
    assert dataset_payload["split_descriptors"] == [split_manifest.descriptor()]
    assert "dataset_manifest_sha256" not in split_manifest.payload_without_hash()
    assert manifest.dataset_manifest_sha256 == sha256_hex(
        canonical_json_bytes(dataset_payload)
    )


def test_fixture_manifest_rejects_bulk_mixed_or_corrupt_content() -> None:
    episode = sealed_episode()
    with pytest.raises(ContractValidationError, match="fixture limit exceeded"):
        build_fixture_manifest((episode,) * (MAX_FIXTURE_MANIFEST_EPISODES + 1))

    mixed = sealed_episode(episode_id=1, dataset_seed=20261103)
    with pytest.raises(ContractValidationError, match="mixed dataset seeds"):
        build_fixture_manifest((episode, mixed))

    encoded = serialize_fixture_manifest(build_fixture_manifest((episode,)))
    value = json.loads(encoded)
    value["dataset_manifest_sha256"] = "0" * 64
    with pytest.raises(ContractValidationError, match="SHA-256 verification"):
        deserialize_fixture_manifest(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
            + b"\n"
        )


def test_memorization_selection_is_balanced_sorted_and_train_only() -> None:
    episodes = (
        sealed_episode(episode_id=3, query_family=QueryFamily.COMPOSITION),
        sealed_episode(episode_id=0, query_family=QueryFamily.DIRECT),
        sealed_episode(episode_id=2, query_family=QueryFamily.DIRECT),
        sealed_episode(episode_id=1, query_family=QueryFamily.COMPOSITION),
    )
    selection = select_memorization_episodes(episodes, per_family=1)
    direct_hashes = sorted(
        episode.hashes.episode_sha256
        for episode in episodes
        if episode.spec.query_family is QueryFamily.DIRECT
    )
    composition_hashes = sorted(
        episode.hashes.episode_sha256
        for episode in episodes
        if episode.spec.query_family is QueryFamily.COMPOSITION
    )
    assert selection.direct_episode_hashes == (direct_hashes[0],)
    assert selection.composition_episode_hashes == (composition_hashes[0],)

    nontrain = sealed_episode(
        episode_id=9,
        split=Split.UNSEEN_BINDING,
        query_family=QueryFamily.DIRECT,
    )
    with pytest.raises(ContractValidationError, match="train episodes only"):
        select_memorization_episodes((nontrain,), per_family=1)


def test_memorization_selection_schema_fails_closed() -> None:
    low = "0" * 64
    high = "f" * 64
    with pytest.raises(ContractValidationError, match="equal non-empty"):
        MemorizationSelection((low,), ())
    with pytest.raises(ContractValidationError, match="canonically sorted"):
        MemorizationSelection((high, low), (low, high))
    with pytest.raises(ContractValidationError, match="SHA-256"):
        MemorizationSelection(("not-a-hash",), (low,))
