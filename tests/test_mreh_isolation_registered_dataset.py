from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from npsa.experiments.mreh_isolation.manifests import (
    MAX_FIXTURE_MANIFEST_EPISODES,
    MemorizationSelection,
    allocate_relation_pairs,
    build_fixture_manifest,
)
from npsa.experiments.mreh_isolation.registered_dataset import (
    REGISTERED_DATASET_SEED,
    REGISTERED_MEMORIZATION_EPISODE_COUNT,
    REGISTERED_PHYSICAL_EPISODE_COUNT,
    assert_fixture_limit_preserved,
    build_registered_dataset_identity_from_membership,
    deserialize_registered_dataset_identity,
    publish_registered_dataset_bundle,
    serialize_registered_dataset_identity,
    verify_registered_dataset_bundle,
)
from npsa.experiments.mreh_isolation.schema import (
    GENERATOR_VERSION,
    ContractValidationError,
    Split,
)
from npsa.experiments.mreh_isolation.serialization import canonical_json_line
from mreh_isolation_helpers import SOURCE_COMMIT, sealed_episode


def _h(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _registered_membership_fixture() -> tuple[
    dict[Split, tuple[str, ...]], MemorizationSelection
]:
    train = tuple(sorted(_h(f"train-{index}") for index in range(2048)))
    direct = train[:256]
    composition = train[256:512]
    memorization = MemorizationSelection(
        direct_episode_hashes=direct,
        composition_episode_hashes=composition,
    )
    membership = {
        Split.TRAIN: train,
        Split.MEMORIZATION: tuple(sorted(memorization.episode_hashes)),
        Split.SEEN_COMPOSITION: tuple(
            sorted(_h(f"seen-{index}") for index in range(512))
        ),
        Split.UNSEEN_BINDING: tuple(
            sorted(_h(f"unseen-{index}") for index in range(512))
        ),
        Split.HELDOUT_COMPOSITION: tuple(
            sorted(_h(f"heldout-{index}") for index in range(512))
        ),
    }
    return membership, memorization


def test_registered_identity_geometry_and_digest_stable() -> None:
    membership, memorization = _registered_membership_fixture()
    identity = build_registered_dataset_identity_from_membership(
        generator_version=GENERATOR_VERSION,
        source_commit=SOURCE_COMMIT,
        dataset_seed=REGISTERED_DATASET_SEED,
        split_episode_hashes=membership,
        memorization_selection=memorization,
    )
    assert identity.dataset_seed == 20261102
    assert sum(
        len(item.episode_hashes)
        for item in identity.split_manifests
        if item.split is not Split.MEMORIZATION
    ) == REGISTERED_PHYSICAL_EPISODE_COUNT
    assert (
        len(identity.domain_episode_hashes()["memorization"])
        == REGISTERED_MEMORIZATION_EPISODE_COUNT
    )
    again = build_registered_dataset_identity_from_membership(
        generator_version=GENERATOR_VERSION,
        source_commit=SOURCE_COMMIT,
        dataset_seed=REGISTERED_DATASET_SEED,
        split_episode_hashes=membership,
        memorization_selection=memorization,
        relation_pair_allocation=allocate_relation_pairs(REGISTERED_DATASET_SEED),
    )
    assert again.dataset_manifest_sha256 == identity.dataset_manifest_sha256
    sealed = serialize_registered_dataset_identity(identity)
    rebuilt = deserialize_registered_dataset_identity(sealed)
    assert rebuilt.dataset_manifest_sha256 == identity.dataset_manifest_sha256
    assert rebuilt.domain_episode_hashes() == identity.domain_episode_hashes()


def test_rejects_wrong_geometry_seed_commit_and_duplicates() -> None:
    membership, memorization = _registered_membership_fixture()
    broken = dict(membership)
    broken[Split.SEEN_COMPOSITION] = membership[Split.SEEN_COMPOSITION][:-1]
    with pytest.raises(ContractValidationError, match="exactly 512"):
        build_registered_dataset_identity_from_membership(
            generator_version=GENERATOR_VERSION,
            source_commit=SOURCE_COMMIT,
            dataset_seed=REGISTERED_DATASET_SEED,
            split_episode_hashes=broken,
            memorization_selection=memorization,
        )
    with pytest.raises(ContractValidationError, match="20261102"):
        build_registered_dataset_identity_from_membership(
            generator_version=GENERATOR_VERSION,
            source_commit=SOURCE_COMMIT,
            dataset_seed=1,
            split_episode_hashes=membership,
            memorization_selection=memorization,
        )
    dup = dict(membership)
    dup[Split.UNSEEN_BINDING] = membership[Split.SEEN_COMPOSITION]
    with pytest.raises(ContractValidationError, match="duplicated"):
        build_registered_dataset_identity_from_membership(
            generator_version=GENERATOR_VERSION,
            source_commit=SOURCE_COMMIT,
            dataset_seed=REGISTERED_DATASET_SEED,
            split_episode_hashes=dup,
            memorization_selection=memorization,
        )


def test_rejects_swapped_domains_and_tampered_split_digest() -> None:
    membership, memorization = _registered_membership_fixture()
    identity = build_registered_dataset_identity_from_membership(
        generator_version=GENERATOR_VERSION,
        source_commit=SOURCE_COMMIT,
        dataset_seed=REGISTERED_DATASET_SEED,
        split_episode_hashes=membership,
        memorization_selection=memorization,
    )
    swapped = dict(membership)
    swapped[Split.SEEN_COMPOSITION], swapped[Split.HELDOUT_COMPOSITION] = (
        membership[Split.HELDOUT_COMPOSITION],
        membership[Split.SEEN_COMPOSITION],
    )
    other = build_registered_dataset_identity_from_membership(
        generator_version=GENERATOR_VERSION,
        source_commit=SOURCE_COMMIT,
        dataset_seed=REGISTERED_DATASET_SEED,
        split_episode_hashes=swapped,
        memorization_selection=memorization,
    )
    assert other.dataset_manifest_sha256 != identity.dataset_manifest_sha256
    sealed = serialize_registered_dataset_identity(identity)
    payload = json.loads(sealed[:-1].decode("utf-8"))
    payload["split_manifests"][0]["split_manifest_sha256"] = "f" * 64
    with pytest.raises(ContractValidationError, match="split_manifest_sha256"):
        deserialize_registered_dataset_identity(canonical_json_line(payload))


def test_rejects_run_provenance_and_noncanonical_bytes() -> None:
    membership, memorization = _registered_membership_fixture()
    identity = build_registered_dataset_identity_from_membership(
        generator_version=GENERATOR_VERSION,
        source_commit=SOURCE_COMMIT,
        dataset_seed=REGISTERED_DATASET_SEED,
        split_episode_hashes=membership,
        memorization_selection=memorization,
    )
    payload = identity.primitive()
    payload["paired_run_seed"] = 101
    with pytest.raises(ContractValidationError, match="run/arm provenance"):
        deserialize_registered_dataset_identity(canonical_json_line(payload))
    sealed = serialize_registered_dataset_identity(identity)
    with pytest.raises(ContractValidationError, match="canonical"):
        deserialize_registered_dataset_identity(sealed[:-1] + b" \n")


def test_publish_and_verify_identity_only_bundle(tmp_path: Path) -> None:
    membership, memorization = _registered_membership_fixture()
    identity = build_registered_dataset_identity_from_membership(
        generator_version=GENERATOR_VERSION,
        source_commit=SOURCE_COMMIT,
        dataset_seed=REGISTERED_DATASET_SEED,
        split_episode_hashes=membership,
        memorization_selection=memorization,
    )
    published = publish_registered_dataset_bundle(
        root=tmp_path,
        relative_directory="datasets/registered-identity-only",
        identity=identity,
    )
    verified = verify_registered_dataset_bundle(published)
    assert verified.dataset_manifest_sha256 == identity.dataset_manifest_sha256
    with pytest.raises(ContractValidationError, match="normalized relative POSIX"):
        publish_registered_dataset_bundle(
            root=tmp_path,
            relative_directory="../escape",
            identity=identity,
        )


def test_fixture_limit_preserved() -> None:
    assert_fixture_limit_preserved()
    assert MAX_FIXTURE_MANIFEST_EPISODES == 64
    episodes = tuple(sealed_episode(episode_id=index) for index in range(65))
    with pytest.raises(ContractValidationError, match="fixture limit exceeded"):
        build_fixture_manifest(episodes)
