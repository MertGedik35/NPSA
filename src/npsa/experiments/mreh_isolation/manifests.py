"""WP1 split plans, relation-pair allocation and fixture manifest integrity."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from typing import Any

from .schema import (
    GENERATOR_VERSION,
    RELATION_MAX,
    RELATION_MIN,
    SCHEMA_VERSION,
    ContractValidationError,
    GeneratedEpisode,
    QueryFamily,
    Split,
)
from .serialization import (
    canonical_json_bytes,
    canonical_json_line,
    episode_from_primitive,
    episode_primitive,
    sha256_hex,
)


REGISTERED_DATASET_SEED = 20261102
MAX_FIXTURE_MANIFEST_EPISODES = 64
RELATION_ALLOCATION_ALGORITHM = "sha256-permutation-cyclic-offsets-v1"
FIXTURE_MANIFEST_KIND = "wp1_synthetic_fixture"
FIXTURE_MANIFEST_SCHEMA = "npsa-g0-mreh-isolation-fixture-manifest-v1"


RelationPair = tuple[int, int]


def _relation_order(dataset_seed: int) -> tuple[int, ...]:
    relations = tuple(range(RELATION_MIN, RELATION_MAX + 1))
    prefix = f"npsa-g0-mreh-iso/relation-order/{dataset_seed}/"
    return tuple(
        sorted(
            relations,
            key=lambda relation: (
                hashlib.sha256(f"{prefix}{relation}".encode("utf-8")).digest(),
                relation,
            ),
        )
    )


@dataclass(frozen=True)
class SplitSpec:
    split: Split
    episode_count: int
    direct_count: int
    composition_count: int
    relation_pool: str
    generated: bool = True

    def __post_init__(self) -> None:
        for name, value in (
            ("episode_count", self.episode_count),
            ("direct_count", self.direct_count),
            ("composition_count", self.composition_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContractValidationError(f"{name} must be a nonnegative integer")
        if self.direct_count + self.composition_count != self.episode_count:
            raise ContractValidationError("query-family counts must equal episode_count")
        if self.relation_pool not in {"training", "heldout"}:
            raise ContractValidationError("relation_pool must be training or heldout")

    def primitive(self) -> dict[str, Any]:
        return {
            "composition_count": self.composition_count,
            "direct_count": self.direct_count,
            "episode_count": self.episode_count,
            "generated": self.generated,
            "relation_pool": self.relation_pool,
            "split": self.split.value,
        }


REGISTERED_SPLIT_SPECS: tuple[SplitSpec, ...] = (
    SplitSpec(Split.TRAIN, 2048, 1024, 1024, "training"),
    SplitSpec(Split.MEMORIZATION, 512, 256, 256, "training", generated=False),
    SplitSpec(Split.SEEN_COMPOSITION, 512, 0, 512, "training"),
    SplitSpec(Split.UNSEEN_BINDING, 512, 256, 256, "training"),
    SplitSpec(Split.HELDOUT_COMPOSITION, 512, 0, 512, "heldout"),
)


@dataclass(frozen=True)
class RelationPairAllocation:
    dataset_seed: int
    algorithm: str
    relation_order: tuple[int, ...]
    training_pairs: tuple[RelationPair, ...]
    heldout_pairs: tuple[RelationPair, ...]

    def __post_init__(self) -> None:
        if isinstance(self.dataset_seed, bool) or not isinstance(self.dataset_seed, int):
            raise ContractValidationError("allocation dataset_seed must be an integer")
        if self.dataset_seed < 0:
            raise ContractValidationError("allocation dataset_seed must be nonnegative")
        if self.algorithm != RELATION_ALLOCATION_ALGORITHM:
            raise ContractValidationError("unknown relation allocation algorithm")
        relations = tuple(range(RELATION_MIN, RELATION_MAX + 1))
        if tuple(sorted(self.relation_order)) != relations:
            raise ContractValidationError("relation_order must be a permutation of R0..R7")
        if self.relation_order != _relation_order(self.dataset_seed):
            raise ContractValidationError("relation_order does not match dataset_seed")
        if len(self.training_pairs) != 40 or len(self.heldout_pairs) != 16:
            raise ContractValidationError("relation allocation must contain 40/16 pairs")
        all_pairs = self.training_pairs + self.heldout_pairs
        expected = {(left, right) for left in relations for right in relations if left != right}
        if len(set(all_pairs)) != 56 or set(all_pairs) != expected:
            raise ContractValidationError(
                "relation allocation must partition all 56 ordered non-self pairs"
            )
        expected_training = tuple(
            (
                self.relation_order[index],
                self.relation_order[(index + offset) % len(self.relation_order)],
            )
            for offset in range(1, 6)
            for index in range(len(self.relation_order))
        )
        expected_heldout = tuple(
            (
                self.relation_order[index],
                self.relation_order[(index + offset) % len(self.relation_order)],
            )
            for offset in range(6, 8)
            for index in range(len(self.relation_order))
        )
        if self.training_pairs != expected_training or self.heldout_pairs != expected_heldout:
            raise ContractValidationError(
                "relation pairs do not match the seed-bound allocation algorithm"
            )
        self._validate_balanced(self.training_pairs, expected_count=5, name="training")
        self._validate_balanced(self.heldout_pairs, expected_count=2, name="heldout")

    @staticmethod
    def _validate_balanced(
        pairs: tuple[RelationPair, ...], *, expected_count: int, name: str
    ) -> None:
        first = Counter(left for left, _ in pairs)
        second = Counter(right for _, right in pairs)
        for relation in range(RELATION_MIN, RELATION_MAX + 1):
            if first[relation] != expected_count or second[relation] != expected_count:
                raise ContractValidationError(
                    f"{name} relation appearances are not direction-balanced"
                )

    def primitive(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "dataset_seed": self.dataset_seed,
            "heldout_pairs": [list(pair) for pair in self.heldout_pairs],
            "relation_order": list(self.relation_order),
            "training_pairs": [list(pair) for pair in self.training_pairs],
        }


def allocate_relation_pairs(dataset_seed: int) -> RelationPairAllocation:
    """Create a seed-bound, direction-balanced 40/16 ordered-pair partition."""

    if isinstance(dataset_seed, bool) or not isinstance(dataset_seed, int):
        raise ContractValidationError("dataset_seed must be an integer")
    if dataset_seed < 0:
        raise ContractValidationError("dataset_seed must be nonnegative")
    order = _relation_order(dataset_seed)
    training = tuple(
        (order[index], order[(index + offset) % len(order)])
        for offset in range(1, 6)
        for index in range(len(order))
    )
    heldout = tuple(
        (order[index], order[(index + offset) % len(order)])
        for offset in range(6, 8)
        for index in range(len(order))
    )
    return RelationPairAllocation(
        dataset_seed=dataset_seed,
        algorithm=RELATION_ALLOCATION_ALGORITHM,
        relation_order=order,
        training_pairs=training,
        heldout_pairs=heldout,
    )


@dataclass(frozen=True)
class RegisteredDatasetPlan:
    dataset_seed: int
    split_specs: tuple[SplitSpec, ...]
    relation_pair_allocation: RelationPairAllocation
    memorization_per_family: int = 256

    def __post_init__(self) -> None:
        if self.dataset_seed != self.relation_pair_allocation.dataset_seed:
            raise ContractValidationError("plan/allocation dataset seeds differ")
        if self.split_specs != REGISTERED_SPLIT_SPECS:
            raise ContractValidationError("registered split specifications changed")
        if self.memorization_per_family != 256:
            raise ContractValidationError("memorization selection must be 256/256")

    def primitive(self) -> dict[str, Any]:
        return {
            "dataset_seed": self.dataset_seed,
            "memorization_per_family": self.memorization_per_family,
            "relation_pair_allocation": self.relation_pair_allocation.primitive(),
            "split_specs": [spec.primitive() for spec in self.split_specs],
        }


def registered_dataset_plan(
    dataset_seed: int = REGISTERED_DATASET_SEED,
) -> RegisteredDatasetPlan:
    """Return definitions only; this function never generates dataset episodes."""

    return RegisteredDatasetPlan(
        dataset_seed=dataset_seed,
        split_specs=REGISTERED_SPLIT_SPECS,
        relation_pair_allocation=allocate_relation_pairs(dataset_seed),
    )


@dataclass(frozen=True)
class MemorizationSelection:
    direct_episode_hashes: tuple[str, ...]
    composition_episode_hashes: tuple[str, ...]

    def __post_init__(self) -> None:
        families = (
            self.direct_episode_hashes,
            self.composition_episode_hashes,
        )
        if not all(families) or len(families[0]) != len(families[1]):
            raise ContractValidationError(
                "memorization selection requires equal non-empty query-family counts"
            )
        for hashes in families:
            if hashes != tuple(sorted(hashes)) or len(set(hashes)) != len(hashes):
                raise ContractValidationError(
                    "memorization hashes must be unique and canonically sorted"
                )
            if any(
                len(value) != 64
                or value != value.lower()
                or any(character not in "0123456789abcdef" for character in value)
                for value in hashes
            ):
                raise ContractValidationError(
                    "memorization hashes must be lowercase SHA-256 hex digests"
                )

    @property
    def episode_hashes(self) -> tuple[str, ...]:
        return self.direct_episode_hashes + self.composition_episode_hashes

    def primitive(self) -> dict[str, Any]:
        return {
            "composition_episode_hashes": list(self.composition_episode_hashes),
            "direct_episode_hashes": list(self.direct_episode_hashes),
        }


def select_memorization_episodes(
    training_episodes: tuple[GeneratedEpisode, ...],
    *,
    per_family: int = 256,
) -> MemorizationSelection:
    """Select the lowest canonical episode hashes within each query family."""

    if isinstance(per_family, bool) or not isinstance(per_family, int) or per_family <= 0:
        raise ContractValidationError("per_family must be a positive integer")
    if any(episode.spec.split is not Split.TRAIN for episode in training_episodes):
        raise ContractValidationError("memorization selection accepts train episodes only")
    hashes = [episode.hashes.episode_sha256 for episode in training_episodes]
    if len(set(hashes)) != len(hashes):
        raise ContractValidationError("training episodes contain duplicate hashes")
    direct = sorted(
        episode.hashes.episode_sha256
        for episode in training_episodes
        if episode.spec.query_family is QueryFamily.DIRECT
    )
    composition = sorted(
        episode.hashes.episode_sha256
        for episode in training_episodes
        if episode.spec.query_family is QueryFamily.COMPOSITION
    )
    if len(direct) < per_family or len(composition) < per_family:
        raise ContractValidationError("insufficient episodes for balanced memorization selection")
    return MemorizationSelection(
        direct_episode_hashes=tuple(direct[:per_family]),
        composition_episode_hashes=tuple(composition[:per_family]),
    )


@dataclass(frozen=True)
class SplitManifest:
    split: Split
    episode_hashes: tuple[str, ...]
    split_manifest_sha256: str

    def __post_init__(self) -> None:
        if not self.episode_hashes:
            raise ContractValidationError("split manifest requires at least one episode")
        if tuple(sorted(self.episode_hashes)) != self.episode_hashes:
            raise ContractValidationError("split manifest episode hashes must be sorted")
        if len(set(self.episode_hashes)) != len(self.episode_hashes):
            raise ContractValidationError("split manifest contains duplicate episode hashes")
        for value in self.episode_hashes + (self.split_manifest_sha256,):
            if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                raise ContractValidationError("split manifest hashes must be SHA-256 hex")

    def payload_without_hash(self) -> dict[str, Any]:
        return {
            "episode_hashes": list(self.episode_hashes),
            "split": self.split.value,
        }

    def primitive(self) -> dict[str, Any]:
        return {
            **self.payload_without_hash(),
            "split_manifest_sha256": self.split_manifest_sha256,
        }

    def descriptor(self) -> dict[str, Any]:
        return {
            "episode_count": len(self.episode_hashes),
            "split": self.split.value,
            "split_manifest_sha256": self.split_manifest_sha256,
        }


def _build_split_manifests(
    episodes: tuple[GeneratedEpisode, ...],
) -> tuple[SplitManifest, ...]:
    result: list[SplitManifest] = []
    for split in sorted(Split, key=lambda value: value.value):
        hashes = tuple(
            sorted(
                episode.hashes.episode_sha256
                for episode in episodes
                if episode.spec.split is split
            )
        )
        if not hashes:
            continue
        payload = {"episode_hashes": list(hashes), "split": split.value}
        result.append(
            SplitManifest(
                split=split,
                episode_hashes=hashes,
                split_manifest_sha256=sha256_hex(canonical_json_bytes(payload)),
            )
        )
    return tuple(result)


@dataclass(frozen=True)
class FixtureManifest:
    generator_version: str
    source_commit: str
    dataset_seed: int
    relation_pair_allocation: RelationPairAllocation
    episodes: tuple[GeneratedEpisode, ...]
    split_manifests: tuple[SplitManifest, ...]
    dataset_manifest_sha256: str
    manifest_kind: str = FIXTURE_MANIFEST_KIND
    schema_version: str = FIXTURE_MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        if self.manifest_kind != FIXTURE_MANIFEST_KIND:
            raise ContractValidationError("WP1 supports synthetic fixture manifests only")
        if self.schema_version != FIXTURE_MANIFEST_SCHEMA:
            raise ContractValidationError("unsupported fixture manifest schema")
        if not 1 <= len(self.episodes) <= MAX_FIXTURE_MANIFEST_EPISODES:
            raise ContractValidationError(
                f"fixture manifests require 1..{MAX_FIXTURE_MANIFEST_EPISODES} episodes"
            )
        if self.dataset_seed != self.relation_pair_allocation.dataset_seed:
            raise ContractValidationError("manifest/allocation dataset seeds differ")
        expected_episode_order = tuple(
            sorted(
                self.episodes,
                key=lambda episode: (
                    episode.spec.split.value,
                    episode.spec.episode_id,
                    episode.hashes.episode_sha256,
                ),
            )
        )
        if self.episodes != expected_episode_order:
            raise ContractValidationError("fixture episodes are not canonically ordered")
        if self.split_manifests != tuple(
            sorted(self.split_manifests, key=lambda manifest: manifest.split.value)
        ):
            raise ContractValidationError("split manifests are not canonically ordered")
        identities: set[tuple[str, int]] = set()
        for episode in self.episodes:
            episode.validate_structure()
            if episode.spec.generator_version != self.generator_version:
                raise ContractValidationError("mixed generator versions in fixture manifest")
            if episode.spec.source_commit != self.source_commit:
                raise ContractValidationError("mixed source commits in fixture manifest")
            if episode.spec.dataset_seed != self.dataset_seed:
                raise ContractValidationError("mixed dataset seeds in fixture manifest")
            identity = (episode.spec.split.value, episode.spec.episode_id)
            if identity in identities:
                raise ContractValidationError("duplicate split/episode_id in fixture manifest")
            identities.add(identity)
        if self.split_manifests != _build_split_manifests(self.episodes):
            raise ContractValidationError("split manifests do not match fixture episodes")
        if len(self.dataset_manifest_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.dataset_manifest_sha256
        ):
            raise ContractValidationError(
                "dataset_manifest_sha256 must be lowercase SHA-256 hex"
            )

    def payload_without_hash(self) -> dict[str, Any]:
        return {
            "dataset_seed": self.dataset_seed,
            "generator_version": self.generator_version,
            "manifest_kind": self.manifest_kind,
            "relation_pair_allocation": self.relation_pair_allocation.primitive(),
            "schema_version": self.schema_version,
            "source_commit": self.source_commit,
            "split_descriptors": [
                manifest.descriptor() for manifest in self.split_manifests
            ],
        }

    def primitive(self) -> dict[str, Any]:
        return {
            **self.payload_without_hash(),
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "episodes": [episode_primitive(episode) for episode in self.episodes],
            "split_manifests": [
                manifest.primitive() for manifest in self.split_manifests
            ],
        }


def build_fixture_manifest(episodes: tuple[GeneratedEpisode, ...]) -> FixtureManifest:
    if not episodes:
        raise ContractValidationError("fixture manifest requires at least one episode")
    if len(episodes) > MAX_FIXTURE_MANIFEST_EPISODES:
        raise ContractValidationError(
            "WP1 refuses registered-size or bulk manifests; fixture limit exceeded"
        )
    episodes = tuple(
        sorted(
            episodes,
            key=lambda episode: (
                episode.spec.split.value,
                episode.spec.episode_id,
                episode.hashes.episode_sha256,
            ),
        )
    )
    first = episodes[0]
    allocation = allocate_relation_pairs(first.spec.dataset_seed)
    split_manifests = _build_split_manifests(episodes)
    provisional = FixtureManifest(
        generator_version=first.spec.generator_version,
        source_commit=first.spec.source_commit,
        dataset_seed=first.spec.dataset_seed,
        relation_pair_allocation=allocation,
        episodes=episodes,
        split_manifests=split_manifests,
        dataset_manifest_sha256="0" * 64,
    )
    digest = sha256_hex(canonical_json_bytes(provisional.payload_without_hash()))
    return FixtureManifest(
        generator_version=provisional.generator_version,
        source_commit=provisional.source_commit,
        dataset_seed=provisional.dataset_seed,
        relation_pair_allocation=provisional.relation_pair_allocation,
        episodes=provisional.episodes,
        split_manifests=provisional.split_manifests,
        dataset_manifest_sha256=digest,
    )


def serialize_fixture_manifest(manifest: FixtureManifest) -> bytes:
    expected = sha256_hex(canonical_json_bytes(manifest.payload_without_hash()))
    if manifest.dataset_manifest_sha256 != expected:
        raise ContractValidationError("fixture manifest hash mismatch")
    return canonical_json_line(manifest.primitive())


def _parse_pair_list(value: object, name: str) -> tuple[RelationPair, ...]:
    if not isinstance(value, list):
        raise ContractValidationError(f"{name} must be a list")
    result: list[RelationPair] = []
    for item in value:
        if not isinstance(item, list) or len(item) != 2:
            raise ContractValidationError(f"{name} entries must be two-item lists")
        left, right = item
        if isinstance(left, bool) or isinstance(right, bool):
            raise ContractValidationError(f"{name} entries must be integer pairs")
        if not isinstance(left, int) or not isinstance(right, int):
            raise ContractValidationError(f"{name} entries must be integer pairs")
        result.append((left, right))
    return tuple(result)


def deserialize_fixture_manifest(data: bytes) -> FixtureManifest:
    if not isinstance(data, bytes):
        raise ContractValidationError("serialized manifest must be bytes")
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise ContractValidationError("canonical manifest JSONL must end in one LF")
    try:
        value = json.loads(data[:-1].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("invalid UTF-8 fixture manifest JSONL") from error
    expected_keys = {
        "dataset_seed",
        "episodes",
        "generator_version",
        "manifest_kind",
        "dataset_manifest_sha256",
        "relation_pair_allocation",
        "schema_version",
        "source_commit",
        "split_descriptors",
        "split_manifests",
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ContractValidationError("fixture manifest keys mismatch")
    allocation_value = value["relation_pair_allocation"]
    allocation_keys = {
        "algorithm",
        "dataset_seed",
        "heldout_pairs",
        "relation_order",
        "training_pairs",
    }
    if not isinstance(allocation_value, dict) or set(allocation_value) != allocation_keys:
        raise ContractValidationError("relation allocation keys mismatch")
    relation_order_value = allocation_value["relation_order"]
    if not isinstance(relation_order_value, list):
        raise ContractValidationError("relation_order must be a list")
    allocation = RelationPairAllocation(
        dataset_seed=allocation_value["dataset_seed"],
        algorithm=allocation_value["algorithm"],
        relation_order=tuple(relation_order_value),
        training_pairs=_parse_pair_list(allocation_value["training_pairs"], "training_pairs"),
        heldout_pairs=_parse_pair_list(allocation_value["heldout_pairs"], "heldout_pairs"),
    )
    episodes_value = value["episodes"]
    if not isinstance(episodes_value, list):
        raise ContractValidationError("manifest episodes must be a list")
    episodes = tuple(episode_from_primitive(item) for item in episodes_value)
    split_manifest_values = value["split_manifests"]
    if not isinstance(split_manifest_values, list):
        raise ContractValidationError("split_manifests must be a list")
    split_manifests: list[SplitManifest] = []
    split_keys = {"episode_hashes", "split", "split_manifest_sha256"}
    for split_value in split_manifest_values:
        if not isinstance(split_value, dict) or set(split_value) != split_keys:
            raise ContractValidationError("split manifest keys mismatch")
        hashes_value = split_value["episode_hashes"]
        if not isinstance(hashes_value, list) or not all(
            isinstance(item, str) for item in hashes_value
        ):
            raise ContractValidationError("split episode_hashes must be strings")
        try:
            parsed_split = Split(split_value["split"])
        except (TypeError, ValueError) as error:
            raise ContractValidationError("invalid split manifest split") from error
        split_manifests.append(
            SplitManifest(
                split=parsed_split,
                episode_hashes=tuple(hashes_value),
                split_manifest_sha256=split_value["split_manifest_sha256"],
            )
        )
    manifest = FixtureManifest(
        generator_version=value["generator_version"],
        source_commit=value["source_commit"],
        dataset_seed=value["dataset_seed"],
        relation_pair_allocation=allocation,
        episodes=episodes,
        split_manifests=tuple(split_manifests),
        dataset_manifest_sha256=value["dataset_manifest_sha256"],
        manifest_kind=value["manifest_kind"],
        schema_version=value["schema_version"],
    )
    if value["split_descriptors"] != [
        split_manifest.descriptor() for split_manifest in manifest.split_manifests
    ]:
        raise ContractValidationError("split descriptors do not match split manifests")
    if (
        sha256_hex(canonical_json_bytes(manifest.payload_without_hash()))
        != manifest.dataset_manifest_sha256
    ):
        raise ContractValidationError("serialized fixture manifest failed SHA-256 verification")
    if serialize_fixture_manifest(manifest) != data:
        raise ContractValidationError("fixture manifest bytes are not canonical")
    return manifest
