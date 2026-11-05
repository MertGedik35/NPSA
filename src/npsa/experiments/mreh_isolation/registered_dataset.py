"""Registered-size G0-MREH dataset identity, serialization and verification.

Implements Section 6.4 dataset/split digest reconstruction for the registered
geometry without generating the scientific dataset and without weakening the
fixture-only 64-episode API.

Physical generated episodes: train 2048 + seen 512 + unseen 512 + heldout 512
= 3584 records. Memorization is a sealed 256+256 train projection (references
only; no new generated episode records).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from .artifact_validation import (
    atomic_publish_directory,
    decode_canonical_json_line,
    normalized_relative_path,
    require_git_sha,
    require_sha256,
)
from .manifests import (
    MAX_FIXTURE_MANIFEST_EPISODES,
    REGISTERED_DATASET_SEED,
    REGISTERED_SPLIT_SPECS,
    MemorizationSelection,
    RelationPairAllocation,
    SplitManifest,
    SplitSpec,
    allocate_relation_pairs,
    select_memorization_episodes,
)
from .schema import (
    GENERATOR_VERSION,
    ContractValidationError,
    GeneratedEpisode,
    Split,
)
from .serialization import (
    canonical_json_bytes,
    canonical_json_line,
    compute_episode_hashes,
    episode_from_primitive,
    episode_primitive,
    sha256_hex,
)


REGISTERED_DATASET_MANIFEST_KIND = "wp1_registered_dataset"
REGISTERED_DATASET_SCHEMA = "npsa-g0-mreh-isolation-registered-dataset-manifest-v1"
REGISTERED_PHYSICAL_EPISODE_COUNT = 3584
REGISTERED_MEMORIZATION_EPISODE_COUNT = 512
REGISTERED_MEMORIZATION_PER_FAMILY = 256

REGISTERED_GENERATED_SPLIT_COUNTS: Mapping[Split, int] = {
    Split.TRAIN: 2048,
    Split.SEEN_COMPOSITION: 512,
    Split.UNSEEN_BINDING: 512,
    Split.HELDOUT_COMPOSITION: 512,
}

DATASET_MANIFEST_FILENAME = "dataset_manifest.jsonl"
EPISODES_JSONL_FILENAME = "episodes.jsonl"
SPLIT_MANIFESTS_JSONL_FILENAME = "split_manifests.jsonl"
MEMORIZATION_SELECTION_FILENAME = "memorization_selection.jsonl"

_PROHIBITED_DATASET_KEYS = frozenset(
    {
        "paired_run_seed",
        "model_initialization_seed",
        "arm",
        "arm_identifier",
        "execution_environment",
        "training_configuration",
        "run_id",
        "result_id",
        "run_manifest_sha256",
        "result_checksum_manifest_sha256",
    }
)


@dataclass(frozen=True)
class RegisteredDatasetIdentity:
    """§6.4 full-dataset identity (no episode bodies; no run provenance)."""

    generator_version: str
    source_commit: str
    dataset_seed: int
    relation_pair_allocation: RelationPairAllocation
    split_manifests: tuple[SplitManifest, ...]
    memorization_selection: MemorizationSelection
    dataset_manifest_sha256: str
    manifest_kind: str = REGISTERED_DATASET_MANIFEST_KIND
    schema_version: str = REGISTERED_DATASET_SCHEMA

    def __post_init__(self) -> None:
        if self.manifest_kind != REGISTERED_DATASET_MANIFEST_KIND:
            raise ContractValidationError("registered dataset manifest kind mismatch")
        if self.schema_version != REGISTERED_DATASET_SCHEMA:
            raise ContractValidationError("registered dataset schema mismatch")
        if self.dataset_seed != REGISTERED_DATASET_SEED:
            raise ContractValidationError(
                "registered dataset seed must be exactly 20261102"
            )
        if self.dataset_seed != self.relation_pair_allocation.dataset_seed:
            raise ContractValidationError("manifest/allocation dataset seeds differ")
        if self.generator_version != GENERATOR_VERSION:
            raise ContractValidationError("registered generator_version mismatch")
        require_git_sha("source_commit", self.source_commit)
        require_sha256("dataset_manifest_sha256", self.dataset_manifest_sha256)
        if self.split_manifests != tuple(
            sorted(self.split_manifests, key=lambda item: item.split.value)
        ):
            raise ContractValidationError("split manifests are not canonically ordered")
        _assert_registered_split_geometry(self.split_manifests)
        _assert_memorization_matches_split(
            memorization_selection=self.memorization_selection,
            split_manifests=self.split_manifests,
        )
        _assert_memorization_subset_of_train(
            memorization_selection=self.memorization_selection,
            train_hashes=self.train_episode_hashes(),
        )

    def payload_without_hash(self) -> dict[str, object]:
        payload = {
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
        _reject_prohibited_dataset_keys(payload)
        return payload

    def assert_digest_consistent(self) -> None:
        expected = sha256_hex(canonical_json_bytes(self.payload_without_hash()))
        if self.dataset_manifest_sha256 != expected:
            raise ContractValidationError(
                "dataset_manifest_sha256 disagrees with §6.4 payload"
            )

    def primitive(self) -> dict[str, object]:
        self.assert_digest_consistent()
        return {
            **self.payload_without_hash(),
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "memorization_selection": self.memorization_selection.primitive(),
            "split_manifests": [item.primitive() for item in self.split_manifests],
        }

    def domain_episode_hashes(self) -> dict[str, tuple[str, ...]]:
        by_split = {item.split: item.episode_hashes for item in self.split_manifests}
        return {
            "memorization": by_split[Split.MEMORIZATION],
            "seen_composition": by_split[Split.SEEN_COMPOSITION],
            "unseen_binding": by_split[Split.UNSEEN_BINDING],
            "heldout_composition": by_split[Split.HELDOUT_COMPOSITION],
        }

    def train_episode_hashes(self) -> tuple[str, ...]:
        for item in self.split_manifests:
            if item.split is Split.TRAIN:
                return item.episode_hashes
        raise ContractValidationError("registered identity missing train split")


def build_registered_dataset_identity_from_membership(
    *,
    generator_version: str,
    source_commit: str,
    dataset_seed: int,
    split_episode_hashes: Mapping[Split, Sequence[str]],
    memorization_selection: MemorizationSelection,
    relation_pair_allocation: RelationPairAllocation | None = None,
) -> RegisteredDatasetIdentity:
    """Build §6.4 identity from canonical membership indexes (no episode bodies)."""

    if dataset_seed != REGISTERED_DATASET_SEED:
        raise ContractValidationError("registered dataset seed must be exactly 20261102")
    allocation = relation_pair_allocation or allocate_relation_pairs(dataset_seed)
    if allocation.dataset_seed != dataset_seed:
        raise ContractValidationError("allocation dataset seed mismatch")
    normalized = _normalize_registered_membership(split_episode_hashes)
    _assert_memorization_subset_of_train(
        memorization_selection=memorization_selection,
        train_hashes=normalized[Split.TRAIN],
    )
    split_manifests = _split_manifests_from_membership(normalized)
    provisional = RegisteredDatasetIdentity(
        generator_version=generator_version,
        source_commit=source_commit,
        dataset_seed=dataset_seed,
        relation_pair_allocation=allocation,
        split_manifests=split_manifests,
        memorization_selection=memorization_selection,
        dataset_manifest_sha256="0" * 64,
    )
    digest = sha256_hex(canonical_json_bytes(provisional.payload_without_hash()))
    sealed = RegisteredDatasetIdentity(
        generator_version=provisional.generator_version,
        source_commit=provisional.source_commit,
        dataset_seed=provisional.dataset_seed,
        relation_pair_allocation=provisional.relation_pair_allocation,
        split_manifests=provisional.split_manifests,
        memorization_selection=provisional.memorization_selection,
        dataset_manifest_sha256=digest,
    )
    sealed.assert_digest_consistent()
    return sealed


def build_registered_dataset_identity_from_episodes(
    *,
    physical_episodes: Sequence[GeneratedEpisode],
    memorization_selection: MemorizationSelection | None = None,
) -> RegisteredDatasetIdentity:
    """Build identity from physical generated episodes + sealed train projection."""

    episodes = _canonicalize_physical_episodes(physical_episodes)
    if len(episodes) != REGISTERED_PHYSICAL_EPISODE_COUNT:
        raise ContractValidationError(
            "registered physical episode census must be exactly 3584 records"
        )
    train = tuple(item for item in episodes if item.spec.split is Split.TRAIN)
    selection = memorization_selection or select_memorization_episodes(
        train, per_family=REGISTERED_MEMORIZATION_PER_FAMILY
    )
    expected = select_memorization_episodes(
        train, per_family=REGISTERED_MEMORIZATION_PER_FAMILY
    )
    if selection != expected:
        raise ContractValidationError(
            "memorization selection must equal the sealed train projection"
        )
    first = episodes[0]
    membership: dict[Split, tuple[str, ...]] = {
        split: tuple(
            sorted(
                episode.hashes.episode_sha256
                for episode in episodes
                if episode.spec.split is split
            )
        )
        for split in REGISTERED_GENERATED_SPLIT_COUNTS
    }
    membership[Split.MEMORIZATION] = tuple(sorted(selection.episode_hashes))
    return build_registered_dataset_identity_from_membership(
        generator_version=first.spec.generator_version,
        source_commit=first.spec.source_commit,
        dataset_seed=first.spec.dataset_seed,
        split_episode_hashes=membership,
        memorization_selection=selection,
    )


def serialize_registered_dataset_identity(identity: RegisteredDatasetIdentity) -> bytes:
    """Canonical JSONL envelope for the registered dataset identity."""

    payload = identity.primitive()
    _reject_prohibited_dataset_keys(payload)
    data = canonical_json_line(payload)
    rebuilt = deserialize_registered_dataset_identity(data)
    if rebuilt.dataset_manifest_sha256 != identity.dataset_manifest_sha256:
        raise ContractValidationError("registered identity serialization round-trip failed")
    return data


def deserialize_registered_dataset_identity(data: bytes) -> RegisteredDatasetIdentity:
    value = decode_canonical_json_line(data, name="registered dataset identity")
    if not isinstance(value, dict):
        raise ContractValidationError("registered dataset identity must be a JSON object")
    _reject_prohibited_dataset_keys(value)
    expected_keys = {
        "dataset_manifest_sha256",
        "dataset_seed",
        "generator_version",
        "manifest_kind",
        "memorization_selection",
        "relation_pair_allocation",
        "schema_version",
        "source_commit",
        "split_descriptors",
        "split_manifests",
    }
    if set(value) != expected_keys:
        raise ContractValidationError("registered dataset identity keys mismatch")
    allocation = _parse_relation_allocation(value["relation_pair_allocation"])
    memorization = _parse_memorization_selection(value["memorization_selection"])
    split_manifests = _parse_split_manifests(value["split_manifests"])
    identity = RegisteredDatasetIdentity(
        generator_version=value["generator_version"],
        source_commit=value["source_commit"],
        dataset_seed=value["dataset_seed"],
        relation_pair_allocation=allocation,
        split_manifests=split_manifests,
        memorization_selection=memorization,
        dataset_manifest_sha256=value["dataset_manifest_sha256"],
        manifest_kind=value["manifest_kind"],
        schema_version=value["schema_version"],
    )
    if value["split_descriptors"] != [
        item.descriptor() for item in identity.split_manifests
    ]:
        raise ContractValidationError("split descriptors do not match split manifests")
    identity.assert_digest_consistent()
    return identity


def serialize_registered_episodes_jsonl(
    physical_episodes: Sequence[GeneratedEpisode],
) -> bytes:
    """Stream-friendly JSONL of physical generated episodes only."""

    episodes = _canonicalize_physical_episodes(physical_episodes)
    if any(episode.spec.split is Split.MEMORIZATION for episode in episodes):
        raise ContractValidationError(
            "registered episode JSONL must not contain memorization records"
        )
    chunks = [canonical_json_line(episode_primitive(episode)) for episode in episodes]
    return b"".join(chunks)


def iter_registered_episodes_jsonl(data: bytes) -> Iterator[GeneratedEpisode]:
    if not isinstance(data, bytes):
        raise ContractValidationError("episodes JSONL must be bytes")
    if data and (not data.endswith(b"\n") or b"\r" in data):
        raise ContractValidationError("episodes JSONL must use LF terminators only")
    offset = 0
    length = len(data)
    while offset < length:
        end = data.find(b"\n", offset)
        if end < 0:
            raise ContractValidationError("episodes JSONL truncated without LF")
        line = data[offset : end + 1]
        offset = end + 1
        value = decode_canonical_json_line(line, name="registered episode record")
        episode = episode_from_primitive(value)
        if episode.spec.split is Split.MEMORIZATION:
            raise ContractValidationError(
                "registered episode JSONL must not contain memorization records"
            )
        yield episode


def publish_registered_dataset_bundle(
    *,
    root: Path,
    relative_directory: str,
    identity: RegisteredDatasetIdentity,
    physical_episodes: Sequence[GeneratedEpisode] | None = None,
) -> Path:
    """Atomically publish identity (+ optional episode bodies) under a safe path."""

    normalized_relative_path("relative_directory", relative_directory)
    children: dict[str, bytes] = {
        SPLIT_MANIFESTS_JSONL_FILENAME: _serialize_split_manifests_jsonl(
            identity.split_manifests
        ),
        MEMORIZATION_SELECTION_FILENAME: canonical_json_line(
            identity.memorization_selection.primitive()
        ),
    }
    if physical_episodes is not None:
        episode_bytes = serialize_registered_episodes_jsonl(physical_episodes)
        rebuilt = build_registered_dataset_identity_from_episodes(
            physical_episodes=tuple(iter_registered_episodes_jsonl(episode_bytes)),
            memorization_selection=identity.memorization_selection,
        )
        if rebuilt.dataset_manifest_sha256 != identity.dataset_manifest_sha256:
            raise ContractValidationError(
                "episode bodies disagree with registered dataset identity"
            )
        children[EPISODES_JSONL_FILENAME] = episode_bytes
    result = atomic_publish_directory(
        root=root,
        relative_directory=relative_directory,
        child_artifacts=children,
        final_manifest_name=DATASET_MANIFEST_FILENAME,
        final_manifest_bytes=serialize_registered_dataset_identity(identity),
        validate=lambda staging: verify_registered_dataset_bundle(staging),
    )
    return result.final_directory


def verify_registered_dataset_bundle(directory: Path) -> RegisteredDatasetIdentity:
    """Independently verify a published registered dataset bundle from stored bytes."""

    if not directory.is_dir():
        raise ContractValidationError("registered dataset bundle directory is missing")
    identity_path = directory / DATASET_MANIFEST_FILENAME
    identity = deserialize_registered_dataset_identity(identity_path.read_bytes())
    split_path = directory / SPLIT_MANIFESTS_JSONL_FILENAME
    sealed_splits = tuple(_iter_split_manifests_jsonl(split_path.read_bytes()))
    if sealed_splits != identity.split_manifests:
        raise ContractValidationError(
            "split_manifests.jsonl disagrees with dataset identity"
        )
    mem_path = directory / MEMORIZATION_SELECTION_FILENAME
    sealed_mem = _parse_memorization_selection(
        decode_canonical_json_line(
            mem_path.read_bytes(), name="memorization selection"
        )
    )
    if sealed_mem != identity.memorization_selection:
        raise ContractValidationError(
            "memorization_selection.jsonl disagrees with dataset identity"
        )
    episodes_path = directory / EPISODES_JSONL_FILENAME
    if episodes_path.exists():
        episodes = tuple(iter_registered_episodes_jsonl(episodes_path.read_bytes()))
        rebuilt = build_registered_dataset_identity_from_episodes(
            physical_episodes=episodes,
            memorization_selection=identity.memorization_selection,
        )
        if rebuilt.dataset_manifest_sha256 != identity.dataset_manifest_sha256:
            raise ContractValidationError(
                "stored episode bodies fail registered identity reconstruction"
            )
    return identity


def assert_fixture_limit_preserved() -> None:
    if MAX_FIXTURE_MANIFEST_EPISODES != 64:
        raise ContractValidationError("fixture 64-episode limit must remain unchanged")


def _assert_registered_split_geometry(split_manifests: Sequence[SplitManifest]) -> None:
    by_split = {item.split: item for item in split_manifests}
    expected_splits = set(REGISTERED_GENERATED_SPLIT_COUNTS) | {Split.MEMORIZATION}
    if set(by_split) != expected_splits:
        raise ContractValidationError(
            "registered dataset split set must be train/memorization/eval domains"
        )
    for split, count in REGISTERED_GENERATED_SPLIT_COUNTS.items():
        if len(by_split[split].episode_hashes) != count:
            raise ContractValidationError(
                f"registered {split.value} split requires exactly {count} episodes"
            )
    if len(by_split[Split.MEMORIZATION].episode_hashes) != REGISTERED_MEMORIZATION_EPISODE_COUNT:
        raise ContractValidationError(
            "registered memorization split requires exactly 512 projected episodes"
        )
    for spec in REGISTERED_SPLIT_SPECS:
        if spec.split is Split.MEMORIZATION:
            continue
        if not isinstance(spec, SplitSpec):
            raise ContractValidationError("registered split specs corrupted")
        if len(by_split[spec.split].episode_hashes) != spec.episode_count:
            raise ContractValidationError("registered split geometry disagrees with plan")
    seen: set[str] = set()
    for item in split_manifests:
        for digest in item.episode_hashes:
            require_sha256(f"{item.split.value} episode hash", digest)
            if item.split is not Split.MEMORIZATION and digest in seen:
                raise ContractValidationError(
                    "physical episode hash duplicated across registered splits"
                )
            if item.split is not Split.MEMORIZATION:
                seen.add(digest)


def _assert_memorization_matches_split(
    *,
    memorization_selection: MemorizationSelection,
    split_manifests: Sequence[SplitManifest],
) -> None:
    mem_split = next(
        item for item in split_manifests if item.split is Split.MEMORIZATION
    )
    if tuple(sorted(memorization_selection.episode_hashes)) != mem_split.episode_hashes:
        raise ContractValidationError(
            "memorization selection disagrees with memorization split manifest"
        )
    if len(memorization_selection.direct_episode_hashes) != REGISTERED_MEMORIZATION_PER_FAMILY:
        raise ContractValidationError("memorization direct family must contain 256 hashes")
    if (
        len(memorization_selection.composition_episode_hashes)
        != REGISTERED_MEMORIZATION_PER_FAMILY
    ):
        raise ContractValidationError(
            "memorization composition family must contain 256 hashes"
        )


def _assert_memorization_subset_of_train(
    *,
    memorization_selection: MemorizationSelection,
    train_hashes: Sequence[str],
) -> None:
    train_set = set(train_hashes)
    for digest in memorization_selection.episode_hashes:
        if digest not in train_set:
            raise ContractValidationError(
                "memorization projection must reference train episode identities"
            )


def _normalize_registered_membership(
    split_episode_hashes: Mapping[Split, Sequence[str]],
) -> dict[Split, tuple[str, ...]]:
    expected = set(REGISTERED_GENERATED_SPLIT_COUNTS) | {Split.MEMORIZATION}
    if set(split_episode_hashes) != expected:
        raise ContractValidationError("registered membership split set is incomplete")
    normalized: dict[Split, tuple[str, ...]] = {}
    for split in sorted(expected, key=lambda item: item.value):
        hashes = tuple(split_episode_hashes[split])
        if tuple(sorted(hashes)) != hashes:
            raise ContractValidationError(
                f"{split.value} membership hashes must be sorted"
            )
        if len(set(hashes)) != len(hashes):
            raise ContractValidationError(
                f"{split.value} membership contains duplicate episode hashes"
            )
        for digest in hashes:
            require_sha256(f"{split.value} episode hash", digest)
        normalized[split] = hashes
    return normalized


def _split_manifests_from_membership(
    membership: Mapping[Split, tuple[str, ...]],
) -> tuple[SplitManifest, ...]:
    result: list[SplitManifest] = []
    for split in sorted(membership, key=lambda item: item.value):
        hashes = membership[split]
        payload = {"episode_hashes": list(hashes), "split": split.value}
        result.append(
            SplitManifest(
                split=split,
                episode_hashes=hashes,
                split_manifest_sha256=sha256_hex(canonical_json_bytes(payload)),
            )
        )
    return tuple(result)


def _canonicalize_physical_episodes(
    physical_episodes: Sequence[GeneratedEpisode],
) -> tuple[GeneratedEpisode, ...]:
    if not physical_episodes:
        raise ContractValidationError("registered physical episodes are required")
    episodes = tuple(
        sorted(
            physical_episodes,
            key=lambda episode: (
                episode.spec.split.value,
                episode.spec.episode_id,
                episode.hashes.episode_sha256,
            ),
        )
    )
    if any(episode.spec.split is Split.MEMORIZATION for episode in episodes):
        raise ContractValidationError(
            "physical registered episodes must not include memorization records"
        )
    first = episodes[0]
    identities: set[tuple[str, int]] = set()
    for episode in episodes:
        episode.validate_structure()
        recomputed = compute_episode_hashes(episode.spec)
        if episode.hashes != recomputed:
            raise ContractValidationError(
                "episode hashes disagree with recomputed token/metadata digests"
            )
        if episode.spec.generator_version != first.spec.generator_version:
            raise ContractValidationError("mixed generator versions in registered dataset")
        if episode.spec.source_commit != first.spec.source_commit:
            raise ContractValidationError("mixed source commits in registered dataset")
        if episode.spec.dataset_seed != first.spec.dataset_seed:
            raise ContractValidationError("mixed dataset seeds in registered dataset")
        if episode.spec.split not in REGISTERED_GENERATED_SPLIT_COUNTS:
            raise ContractValidationError("unsupported physical registered split")
        key = (episode.spec.split.value, episode.spec.episode_id)
        if key in identities:
            raise ContractValidationError("duplicate split/episode_id in registered dataset")
        identities.add(key)
    counts = {
        split: sum(1 for episode in episodes if episode.spec.split is split)
        for split in REGISTERED_GENERATED_SPLIT_COUNTS
    }
    if counts != dict(REGISTERED_GENERATED_SPLIT_COUNTS):
        raise ContractValidationError("registered physical split geometry mismatch")
    return episodes


def _reject_prohibited_dataset_keys(value: object, *, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractValidationError("dataset JSON keys must be strings")
            if key in _PROHIBITED_DATASET_KEYS:
                raise ContractValidationError(
                    f"dataset artifact must not contain run/arm provenance key {key!r}"
                )
            _reject_prohibited_dataset_keys(item, path=f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, item in enumerate(value):
            _reject_prohibited_dataset_keys(item, path=f"{path}[{index}]")


def _parse_relation_allocation(value: object) -> RelationPairAllocation:
    if not isinstance(value, dict):
        raise ContractValidationError("relation_pair_allocation must be an object")
    expected = {
        "algorithm",
        "dataset_seed",
        "heldout_pairs",
        "relation_order",
        "training_pairs",
    }
    if set(value) != expected:
        raise ContractValidationError("relation allocation keys mismatch")
    relation_order = value["relation_order"]
    if not isinstance(relation_order, list):
        raise ContractValidationError("relation_order must be a list")
    return RelationPairAllocation(
        dataset_seed=value["dataset_seed"],
        algorithm=value["algorithm"],
        relation_order=tuple(relation_order),
        training_pairs=_parse_pair_list(value["training_pairs"], "training_pairs"),
        heldout_pairs=_parse_pair_list(value["heldout_pairs"], "heldout_pairs"),
    )


def _parse_pair_list(value: object, name: str) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, list):
        raise ContractValidationError(f"{name} must be a list")
    result: list[tuple[int, int]] = []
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


def _parse_memorization_selection(value: object) -> MemorizationSelection:
    if not isinstance(value, dict):
        raise ContractValidationError("memorization_selection must be an object")
    expected = {"composition_episode_hashes", "direct_episode_hashes"}
    if set(value) != expected:
        raise ContractValidationError("memorization_selection keys mismatch")
    direct = value["direct_episode_hashes"]
    composition = value["composition_episode_hashes"]
    if not isinstance(direct, list) or not isinstance(composition, list):
        raise ContractValidationError("memorization family hashes must be lists")
    if not all(isinstance(item, str) for item in direct + composition):
        raise ContractValidationError("memorization hashes must be strings")
    return MemorizationSelection(
        direct_episode_hashes=tuple(direct),
        composition_episode_hashes=tuple(composition),
    )


def _parse_split_manifests(value: object) -> tuple[SplitManifest, ...]:
    if not isinstance(value, list):
        raise ContractValidationError("split_manifests must be a list")
    result: list[SplitManifest] = []
    keys = {"episode_hashes", "split", "split_manifest_sha256"}
    for item in value:
        if not isinstance(item, dict) or set(item) != keys:
            raise ContractValidationError("split manifest keys mismatch")
        hashes = item["episode_hashes"]
        if not isinstance(hashes, list) or not all(isinstance(x, str) for x in hashes):
            raise ContractValidationError("split episode_hashes must be strings")
        try:
            split = Split(item["split"])
        except (TypeError, ValueError) as error:
            raise ContractValidationError("invalid split manifest split") from error
        payload = {"episode_hashes": list(hashes), "split": split.value}
        digest = item["split_manifest_sha256"]
        if digest != sha256_hex(canonical_json_bytes(payload)):
            raise ContractValidationError("split_manifest_sha256 reconstruction failed")
        result.append(
            SplitManifest(
                split=split,
                episode_hashes=tuple(hashes),
                split_manifest_sha256=digest,
            )
        )
    return tuple(result)


def _serialize_split_manifests_jsonl(split_manifests: Sequence[SplitManifest]) -> bytes:
    return b"".join(
        canonical_json_line(item.primitive())
        for item in sorted(split_manifests, key=lambda manifest: manifest.split.value)
    )


def _iter_split_manifests_jsonl(data: bytes) -> Iterator[SplitManifest]:
    if not isinstance(data, bytes):
        raise ContractValidationError("split manifests JSONL must be bytes")
    if data and (not data.endswith(b"\n") or b"\r" in data):
        raise ContractValidationError("split manifests JSONL must use LF terminators only")
    offset = 0
    while offset < len(data):
        end = data.find(b"\n", offset)
        if end < 0:
            raise ContractValidationError("split manifests JSONL truncated without LF")
        line = data[offset : end + 1]
        offset = end + 1
        value = decode_canonical_json_line(line, name="split manifest record")
        yield _parse_split_manifests([value])[0]


__all__ = [
    "DATASET_MANIFEST_FILENAME",
    "EPISODES_JSONL_FILENAME",
    "MEMORIZATION_SELECTION_FILENAME",
    "REGISTERED_DATASET_MANIFEST_KIND",
    "REGISTERED_DATASET_SCHEMA",
    "REGISTERED_DATASET_SEED",
    "REGISTERED_GENERATED_SPLIT_COUNTS",
    "REGISTERED_MEMORIZATION_EPISODE_COUNT",
    "REGISTERED_MEMORIZATION_PER_FAMILY",
    "REGISTERED_PHYSICAL_EPISODE_COUNT",
    "SPLIT_MANIFESTS_JSONL_FILENAME",
    "RegisteredDatasetIdentity",
    "assert_fixture_limit_preserved",
    "build_registered_dataset_identity_from_episodes",
    "build_registered_dataset_identity_from_membership",
    "deserialize_registered_dataset_identity",
    "iter_registered_episodes_jsonl",
    "publish_registered_dataset_bundle",
    "serialize_registered_dataset_identity",
    "serialize_registered_episodes_jsonl",
    "verify_registered_dataset_bundle",
]
