"""Canonical UTF-8 JSONL serialization and SHA-256 integrity for WP1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Any

from .schema import (
    ContractValidationError,
    EpisodeHashes,
    EpisodeSpec,
    GeneratedEpisode,
    LayoutTemplate,
    QueryFamily,
    SCHEMA_VERSION,
    Split,
)


_TOP_LEVEL_KEYS = {"hashes", "metadata", "token_ids"}
_HASH_KEYS = {
    "episode_sha256",
    "metadata_sha256",
    "semantic_signature_sha256",
    "token_sha256",
}
_METADATA_KEYS = {
    "answer_binding_key",
    "answer_position",
    "canonical_episode_signature",
    "dataset_seed",
    "episode_id",
    "fact_triple_keys",
    "generator_version",
    "query_family",
    "relation_pair",
    "roles",
    "schema_version",
    "source_block_ids",
    "source_commit",
    "split",
    "target_position",
    "template_id",
}
_ROLE_KEYS = {"d0", "d1", "d2", "d3", "m", "r1", "r2", "rd0", "rd2", "s", "t"}


def _normalize_json(value: Any, *, path: str = "$") -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        raise ContractValidationError(f"floats are not permitted in canonical JSON at {path}")
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractValidationError(
                    f"canonical JSON object keys must be strings at {path}"
                )
            result[key] = _normalize_json(item, path=f"{path}.{key}")
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            _normalize_json(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise ContractValidationError(
        f"unsupported canonical JSON value {type(value).__name__} at {path}"
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically: UTF-8, sorted keys, compact, no floats."""

    normalized = _normalize_json(value)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_line(value: Any) -> bytes:
    return canonical_json_bytes(value) + b"\n"


def sha256_hex(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def compute_episode_hashes(spec: EpisodeSpec) -> EpisodeHashes:
    metadata = spec.metadata_primitive
    token_ids = list(spec.token_ids)
    semantic = metadata["canonical_episode_signature"]
    return EpisodeHashes(
        token_sha256=sha256_hex(canonical_json_bytes(token_ids)),
        metadata_sha256=sha256_hex(canonical_json_bytes(metadata)),
        semantic_signature_sha256=sha256_hex(canonical_json_bytes(semantic)),
        episode_sha256=sha256_hex(
            canonical_json_bytes({"metadata": metadata, "token_ids": token_ids})
        ),
    )


def seal_episode(spec: EpisodeSpec) -> GeneratedEpisode:
    episode = GeneratedEpisode(spec=spec, hashes=compute_episode_hashes(spec))
    episode.validate_structure()
    return episode

def episode_primitive(episode: GeneratedEpisode) -> dict[str, Any]:
    episode.validate_structure()
    expected_hashes = compute_episode_hashes(episode.spec)
    if episode.hashes != expected_hashes:
        raise ContractValidationError("episode hash mismatch")
    return {
        "hashes": {
            "episode_sha256": episode.hashes.episode_sha256,
            "metadata_sha256": episode.hashes.metadata_sha256,
            "semantic_signature_sha256": episode.hashes.semantic_signature_sha256,
            "token_sha256": episode.hashes.token_sha256,
        },
        "metadata": episode.metadata_primitive,
        "token_ids": list(episode.token_ids),
    }


def serialize_episode(episode: GeneratedEpisode) -> bytes:
    return canonical_json_line(episode_primitive(episode))


def _require_exact_keys(value: object, expected: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractValidationError(f"{name} must be a JSON object")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ContractValidationError(
            f"{name} keys mismatch; missing={missing}, extra={extra}"
        )
    return value


def episode_from_primitive(value: object) -> GeneratedEpisode:
    top = _require_exact_keys(value, _TOP_LEVEL_KEYS, "episode")
    metadata = _require_exact_keys(top["metadata"], _METADATA_KEYS, "metadata")
    hashes = _require_exact_keys(top["hashes"], _HASH_KEYS, "hashes")
    roles = _require_exact_keys(metadata["roles"], _ROLE_KEYS, "roles")
    if metadata["schema_version"] != SCHEMA_VERSION:
        raise ContractValidationError("unsupported episode schema_version")
    try:
        spec = EpisodeSpec(
            source_commit=metadata["source_commit"],
            split=Split(metadata["split"]),
            dataset_seed=metadata["dataset_seed"],
            episode_id=metadata["episode_id"],
            template=LayoutTemplate(metadata["template_id"]),
            query_family=QueryFamily(metadata["query_family"]),
            s=roles["s"],
            m=roles["m"],
            t=roles["t"],
            d0=roles["d0"],
            d1=roles["d1"],
            d2=roles["d2"],
            d3=roles["d3"],
            r1=roles["r1"],
            r2=roles["r2"],
            rd0=roles["rd0"],
            rd2=roles["rd2"],
            generator_version=metadata["generator_version"],
        )
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, ContractValidationError):
            raise
        raise ContractValidationError("invalid episode enum or field type") from error

    supplied_tokens = top["token_ids"]
    if not isinstance(supplied_tokens, list) or tuple(supplied_tokens) != spec.token_ids:
        raise ContractValidationError("serialized token_ids do not match episode metadata")
    if metadata != spec.metadata_primitive:
        raise ContractValidationError("serialized metadata does not match derived metadata")
    try:
        supplied_hashes = EpisodeHashes(
            token_sha256=hashes["token_sha256"],
            metadata_sha256=hashes["metadata_sha256"],
            semantic_signature_sha256=hashes["semantic_signature_sha256"],
            episode_sha256=hashes["episode_sha256"],
        )
    except (TypeError, ValueError) as error:
        if isinstance(error, ContractValidationError):
            raise
        raise ContractValidationError("invalid hash fields") from error
    episode = GeneratedEpisode(spec=spec, hashes=supplied_hashes)
    if supplied_hashes != compute_episode_hashes(spec):
        raise ContractValidationError("serialized episode failed SHA-256 verification")
    episode.validate_structure()
    return episode


def deserialize_episode(data: bytes) -> GeneratedEpisode:
    if not isinstance(data, bytes):
        raise ContractValidationError("serialized episode must be bytes")
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise ContractValidationError("canonical episode JSONL must end in one LF")
    try:
        value = json.loads(data[:-1].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("invalid UTF-8 canonical episode JSONL") from error
    episode = episode_from_primitive(value)
    if serialize_episode(episode) != data:
        raise ContractValidationError("episode bytes are not canonical")
    return episode
