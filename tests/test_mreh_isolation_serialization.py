from __future__ import annotations

import json

import pytest

from npsa.experiments.mreh_isolation import (
    ContractValidationError,
    canonical_json_bytes,
    deserialize_episode,
    serialize_episode,
)

from mreh_isolation_helpers import sealed_episode


def test_canonical_json_is_sorted_compact_utf8_and_rejects_floats() -> None:
    assert canonical_json_bytes({"z": [2, 1], "a": "ğ"}) == (
        b'{"a":"\xc4\x9f","z":[2,1]}'
    )
    with pytest.raises(ContractValidationError, match="floats are not permitted"):
        canonical_json_bytes({"value": 1.0})
    with pytest.raises(ContractValidationError, match="keys must be strings"):
        canonical_json_bytes({1: "bad"})


def test_episode_serialization_round_trip_is_byte_exact() -> None:
    episode = sealed_episode()
    encoded = serialize_episode(episode)
    assert encoded.endswith(b"\n")
    assert b" " not in encoded
    decoded = deserialize_episode(encoded)
    assert decoded == episode
    assert serialize_episode(decoded) == encoded


def test_episode_hashes_are_stable_known_fixture() -> None:
    episode = sealed_episode()
    assert episode.hashes.token_sha256 == (
        "bce4850f8b932640f598ca128c5eaef02c686d844e1033d47b177efa0be575b7"
    )
    assert episode.hashes.metadata_sha256 == (
        "a662efe5453216692f37bdbaa53b883657c66f383c0cb3f31743ca0cbc1c8280"
    )
    assert episode.hashes.semantic_signature_sha256 == (
        "0eff11b43db25255ee44f3eb64388622546256c43d33ce8580a0e62b1828be7d"
    )
    assert episode.hashes.episode_sha256 == (
        "1e83d815264cd29cc613e5fea72bb41f2a4beb6a47b2ecf7421fc93d72881109"
    )


def test_token_or_hash_mutation_fails_closed() -> None:
    encoded = serialize_episode(sealed_episode())
    value = json.loads(encoded)
    value["token_ids"][21] = 65
    mutated_tokens = canonical_json_bytes(value) + b"\n"
    with pytest.raises(ContractValidationError, match="token_ids do not match"):
        deserialize_episode(mutated_tokens)

    value = json.loads(encoded)
    value["hashes"]["episode_sha256"] = "0" * 64
    mutated_hash = canonical_json_bytes(value) + b"\n"
    with pytest.raises(ContractValidationError, match="SHA-256 verification"):
        deserialize_episode(mutated_hash)


def test_noncanonical_or_malformed_episode_bytes_are_rejected() -> None:
    encoded = serialize_episode(sealed_episode())
    with pytest.raises(ContractValidationError, match="end in one LF"):
        deserialize_episode(encoded.rstrip(b"\n"))
    with pytest.raises(ContractValidationError, match="not canonical"):
        deserialize_episode(encoded.replace(b'"hashes":', b'"hashes" :', 1))
    with pytest.raises(ContractValidationError, match="keys mismatch"):
        value = json.loads(encoded)
        value["unexpected"] = 1
        deserialize_episode(canonical_json_bytes(value) + b"\n")

def test_run_provenance_is_rejected_from_dataset_metadata() -> None:
    value = json.loads(serialize_episode(sealed_episode()))
    value["metadata"]["paired_run_seed"] = 101
    with pytest.raises(ContractValidationError, match="metadata keys mismatch"):
        deserialize_episode(canonical_json_bytes(value) + b"\n")
