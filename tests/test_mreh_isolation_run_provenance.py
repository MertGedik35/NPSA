from __future__ import annotations

import json

import pytest

from npsa.experiments.mreh_isolation import (
    REGISTERED_ARMS,
    REGISTERED_PAIRED_RUN_SEEDS,
    ContractValidationError,
    build_fixture_manifest,
    build_result_checksum_manifest,
    build_run_manifest,
    canonical_json_bytes,
    deserialize_result_checksum_manifest,
    deserialize_run_manifest,
    serialize_fixture_manifest,
    serialize_result_checksum_manifest,
    serialize_run_manifest,
    sha256_hex,
)

from mreh_isolation_helpers import sealed_episode


def _run_manifest(*, seed: int = 101, arm: str = "A"):
    dataset = build_fixture_manifest((sealed_episode(),))
    return build_run_manifest(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        paired_run_seed=seed,
        arm_id=arm,
        execution_environment={"device": "cpu", "python": "3.13.5"},
        training_configuration={"dtype": "float64", "steps": 600},
        run_id=f"run-{seed}-{arm}",
        result_id=f"result-{seed}-{arm}",
    )


def test_all_registered_seeds_and_arms_share_one_dataset_identity() -> None:
    dataset = build_fixture_manifest((sealed_episode(),))
    dataset_bytes = serialize_fixture_manifest(dataset)
    assert b"paired_run_seed" not in dataset_bytes
    assert b"arm_id" not in dataset_bytes
    run_hashes: set[str] = set()

    for seed in REGISTERED_PAIRED_RUN_SEEDS:
        for arm in REGISTERED_ARMS:
            run = build_run_manifest(
                dataset_manifest_sha256=dataset.dataset_manifest_sha256,
                paired_run_seed=seed,
                arm_id=arm,
                execution_environment={"device": "cpu"},
                training_configuration={"dtype": "float64", "steps": 600},
                run_id=f"run-{seed}-{arm}",
                result_id=f"result-{seed}-{arm}",
            )
            assert run.dataset_manifest_sha256 == dataset.dataset_manifest_sha256
            assert serialize_fixture_manifest(dataset) == dataset_bytes
            run_hashes.add(run.run_manifest_sha256)

    assert len(run_hashes) == len(REGISTERED_PAIRED_RUN_SEEDS) * len(REGISTERED_ARMS)


def test_run_manifest_self_digest_is_outside_its_payload() -> None:
    manifest = _run_manifest()
    payload = manifest.payload_without_hash()
    assert "run_manifest_sha256" not in payload
    assert manifest.run_manifest_sha256 == sha256_hex(canonical_json_bytes(payload))

    encoded = serialize_run_manifest(manifest)
    assert deserialize_run_manifest(encoded) == manifest
    assert serialize_run_manifest(deserialize_run_manifest(encoded)) == encoded


def test_run_manifest_hash_changes_without_changing_dataset_identity() -> None:
    dataset = build_fixture_manifest((sealed_episode(),))
    dataset_bytes = serialize_fixture_manifest(dataset)
    first = _run_manifest(seed=101, arm="A")
    second = _run_manifest(seed=1009, arm="C")

    assert first.dataset_manifest_sha256 == second.dataset_manifest_sha256
    assert first.run_manifest_sha256 != second.run_manifest_sha256
    assert serialize_fixture_manifest(dataset) == dataset_bytes


def test_run_manifest_rejects_invalid_or_corrupt_provenance() -> None:
    dataset = build_fixture_manifest((sealed_episode(),))
    common = {
        "dataset_manifest_sha256": dataset.dataset_manifest_sha256,
        "execution_environment": {"device": "cpu"},
        "training_configuration": {"steps": 600},
        "run_id": "run",
        "result_id": "result",
    }
    with pytest.raises(ContractValidationError, match="not preregistered"):
        build_run_manifest(**common, paired_run_seed=102, arm_id="A")
    with pytest.raises(ContractValidationError, match="A, B, or C"):
        build_run_manifest(**common, paired_run_seed=101, arm_id="D")
    with pytest.raises(ContractValidationError, match="must equal"):
        build_run_manifest(
            **common,
            paired_run_seed=101,
            model_initialization_seed=211,
            arm_id="A",
        )

    value = json.loads(serialize_run_manifest(_run_manifest()))
    value["run_manifest_sha256"] = "0" * 64
    with pytest.raises(ContractValidationError, match="SHA-256 mismatch"):
        deserialize_run_manifest(canonical_json_bytes(value) + b"\n")


def test_result_checksum_uses_exact_artifact_bytes_and_no_self_hash() -> None:
    run = _run_manifest()
    artifacts = {
        "metrics.jsonl": b'{"step":1}\n',
        "predictions/unseen_binding.jsonl": b'{"prediction":18}\n',
    }
    manifest = build_result_checksum_manifest(
        run_manifest_sha256=run.run_manifest_sha256,
        artifact_bytes=artifacts,
    )
    payload = manifest.payload_without_hash()

    assert "checksum_manifest_sha256" not in payload
    assert manifest.checksum_manifest_sha256 == sha256_hex(canonical_json_bytes(payload))
    assert manifest.artifacts[0].sha256 == sha256_hex(artifacts["metrics.jsonl"])
    without_lf = build_result_checksum_manifest(
        run_manifest_sha256=run.run_manifest_sha256,
        artifact_bytes={"metrics.jsonl": b'{"step":1}'},
    )
    assert without_lf.artifacts[0].sha256 != manifest.artifacts[0].sha256

    encoded = serialize_result_checksum_manifest(manifest)
    assert deserialize_result_checksum_manifest(encoded) == manifest


@pytest.mark.parametrize(
    "path",
    [
        "checksum_manifest.json",
        "checksum_manifest.sha256",
        "run_manifest.json",
        "runs/101/A/run_manifest.json",
        "runs/101/A/checksum_manifest.sha256",
        "../metrics.jsonl",
        "/absolute/metrics.jsonl",
    ],
)
def test_result_checksum_rejects_self_or_unsafe_paths(path: str) -> None:
    with pytest.raises(ContractValidationError):
        build_result_checksum_manifest(
            run_manifest_sha256=_run_manifest().run_manifest_sha256,
            artifact_bytes={path: b"fixture"},
        )
