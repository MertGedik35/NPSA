from __future__ import annotations

import json

import pytest

from npsa.experiments.mreh_isolation.runner_config import THREAD_ENVIRONMENT
from npsa.experiments.mreh_isolation.runner_manifests import (
    build_arm_manifest,
    build_environment_manifest,
    deserialize_arm_manifest,
    deserialize_environment_manifest,
    registered_model_configuration,
    registered_optimizer_configuration,
    serialize_arm_manifest,
    serialize_environment_manifest,
)
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    REGISTERED_PAIRED_RUN_SEEDS,
)
from npsa.experiments.mreh_isolation.serialization import canonical_json_line


H64 = "a" * 64


def _environment() -> dict[str, object]:
    return {
        "backends": {"blas": "x", "mkl": "x", "onednn": "x", "openmp": "x"},
        "cpu": {
            "architecture": "x86_64",
            "features": ["x"],
            "model": "x",
            "vendor": "x",
        },
        "experiment_commit": "b" * 40,
        "git_dirty": False,
        "numpy": {"build": "x", "config_sha256": H64, "version": "x"},
        "os": {"machine": "x", "name": "x", "version": "x"},
        "python": {
            "executable_sha256": H64,
            "implementation": "CPython",
            "version": "x",
        },
        "runtime": {
            "deterministic_algorithms": True,
            "deterministic_debug_mode": "error",
            "device": "cpu",
            "dtype": "torch.float64",
            "environment": THREAD_ENVIRONMENT,
            "interop_threads": 1,
            "intraop_threads": 1,
            "locale": "C",
            "timezone": "UTC",
        },
        "schema": "npsa-g0-mreh-environment-v1",
        "torch": {"build": "x", "config_sha256": H64, "version": "x"},
    }


def _arm_payload() -> dict[str, object]:
    arms = []
    for arm in ("A", "B", "C"):
        arms.append(
            {
                "arm": arm,
                "forward_exercised_parameters": 90,
                "graph_edges": ["root->part"],
                "graph_nodes": ["root", "part"],
                "intervention": f"fixture-{arm}",
                "optimizer_parameters": 100,
                "stored_parameters": 100,
                "trainable_parameters": 100 if arm == "A" else 90,
            }
        )
    fingerprints = {
        arm: {
            "post_configuration_sha256": H64,
            "post_state_sha256": H64,
            "pre_configuration_sha256": H64,
            "pre_state_sha256": H64,
        }
        for arm in ("A", "B", "C")
    }
    return {
        "arms": arms,
        "paired_seeds": [
            {"fingerprints": fingerprints, "seed": seed}
            for seed in REGISTERED_PAIRED_RUN_SEEDS
        ],
        "registered_model_configuration": registered_model_configuration(),
        "registered_optimizer_configuration": registered_optimizer_configuration(),
        "schema": "npsa-g0-mreh-arm-manifest-v1",
        "wp3_commit": "c" * 40,
    }


def test_environment_manifest_round_trip_and_digest_corruption() -> None:
    manifest = build_environment_manifest(_environment())
    encoded = serialize_environment_manifest(manifest)
    assert deserialize_environment_manifest(encoded) == manifest
    value = json.loads(encoded)
    value["environment_sha256"] = "0" * 64
    with pytest.raises(ContractValidationError, match="SHA-256 mismatch"):
        deserialize_environment_manifest(canonical_json_line(value))


def test_arm_manifest_round_trip_requires_ordered_arms_and_all_seeds() -> None:
    manifest = build_arm_manifest(_arm_payload())
    encoded = serialize_arm_manifest(manifest)
    assert deserialize_arm_manifest(encoded) == manifest
    payload = _arm_payload()
    payload["arms"] = list(reversed(payload["arms"]))  # type: ignore[arg-type]
    with pytest.raises(ContractValidationError, match="order must be A/B/C"):
        build_arm_manifest(payload)
    payload = _arm_payload()
    payload["paired_seeds"] = payload["paired_seeds"][:-1]  # type: ignore[index]
    with pytest.raises(ContractValidationError, match="ten registered seeds"):
        build_arm_manifest(payload)


def test_arm_manifest_rejects_unknown_fields_and_negative_capacity() -> None:
    payload = _arm_payload()
    payload["outcome"] = 0.99
    with pytest.raises(ContractValidationError, match="keys mismatch"):
        build_arm_manifest(payload)
    payload = _arm_payload()
    payload["arms"][0]["stored_parameters"] = -1  # type: ignore[index]
    with pytest.raises(ContractValidationError, match="non-negative"):
        build_arm_manifest(payload)


@pytest.mark.parametrize("configuration", ["model", "optimizer"])
def test_arm_manifest_rejects_registered_configuration_drift(
    configuration: str,
) -> None:
    payload = _arm_payload()
    if configuration == "model":
        payload["registered_model_configuration"]["outcome"] = "leak"  # type: ignore[index]
    else:
        payload["registered_optimizer_configuration"]["lr"] = float(1.0).hex()  # type: ignore[index]
    with pytest.raises(ContractValidationError, match="configuration differs from WP3"):
        build_arm_manifest(payload)
