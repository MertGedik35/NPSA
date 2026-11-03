"""Exact environment and arm manifests for the WP4 runner."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping

from .arms import (
    ArmName,
    build_registered_reference,
    construct_registered_arms,
    model_configuration_payload,
)
from .artifact_validation import (
    decode_canonical_json_line,
    require_exact_keys,
    require_git_sha,
    require_sha256,
)
from .runner_config import ENVIRONMENT_SCHEMA, validate_environment_payload
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS
from .serialization import canonical_json_bytes, canonical_json_line, sha256_hex


ARM_MANIFEST_SCHEMA = "npsa-g0-mreh-arm-manifest-v1"
_ENV_ENVELOPE_KEYS = {"environment_sha256", "payload"}
_ARM_ENVELOPE_KEYS = {"arm_manifest_sha256", "payload"}
_ARM_PAYLOAD_KEYS = {
    "arms",
    "paired_seeds",
    "registered_model_configuration",
    "registered_optimizer_configuration",
    "schema",
    "wp3_commit",
}
_ARM_KEYS = {
    "arm",
    "forward_exercised_parameters",
    "graph_edges",
    "graph_nodes",
    "intervention",
    "optimizer_parameters",
    "stored_parameters",
    "trainable_parameters",
}
_SEED_KEYS = {"fingerprints", "seed"}
_FINGERPRINT_KEYS = {
    "post_configuration_sha256",
    "post_state_sha256",
    "pre_configuration_sha256",
    "pre_state_sha256",
}


def _hex_floats(value: Any) -> Any:
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, Mapping):
        return {str(key): _hex_floats(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_hex_floats(item) for item in value]
    return value


@lru_cache(maxsize=1)
def _registered_model_configuration() -> dict[str, Any]:
    return _hex_floats(
        model_configuration_payload(
            build_registered_reference(REGISTERED_PAIRED_RUN_SEEDS[0])
        )
    )


def registered_model_configuration() -> dict[str, Any]:
    """Return the exact outcome-free WP3 reference configuration."""

    return deepcopy(_registered_model_configuration())


def registered_optimizer_configuration() -> dict[str, Any]:
    """Return the exact reviewed Adam configuration in canonical JSON form."""

    return {
        "amsgrad": False,
        "betas": [float(0.9).hex(), float(0.999).hex()],
        "capturable": False,
        "differentiable": False,
        "eps": float(1.0e-8).hex(),
        "foreach": None,
        "fused": None,
        "lr": float(0.005).hex(),
        "maximize": False,
        "weight_decay": float(0.0).hex(),
    }


@lru_cache(maxsize=1)
def _registered_arm_descriptors() -> tuple[dict[str, Any], ...]:
    bundle = construct_registered_arms(REGISTERED_PAIRED_RUN_SEEDS[0])
    interventions = {
        ArmName.FULL: "full",
        ArmName.GRAPH_OUTPUT_DISABLED: "graph_output_disabled",
        ArmName.RELATION_EDGES_DISABLED: "relation_edges_disabled",
    }
    trainable = {
        ArmName.FULL: 6374,
        ArmName.GRAPH_OUTPUT_DISABLED: 6230,
        ArmName.RELATION_EDGES_DISABLED: 6374,
    }
    descriptors = []
    for name in ArmName:
        configuration = model_configuration_payload(bundle.arm(name).model)
        descriptors.append(
            {
                "arm": name.value,
                "forward_exercised_parameters": 6374,
                "graph_edges": _hex_floats(configuration["edges"]),
                "graph_nodes": _hex_floats(configuration["nodes"]),
                "intervention": interventions[name],
                "optimizer_parameters": 6374,
                "stored_parameters": 6374,
                "trainable_parameters": trainable[name],
            }
        )
    return tuple(descriptors)


def registered_arm_descriptors() -> list[dict[str, Any]]:
    """Return exact outcome-free WP3 A/B/C graph and capacity descriptors."""

    return deepcopy(list(_registered_arm_descriptors()))


@dataclass(frozen=True)
class EnvironmentManifest:
    payload: dict[str, Any]
    environment_sha256: str

    def __post_init__(self) -> None:
        digest = validate_environment_payload(self.payload)
        require_sha256("environment_sha256", self.environment_sha256)
        if digest != self.environment_sha256:
            raise ContractValidationError("environment SHA-256 mismatch")

    def envelope(self) -> dict[str, Any]:
        return {"environment_sha256": self.environment_sha256, "payload": self.payload}


def build_environment_manifest(payload: Mapping[str, Any]) -> EnvironmentManifest:
    canonical_payload = dict(payload)
    return EnvironmentManifest(
        payload=canonical_payload,
        environment_sha256=validate_environment_payload(canonical_payload),
    )


def serialize_environment_manifest(manifest: EnvironmentManifest) -> bytes:
    manifest.__post_init__()
    return canonical_json_line(manifest.envelope())


def deserialize_environment_manifest(data: bytes) -> EnvironmentManifest:
    envelope = require_exact_keys(
        "environment envelope",
        decode_canonical_json_line(data, name="environment manifest"),
        _ENV_ENVELOPE_KEYS,
    )
    payload = envelope["payload"]
    if not isinstance(payload, dict) or payload.get("schema") != ENVIRONMENT_SCHEMA:
        raise ContractValidationError("environment payload/schema is invalid")
    manifest = EnvironmentManifest(
        payload=payload,
        environment_sha256=envelope["environment_sha256"],
    )
    if serialize_environment_manifest(manifest) != data:
        raise ContractValidationError("environment manifest bytes are not canonical")
    return manifest


def validate_arm_manifest_payload(payload: Mapping[str, Any]) -> str:
    item = require_exact_keys("arm manifest payload", payload, _ARM_PAYLOAD_KEYS)
    if item["schema"] != ARM_MANIFEST_SCHEMA:
        raise ContractValidationError("unsupported arm manifest schema")
    require_git_sha("wp3_commit", item["wp3_commit"])
    model_configuration = item["registered_model_configuration"]
    if not isinstance(model_configuration, dict):
        raise ContractValidationError("registered_model_configuration must be an object")
    if model_configuration != _registered_model_configuration():
        raise ContractValidationError("registered model configuration differs from WP3")
    optimizer_configuration = item["registered_optimizer_configuration"]
    if not isinstance(optimizer_configuration, dict):
        raise ContractValidationError("registered_optimizer_configuration must be an object")
    if optimizer_configuration != registered_optimizer_configuration():
        raise ContractValidationError("registered optimizer configuration differs from WP3")
    arms = item["arms"]
    if not isinstance(arms, list) or len(arms) != 3:
        raise ContractValidationError("arm manifest must contain exactly A/B/C")
    normalized_arms = [
        require_exact_keys(f"arm descriptor {index}", arm, _ARM_KEYS)
        for index, arm in enumerate(arms)
    ]
    if [arm["arm"] for arm in normalized_arms] != ["A", "B", "C"]:
        raise ContractValidationError("arm manifest order must be A/B/C")
    if normalized_arms != list(_registered_arm_descriptors()):
        raise ContractValidationError("arm descriptors differ from registered WP3 arms")
    paired = item["paired_seeds"]
    if not isinstance(paired, list) or [
        value.get("seed") if isinstance(value, dict) else None for value in paired
    ] != list(REGISTERED_PAIRED_RUN_SEEDS):
        raise ContractValidationError("paired_seeds must follow the ten registered seeds")
    for value in paired:
        seed_item = require_exact_keys("paired-seed descriptor", value, _SEED_KEYS)
        fingerprints = seed_item["fingerprints"]
        if not isinstance(fingerprints, dict) or list(fingerprints) != ["A", "B", "C"]:
            raise ContractValidationError("fingerprints must contain ordered A/B/C entries")
        for arm in ("A", "B", "C"):
            fingerprint = require_exact_keys(
                f"fingerprint {arm}", fingerprints[arm], _FINGERPRINT_KEYS
            )
            for name, digest in fingerprint.items():
                require_sha256(name, digest)
    return sha256_hex(canonical_json_bytes(dict(payload)))


@dataclass(frozen=True)
class ArmManifest:
    payload: dict[str, Any]
    arm_manifest_sha256: str

    def __post_init__(self) -> None:
        digest = validate_arm_manifest_payload(self.payload)
        require_sha256("arm_manifest_sha256", self.arm_manifest_sha256)
        if digest != self.arm_manifest_sha256:
            raise ContractValidationError("arm manifest SHA-256 mismatch")

    def envelope(self) -> dict[str, Any]:
        return {"arm_manifest_sha256": self.arm_manifest_sha256, "payload": self.payload}


def build_arm_manifest(payload: Mapping[str, Any]) -> ArmManifest:
    canonical_payload = dict(payload)
    return ArmManifest(
        payload=canonical_payload,
        arm_manifest_sha256=validate_arm_manifest_payload(canonical_payload),
    )


def serialize_arm_manifest(manifest: ArmManifest) -> bytes:
    manifest.__post_init__()
    return canonical_json_line(manifest.envelope())


def deserialize_arm_manifest(data: bytes) -> ArmManifest:
    envelope = require_exact_keys(
        "arm manifest envelope",
        decode_canonical_json_line(data, name="arm manifest"),
        _ARM_ENVELOPE_KEYS,
    )
    payload = envelope["payload"]
    if not isinstance(payload, dict):
        raise ContractValidationError("arm manifest payload must be an object")
    manifest = ArmManifest(
        payload=payload,
        arm_manifest_sha256=envelope["arm_manifest_sha256"],
    )
    if serialize_arm_manifest(manifest) != data:
        raise ContractValidationError("arm manifest bytes are not canonical")
    return manifest


__all__ = [
    "ARM_MANIFEST_SCHEMA",
    "ArmManifest",
    "EnvironmentManifest",
    "build_arm_manifest",
    "build_environment_manifest",
    "deserialize_arm_manifest",
    "deserialize_environment_manifest",
    "registered_model_configuration",
    "registered_optimizer_configuration",
    "registered_arm_descriptors",
    "serialize_arm_manifest",
    "serialize_environment_manifest",
    "validate_arm_manifest_payload",
]
