"""Safe, diagnostic-only step-600 checkpoint format for WP4."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import numpy as np
import torch

from .artifact_validation import (
    decode_canonical_json_line,
    normalized_relative_path,
    require_exact_keys,
    require_sha256,
)
from .runner_config import (
    ExecutionAuthorization,
    ExecutionMode,
    parse_encoder_version_value,
    require_authorization,
    validate_encoder_version_value,
)
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS
from .serialization import canonical_json_bytes, canonical_json_line, sha256_hex


CHECKPOINT_SCHEMA = "npsa-g0-mreh-checkpoint-v1"
MAX_CHECKPOINT_BYTES = 16 * 1024**3
_ALLOWED_DTYPES = {
    torch.float64: ("float64", np.dtype("<f8")),
    torch.float32: ("float32", np.dtype("<f4")),
    torch.int64: ("int64", np.dtype("<i8")),
    torch.bool: ("bool", np.dtype("?")),
}
_PAYLOAD_KEYS = {
    "arm",
    "completed_step",
    "encoder_version",
    "model_configuration_sha256",
    "model_state_sha256",
    "optimizer_configuration_sha256",
    "paired_run_seed",
    "result_id",
    "run_id",
    "schema",
    "tensors",
}
_ENVELOPE_KEYS = {"checkpoint_metadata_sha256", "payload"}
_TENSOR_KEYS = {
    "byte_count",
    "dtype",
    "name",
    "relative_path",
    "role",
    "sha256",
    "shape",
}


@dataclass(frozen=True, order=True)
class TensorDescriptor:
    name: str
    role: str
    dtype: str
    shape: tuple[int, ...]
    byte_count: int
    relative_path: str
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ContractValidationError("tensor name must be nonempty")
        if any(token in self.name for token in ("/", "\\", "..")):
            raise ContractValidationError("tensor name contains a prohibited path token")
        if not isinstance(self.role, str) or not self.role:
            raise ContractValidationError("tensor role must be nonempty")
        if self.dtype not in {value[0] for value in _ALLOWED_DTYPES.values()}:
            raise ContractValidationError("checkpoint tensor dtype is not allowed")
        if not isinstance(self.shape, tuple) or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 0
            for size in self.shape
        ):
            raise ContractValidationError("tensor shape is invalid")
        if isinstance(self.byte_count, bool) or not isinstance(self.byte_count, int):
            raise ContractValidationError("tensor byte_count must be an integer")
        itemsize = next(
            dtype.itemsize
            for name, dtype in _ALLOWED_DTYPES.values()
            if name == self.dtype
        )
        elements = 1
        for size in self.shape:
            elements *= size
        if self.byte_count != elements * itemsize:
            raise ContractValidationError("tensor byte_count does not match shape/dtype")
        normalized_relative_path("tensor relative_path", self.relative_path)
        if self.relative_path != f"tensors/{self.name}.bin":
            raise ContractValidationError(
                "tensor relative_path must be derived from its tensor name"
            )
        require_sha256("tensor sha256", self.sha256)

    def primitive(self) -> dict[str, Any]:
        return {
            "byte_count": self.byte_count,
            "dtype": self.dtype,
            "name": self.name,
            "relative_path": self.relative_path,
            "role": self.role,
            "sha256": self.sha256,
            "shape": list(self.shape),
        }


@dataclass(frozen=True)
class CheckpointMetadata:
    run_id: str
    result_id: str
    paired_run_seed: int
    arm: str
    encoder_version: str
    model_state_sha256: str
    model_configuration_sha256: str
    optimizer_configuration_sha256: str
    tensors: tuple[TensorDescriptor, ...]
    checkpoint_metadata_sha256: str
    completed_step: int = 600
    schema: str = CHECKPOINT_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ContractValidationError("checkpoint run_id must be nonempty")
        if not isinstance(self.result_id, str) or not self.result_id:
            raise ContractValidationError("checkpoint result_id must be nonempty")
        if self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
            raise ContractValidationError("checkpoint seed is not preregistered")
        if self.arm not in ("A", "B", "C"):
            raise ContractValidationError("checkpoint arm must be A, B, or C")
        if self.completed_step != 600:
            raise ContractValidationError("only step-600 diagnostic checkpoints are valid")
        validate_encoder_version_value(
            self.encoder_version,
            paired_run_seed=self.paired_run_seed,
            arm=self.arm,
            completed_updates=600,
        )
        for name in (
            "model_state_sha256",
            "model_configuration_sha256",
            "optimizer_configuration_sha256",
            "checkpoint_metadata_sha256",
        ):
            require_sha256(name, getattr(self, name))
        _, _, _, encoder_state_sha256 = parse_encoder_version_value(
            self.encoder_version
        )
        if encoder_state_sha256 != self.model_state_sha256:
            raise ContractValidationError(
                "checkpoint encoder version state does not match model state"
            )
        if self.schema != CHECKPOINT_SCHEMA:
            raise ContractValidationError("unsupported checkpoint schema")
        if not self.tensors or self.tensors != tuple(sorted(self.tensors)):
            raise ContractValidationError("checkpoint tensor descriptors must be sorted")
        if len({item.name for item in self.tensors}) != len(self.tensors):
            raise ContractValidationError("checkpoint tensor names must be unique")
        if len({item.relative_path for item in self.tensors}) != len(self.tensors):
            raise ContractValidationError("checkpoint tensor paths must be unique")
        if sum(item.byte_count for item in self.tensors) > MAX_CHECKPOINT_BYTES:
            raise ContractValidationError("checkpoint exceeds the 16 GiB byte limit")
        expected = sha256_hex(canonical_json_bytes(self.payload()))
        if self.checkpoint_metadata_sha256 != expected:
            raise ContractValidationError("checkpoint metadata SHA-256 mismatch")

    def payload(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "completed_step": self.completed_step,
            "encoder_version": self.encoder_version,
            "model_configuration_sha256": self.model_configuration_sha256,
            "model_state_sha256": self.model_state_sha256,
            "optimizer_configuration_sha256": self.optimizer_configuration_sha256,
            "paired_run_seed": self.paired_run_seed,
            "result_id": self.result_id,
            "run_id": self.run_id,
            "schema": self.schema,
            "tensors": [item.primitive() for item in self.tensors],
        }

    def envelope(self) -> dict[str, Any]:
        return {
            "checkpoint_metadata_sha256": self.checkpoint_metadata_sha256,
            "payload": self.payload(),
        }


@dataclass(frozen=True)
class EncodedCheckpoint:
    metadata: CheckpointMetadata
    metadata_bytes: bytes
    tensor_bytes: dict[str, bytes]


def _tensor_bytes(tensor: torch.Tensor) -> tuple[str, bytes]:
    value = tensor.detach().cpu().contiguous()
    if value.dtype not in _ALLOWED_DTYPES:
        raise ContractValidationError("checkpoint tensor dtype is not allowed")
    name, numpy_dtype = _ALLOWED_DTYPES[value.dtype]
    array = value.numpy().astype(numpy_dtype, copy=False)
    return name, array.tobytes(order="C")


def encode_diagnostic_checkpoint(
    *,
    authorization: ExecutionAuthorization,
    run_id: str,
    result_id: str,
    paired_run_seed: int,
    arm: str,
    encoder_version: str,
    model_state_sha256: str,
    model_configuration_sha256: str,
    optimizer_configuration_sha256: str,
    tensors: Mapping[str, tuple[str, torch.Tensor]],
) -> EncodedCheckpoint:
    require_authorization(authorization.mode, authorization)
    if authorization.mode is ExecutionMode.SYNTHETIC and not (
        run_id.startswith("synthetic/") and result_id.startswith("synthetic/")
    ):
        raise PermissionError("synthetic checkpoints must use synthetic identities")
    if authorization.mode is ExecutionMode.PREFLIGHT:
        raise PermissionError("preflight mode cannot produce a step-600 checkpoint")
    descriptors: list[TensorDescriptor] = []
    files: dict[str, bytes] = {}
    for name, (role, tensor) in sorted(tensors.items()):
        dtype, raw = _tensor_bytes(tensor)
        relative_path = f"tensors/{name}.bin"
        descriptor = TensorDescriptor(
            name=name,
            role=role,
            dtype=dtype,
            shape=tuple(tensor.shape),
            byte_count=len(raw),
            relative_path=relative_path,
            sha256=sha256_hex(raw),
        )
        descriptors.append(descriptor)
        files[relative_path] = raw
    provisional_payload = {
        "arm": arm,
        "completed_step": 600,
        "encoder_version": encoder_version,
        "model_configuration_sha256": model_configuration_sha256,
        "model_state_sha256": model_state_sha256,
        "optimizer_configuration_sha256": optimizer_configuration_sha256,
        "paired_run_seed": paired_run_seed,
        "result_id": result_id,
        "run_id": run_id,
        "schema": CHECKPOINT_SCHEMA,
        "tensors": [item.primitive() for item in descriptors],
    }
    metadata = CheckpointMetadata(
        run_id=run_id,
        result_id=result_id,
        paired_run_seed=paired_run_seed,
        arm=arm,
        encoder_version=encoder_version,
        model_state_sha256=model_state_sha256,
        model_configuration_sha256=model_configuration_sha256,
        optimizer_configuration_sha256=optimizer_configuration_sha256,
        tensors=tuple(descriptors),
        checkpoint_metadata_sha256=sha256_hex(
            canonical_json_bytes(provisional_payload)
        ),
    )
    return EncodedCheckpoint(
        metadata=metadata,
        metadata_bytes=canonical_json_line(metadata.envelope()),
        tensor_bytes=files,
    )


def deserialize_checkpoint_metadata(data: bytes) -> CheckpointMetadata:
    envelope = require_exact_keys(
        "checkpoint envelope",
        decode_canonical_json_line(data, name="checkpoint metadata"),
        _ENVELOPE_KEYS,
    )
    payload = require_exact_keys("checkpoint payload", envelope["payload"], _PAYLOAD_KEYS)
    raw_tensors = payload["tensors"]
    if not isinstance(raw_tensors, list):
        raise ContractValidationError("checkpoint tensors must be a list")
    descriptors = []
    for value in raw_tensors:
        item = require_exact_keys("tensor descriptor", value, _TENSOR_KEYS)
        shape = item["shape"]
        if not isinstance(shape, list):
            raise ContractValidationError("tensor shape must be a list")
        descriptors.append(
            TensorDescriptor(
                name=item["name"],
                role=item["role"],
                dtype=item["dtype"],
                shape=tuple(shape),
                byte_count=item["byte_count"],
                relative_path=item["relative_path"],
                sha256=item["sha256"],
            )
        )
    metadata = CheckpointMetadata(
        run_id=payload["run_id"],
        result_id=payload["result_id"],
        paired_run_seed=payload["paired_run_seed"],
        arm=payload["arm"],
        encoder_version=payload["encoder_version"],
        model_state_sha256=payload["model_state_sha256"],
        model_configuration_sha256=payload["model_configuration_sha256"],
        optimizer_configuration_sha256=payload["optimizer_configuration_sha256"],
        tensors=tuple(descriptors),
        checkpoint_metadata_sha256=envelope["checkpoint_metadata_sha256"],
        completed_step=payload["completed_step"],
        schema=payload["schema"],
    )
    if canonical_json_line(metadata.envelope()) != data:
        raise ContractValidationError("checkpoint metadata bytes are not canonical")
    return metadata


def validate_checkpoint_bundle(
    *,
    root: Path,
    metadata_bytes: bytes,
    allowlist: Mapping[str, tuple[str, str, tuple[int, ...]]],
    max_total_bytes: int = MAX_CHECKPOINT_BYTES,
) -> CheckpointMetadata:
    """Validate metadata and exact children without allocating tensors."""

    metadata = deserialize_checkpoint_metadata(metadata_bytes)
    if set(allowlist) != {item.name for item in metadata.tensors}:
        raise ContractValidationError("checkpoint tensor allowlist mismatch")
    total = sum(item.byte_count for item in metadata.tensors)
    if total > max_total_bytes:
        raise ContractValidationError("checkpoint exceeds configured byte limit")
    root = root.resolve()
    metadata_path = root / "metadata.json"
    if not metadata_path.is_file() or metadata_path.read_bytes() != metadata_bytes:
        raise ContractValidationError(
            "checkpoint metadata bytes do not match bundle metadata.json"
        )
    expected_files = {"metadata.json"}
    for descriptor in metadata.tensors:
        expected = allowlist[descriptor.name]
        if (descriptor.role, descriptor.dtype, descriptor.shape) != expected:
            raise ContractValidationError("checkpoint tensor descriptor violates allowlist")
        path = root.joinpath(*PurePosixPath(descriptor.relative_path).parts)
        resolved = path.resolve()
        if root not in resolved.parents:
            raise ContractValidationError("checkpoint tensor path escapes root")
        if not resolved.is_file():
            raise ContractValidationError("checkpoint tensor child is missing")
        if resolved.stat().st_size != descriptor.byte_count:
            raise ContractValidationError("checkpoint tensor byte count mismatch")
        with resolved.open("rb") as handle:
            digest = sha256_hex(handle.read())
        if digest != descriptor.sha256:
            raise ContractValidationError("checkpoint tensor SHA-256 mismatch")
        expected_files.add(descriptor.relative_path)
    actual_files = {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    }
    if actual_files != expected_files:
        raise ContractValidationError("checkpoint file count/path set mismatch")
    return metadata


__all__ = [
    "CHECKPOINT_SCHEMA",
    "CheckpointMetadata",
    "EncodedCheckpoint",
    "MAX_CHECKPOINT_BYTES",
    "TensorDescriptor",
    "deserialize_checkpoint_metadata",
    "encode_diagnostic_checkpoint",
    "validate_checkpoint_bundle",
]
