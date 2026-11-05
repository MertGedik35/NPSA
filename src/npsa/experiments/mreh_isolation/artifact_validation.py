"""Fail-closed canonical parsing and atomic publication for WP4 artifacts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any

from .schema import ContractValidationError
from .serialization import canonical_json_bytes, canonical_json_line, sha256_hex


SHA256_RE = re.compile(r"[0-9a-f]{64}")
GIT_SHA_RE = re.compile(r"[0-9a-f]{40}")
QUARANTINE_INVENTORY_SCHEMA = "npsa-g0-mreh-quarantine-inventory-v1"


def require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise ContractValidationError(f"{name} must be lowercase SHA-256 hex")
    return value


def require_git_sha(name: str, value: object) -> str:
    if not isinstance(value, str) or GIT_SHA_RE.fullmatch(value) is None:
        raise ContractValidationError(f"{name} must be a lowercase 40-character Git SHA")
    return value


def require_exact_keys(
    name: str, value: object, expected: set[str] | frozenset[str]
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractValidationError(f"{name} must be a JSON object")
    actual = set(value)
    if actual != set(expected):
        raise ContractValidationError(
            f"{name} keys mismatch; "
            f"missing={sorted(set(expected) - actual)}, "
            f"extra={sorted(actual - set(expected))}"
        )
    return value


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractValidationError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def decode_canonical_json(data: bytes, *, name: str) -> object:
    """Decode one canonical JSON payload without a line terminator."""

    if not isinstance(data, bytes):
        raise ContractValidationError(f"{name} must be bytes")
    if not data or data.endswith((b"\n", b"\r")) or b"\r" in data:
        raise ContractValidationError(f"{name} must be canonical JSON without CR/LF")
    try:
        value = json.loads(
            data.decode("utf-8", errors="strict"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ContractValidationError(f"non-finite JSON token {token!r} is prohibited")
            ),
        )
    except ContractValidationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(f"invalid UTF-8 canonical {name}") from error
    try:
        canonical = canonical_json_bytes(value)
    except ContractValidationError:
        raise
    if canonical != data:
        raise ContractValidationError(f"{name} bytes are not canonical")
    return value


def decode_canonical_json_line(data: bytes, *, name: str) -> object:
    """Decode one canonical JSONL record with exactly one LF."""

    if not isinstance(data, bytes):
        raise ContractValidationError(f"{name} must be bytes")
    if not data.endswith(b"\n") or data.endswith(b"\n\n") or b"\r" in data:
        raise ContractValidationError(f"{name} must end in exactly one LF")
    value = decode_canonical_json(data[:-1], name=name)
    if canonical_json_line(value) != data:
        raise ContractValidationError(f"{name} bytes are not canonical")
    return value


def finite_float64_hex(value: float) -> str:
    if isinstance(value, bool) or not isinstance(value, float) or not math.isfinite(value):
        raise ContractValidationError("value must be a finite Python float")
    return value.hex()


def parse_float64_hex(name: str, value: object) -> float:
    if not isinstance(value, str) or value.lower() != value:
        raise ContractValidationError(f"{name} must be a lowercase float64 hex string")
    try:
        decoded = float.fromhex(value)
    except ValueError as error:
        raise ContractValidationError(f"{name} is not a float64 hex string") from error
    if not math.isfinite(decoded) or decoded.hex() != value:
        raise ContractValidationError(f"{name} is not canonical finite float64 hex")
    return decoded


def normalized_relative_path(name: str, value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ContractValidationError(f"{name} must be a normalized relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value:
        raise ContractValidationError(f"{name} must be a normalized relative POSIX path")
    return value


@dataclass(frozen=True)
class PublicationResult:
    final_directory: Path
    artifact_sha256: dict[str, str]


class PublicationInterrupted(RuntimeError):
    """Synthetic/infrastructure interruption after child publication."""


def _write_exact_file(path: Path, data: bytes) -> None:
    if not isinstance(data, bytes):
        raise ContractValidationError("artifact content must be exact bytes")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _quarantine_inventory(
    *, directory: Path, publication_identity: str
) -> tuple[bytes, str]:
    files = []
    for path in sorted(
        (item for item in directory.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(directory).as_posix(),
    ):
        data = path.read_bytes()
        files.append(
            {
                "byte_count": len(data),
                "relative_path": path.relative_to(directory).as_posix(),
                "sha256": sha256_hex(data),
            }
        )
    payload = {
        "files": files,
        "publication_identity": publication_identity,
        "schema": QUARANTINE_INVENTORY_SCHEMA,
    }
    digest = sha256_hex(canonical_json_bytes(payload))
    return (
        canonical_json_line(
            {"payload": payload, "quarantine_inventory_sha256": digest}
        ),
        digest,
    )


def atomic_publish_directory(
    *,
    root: Path,
    relative_directory: str,
    child_artifacts: Mapping[str, bytes],
    final_manifest_name: str,
    final_manifest_bytes: bytes,
    validate: Callable[[Path], None] | None = None,
    inject_interruption: bool = False,
    release_reservation_on_failure: bool = False,
) -> PublicationResult:
    """Publish an immutable bundle with the final manifest written last.

    The temporary directory and final destination are siblings on one
    filesystem. On failure, the unedited staging directory is atomically moved
    into ``.quarantine``. There is deliberately no resume API.

    Scientific WP4 identities retain the reservation after interruption by
    default (``release_reservation_on_failure=False``). Prospective software
    fixtures may set ``release_reservation_on_failure=True`` so a failed
    attempt does not permanently lock the same relative path.
    """

    relative_directory = normalized_relative_path(
        "relative_directory", relative_directory
    )
    final_manifest_name = normalized_relative_path(
        "final_manifest_name", final_manifest_name
    )
    if "/" in final_manifest_name:
        raise ContractValidationError("final manifest must be a top-level file")
    normalized_children: dict[str, bytes] = {}
    for path, data in child_artifacts.items():
        normalized = normalized_relative_path("artifact path", path)
        if normalized == final_manifest_name:
            raise ContractValidationError("final manifest cannot be a child artifact")
        if normalized in normalized_children:
            raise ContractValidationError("artifact paths must be unique")
        if not isinstance(data, bytes):
            raise ContractValidationError("artifact content must be exact bytes")
        normalized_children[normalized] = data

    root = root.resolve()
    relative = PurePosixPath(relative_directory)
    if relative.parts[0] in {
        ".quarantine",
        ".quarantine-inventories",
        ".reservations",
    }:
        raise ContractValidationError("publication path uses a reserved namespace")
    final_directory = root.joinpath(*relative.parts)
    final_directory.parent.mkdir(parents=True, exist_ok=True)
    if final_directory.exists():
        raise FileExistsError(f"publication target already exists: {final_directory}")
    reservation_root = root / ".reservations"
    reservation_root.mkdir(parents=True, exist_ok=True)
    reservation_key = sha256_hex(relative_directory.encode("utf-8"))
    reservation_path = reservation_root / f"{reservation_key}.json"
    _write_exact_file(
        reservation_path,
        canonical_json_line(
            {
                "publication_identity": relative_directory,
                "schema": "npsa-g0-mreh-publication-reservation-v1",
            }
        ),
    )

    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{final_directory.name}.partial-",
            dir=final_directory.parent,
        )
    )
    try:
        for path in sorted(normalized_children):
            child_path = staging.joinpath(*PurePosixPath(path).parts)
            if staging not in child_path.resolve().parents:
                raise ContractValidationError("artifact path escapes staging directory")
            _write_exact_file(child_path, normalized_children[path])
        if inject_interruption:
            raise PublicationInterrupted("injected interruption before final manifest")
        _write_exact_file(staging / final_manifest_name, final_manifest_bytes)
        if validate is not None:
            validate(staging)
        os.replace(staging, final_directory)
    except BaseException as error:
        quarantine_root = root / ".quarantine"
        quarantine_root.mkdir(parents=True, exist_ok=True)
        quarantine = quarantine_root / reservation_key
        if staging.exists():
            os.replace(staging, quarantine)
            inventory_bytes, inventory_sha256 = _quarantine_inventory(
                directory=quarantine,
                publication_identity=relative_directory,
            )
            inventory_path = (
                root / ".quarantine-inventories" / f"{reservation_key}.json"
            )
            _write_exact_file(inventory_path, inventory_bytes)
            error.quarantine_inventory_sha256 = inventory_sha256
            error.quarantine_inventory_path = inventory_path
        if release_reservation_on_failure and reservation_path.exists():
            reservation_path.unlink()
        raise

    if reservation_path.exists():
        reservation_path.unlink()
    digests = {
        path: sha256_hex(data) for path, data in sorted(normalized_children.items())
    }
    digests[final_manifest_name] = sha256_hex(final_manifest_bytes)
    return PublicationResult(final_directory=final_directory, artifact_sha256=digests)


__all__ = [
    "GIT_SHA_RE",
    "QUARANTINE_INVENTORY_SCHEMA",
    "PublicationInterrupted",
    "PublicationResult",
    "SHA256_RE",
    "atomic_publish_directory",
    "decode_canonical_json",
    "decode_canonical_json_line",
    "finite_float64_hex",
    "normalized_relative_path",
    "parse_float64_hex",
    "require_exact_keys",
    "require_git_sha",
    "require_sha256",
]
