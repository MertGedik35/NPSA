"""Exact Section 7.3 paired batch-index stream."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Protocol

import numpy as np

from .artifact_validation import (
    decode_canonical_json_line,
    require_exact_keys,
    require_sha256,
)
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS
from .serialization import canonical_json_bytes, canonical_json_line, sha256_hex


BATCH_SCHEDULE_SCHEMA = "npsa-g0-mreh-batch-schedule-v1"
BATCH_ALGORITHM = "pcg64-fisher-yates-without-replacement-v1"
TRAIN_EPISODE_COUNT = 2048
BATCH_SIZE = 8
UPDATE_STEPS = 600
EXPOSURE_COUNT = BATCH_SIZE * UPDATE_STEPS
_DOMAIN = "npsa/g0-mreh/wp4/batch-stream/v1/"
_PAYLOAD_KEYS = {
    "algorithm",
    "batch_size",
    "batches",
    "paired_run_seed",
    "schema",
    "train_episode_count",
}
_ENVELOPE_KEYS = {"batch_schedule_sha256", "payload"}


class RawUInt64Source(Protocol):
    def random_raw(self) -> Any: ...


def derive_batch_seed(paired_run_seed: int) -> int:
    if paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
        raise ContractValidationError("paired_run_seed is not preregistered")
    digest = hashlib.sha256(f"{_DOMAIN}{paired_run_seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def draw_unbiased_index(source: RawUInt64Source, modulus: int) -> int:
    """Draw uniformly from ``range(modulus)`` using raw uint64 rejection."""

    if isinstance(modulus, bool) or not isinstance(modulus, int) or modulus <= 0:
        raise ContractValidationError("modulus must be a positive integer")
    if modulus > 1 << 64:
        raise ContractValidationError("modulus exceeds the uint64 range")
    span = 1 << 64
    limit = span - (span % modulus)
    while True:
        raw = int(source.random_raw())
        if raw < 0 or raw >= span:
            raise ContractValidationError("random_raw must return an unsigned uint64")
        if raw < limit:
            return raw % modulus


def fisher_yates_epoch(source: RawUInt64Source, size: int) -> tuple[int, ...]:
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ContractValidationError("epoch size must be a positive integer")
    values = list(range(size))
    for index in range(size - 1, 0, -1):
        other = draw_unbiased_index(source, index + 1)
        values[index], values[other] = values[other], values[index]
    return tuple(values)


def _generate_normative_batches(paired_run_seed: int) -> tuple[tuple[int, ...], ...]:
    bit_generator = np.random.PCG64(derive_batch_seed(paired_run_seed))
    indices: list[int] = []
    while len(indices) < EXPOSURE_COUNT:
        indices.extend(fisher_yates_epoch(bit_generator, TRAIN_EPISODE_COUNT))
    retained = indices[:EXPOSURE_COUNT]
    return tuple(
        tuple(retained[start : start + BATCH_SIZE])
        for start in range(0, EXPOSURE_COUNT, BATCH_SIZE)
    )


@dataclass(frozen=True)
class BatchSchedule:
    paired_run_seed: int
    batches: tuple[tuple[int, ...], ...]
    batch_schedule_sha256: str

    def __post_init__(self) -> None:
        if self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
            raise ContractValidationError("paired_run_seed is not preregistered")
        require_sha256("batch_schedule_sha256", self.batch_schedule_sha256)
        if len(self.batches) != UPDATE_STEPS:
            raise ContractValidationError("schedule must contain exactly 600 batches")
        for row in self.batches:
            if len(row) != BATCH_SIZE:
                raise ContractValidationError("every schedule row must contain eight indices")
            if any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
                or value >= TRAIN_EPISODE_COUNT
                for value in row
            ):
                raise ContractValidationError("schedule index is outside 0..2047")
        flat = self.flat_indices
        expected = set(range(TRAIN_EPISODE_COUNT))
        if set(flat[:TRAIN_EPISODE_COUNT]) != expected:
            raise ContractValidationError("first epoch is not a complete permutation")
        if set(flat[TRAIN_EPISODE_COUNT : 2 * TRAIN_EPISODE_COUNT]) != expected:
            raise ContractValidationError("second epoch is not a complete permutation")
        third = flat[2 * TRAIN_EPISODE_COUNT :]
        if len(third) != 704 or len(set(third)) != 704:
            raise ContractValidationError("third epoch must contribute 704 unique indices")
        if self.batches != _generate_normative_batches(self.paired_run_seed):
            raise ContractValidationError(
                "batch schedule does not match the seed-derived normative stream"
            )
        expected_digest = sha256_hex(canonical_json_bytes(self.payload()))
        if self.batch_schedule_sha256 != expected_digest:
            raise ContractValidationError("batch schedule SHA-256 mismatch")

    @property
    def flat_indices(self) -> tuple[int, ...]:
        return tuple(value for row in self.batches for value in row)

    def payload(self) -> dict[str, Any]:
        return {
            "algorithm": BATCH_ALGORITHM,
            "batch_size": BATCH_SIZE,
            "batches": [list(row) for row in self.batches],
            "paired_run_seed": self.paired_run_seed,
            "schema": BATCH_SCHEDULE_SCHEMA,
            "train_episode_count": TRAIN_EPISODE_COUNT,
        }

    def envelope(self) -> dict[str, Any]:
        return {
            "batch_schedule_sha256": self.batch_schedule_sha256,
            "payload": self.payload(),
        }


def build_batch_schedule(paired_run_seed: int) -> BatchSchedule:
    batches = _generate_normative_batches(paired_run_seed)
    payload = {
        "algorithm": BATCH_ALGORITHM,
        "batch_size": BATCH_SIZE,
        "batches": [list(row) for row in batches],
        "paired_run_seed": paired_run_seed,
        "schema": BATCH_SCHEDULE_SCHEMA,
        "train_episode_count": TRAIN_EPISODE_COUNT,
    }
    return BatchSchedule(
        paired_run_seed=paired_run_seed,
        batches=batches,
        batch_schedule_sha256=sha256_hex(canonical_json_bytes(payload)),
    )


def serialize_batch_schedule(schedule: BatchSchedule) -> bytes:
    schedule.__post_init__()
    return canonical_json_line(schedule.envelope())


def deserialize_batch_schedule(data: bytes) -> BatchSchedule:
    envelope = require_exact_keys(
        "batch schedule envelope",
        decode_canonical_json_line(data, name="batch schedule"),
        _ENVELOPE_KEYS,
    )
    payload = require_exact_keys(
        "batch schedule payload", envelope["payload"], _PAYLOAD_KEYS
    )
    if payload["schema"] != BATCH_SCHEDULE_SCHEMA:
        raise ContractValidationError("unsupported batch schedule schema")
    if payload["algorithm"] != BATCH_ALGORITHM:
        raise ContractValidationError("unsupported batch schedule algorithm")
    if payload["batch_size"] != BATCH_SIZE:
        raise ContractValidationError("batch_size must equal eight")
    if payload["train_episode_count"] != TRAIN_EPISODE_COUNT:
        raise ContractValidationError("train_episode_count must equal 2048")
    raw_batches = payload["batches"]
    if not isinstance(raw_batches, list):
        raise ContractValidationError("batches must be a JSON array")
    try:
        batches = tuple(tuple(row) for row in raw_batches)
    except TypeError as error:
        raise ContractValidationError("every batch must be a JSON array") from error
    schedule = BatchSchedule(
        paired_run_seed=payload["paired_run_seed"],
        batches=batches,
        batch_schedule_sha256=envelope["batch_schedule_sha256"],
    )
    if serialize_batch_schedule(schedule) != data:
        raise ContractValidationError("batch schedule bytes are not canonical")
    return schedule


__all__ = [
    "BATCH_ALGORITHM",
    "BATCH_SCHEDULE_SCHEMA",
    "BATCH_SIZE",
    "BatchSchedule",
    "EXPOSURE_COUNT",
    "TRAIN_EPISODE_COUNT",
    "UPDATE_STEPS",
    "build_batch_schedule",
    "derive_batch_seed",
    "deserialize_batch_schedule",
    "draw_unbiased_index",
    "fisher_yates_epoch",
    "serialize_batch_schedule",
]
