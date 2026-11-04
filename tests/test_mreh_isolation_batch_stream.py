from __future__ import annotations

import hashlib
import json

import pytest

from npsa.experiments.mreh_isolation.batch_stream import (
    BATCH_SIZE,
    EXPOSURE_COUNT,
    TRAIN_EPISODE_COUNT,
    UPDATE_STEPS,
    build_batch_schedule,
    derive_batch_seed,
    deserialize_batch_schedule,
    draw_unbiased_index,
    fisher_yates_epoch,
    serialize_batch_schedule,
)
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    REGISTERED_PAIRED_RUN_SEEDS,
)
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    canonical_json_line,
    sha256_hex,
)


class RawFixture:
    def __init__(self, values: list[int]):
        self.values = iter(values)

    def random_raw(self) -> int:
        return next(self.values)


def test_raw_rejection_and_fisher_yates_hand_fixtures() -> None:
    # For modulus ten, the top six uint64 values are rejected.
    assert draw_unbiased_index(RawFixture([(1 << 64) - 1, 23]), 10) == 3
    # Descending swaps j=(0,0,0) for i=(3,2,1).
    assert fisher_yates_epoch(RawFixture([0, 0, 0]), 4) == (1, 2, 3, 0)
    with pytest.raises(ContractValidationError, match="unsigned uint64"):
        draw_unbiased_index(RawFixture([-1]), 3)


def test_batch_seed_domain_separation_fixture() -> None:
    assert derive_batch_seed(101) == 6548317713194260765
    with pytest.raises(ContractValidationError, match="not preregistered"):
        derive_batch_seed(102)


def test_registered_schedule_has_exact_epochs_batches_and_replay() -> None:
    first = build_batch_schedule(101)
    second = build_batch_schedule(101)
    assert first == second
    assert len(first.batches) == UPDATE_STEPS
    assert all(len(row) == BATCH_SIZE for row in first.batches)
    assert len(first.flat_indices) == EXPOSURE_COUNT
    assert set(first.flat_indices[:TRAIN_EPISODE_COUNT]) == set(
        range(TRAIN_EPISODE_COUNT)
    )
    assert set(
        first.flat_indices[TRAIN_EPISODE_COUNT : 2 * TRAIN_EPISODE_COUNT]
    ) == set(range(TRAIN_EPISODE_COUNT))
    assert len(set(first.flat_indices[2 * TRAIN_EPISODE_COUNT :])) == 704
    assert first.batches[255][-1] == first.flat_indices[2047]
    assert first.batches[256][0] == first.flat_indices[2048]
    assert first.batches[511][-1] == first.flat_indices[4095]
    assert first.batches[512][0] == first.flat_indices[4096]
    encoded = serialize_batch_schedule(first)
    assert encoded == serialize_batch_schedule(second)
    assert first.batch_schedule_sha256 == (
        "9229d9c8553befb20d32c5f35b381b6a3111341257830bf520400490c2316298"
    )
    assert hashlib.sha256(encoded).hexdigest() == (
        "f2424e5497ff5cb93358d6298d70b30f556e4008e93bba8b9785490b0c8cc51c"
    )
    assert first.batches[0] == (627, 899, 931, 490, 2035, 1144, 199, 1333)
    assert deserialize_batch_schedule(encoded) == first


def test_all_registered_seed_schedules_are_distinct_and_arm_independent() -> None:
    schedules = {
        seed: build_batch_schedule(seed) for seed in REGISTERED_PAIRED_RUN_SEEDS
    }
    assert len({item.batch_schedule_sha256 for item in schedules.values()}) == 10
    for schedule in schedules.values():
        arm_references = {arm: serialize_batch_schedule(schedule) for arm in "ABC"}
        assert arm_references["A"] == arm_references["B"] == arm_references["C"]


def test_schedule_parser_rejects_corruption_unknown_keys_and_duplicates() -> None:
    encoded = serialize_batch_schedule(build_batch_schedule(101))
    value = json.loads(encoded)
    value["batch_schedule_sha256"] = "0" * 64
    with pytest.raises(ContractValidationError, match="SHA-256 mismatch"):
        deserialize_batch_schedule(canonical_json_line(value))

    value = json.loads(encoded)
    value["payload"]["unknown"] = 1
    with pytest.raises(ContractValidationError, match="keys mismatch"):
        deserialize_batch_schedule(canonical_json_line(value))

    with pytest.raises(ContractValidationError, match="duplicate JSON key"):
        deserialize_batch_schedule(b'{"payload":{},"payload":{},"batch_schedule_sha256":"x"}\n')


def test_schedule_parser_rejects_self_consistent_but_non_normative_stream() -> None:
    envelope = json.loads(serialize_batch_schedule(build_batch_schedule(101)))
    flat = list(range(TRAIN_EPISODE_COUNT)) * 2 + list(range(704))
    envelope["payload"]["batches"] = [
        flat[start : start + BATCH_SIZE]
        for start in range(0, EXPOSURE_COUNT, BATCH_SIZE)
    ]
    envelope["batch_schedule_sha256"] = sha256_hex(
        canonical_json_bytes(envelope["payload"])
    )
    with pytest.raises(ContractValidationError, match="seed-derived normative"):
        deserialize_batch_schedule(canonical_json_line(envelope))
