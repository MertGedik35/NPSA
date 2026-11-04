from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

from npsa.experiments.mreh_isolation import ArmName, build_registered_reference
from npsa.experiments.mreh_isolation.runner_config import (
    CONTRACT_VERSION,
    EncoderVersionClock,
    ExecutionAuthorization,
    ExecutionMode,
    THREAD_ENVIRONMENT,
    build_run_and_result_ids,
    build_study_id,
    build_wp4_run_manifest,
    require_authorization,
    validate_environment_payload,
    validate_wp4_run_manifest,
)
from npsa.experiments.mreh_isolation.schema import ContractValidationError
from npsa.experiments.mreh_isolation.serialization import sha256_hex


H64 = "a" * 64
COMMIT = "b" * 40


def _environment_payload() -> dict[str, object]:
    return {
        "backends": {
            "blas": "fixture",
            "mkl": "not-present",
            "onednn": "fixture",
            "openmp": "fixture",
        },
        "cpu": {
            "architecture": "x86_64",
            "features": ["fixture"],
            "model": "fixture",
            "vendor": "fixture",
        },
        "experiment_commit": COMMIT,
        "git_dirty": False,
        "numpy": {"build": "fixture", "config_sha256": H64, "version": "2.5.4"},
        "os": {"machine": "AMD64", "name": "Windows", "version": "fixture"},
        "python": {
            "executable_sha256": H64,
            "implementation": "CPython",
            "version": "3.13.5",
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
        "torch": {"build": "fixture", "config_sha256": H64, "version": "2.15.0"},
    }


def test_study_run_and_result_identities_are_deterministic_and_arm_specific() -> None:
    auth = ExecutionAuthorization.synthetic_fixture()
    study = build_study_id(
        dataset_manifest_sha256=H64,
        execution_authorization_sha256=auth.authorization_sha256,
        experiment_commit=COMMIT,
    )
    first = build_run_and_result_ids(
        study_id=study,
        dataset_manifest_sha256=H64,
        environment_sha256=H64,
        arm_manifest_sha256=H64,
        batch_schedule_sha256=H64,
        execution_authorization_sha256=auth.authorization_sha256,
        experiment_commit=COMMIT,
        paired_run_seed=101,
        arm="A",
    )
    assert first == build_run_and_result_ids(
        study_id=study,
        dataset_manifest_sha256=H64,
        environment_sha256=H64,
        arm_manifest_sha256=H64,
        batch_schedule_sha256=H64,
        execution_authorization_sha256=auth.authorization_sha256,
        experiment_commit=COMMIT,
        paired_run_seed=101,
        arm=ArmName.FULL,
    )
    assert study == (
        "g0-mreh-iso/study-v1/"
        "6cd28f6b5889fe886ee790d30064797aaa4406093170d6065aeef5eed4a398b6"
    )
    assert first == (
        "g0-mreh-iso/run-v1/"
        "019af5abfedc58d9323b3af596159b686921d56e02d68a922a65a70efed4e5da",
        "g0-mreh-iso/result-v1/"
        "033fd34f99e67b2c6d9f6dcd2f8d4e17cee30fc775d115935fb1905d564d2b5d",
    )
    other = build_run_and_result_ids(
        study_id=study,
        dataset_manifest_sha256=H64,
        environment_sha256=H64,
        arm_manifest_sha256=H64,
        batch_schedule_sha256=H64,
        execution_authorization_sha256=auth.authorization_sha256,
        experiment_commit=COMMIT,
        paired_run_seed=101,
        arm="B",
    )
    assert first != other
    with pytest.raises(ContractValidationError, match="does not match dataset"):
        build_run_and_result_ids(
            study_id="g0-mreh-iso/study-v1/" + "c" * 64,
            dataset_manifest_sha256=H64,
            environment_sha256=H64,
            arm_manifest_sha256=H64,
            batch_schedule_sha256=H64,
            execution_authorization_sha256=auth.authorization_sha256,
            experiment_commit=COMMIT,
            paired_run_seed=101,
            arm="A",
        )


def test_authorization_modes_fail_closed() -> None:
    synthetic = ExecutionAuthorization.synthetic_fixture()
    assert require_authorization(ExecutionMode.SYNTHETIC, synthetic) is synthetic
    with pytest.raises(PermissionError, match="requires explicit"):
        require_authorization(ExecutionMode.SCIENTIFIC, None)
    with pytest.raises(PermissionError, match="does not match"):
        require_authorization(ExecutionMode.SCIENTIFIC, synthetic)
    with pytest.raises(ContractValidationError, match="cannot be scientific"):
        ExecutionAuthorization(
            ExecutionMode.SCIENTIFIC, sha256_hex(b"fake"), True, True
        )


def test_contract_013_version_migration_is_fail_closed() -> None:
    assert CONTRACT_VERSION == "0.1.3-draft"
    authorization = ExecutionAuthorization.synthetic_fixture()
    study = build_study_id(
        dataset_manifest_sha256=H64,
        execution_authorization_sha256=authorization.authorization_sha256,
        experiment_commit=COMMIT,
    )
    manifest = build_wp4_run_manifest(
        study_id=study,
        dataset_manifest_sha256=H64,
        environment_sha256=H64,
        arm_manifest_sha256=H64,
        batch_schedule_sha256=H64,
        execution_authorization_sha256=authorization.authorization_sha256,
        experiment_commit=COMMIT,
        paired_run_seed=101,
        arm="A",
    )
    assert manifest.training_configuration["contract_version"] == CONTRACT_VERSION
    manifest.training_configuration["contract_version"] = "0.1.2-draft"
    with pytest.raises(ContractValidationError, match="configuration values mismatch"):
        validate_wp4_run_manifest(manifest)


def test_contract_013_statistical_reference_fixtures() -> None:
    differences = np.asarray(
        [-5, -3, -1, 0, 1, 2, 4, 6, 8, 10], dtype=np.float64
    ) / np.float64(512)
    assert np.std(differences, ddof=1, dtype=np.float64).hex() == (
        "0x1.3360b2acd9f15p-7"
    )
    assert np.std(differences, ddof=0, dtype=np.float64).hex() == (
        "0x1.239aa74b276b2p-7"
    )

    expected = (
        (
            (8, 9, 9, 3, 2, 6, 6, 8, 4, 1),
            "dae4b3852d2ee6a7c39fe9f1b59596f9f3be84af1c6b42cbcef2fb3d175539d5",
        ),
        (
            (4, 4, 9, 7, 4, 9, 0, 8, 1, 0),
            "5f763bb5acfe8655d8e1281f1ba53ef9d1c5d758f4af06f254328aa0bda2aabf",
        ),
        (
            (5, 1, 6, 8, 8, 1, 7, 0, 0, 0),
            "376197661cbca4a4ecc29a58f5727f64a7893ece05b060926bafac4c2bf306a2",
        ),
        (
            (0, 1, 0, 7, 9, 1, 7, 2, 5, 7),
            "86905cb76fe3dee74c42ee62a1da2fd677bef48d91e37c5fd90632c44e9e5b7a",
        ),
    )
    rng = np.random.Generator(np.random.PCG64(314159))
    for first_row, expected_sha256 in expected:
        indices = rng.integers(
            0,
            10,
            size=(10000, 10),
            dtype=np.int64,
            endpoint=False,
        )
        assert indices.shape == (10000, 10)
        assert indices.dtype == np.dtype(np.int64)
        assert tuple(int(value) for value in indices[0]) == first_row
        matrix_bytes = np.asarray(
            indices, dtype="<i8", order="C"
        ).tobytes(order="C")
        assert len(matrix_bytes) == 800_000
        assert hashlib.sha256(matrix_bytes).hexdigest() == expected_sha256


def test_encoder_clock_binds_step_arm_seed_and_state() -> None:
    model = build_registered_reference(101)
    clock = EncoderVersionClock(model, paired_run_seed=101, arm=ArmName.FULL)
    assert "/step-000/" in clock.current.value
    assert "/arm-A/" in clock.current.value
    clock.assert_unchanged(model)
    parameter = next(model.parameters())
    parameter.data.add_(0.01)
    with pytest.raises(RuntimeError, match="changed"):
        clock.assert_unchanged(model)
    advanced = clock.advance_after_successful_update(model)
    assert advanced.completed_updates == 1
    assert "/step-001/" in advanced.value


def test_environment_payload_is_exact_and_runtime_validation_is_subprocess_safe() -> None:
    digest = validate_environment_payload(_environment_payload())
    assert len(digest) == 64
    bad = _environment_payload()
    bad["runtime"] = {**bad["runtime"], "intraop_threads": 2}  # type: ignore[arg-type]
    with pytest.raises(ContractValidationError, match="Section 7.8"):
        validate_environment_payload(bad)

    script = (
        "import torch; "
        "torch.set_num_threads(1); torch.set_num_interop_threads(1); "
        "torch.use_deterministic_algorithms(True); "
        "torch.set_deterministic_debug_mode('error'); "
        "from npsa.experiments.mreh_isolation.runner_config import "
        "assert_live_runtime_profile; assert_live_runtime_profile()"
    )
    environment = os.environ.copy()
    environment.update(THREAD_ENVIRONMENT)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
