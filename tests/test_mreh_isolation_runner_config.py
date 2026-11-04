from __future__ import annotations

import os
import subprocess
import sys

import pytest

from npsa.experiments.mreh_isolation import ArmName, build_registered_reference
from npsa.experiments.mreh_isolation.runner_config import (
    EncoderVersionClock,
    ExecutionAuthorization,
    ExecutionMode,
    THREAD_ENVIRONMENT,
    build_run_and_result_ids,
    build_study_id,
    require_authorization,
    validate_environment_payload,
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
