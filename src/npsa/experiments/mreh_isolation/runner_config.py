"""Frozen WP4 identities, authorization boundaries, and runtime validation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import os
import re
from typing import Any, Mapping

import torch

from .arms import ArmName, model_state_sha256
from .artifact_validation import require_git_sha, require_sha256
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS
from .serialization import canonical_json_bytes, sha256_hex
from .run_provenance import (
    RunManifest,
    build_run_manifest,
    deserialize_run_manifest,
)


CONTRACT_VERSION = "0.1.3-draft"
STUDY_KEY_SCHEMA = "npsa-g0-mreh-study-key-v1"
RUN_KEY_SCHEMA = "npsa-g0-mreh-run-key-v1"
RESULT_ID_SCHEMA = "npsa-g0-mreh-result-id-v1"
ENVIRONMENT_SCHEMA = "npsa-g0-mreh-environment-v1"
REGISTERED_EVALUATION_STEPS = (0, 100, 200, 300, 400, 500, 600)
REGISTERED_EVALUATION_DOMAINS = (
    "memorization",
    "seen_composition",
    "unseen_binding",
    "heldout_composition",
)
THREAD_ENVIRONMENT = {
    "PYTHONHASHSEED": "0",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
_ENCODER_VERSION_RE = re.compile(
    r"g0-mreh-iso/encoder-v1/seed-(\d+)/arm-([ABC])/step-(\d{3})/state-([0-9a-f]{64})"
)


class ExecutionMode(str, Enum):
    SYNTHETIC = "synthetic-software-correctness"
    PREFLIGHT = "shape-only-preflight"
    SCIENTIFIC = "outcome-bearing-scientific"


@dataclass(frozen=True)
class ExecutionAuthorization:
    mode: ExecutionMode
    authorization_sha256: str
    reviewed: bool
    test_only: bool

    def __post_init__(self) -> None:
        require_sha256("authorization_sha256", self.authorization_sha256)
        if not isinstance(self.mode, ExecutionMode):
            raise ContractValidationError("authorization mode is invalid")
        if not isinstance(self.reviewed, bool) or not isinstance(self.test_only, bool):
            raise ContractValidationError("authorization flags must be booleans")
        if self.mode is ExecutionMode.SCIENTIFIC and self.test_only:
            raise ContractValidationError("test-only authorization cannot be scientific")

    @classmethod
    def synthetic_fixture(cls, label: str = "wp4-test") -> ExecutionAuthorization:
        digest = sha256_hex(
            canonical_json_bytes(
                {
                    "label": label,
                    "mode": ExecutionMode.SYNTHETIC.value,
                    "schema": "npsa-g0-mreh-synthetic-authorization-v1",
                }
            )
        )
        return cls(
            mode=ExecutionMode.SYNTHETIC,
            authorization_sha256=digest,
            reviewed=False,
            test_only=True,
        )


def require_authorization(
    mode: ExecutionMode, authorization: ExecutionAuthorization | None
) -> ExecutionAuthorization:
    if authorization is None:
        raise PermissionError(f"{mode.value} execution requires explicit authorization")
    if authorization.mode is not mode:
        raise PermissionError("authorization mode does not match requested execution mode")
    if mode is ExecutionMode.SCIENTIFIC:
        if authorization.test_only or not authorization.reviewed:
            raise PermissionError("scientific execution requires reviewed non-test authorization")
    elif mode is ExecutionMode.PREFLIGHT:
        if authorization.test_only or not authorization.reviewed:
            raise PermissionError("preflight execution requires separate reviewed authorization")
    elif not authorization.test_only:
        raise PermissionError("synthetic mode requires a test-only authorization")
    return authorization


def build_study_id(
    *,
    dataset_manifest_sha256: str,
    execution_authorization_sha256: str,
    experiment_commit: str,
) -> str:
    payload = {
        "contract_version": CONTRACT_VERSION,
        "dataset_manifest_sha256": require_sha256(
            "dataset_manifest_sha256", dataset_manifest_sha256
        ),
        "execution_authorization_sha256": require_sha256(
            "execution_authorization_sha256", execution_authorization_sha256
        ),
        "experiment_commit": require_git_sha("experiment_commit", experiment_commit),
        "schema": STUDY_KEY_SCHEMA,
    }
    return f"g0-mreh-iso/study-v1/{sha256_hex(canonical_json_bytes(payload))}"


def build_run_and_result_ids(
    *,
    study_id: str,
    dataset_manifest_sha256: str,
    environment_sha256: str,
    arm_manifest_sha256: str,
    batch_schedule_sha256: str,
    execution_authorization_sha256: str,
    experiment_commit: str,
    paired_run_seed: int,
    arm: str | ArmName,
) -> tuple[str, str]:
    if paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
        raise ContractValidationError("paired_run_seed is not preregistered")
    arm_value = arm.value if isinstance(arm, ArmName) else arm
    if arm_value not in ("A", "B", "C"):
        raise ContractValidationError("arm must be A, B, or C")
    if not isinstance(study_id, str) or not study_id.startswith(
        "g0-mreh-iso/study-v1/"
    ):
        raise ContractValidationError("study_id is invalid")
    expected_study_id = build_study_id(
        dataset_manifest_sha256=dataset_manifest_sha256,
        execution_authorization_sha256=execution_authorization_sha256,
        experiment_commit=experiment_commit,
    )
    if study_id != expected_study_id:
        raise ContractValidationError(
            "study_id does not match dataset, authorization, and experiment commit"
        )
    payload = {
        "arm": arm_value,
        "arm_manifest_sha256": require_sha256(
            "arm_manifest_sha256", arm_manifest_sha256
        ),
        "batch_schedule_sha256": require_sha256(
            "batch_schedule_sha256", batch_schedule_sha256
        ),
        "contract_version": CONTRACT_VERSION,
        "dataset_manifest_sha256": require_sha256(
            "dataset_manifest_sha256", dataset_manifest_sha256
        ),
        "environment_sha256": require_sha256(
            "environment_sha256", environment_sha256
        ),
        "execution_authorization_sha256": require_sha256(
            "execution_authorization_sha256", execution_authorization_sha256
        ),
        "experiment_commit": require_git_sha("experiment_commit", experiment_commit),
        "model_initialization_seed": paired_run_seed,
        "paired_run_seed": paired_run_seed,
        "schema": RUN_KEY_SCHEMA,
        "study_id": study_id,
    }
    run_id = f"g0-mreh-iso/run-v1/{sha256_hex(canonical_json_bytes(payload))}"
    result_payload = {"run_id": run_id, "schema": RESULT_ID_SCHEMA}
    result_id = f"g0-mreh-iso/result-v1/{sha256_hex(canonical_json_bytes(result_payload))}"
    return run_id, result_id


def build_wp4_run_manifest(
    *,
    study_id: str,
    dataset_manifest_sha256: str,
    environment_sha256: str,
    arm_manifest_sha256: str,
    batch_schedule_sha256: str,
    execution_authorization_sha256: str,
    experiment_commit: str,
    paired_run_seed: int,
    arm: str | ArmName,
) -> RunManifest:
    run_id, result_id = build_run_and_result_ids(
        study_id=study_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        environment_sha256=environment_sha256,
        arm_manifest_sha256=arm_manifest_sha256,
        batch_schedule_sha256=batch_schedule_sha256,
        execution_authorization_sha256=execution_authorization_sha256,
        experiment_commit=experiment_commit,
        paired_run_seed=paired_run_seed,
        arm=arm,
    )
    arm_value = arm.value if isinstance(arm, ArmName) else arm
    execution_environment = {
        "environment_sha256": environment_sha256,
        "execution_authorization_sha256": execution_authorization_sha256,
        "experiment_commit": experiment_commit,
        "study_id": study_id,
    }
    training_configuration = {
        "arm_manifest_sha256": arm_manifest_sha256,
        "batch_schedule_sha256": batch_schedule_sha256,
        "batch_size": 8,
        "contract_version": CONTRACT_VERSION,
        "device": "cpu",
        "dtype": "torch.float64",
        "evaluation_domains": list(REGISTERED_EVALUATION_DOMAINS),
        "evaluation_steps": list(REGISTERED_EVALUATION_STEPS),
        "loss": "next-token-cross-entropy-23-transitions-v1",
        "optimizer": {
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
        },
        "update_steps": 600,
    }
    return build_run_manifest(
        dataset_manifest_sha256=dataset_manifest_sha256,
        paired_run_seed=paired_run_seed,
        arm_id=arm_value,
        execution_environment=execution_environment,
        training_configuration=training_configuration,
        run_id=run_id,
        result_id=result_id,
    )


def validate_wp4_run_manifest(manifest: RunManifest) -> None:
    expected_environment_keys = {
        "environment_sha256",
        "execution_authorization_sha256",
        "experiment_commit",
        "study_id",
    }
    expected_training_keys = {
        "arm_manifest_sha256",
        "batch_schedule_sha256",
        "batch_size",
        "contract_version",
        "device",
        "dtype",
        "evaluation_domains",
        "evaluation_steps",
        "loss",
        "optimizer",
        "update_steps",
    }
    expected_optimizer_keys = {
        "amsgrad",
        "betas",
        "capturable",
        "differentiable",
        "eps",
        "foreach",
        "fused",
        "lr",
        "maximize",
        "weight_decay",
    }
    if set(manifest.execution_environment) != expected_environment_keys:
        raise ContractValidationError("WP4 execution_environment keys mismatch")
    if set(manifest.training_configuration) != expected_training_keys:
        raise ContractValidationError("WP4 training_configuration keys mismatch")
    optimizer = manifest.training_configuration["optimizer"]
    if not isinstance(optimizer, Mapping) or set(optimizer) != expected_optimizer_keys:
        raise ContractValidationError("WP4 optimizer keys mismatch")
    expected_optimizer = {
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
    if dict(optimizer) != expected_optimizer:
        raise ContractValidationError("WP4 optimizer values mismatch")
    configuration = manifest.training_configuration
    if (
        configuration["contract_version"] != CONTRACT_VERSION
        or configuration["batch_size"] != 8
        or configuration["update_steps"] != 600
        or configuration["evaluation_steps"] != list(REGISTERED_EVALUATION_STEPS)
        or configuration["evaluation_domains"] != list(REGISTERED_EVALUATION_DOMAINS)
        or configuration["loss"] != "next-token-cross-entropy-23-transitions-v1"
        or configuration["device"] != "cpu"
        or configuration["dtype"] != "torch.float64"
    ):
        raise ContractValidationError("WP4 training configuration values mismatch")
    environment = manifest.execution_environment
    expected_run_id, expected_result_id = build_run_and_result_ids(
        study_id=environment["study_id"],
        dataset_manifest_sha256=manifest.dataset_manifest_sha256,
        environment_sha256=environment["environment_sha256"],
        arm_manifest_sha256=configuration["arm_manifest_sha256"],
        batch_schedule_sha256=configuration["batch_schedule_sha256"],
        execution_authorization_sha256=environment[
            "execution_authorization_sha256"
        ],
        experiment_commit=environment["experiment_commit"],
        paired_run_seed=manifest.paired_run_seed,
        arm=manifest.arm_id,
    )
    if (manifest.run_id, manifest.result_id) != (expected_run_id, expected_result_id):
        raise ContractValidationError("WP4 run/result identity mismatch")


def deserialize_wp4_run_manifest(data: bytes) -> RunManifest:
    manifest = deserialize_run_manifest(data)
    validate_wp4_run_manifest(manifest)
    return manifest


@dataclass(frozen=True)
class EncoderVersion:
    paired_run_seed: int
    arm: ArmName
    completed_updates: int
    model_state_sha256: str

    def __post_init__(self) -> None:
        if self.paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS:
            raise ContractValidationError("paired_run_seed is not preregistered")
        if not isinstance(self.arm, ArmName):
            raise ContractValidationError("arm must be a registered ArmName")
        if (
            isinstance(self.completed_updates, bool)
            or not isinstance(self.completed_updates, int)
            or not 0 <= self.completed_updates <= 600
        ):
            raise ContractValidationError("completed_updates must be in 0..600")
        require_sha256("model_state_sha256", self.model_state_sha256)

    @property
    def value(self) -> str:
        return (
            f"g0-mreh-iso/encoder-v1/seed-{self.paired_run_seed}"
            f"/arm-{self.arm.value}/step-{self.completed_updates:03d}"
            f"/state-{self.model_state_sha256}"
        )


def validate_encoder_version_value(
    value: object,
    *,
    paired_run_seed: int,
    arm: str | ArmName,
    completed_updates: int,
) -> str:
    """Validate and bind a serialized encoder version to one run state."""

    encoded_seed, encoded_arm, encoded_step, state_sha256 = (
        parse_encoder_version_value(value)
    )
    arm_value = arm.value if isinstance(arm, ArmName) else arm
    if (
        encoded_seed != paired_run_seed
        or paired_run_seed not in REGISTERED_PAIRED_RUN_SEEDS
        or encoded_arm != arm_value
        or encoded_step != completed_updates
        or not 0 <= completed_updates <= 600
    ):
        raise ContractValidationError(
            "encoder version does not match seed, arm, or completed-update count"
        )
    require_sha256("encoder version state SHA-256", state_sha256)
    return value


def parse_encoder_version_value(value: object) -> tuple[int, str, int, str]:
    """Parse one structurally exact encoder-version identity."""

    if not isinstance(value, str):
        raise ContractValidationError("encoder version must be a string")
    match = _ENCODER_VERSION_RE.fullmatch(value)
    if match is None:
        raise ContractValidationError("encoder version has invalid structure")
    seed_text, arm, step_text, state_sha256 = match.groups()
    seed = int(seed_text)
    step = int(step_text)
    if seed not in REGISTERED_PAIRED_RUN_SEEDS or not 0 <= step <= 600:
        raise ContractValidationError("encoder version seed or step is not registered")
    require_sha256("encoder version state SHA-256", state_sha256)
    return seed, arm, step, state_sha256


class EncoderVersionClock:
    """Monotone clock that fingerprints only completed parameter states."""

    def __init__(self, model: torch.nn.Module, *, paired_run_seed: int, arm: ArmName):
        self._paired_run_seed = paired_run_seed
        self._arm = arm
        self._completed_updates = 0
        self._version = self._fingerprint(model)

    def _fingerprint(self, model: torch.nn.Module) -> EncoderVersion:
        return EncoderVersion(
            paired_run_seed=self._paired_run_seed,
            arm=self._arm,
            completed_updates=self._completed_updates,
            model_state_sha256=model_state_sha256(model),
        )

    @property
    def current(self) -> EncoderVersion:
        return self._version

    def assert_unchanged(self, model: torch.nn.Module) -> None:
        if model_state_sha256(model) != self._version.model_state_sha256:
            raise RuntimeError("model parameters changed before encoder-version advance")

    def advance_after_successful_update(self, model: torch.nn.Module) -> EncoderVersion:
        if self._completed_updates >= 600:
            raise RuntimeError("encoder-version clock cannot advance beyond step 600")
        self._completed_updates += 1
        self._version = self._fingerprint(model)
        return self._version


_ENVIRONMENT_KEYS = {
    "backends",
    "cpu",
    "experiment_commit",
    "git_dirty",
    "numpy",
    "os",
    "python",
    "runtime",
    "schema",
    "torch",
}


def validate_environment_payload(payload: Mapping[str, Any]) -> str:
    if not isinstance(payload, Mapping) or set(payload) != _ENVIRONMENT_KEYS:
        raise ContractValidationError("environment payload keys mismatch")
    if payload["schema"] != ENVIRONMENT_SCHEMA or payload["git_dirty"] is not False:
        raise ContractValidationError("environment schema or clean-commit flag is invalid")
    require_git_sha("experiment_commit", payload["experiment_commit"])
    runtime = payload["runtime"]
    expected_runtime = {
        "device",
        "dtype",
        "intraop_threads",
        "interop_threads",
        "deterministic_algorithms",
        "deterministic_debug_mode",
        "environment",
        "locale",
        "timezone",
    }
    if not isinstance(runtime, Mapping) or set(runtime) != expected_runtime:
        raise ContractValidationError("environment runtime keys mismatch")
    if (
        runtime["device"] != "cpu"
        or runtime["dtype"] != "torch.float64"
        or runtime["intraop_threads"] != 1
        or runtime["interop_threads"] != 1
        or runtime["deterministic_algorithms"] is not True
        or runtime["deterministic_debug_mode"] != "error"
        or runtime["environment"] != THREAD_ENVIRONMENT
    ):
        raise ContractValidationError("environment runtime does not match Section 7.8")
    for key, expected in (
        ("os", {"name", "version", "machine"}),
        ("python", {"implementation", "version", "executable_sha256"}),
        ("torch", {"version", "build", "config_sha256"}),
        ("numpy", {"version", "build", "config_sha256"}),
        ("cpu", {"vendor", "model", "architecture", "features"}),
        ("backends", {"blas", "mkl", "openmp", "onednn"}),
    ):
        value = payload[key]
        if not isinstance(value, Mapping) or set(value) != expected:
            raise ContractValidationError(f"environment {key} keys mismatch")
    for key in ("name", "version", "machine"):
        if not isinstance(payload["os"][key], str) or not payload["os"][key]:
            raise ContractValidationError(f"environment os.{key} must be nonempty")
    for key in ("implementation", "version"):
        if not isinstance(payload["python"][key], str) or not payload["python"][key]:
            raise ContractValidationError(f"environment python.{key} must be nonempty")
    require_sha256("python.executable_sha256", payload["python"]["executable_sha256"])
    for library in ("torch", "numpy"):
        for key in ("version", "build"):
            if not isinstance(payload[library][key], str) or not payload[library][key]:
                raise ContractValidationError(
                    f"environment {library}.{key} must be nonempty"
                )
        require_sha256(
            f"{library}.config_sha256", payload[library]["config_sha256"]
        )
    for key in ("vendor", "model", "architecture"):
        if not isinstance(payload["cpu"][key], str) or not payload["cpu"][key]:
            raise ContractValidationError(f"environment cpu.{key} must be nonempty")
    features = payload["cpu"]["features"]
    if (
        not isinstance(features, list)
        or any(not isinstance(value, str) or not value for value in features)
        or features != sorted(set(features))
    ):
        raise ContractValidationError("environment CPU features must be sorted unique strings")
    if any(
        not isinstance(value, str) or not value for value in payload["backends"].values()
    ):
        raise ContractValidationError("environment backend values must be nonempty strings")
    if not isinstance(runtime["locale"], str) or not runtime["locale"]:
        raise ContractValidationError("environment locale must be nonempty")
    if not isinstance(runtime["timezone"], str) or not runtime["timezone"]:
        raise ContractValidationError("environment timezone must be nonempty")
    return sha256_hex(canonical_json_bytes(dict(payload)))


def assert_live_runtime_profile() -> None:
    for name, expected in THREAD_ENVIRONMENT.items():
        if os.environ.get(name) != expected:
            raise RuntimeError(f"{name} must equal {expected!r} before numerical imports")
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Torch intra-op and inter-op thread counts must both equal one")
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("deterministic algorithms must be enabled")
    if torch.get_deterministic_debug_mode() != 2:
        raise RuntimeError("deterministic debug mode must be error")


__all__ = [
    "CONTRACT_VERSION",
    "ENVIRONMENT_SCHEMA",
    "EncoderVersion",
    "EncoderVersionClock",
    "ExecutionAuthorization",
    "ExecutionMode",
    "REGISTERED_EVALUATION_DOMAINS",
    "REGISTERED_EVALUATION_STEPS",
    "THREAD_ENVIRONMENT",
    "assert_live_runtime_profile",
    "build_run_and_result_ids",
    "build_study_id",
    "build_wp4_run_manifest",
    "deserialize_wp4_run_manifest",
    "parse_encoder_version_value",
    "require_authorization",
    "validate_environment_payload",
    "validate_encoder_version_value",
    "validate_wp4_run_manifest",
]
