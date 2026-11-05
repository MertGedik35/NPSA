"""Registered Section 7.2 CPU float64 preflight software (non-executing by default).

This module implements the contractual preflight configuration, projection
formula, measurement schema and fail-closed gates.

Authoritative preflight execution requires separately reviewed
``ExecutionMode.PREFLIGHT`` authorization on a designated experiment machine.
Developer-laptop timings must not be frozen as the registered environment.
Synthetic fixture measurements are allowed for software tests only.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from statistics import median
from typing import Callable, Mapping, Sequence

from .arms import (
    ArmName,
    REGISTERED_OPTIMIZER,
    build_registered_optimizer,
    build_registered_reference,
)
from .card_a_coverage_policy import CARD_A_DOMAIN_EPISODE_COUNTS
from .runner_config import (
    CONTRACT_VERSION,
    ENVIRONMENT_SCHEMA,
    ExecutionAuthorization,
    ExecutionMode,
    REGISTERED_EVALUATION_DOMAINS,
    THREAD_ENVIRONMENT,
    require_authorization,
    validate_environment_payload,
)
from .schema import EPISODE_LENGTH, ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS
from .serialization import canonical_json_bytes, sha256_hex


PREFLIGHT_SCHEMA = "npsa-g0-mreh-cpu-preflight-v1"
PREFLIGHT_CONTRACT_SECTION = "7.2"

PREFLIGHT_BATCH_SIZE = 8
PREFLIGHT_EPISODE_LENGTH = EPISODE_LENGTH
PREFLIGHT_WARMUP_UPDATES = 5
PREFLIGHT_TIMED_UPDATES = 20
PREFLIGHT_EVAL_PASSES_PER_DOMAIN = 2
PREFLIGHT_DOMAIN_EPISODE_COUNT = 512
PREFLIGHT_SEED_COUNT = len(REGISTERED_PAIRED_RUN_SEEDS)
PREFLIGHT_CHECKPOINT_FACTOR = 7  # initialization + six evaluation checkpoints
PREFLIGHT_OVERHEAD_FACTOR = 1.25
PREFLIGHT_UPDATE_STEPS = 600

PREFLIGHT_MAX_PROJECTED_SECONDS = 259_200
PREFLIGHT_MAX_PEAK_RSS_BYTES = 16 * 1024**3
PREFLIGHT_MAX_PROJECTED_ARTIFACT_BYTES = 20 * 1024**3

PREFLIGHT_ARMS = (
    ArmName.FULL,
    ArmName.GRAPH_OUTPUT_DISABLED,
    ArmName.RELATION_EDGES_DISABLED,
)
PREFLIGHT_DOMAINS = REGISTERED_EVALUATION_DOMAINS
PREFLIGHT_DOMAIN_SHAPES = {
    domain: PREFLIGHT_DOMAIN_EPISODE_COUNT for domain in PREFLIGHT_DOMAINS
}
PREFLIGHT_DTYPE = "torch.float64"
PREFLIGHT_DEVICE = "cpu"
PREFLIGHT_INTRAOP_THREADS = 1
PREFLIGHT_INTEROP_THREADS = 1
PREFLIGHT_DETERMINISTIC_ALGORITHMS = True
PREFLIGHT_DETERMINISTIC_DEBUG_MODE = "error"

if PREFLIGHT_DOMAIN_SHAPES != dict(CARD_A_DOMAIN_EPISODE_COUNTS):
    raise RuntimeError(
        "preflight domain shapes must match the registered 512-episode evaluation domains"
    )

# Explicit non-authoritative labels for software-development hosts.
DEVELOPER_MACHINE_ROLE = "software-development-and-testing-only"
EXPERIMENT_MACHINE_ROLE = "registered-experiment-machine"


class PreflightEvidenceState(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    MISSING = "missing"


@dataclass(frozen=True)
class PreflightRuntimeConfig:
    device: str = PREFLIGHT_DEVICE
    dtype: str = PREFLIGHT_DTYPE
    batch_size: int = PREFLIGHT_BATCH_SIZE
    episode_length: int = PREFLIGHT_EPISODE_LENGTH
    warmup_updates: int = PREFLIGHT_WARMUP_UPDATES
    timed_updates: int = PREFLIGHT_TIMED_UPDATES
    eval_passes_per_domain: int = PREFLIGHT_EVAL_PASSES_PER_DOMAIN
    domain_episode_counts: Mapping[str, int] | None = None
    intraop_threads: int = PREFLIGHT_INTRAOP_THREADS
    interop_threads: int = PREFLIGHT_INTEROP_THREADS
    deterministic_algorithms: bool = PREFLIGHT_DETERMINISTIC_ALGORITHMS
    deterministic_debug_mode: str = PREFLIGHT_DETERMINISTIC_DEBUG_MODE
    optimizer: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        validate_preflight_runtime_config(self)


@dataclass(frozen=True)
class ArmPreflightTimings:
    arm: str
    timed_update_seconds: tuple[float, ...]
    domain_evaluation_seconds: Mapping[str, tuple[float, ...]]

    def __post_init__(self) -> None:
        if self.arm not in {item.value for item in PREFLIGHT_ARMS}:
            raise ContractValidationError("preflight arm is not registered")
        if len(self.timed_update_seconds) != PREFLIGHT_TIMED_UPDATES:
            raise ContractValidationError(
                "preflight requires exactly 20 timed update measurements"
            )
        _require_finite_nonnegative_seconds(
            self.timed_update_seconds, "timed update seconds"
        )
        if set(self.domain_evaluation_seconds) != set(PREFLIGHT_DOMAINS):
            raise ContractValidationError(
                "preflight requires timings for all four registered domains"
            )
        for domain, samples in self.domain_evaluation_seconds.items():
            if len(samples) != PREFLIGHT_EVAL_PASSES_PER_DOMAIN:
                raise ContractValidationError(
                    f"preflight domain {domain} requires exactly two evaluation timings"
                )
            _require_finite_nonnegative_seconds(
                samples, f"evaluation seconds for {domain}"
            )

    @property
    def median_update_seconds(self) -> float:
        return float(median(self.timed_update_seconds))

    def median_evaluation_seconds(self, domain: str) -> float:
        return float(median(self.domain_evaluation_seconds[domain]))


@dataclass(frozen=True)
class PreflightMeasurementBundle:
    arms: tuple[ArmPreflightTimings, ...]
    peak_rss_bytes: int | None
    projected_artifact_bytes: int | None
    environment_payload: Mapping[str, object] | None
    machine_role: str
    synthetic_fixture: bool
    warmup_updates_executed: int | None = None
    domain_episode_counts: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        if tuple(item.arm for item in self.arms) != tuple(
            item.value for item in PREFLIGHT_ARMS
        ):
            raise ContractValidationError("preflight measurements must cover arms A, B, C")
        if self.peak_rss_bytes is not None and (
            not isinstance(self.peak_rss_bytes, int)
            or isinstance(self.peak_rss_bytes, bool)
            or self.peak_rss_bytes < 0
        ):
            raise ContractValidationError("peak_rss_bytes must be a nonnegative int")
        if self.projected_artifact_bytes is not None and (
            not isinstance(self.projected_artifact_bytes, int)
            or isinstance(self.projected_artifact_bytes, bool)
            or self.projected_artifact_bytes < 0
        ):
            raise ContractValidationError(
                "projected_artifact_bytes must be a nonnegative int"
            )
        if not isinstance(self.synthetic_fixture, bool):
            raise ContractValidationError("synthetic_fixture must be a bool")
        if not isinstance(self.machine_role, str) or not self.machine_role:
            raise ContractValidationError("machine_role must be a nonempty string")
        if self.warmup_updates_executed is not None and (
            not isinstance(self.warmup_updates_executed, int)
            or isinstance(self.warmup_updates_executed, bool)
            or self.warmup_updates_executed != PREFLIGHT_WARMUP_UPDATES
        ):
            raise ContractValidationError(
                "warmup_updates_executed must equal the registered five warm-up updates"
            )
        if self.domain_episode_counts is not None and dict(
            self.domain_episode_counts
        ) != PREFLIGHT_DOMAIN_SHAPES:
            raise ContractValidationError(
                "measurement domain shapes must be exactly four registered 512-episode domains"
            )


@dataclass(frozen=True)
class PreflightProjection:
    projected_seconds: float
    per_arm_seconds: Mapping[str, float]


@dataclass(frozen=True)
class PreflightGateResult:
    state: PreflightEvidenceState
    projected_seconds: float | None
    peak_rss_bytes: int | None
    projected_artifact_bytes: int | None
    environment_sha256: str | None
    reasons: tuple[str, ...]
    authoritative: bool


def _require_finite_nonnegative_seconds(
    values: Sequence[object], label: str
) -> None:
    for value in values:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not isfinite(float(value))
            or float(value) < 0
        ):
            raise ContractValidationError(f"{label} must be finite nonnegative numbers")


def _seconds_hex(values: Sequence[float]) -> list[str]:
    return [float(value).hex() for value in values]


def validate_preflight_runtime_config(config: PreflightRuntimeConfig) -> None:
    optimizer = (
        dict(REGISTERED_OPTIMIZER)
        if config.optimizer is None
        else dict(config.optimizer)
    )
    if optimizer != dict(REGISTERED_OPTIMIZER):
        raise ContractValidationError(
            "preflight optimizer settings must match REGISTERED_OPTIMIZER"
        )
    domain_counts = (
        PREFLIGHT_DOMAIN_SHAPES
        if config.domain_episode_counts is None
        else dict(config.domain_episode_counts)
    )
    if domain_counts != PREFLIGHT_DOMAIN_SHAPES:
        raise ContractValidationError(
            "preflight evaluation shapes must be four registered 512-episode domains"
        )
    if (
        config.device != PREFLIGHT_DEVICE
        or config.dtype != PREFLIGHT_DTYPE
        or config.batch_size != PREFLIGHT_BATCH_SIZE
        or config.episode_length != PREFLIGHT_EPISODE_LENGTH
        or config.warmup_updates != PREFLIGHT_WARMUP_UPDATES
        or config.timed_updates != PREFLIGHT_TIMED_UPDATES
        or config.eval_passes_per_domain != PREFLIGHT_EVAL_PASSES_PER_DOMAIN
        or config.intraop_threads != PREFLIGHT_INTRAOP_THREADS
        or config.interop_threads != PREFLIGHT_INTEROP_THREADS
        or config.deterministic_algorithms is not PREFLIGHT_DETERMINISTIC_ALGORITHMS
        or config.deterministic_debug_mode != PREFLIGHT_DETERMINISTIC_DEBUG_MODE
    ):
        raise ContractValidationError(
            "preflight runtime configuration disagrees with Section 7.2/7.8"
        )


def project_preflight_seconds(
    arm_timings: Sequence[ArmPreflightTimings],
) -> PreflightProjection:
    if tuple(item.arm for item in arm_timings) != tuple(
        item.value for item in PREFLIGHT_ARMS
    ):
        raise ContractValidationError("projection requires ordered A/B/C arm timings")
    per_arm: dict[str, float] = {}
    total = 0.0
    for item in arm_timings:
        domain_sum = sum(
            item.median_evaluation_seconds(domain) for domain in PREFLIGHT_DOMAINS
        )
        arm_seconds = (
            PREFLIGHT_UPDATE_STEPS * item.median_update_seconds
            + PREFLIGHT_CHECKPOINT_FACTOR * domain_sum
        )
        per_arm[item.arm] = arm_seconds
        total += arm_seconds
    projected = PREFLIGHT_OVERHEAD_FACTOR * PREFLIGHT_SEED_COUNT * total
    return PreflightProjection(projected_seconds=projected, per_arm_seconds=per_arm)


def evaluate_preflight_gates(
    measurements: PreflightMeasurementBundle,
    *,
    authorization: ExecutionAuthorization | None = None,
) -> PreflightGateResult:
    """Fail-closed gate evaluation. Missing measurements never become PASS."""

    reasons: list[str] = []
    authoritative = False
    environment_sha256: str | None = None

    if measurements.synthetic_fixture:
        reasons.append("synthetic fixture measurements are not authoritative")
    if measurements.machine_role != EXPERIMENT_MACHINE_ROLE:
        reasons.append(
            "machine_role is not the registered experiment machine; "
            f"developer/testing hosts remain {DEVELOPER_MACHINE_ROLE}"
        )
    if measurements.peak_rss_bytes is None:
        reasons.append("peak_rss_bytes measurement is missing")
    if measurements.projected_artifact_bytes is None:
        reasons.append("projected_artifact_bytes measurement is missing")
    if measurements.warmup_updates_executed is None:
        reasons.append("warmup_updates_executed evidence is missing")
    if measurements.domain_episode_counts is None:
        reasons.append("domain_episode_counts evidence is missing")
    if measurements.environment_payload is None:
        reasons.append("canonical environment provenance is missing")
    else:
        try:
            environment_sha256 = validate_environment_payload(
                measurements.environment_payload
            )
        except ContractValidationError as error:
            reasons.append(f"environment provenance invalid: {error}")

    try:
        projection = project_preflight_seconds(measurements.arms)
        projected_seconds: float | None = projection.projected_seconds
    except ContractValidationError as error:
        return PreflightGateResult(
            state=PreflightEvidenceState.FAIL,
            projected_seconds=None,
            peak_rss_bytes=measurements.peak_rss_bytes,
            projected_artifact_bytes=measurements.projected_artifact_bytes,
            environment_sha256=environment_sha256,
            reasons=(f"projection failed: {error}",),
            authoritative=False,
        )

    threshold_fail = False
    if projected_seconds > PREFLIGHT_MAX_PROJECTED_SECONDS:
        threshold_fail = True
        reasons.append(
            f"projected_seconds {projected_seconds} exceeds "
            f"{PREFLIGHT_MAX_PROJECTED_SECONDS}"
        )
    if (
        measurements.peak_rss_bytes is not None
        and measurements.peak_rss_bytes > PREFLIGHT_MAX_PEAK_RSS_BYTES
    ):
        threshold_fail = True
        reasons.append(
            f"peak_rss_bytes {measurements.peak_rss_bytes} exceeds "
            f"{PREFLIGHT_MAX_PEAK_RSS_BYTES}"
        )
    if (
        measurements.projected_artifact_bytes is not None
        and measurements.projected_artifact_bytes
        > PREFLIGHT_MAX_PROJECTED_ARTIFACT_BYTES
    ):
        threshold_fail = True
        reasons.append(
            f"projected_artifact_bytes {measurements.projected_artifact_bytes} exceeds "
            f"{PREFLIGHT_MAX_PROJECTED_ARTIFACT_BYTES}"
        )

    if threshold_fail:
        return PreflightGateResult(
            state=PreflightEvidenceState.FAIL,
            projected_seconds=projected_seconds,
            peak_rss_bytes=measurements.peak_rss_bytes,
            projected_artifact_bytes=measurements.projected_artifact_bytes,
            environment_sha256=environment_sha256,
            reasons=tuple(reasons),
            authoritative=False,
        )

    evidence_incomplete = (
        measurements.peak_rss_bytes is None
        or measurements.projected_artifact_bytes is None
        or measurements.warmup_updates_executed is None
        or measurements.domain_episode_counts is None
        or measurements.environment_payload is None
        or environment_sha256 is None
        or measurements.synthetic_fixture
        or measurements.machine_role != EXPERIMENT_MACHINE_ROLE
        or bool(reasons)
    )
    if evidence_incomplete:
        return PreflightGateResult(
            state=PreflightEvidenceState.MISSING,
            projected_seconds=projected_seconds,
            peak_rss_bytes=measurements.peak_rss_bytes,
            projected_artifact_bytes=measurements.projected_artifact_bytes,
            environment_sha256=environment_sha256,
            reasons=tuple(reasons) or ("required preflight evidence incomplete",),
            authoritative=False,
        )

    try:
        auth = require_authorization(ExecutionMode.PREFLIGHT, authorization)
    except PermissionError as error:
        return PreflightGateResult(
            state=PreflightEvidenceState.MISSING,
            projected_seconds=projected_seconds,
            peak_rss_bytes=measurements.peak_rss_bytes,
            projected_artifact_bytes=measurements.projected_artifact_bytes,
            environment_sha256=environment_sha256,
            reasons=(f"preflight authorization incomplete: {error}",),
            authoritative=False,
        )

    authoritative = (
        auth.mode is ExecutionMode.PREFLIGHT
        and auth.reviewed
        and not auth.test_only
        and not measurements.synthetic_fixture
        and measurements.machine_role == EXPERIMENT_MACHINE_ROLE
    )
    if not authoritative:
        return PreflightGateResult(
            state=PreflightEvidenceState.MISSING,
            projected_seconds=projected_seconds,
            peak_rss_bytes=measurements.peak_rss_bytes,
            projected_artifact_bytes=measurements.projected_artifact_bytes,
            environment_sha256=environment_sha256,
            reasons=("authoritative preflight conditions not satisfied",),
            authoritative=False,
        )

    return PreflightGateResult(
        state=PreflightEvidenceState.PASS,
        projected_seconds=projected_seconds,
        peak_rss_bytes=measurements.peak_rss_bytes,
        projected_artifact_bytes=measurements.projected_artifact_bytes,
        environment_sha256=environment_sha256,
        reasons=(),
        authoritative=True,
    )


def refuse_developer_laptop_authoritative_preflight(*, machine_role: str) -> None:
    if machine_role != EXPERIMENT_MACHINE_ROLE:
        raise PermissionError(
            "authoritative Section 7.2 preflight is prohibited on developer/"
            "software-testing hosts; select a dedicated experiment machine"
        )


def refuse_unauthorized_preflight_execution(
    authorization: ExecutionAuthorization | None,
) -> ExecutionAuthorization:
    return require_authorization(ExecutionMode.PREFLIGHT, authorization)


def build_synthetic_preflight_authorization(label: str = "cpu-preflight-test") -> (
    ExecutionAuthorization
):
    digest = sha256_hex(
        canonical_json_bytes(
            {
                "contract_version": CONTRACT_VERSION,
                "label": label,
                "mode": ExecutionMode.SYNTHETIC.value,
                "schema": "npsa-g0-mreh-synthetic-preflight-authorization-v1",
                "section": PREFLIGHT_CONTRACT_SECTION,
            }
        )
    )
    return ExecutionAuthorization(
        mode=ExecutionMode.SYNTHETIC,
        authorization_sha256=digest,
        reviewed=False,
        test_only=True,
    )


def build_fixture_environment_payload(*, experiment_commit: str) -> dict[str, object]:
    """Minimal schema-valid environment payload for synthetic tests only."""

    digest = "a" * 64
    return {
        "backends": {
            "blas": "reference",
            "mkl": "absent",
            "onednn": "absent",
            "openmp": "absent",
        },
        "cpu": {
            "architecture": "x86_64",
            "features": ["sse2"],
            "model": "synthetic-cpu",
            "vendor": "synthetic",
        },
        "experiment_commit": experiment_commit,
        "git_dirty": False,
        "numpy": {
            "build": "synthetic",
            "config_sha256": digest,
            "version": "0.0.0",
        },
        "os": {"machine": "x86_64", "name": "synthetic-os", "version": "0"},
        "python": {
            "executable_sha256": digest,
            "implementation": "CPython",
            "version": "0.0.0",
        },
        "runtime": {
            "deterministic_algorithms": True,
            "deterministic_debug_mode": "error",
            "device": "cpu",
            "dtype": "torch.float64",
            "environment": dict(THREAD_ENVIRONMENT),
            "interop_threads": 1,
            "intraop_threads": 1,
            "locale": "C",
            "timezone": "UTC",
        },
        "schema": "npsa-g0-mreh-environment-v1",
        "torch": {
            "build": "synthetic",
            "config_sha256": digest,
            "version": "0.0.0",
        },
    }


MeasurementFn = Callable[[PreflightRuntimeConfig], PreflightMeasurementBundle]


def run_preflight_measurement_plan(
    *,
    config: PreflightRuntimeConfig,
    authorization: ExecutionAuthorization | None,
    machine_role: str,
    measure: MeasurementFn | None = None,
) -> PreflightGateResult:
    """Execute the preflight plan only under reviewed experiment-machine authority.

    Software tests must inject ``measure`` fixtures. Omitting ``measure`` without
    authorization raises; this host must not silently become authoritative.
    """

    validate_preflight_runtime_config(config)
    refuse_developer_laptop_authoritative_preflight(machine_role=machine_role)
    refuse_unauthorized_preflight_execution(authorization)
    if measure is None:
        raise PermissionError(
            "authoritative preflight measurement backend is not attached in this "
            "software-readiness build; run later on the selected experiment machine"
        )
    bundle = measure(config)
    if bundle.machine_role != machine_role:
        raise ContractValidationError("measurement machine_role disagrees with caller")
    if bundle.synthetic_fixture:
        raise ContractValidationError(
            "authoritative preflight cannot accept synthetic_fixture measurements"
        )
    return evaluate_preflight_gates(bundle, authorization=authorization)


def assert_registered_optimizer_compatible() -> None:
    # Construction-only check; no training step.
    model = build_registered_reference(REGISTERED_PAIRED_RUN_SEEDS[0])
    optimizer = build_registered_optimizer(model)
    for key, expected in REGISTERED_OPTIMIZER.items():
        actual = optimizer.defaults.get(key, getattr(optimizer, key, None))
        if key == "betas":
            if tuple(actual) != expected:
                raise ContractValidationError("registered optimizer betas mismatch")
        elif actual != expected:
            raise ContractValidationError(f"registered optimizer {key} mismatch")


def preflight_measurement_digest(bundle: PreflightMeasurementBundle) -> str:
    environment_sha256 = None
    if bundle.environment_payload is not None:
        environment_sha256 = validate_environment_payload(bundle.environment_payload)
    payload = {
        "arms": [
            {
                "arm": item.arm,
                "domain_evaluation_seconds": {
                    domain: _seconds_hex(samples)
                    for domain, samples in sorted(item.domain_evaluation_seconds.items())
                },
                "timed_update_seconds": _seconds_hex(item.timed_update_seconds),
            }
            for item in bundle.arms
        ],
        "domain_episode_counts": dict(
            bundle.domain_episode_counts or PREFLIGHT_DOMAIN_SHAPES
        ),
        "environment_schema": ENVIRONMENT_SCHEMA,
        "environment_sha256": environment_sha256,
        "machine_role": bundle.machine_role,
        "peak_rss_bytes": bundle.peak_rss_bytes,
        "projected_artifact_bytes": bundle.projected_artifact_bytes,
        "schema": PREFLIGHT_SCHEMA,
        "synthetic_fixture": bundle.synthetic_fixture,
        "warmup_updates_executed": bundle.warmup_updates_executed,
    }
    return sha256_hex(canonical_json_bytes(payload))


__all__ = [
    "DEVELOPER_MACHINE_ROLE",
    "EXPERIMENT_MACHINE_ROLE",
    "PREFLIGHT_ARMS",
    "PREFLIGHT_BATCH_SIZE",
    "PREFLIGHT_CHECKPOINT_FACTOR",
    "PREFLIGHT_CONTRACT_SECTION",
    "PREFLIGHT_DETERMINISTIC_ALGORITHMS",
    "PREFLIGHT_DETERMINISTIC_DEBUG_MODE",
    "PREFLIGHT_DEVICE",
    "PREFLIGHT_DOMAIN_EPISODE_COUNT",
    "PREFLIGHT_DOMAIN_SHAPES",
    "PREFLIGHT_DOMAINS",
    "PREFLIGHT_DTYPE",
    "PREFLIGHT_EPISODE_LENGTH",
    "PREFLIGHT_EVAL_PASSES_PER_DOMAIN",
    "PREFLIGHT_INTEROP_THREADS",
    "PREFLIGHT_INTRAOP_THREADS",
    "PREFLIGHT_MAX_PEAK_RSS_BYTES",
    "PREFLIGHT_MAX_PROJECTED_ARTIFACT_BYTES",
    "PREFLIGHT_MAX_PROJECTED_SECONDS",
    "PREFLIGHT_OVERHEAD_FACTOR",
    "PREFLIGHT_SCHEMA",
    "PREFLIGHT_SEED_COUNT",
    "PREFLIGHT_TIMED_UPDATES",
    "PREFLIGHT_UPDATE_STEPS",
    "PREFLIGHT_WARMUP_UPDATES",
    "ArmPreflightTimings",
    "PreflightEvidenceState",
    "PreflightGateResult",
    "PreflightMeasurementBundle",
    "PreflightProjection",
    "PreflightRuntimeConfig",
    "assert_registered_optimizer_compatible",
    "build_fixture_environment_payload",
    "build_synthetic_preflight_authorization",
    "evaluate_preflight_gates",
    "preflight_measurement_digest",
    "project_preflight_seconds",
    "refuse_developer_laptop_authoritative_preflight",
    "refuse_unauthorized_preflight_execution",
    "run_preflight_measurement_plan",
    "validate_preflight_runtime_config",
]
