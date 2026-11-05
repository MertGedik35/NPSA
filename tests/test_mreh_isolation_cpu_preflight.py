from __future__ import annotations

import pytest

from npsa.experiments.mreh_isolation.cpu_preflight import (
    DEVELOPER_MACHINE_ROLE,
    EXPERIMENT_MACHINE_ROLE,
    PREFLIGHT_DOMAIN_SHAPES,
    PREFLIGHT_DOMAINS,
    PREFLIGHT_MAX_PEAK_RSS_BYTES,
    PREFLIGHT_MAX_PROJECTED_ARTIFACT_BYTES,
    PREFLIGHT_MAX_PROJECTED_SECONDS,
    PREFLIGHT_OVERHEAD_FACTOR,
    PREFLIGHT_SEED_COUNT,
    PREFLIGHT_TIMED_UPDATES,
    PREFLIGHT_UPDATE_STEPS,
    PREFLIGHT_WARMUP_UPDATES,
    ArmPreflightTimings,
    PreflightEvidenceState,
    PreflightMeasurementBundle,
    PreflightRuntimeConfig,
    assert_registered_optimizer_compatible,
    build_fixture_environment_payload,
    build_synthetic_preflight_authorization,
    evaluate_preflight_gates,
    preflight_measurement_digest,
    project_preflight_seconds,
    refuse_developer_laptop_authoritative_preflight,
    refuse_unauthorized_preflight_execution,
    run_preflight_measurement_plan,
)
from npsa.experiments.mreh_isolation.runner_config import (
    ExecutionAuthorization,
    ExecutionMode,
)
from npsa.experiments.mreh_isolation.schema import ContractValidationError
COMMIT = "b" * 40


def _arm_timings(
    arm: str,
    *,
    update: float = 0.01,
    evaluation: float = 0.02,
) -> ArmPreflightTimings:
    return ArmPreflightTimings(
        arm=arm,
        timed_update_seconds=tuple([update] * PREFLIGHT_TIMED_UPDATES),
        domain_evaluation_seconds={
            domain: (evaluation, evaluation) for domain in PREFLIGHT_DOMAINS
        },
    )


def _bundle(
    *,
    update: float = 0.01,
    evaluation: float = 0.02,
    peak_rss: int | None = 1024,
    artifacts: int | None = 1024,
    synthetic: bool = True,
    machine_role: str = DEVELOPER_MACHINE_ROLE,
    environment: bool = True,
) -> PreflightMeasurementBundle:
    return PreflightMeasurementBundle(
        arms=(
            _arm_timings("A", update=update, evaluation=evaluation),
            _arm_timings("B", update=update, evaluation=evaluation),
            _arm_timings("C", update=update, evaluation=evaluation),
        ),
        peak_rss_bytes=peak_rss,
        projected_artifact_bytes=artifacts,
        environment_payload=(
            build_fixture_environment_payload(experiment_commit=COMMIT)
            if environment
            else None
        ),
        machine_role=machine_role,
        synthetic_fixture=synthetic,
        warmup_updates_executed=PREFLIGHT_WARMUP_UPDATES,
        domain_episode_counts=PREFLIGHT_DOMAIN_SHAPES,
    )


def test_runtime_config_rejects_altered_settings() -> None:
    PreflightRuntimeConfig()
    with pytest.raises(ContractValidationError, match="Section 7.2/7.8"):
        PreflightRuntimeConfig(batch_size=16)
    with pytest.raises(ContractValidationError, match="Section 7.2/7.8"):
        PreflightRuntimeConfig(dtype="torch.float32")
    with pytest.raises(ContractValidationError, match="Section 7.2/7.8"):
        PreflightRuntimeConfig(device="cuda")
    with pytest.raises(ContractValidationError, match="Section 7.2/7.8"):
        PreflightRuntimeConfig(intraop_threads=2)
    with pytest.raises(ContractValidationError, match="Section 7.2/7.8"):
        PreflightRuntimeConfig(interop_threads=4)
    with pytest.raises(ContractValidationError, match="Section 7.2/7.8"):
        PreflightRuntimeConfig(warmup_updates=1)
    with pytest.raises(ContractValidationError, match="512-episode"):
        PreflightRuntimeConfig(
            domain_episode_counts={
                "memorization": 256,
                "seen_composition": 512,
                "unseen_binding": 512,
                "heldout_composition": 512,
            }
        )
    with pytest.raises(ContractValidationError, match="optimizer"):
        PreflightRuntimeConfig(optimizer={"lr": 0.1})


def test_projection_formula_matches_contract() -> None:
    arms = (
        _arm_timings("A", update=1.0, evaluation=2.0),
        _arm_timings("B", update=1.0, evaluation=2.0),
        _arm_timings("C", update=1.0, evaluation=2.0),
    )
    projection = project_preflight_seconds(arms)
    # per arm: 600*1 + 7*(2+2+2+2) = 600 + 56 = 656
    # total arms = 1968; projected = 1.25 * 10 * 1968 = 24600
    assert projection.per_arm_seconds["A"] == pytest.approx(
        PREFLIGHT_UPDATE_STEPS * 1.0 + 7 * (2.0 * 4)
    )
    assert projection.projected_seconds == pytest.approx(
        PREFLIGHT_OVERHEAD_FACTOR * PREFLIGHT_SEED_COUNT * (656.0 * 3)
    )


def test_missing_measurements_never_pass() -> None:
    incomplete = evaluate_preflight_gates(
        _bundle(peak_rss=None, artifacts=None, environment=False)
    )
    assert incomplete.state is PreflightEvidenceState.MISSING
    assert incomplete.authoritative is False

    developer = evaluate_preflight_gates(_bundle(synthetic=False))
    assert developer.state is PreflightEvidenceState.MISSING
    assert any("experiment machine" in reason for reason in developer.reasons)


def test_threshold_failures_are_fail() -> None:
    too_slow = evaluate_preflight_gates(
        _bundle(
            update=100.0,
            evaluation=100.0,
            synthetic=False,
            machine_role=EXPERIMENT_MACHINE_ROLE,
        )
    )
    assert too_slow.state is PreflightEvidenceState.FAIL
    assert too_slow.projected_seconds is not None
    assert too_slow.projected_seconds > PREFLIGHT_MAX_PROJECTED_SECONDS

    too_much_rss = evaluate_preflight_gates(
        _bundle(
            peak_rss=PREFLIGHT_MAX_PEAK_RSS_BYTES + 1,
            synthetic=False,
            machine_role=EXPERIMENT_MACHINE_ROLE,
        )
    )
    assert too_much_rss.state is PreflightEvidenceState.FAIL

    too_many_artifacts = evaluate_preflight_gates(
        _bundle(
            artifacts=PREFLIGHT_MAX_PROJECTED_ARTIFACT_BYTES + 1,
            synthetic=False,
            machine_role=EXPERIMENT_MACHINE_ROLE,
        )
    )
    assert too_many_artifacts.state is PreflightEvidenceState.FAIL


def test_authoritative_pass_requires_reviewed_preflight_auth() -> None:
    reviewed = ExecutionAuthorization(
        mode=ExecutionMode.PREFLIGHT,
        authorization_sha256="c" * 64,
        reviewed=True,
        test_only=False,
    )
    result = evaluate_preflight_gates(
        _bundle(synthetic=False, machine_role=EXPERIMENT_MACHINE_ROLE),
        authorization=reviewed,
    )
    assert result.state is PreflightEvidenceState.PASS
    assert result.authoritative is True
    assert result.environment_sha256 is not None
    assert len(result.environment_sha256) == 64

    synthetic_auth = build_synthetic_preflight_authorization()
    blocked = evaluate_preflight_gates(
        _bundle(synthetic=False, machine_role=EXPERIMENT_MACHINE_ROLE),
        authorization=synthetic_auth,
    )
    assert blocked.state is PreflightEvidenceState.MISSING


def test_developer_host_and_unauthorized_execution_refused() -> None:
    with pytest.raises(PermissionError, match="developer"):
        refuse_developer_laptop_authoritative_preflight(
            machine_role=DEVELOPER_MACHINE_ROLE
        )
    with pytest.raises(PermissionError, match="authorization"):
        refuse_unauthorized_preflight_execution(None)
    with pytest.raises(PermissionError, match="developer"):
        run_preflight_measurement_plan(
            config=PreflightRuntimeConfig(),
            authorization=None,
            machine_role=DEVELOPER_MACHINE_ROLE,
        )
    with pytest.raises(PermissionError, match="authorization"):
        run_preflight_measurement_plan(
            config=PreflightRuntimeConfig(),
            authorization=None,
            machine_role=EXPERIMENT_MACHINE_ROLE,
        )
    reviewed = ExecutionAuthorization(
        mode=ExecutionMode.PREFLIGHT,
        authorization_sha256="d" * 64,
        reviewed=True,
        test_only=False,
    )
    with pytest.raises(PermissionError, match="not attached"):
        run_preflight_measurement_plan(
            config=PreflightRuntimeConfig(),
            authorization=reviewed,
            machine_role=EXPERIMENT_MACHINE_ROLE,
            measure=None,
        )


def test_registered_optimizer_construction_smoke() -> None:
    assert_registered_optimizer_compatible()


def test_incomplete_arm_or_domain_timings_rejected() -> None:
    with pytest.raises(ContractValidationError, match="20 timed"):
        ArmPreflightTimings(
            arm="A",
            timed_update_seconds=(0.1,),
            domain_evaluation_seconds={
                domain: (0.1, 0.1) for domain in PREFLIGHT_DOMAINS
            },
        )
    with pytest.raises(ContractValidationError, match="four registered domains"):
        ArmPreflightTimings(
            arm="A",
            timed_update_seconds=tuple([0.1] * PREFLIGHT_TIMED_UPDATES),
            domain_evaluation_seconds={"memorization": (0.1, 0.1)},
        )


def test_nonfinite_timings_rejected_and_digest_uses_hex() -> None:
    with pytest.raises(ContractValidationError, match="finite nonnegative"):
        ArmPreflightTimings(
            arm="A",
            timed_update_seconds=tuple([float("nan")] * PREFLIGHT_TIMED_UPDATES),
            domain_evaluation_seconds={
                domain: (0.1, 0.1) for domain in PREFLIGHT_DOMAINS
            },
        )
    digest = preflight_measurement_digest(_bundle())
    assert len(digest) == 64
