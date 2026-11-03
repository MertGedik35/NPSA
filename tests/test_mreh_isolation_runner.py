from __future__ import annotations

from dataclasses import replace
import random

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from npsa.experiments.mreh_isolation import (
    ArmName,
    build_registered_optimizer,
    build_registered_reference,
)
from npsa.experiments.mreh_isolation.runner import (
    RunnerLifecycle,
    SyntheticBatchExecutor,
    WP4RunnerStateMachine,
    registered_next_token_loss,
)
from npsa.experiments.mreh_isolation.runner_config import (
    ExecutionAuthorization,
    ExecutionMode,
)
from npsa.experiments.mreh_isolation.runner_logging import reconstruct_evaluation
from npsa.experiments.mreh_isolation.schema import ContractValidationError


H64 = "a" * 64


def _tokens() -> torch.Tensor:
    base = torch.arange(24, dtype=torch.int64)
    return torch.stack(tuple(torch.roll(base, row) for row in range(8)))


def _executor() -> SyntheticBatchExecutor:
    model = build_registered_reference(101)
    return SyntheticBatchExecutor(
        model=model,
        optimizer=build_registered_optimizer(model),
        paired_run_seed=101,
        arm=ArmName.FULL,
        authorization=ExecutionAuthorization.synthetic_fixture(),
    )


def test_registered_loss_is_exact_23_transition_mean() -> None:
    torch.manual_seed(4)
    logits = torch.randn(8, 24, 66, dtype=torch.float64)
    tokens = _tokens()
    expected = F.cross_entropy(
        logits[:, 0:23, :].reshape(8 * 23, 66),
        tokens[:, 1:24].reshape(8 * 23),
        reduction="mean",
    )
    actual = registered_next_token_loss(logits, tokens)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ContractValidationError, match="registered shape"):
        registered_next_token_loss(logits[:1], tokens[:1])
    with pytest.raises(ContractValidationError, match="CPU float64"):
        registered_next_token_loss(logits.float(), tokens)


def test_executor_rejects_non_float64_model() -> None:
    model = build_registered_reference(101).float()
    with pytest.raises(ContractValidationError, match="model tensors must be float64"):
        SyntheticBatchExecutor(
            model=model,
            optimizer=build_registered_optimizer(model),
            paired_run_seed=101,
            arm=ArmName.FULL,
            authorization=ExecutionAuthorization.synthetic_fixture(),
        )


def test_state_machine_is_monotone_terminal_and_has_no_resume() -> None:
    machine = WP4RunnerStateMachine(
        mode=ExecutionMode.SYNTHETIC,
        authorization=ExecutionAuthorization.synthetic_fixture(),
    )
    with pytest.raises(RuntimeError, match="invalid runner transition"):
        machine.advance(RunnerLifecycle.DATASET_VALIDATED)
    machine.advance(RunnerLifecycle.CONFIG_VALIDATED)
    machine.advance(RunnerLifecycle.DATASET_VALIDATED)
    machine.fail()
    with pytest.raises(RuntimeError, match="terminal"):
        machine.advance(RunnerLifecycle.ARMS_CONSTRUCTED)
    assert not hasattr(machine, "resume")


def test_missing_scientific_authorization_prevents_runner_start() -> None:
    with pytest.raises(PermissionError, match="requires explicit"):
        WP4RunnerStateMachine(mode=ExecutionMode.SCIENTIFIC, authorization=None)
    with pytest.raises(PermissionError, match="does not match"):
        WP4RunnerStateMachine(
            mode=ExecutionMode.SCIENTIFIC,
            authorization=ExecutionAuthorization.synthetic_fixture(),
        )


def test_one_synthetic_update_advances_only_after_complete_batch_and_stales_store() -> None:
    executor = _executor()
    old_version = executor.clock.current.value
    stale_store = executor.model.create_store(
        session_id="stale-fixture", encoder_version=old_version
    )
    result = executor.train_one_synthetic_step(
        _tokens(), batch_indices=tuple(range(8))
    )
    assert result.encoder_version_before.completed_updates == 0
    assert result.encoder_version_after.completed_updates == 1
    assert result.encoder_version_before.value != result.encoder_version_after.value
    assert result.loss > 0.0
    assert result.logical_kia_access_bytes > 0
    with pytest.raises(Exception, match="stale encoder"):
        stale_store.snapshot(
            expected_encoder_version=result.encoder_version_after.value
        )
    with pytest.raises(PermissionError, match="exactly one"):
        executor.train_one_synthetic_step(
            _tokens(), batch_indices=tuple(range(8))
        )


def test_evaluation_uses_fresh_sessions_position20_and_preserves_all_state() -> None:
    executor = _executor()
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    result = executor.evaluate_synthetic_batch(
        _tokens(),
        run_id="synthetic/run",
        result_id="synthetic/result",
        split="unseen_binding",
        step=0,
        episode_ids=tuple(range(8)),
        episode_sha256=(H64,) * 8,
    )
    assert len({trace.session_id for trace in result.output.session_traces}) == 8
    assert all(trace.final_store_version == 3 for trace in result.output.session_traces)
    assert all(len(trace.blocks) == 3 for trace in result.output.session_traces)
    for row, record in enumerate(result.records):
        assert record.target == int(_tokens()[row, 21])
        assert record.prediction == int(torch.argmax(result.output.logits[row, 20]))
    aggregate = reconstruct_evaluation(result.records, expected_count=8)
    assert 0 <= aggregate.correct_count <= 8
    assert result.logical_kia_access_bytes > 0
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    assert np.array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_before)


def test_mid_episode_parameter_mutation_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _executor()
    original = executor.model.forward

    def mutating_forward(*args, **kwargs):
        output = original(*args, **kwargs)
        with torch.no_grad():
            next(executor.model.parameters()).add_(0.01)
        return output

    monkeypatch.setattr(executor.model, "forward", mutating_forward)
    with pytest.raises(RuntimeError, match="changed"):
        executor.evaluate_synthetic_batch(
            _tokens(),
            run_id="synthetic/run",
            result_id="synthetic/result",
            split="unseen_binding",
            step=0,
            episode_ids=tuple(range(8)),
            episode_sha256=(H64,) * 8,
        )


def test_evaluation_rejects_nonfinite_logits_even_outside_loss_slice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _executor()
    original = executor.model.forward

    def nonfinite_last_position(*args, **kwargs):
        output = original(*args, **kwargs)
        logits = output.logits.clone()
        logits[0, 23, 0] = torch.inf
        return replace(output, logits=logits)

    monkeypatch.setattr(executor.model, "forward", nonfinite_last_position)
    with pytest.raises(FloatingPointError, match="evaluation logits"):
        executor.evaluate_synthetic_batch(
            _tokens(),
            run_id="synthetic/run",
            result_id="synthetic/result",
            split="unseen_binding",
            step=0,
            episode_ids=tuple(range(8)),
            episode_sha256=(H64,) * 8,
        )
