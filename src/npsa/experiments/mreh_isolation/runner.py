"""Fail-closed WP4 orchestration primitives without a production run CLI."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
import hashlib
import random
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from npsa.model import IntegratedNPSA, IntegratedOutput
from npsa.kia.records import StoreVersionError

from .arms import ArmName
from .runner_config import (
    EncoderVersion,
    EncoderVersionClock,
    ExecutionAuthorization,
    ExecutionMode,
    require_authorization,
)
from .runner_logging import PredictionRecord
from .schema import ContractValidationError, EPISODE_LENGTH, VOCAB_SIZE
from .serialization import canonical_json_bytes


REGISTERED_BATCH_SIZE = 8
REGISTERED_TRANSITIONS = 23
ANSWER_LOGIT_POSITION = 20
ANSWER_TARGET_POSITION = 21


class RunnerLifecycle(str, Enum):
    CREATED = "created"
    CONFIG_VALIDATED = "config_validated"
    DATASET_VALIDATED = "dataset_validated"
    ARMS_CONSTRUCTED = "arms_constructed"
    SCHEDULE_BOUND = "schedule_bound"
    INITIAL_EVALUATED = "initial_evaluated"
    TRAINING = "training"
    FINAL_EVALUATED = "final_evaluated"
    CHECKPOINTED = "checkpointed"
    PUBLISHED = "published"
    FAILED = "failed"


_NEXT_STATE = {
    RunnerLifecycle.CREATED: RunnerLifecycle.CONFIG_VALIDATED,
    RunnerLifecycle.CONFIG_VALIDATED: RunnerLifecycle.DATASET_VALIDATED,
    RunnerLifecycle.DATASET_VALIDATED: RunnerLifecycle.ARMS_CONSTRUCTED,
    RunnerLifecycle.ARMS_CONSTRUCTED: RunnerLifecycle.SCHEDULE_BOUND,
    RunnerLifecycle.SCHEDULE_BOUND: RunnerLifecycle.INITIAL_EVALUATED,
    RunnerLifecycle.INITIAL_EVALUATED: RunnerLifecycle.TRAINING,
    RunnerLifecycle.TRAINING: RunnerLifecycle.FINAL_EVALUATED,
    RunnerLifecycle.FINAL_EVALUATED: RunnerLifecycle.CHECKPOINTED,
    RunnerLifecycle.CHECKPOINTED: RunnerLifecycle.PUBLISHED,
}


class WP4RunnerStateMachine:
    """A monotone lifecycle with terminal failure and no resume operation."""

    def __init__(
        self,
        *,
        mode: ExecutionMode,
        authorization: ExecutionAuthorization | None,
    ) -> None:
        self.mode = mode
        self.authorization = require_authorization(mode, authorization)
        self.state = RunnerLifecycle.CREATED
        self.history = [self.state]

    def advance(self, target: RunnerLifecycle) -> None:
        if self.state in (RunnerLifecycle.FAILED, RunnerLifecycle.PUBLISHED):
            raise RuntimeError("runner lifecycle is terminal")
        expected = _NEXT_STATE.get(self.state)
        if target is not expected:
            raise RuntimeError(f"invalid runner transition {self.state.value} -> {target.value}")
        self.state = target
        self.history.append(target)

    def fail(self) -> None:
        if self.state in (RunnerLifecycle.FAILED, RunnerLifecycle.PUBLISHED):
            raise RuntimeError("runner lifecycle is already terminal")
        self.state = RunnerLifecycle.FAILED
        self.history.append(self.state)


@dataclass(frozen=True)
class SyntheticTrainStepResult:
    loss: float
    encoder_version_before: EncoderVersion
    encoder_version_after: EncoderVersion
    batch_row_sha256: str
    logical_kia_access_bytes: int


@dataclass(frozen=True)
class SyntheticEvaluationResult:
    output: IntegratedOutput
    records: tuple[PredictionRecord, ...]
    logical_kia_access_bytes: int


def registered_next_token_loss(logits: Tensor, token_ids: Tensor) -> Tensor:
    if logits.shape != (REGISTERED_BATCH_SIZE, EPISODE_LENGTH, VOCAB_SIZE):
        raise ContractValidationError("logits must have registered shape [8,24,66]")
    _validate_registered_logits(logits)
    _validate_token_batch(token_ids)
    return F.cross_entropy(
        logits[:, 0:23, :].reshape(REGISTERED_BATCH_SIZE * 23, VOCAB_SIZE),
        token_ids[:, 1:24].reshape(REGISTERED_BATCH_SIZE * 23),
        reduction="mean",
    )


def _validate_registered_logits(logits: Tensor) -> None:
    if logits.device.type != "cpu" or logits.dtype != torch.float64:
        raise ContractValidationError("WP4 logits must be CPU float64")


def _validate_registered_model_runtime(model: IntegratedNPSA) -> None:
    tensors = tuple(model.parameters()) + tuple(model.buffers())
    if not tensors:
        raise ContractValidationError("WP4 model must contain registered tensors")
    for tensor in tensors:
        if tensor.device.type != "cpu":
            raise ContractValidationError("WP4 model tensors must be on CPU")
        if tensor.is_floating_point() and tensor.dtype != torch.float64:
            raise ContractValidationError("WP4 floating model tensors must be float64")


def _validate_token_batch(token_ids: Tensor) -> None:
    if token_ids.device.type != "cpu":
        raise ContractValidationError("WP4 reference tokens must be on CPU")
    if token_ids.dtype != torch.int64 or tuple(token_ids.shape) != (
        REGISTERED_BATCH_SIZE,
        EPISODE_LENGTH,
    ):
        raise ContractValidationError("token_ids must have registered shape [8,24]")
    if torch.any(token_ids < 0) or torch.any(token_ids >= VOCAB_SIZE):
        raise ContractValidationError("token_ids contain an out-of-vocabulary value")


def _all_finite(values: Iterable[Tensor]) -> bool:
    return all(bool(torch.isfinite(value).all()) for value in values)


def _access_bytes(output: IntegratedOutput) -> int:
    total = 0
    for trace in output.session_traces:
        for block in trace.blocks:
            total += block.access_bytes.access_bytes
    return total


def _numpy_global_fingerprint() -> tuple[Any, ...]:
    state = np.random.get_state()
    return (state[0], state[1].tobytes(), state[2], state[3], state[4])


def _optimizer_fingerprint(optimizer: torch.optim.Optimizer) -> str:
    state = deepcopy(optimizer.state_dict())

    def normalize(value: Any) -> Any:
        if isinstance(value, Tensor):
            tensor = value.detach().cpu().contiguous()
            raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            return {
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        if isinstance(value, dict):
            return {
                str(key): normalize(item)
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            }
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        if isinstance(value, float):
            return value.hex()
        if value is None or isinstance(value, (bool, int, str)):
            return value
        raise ContractValidationError("unsupported optimizer-state value")

    return hashlib.sha256(canonical_json_bytes(normalize(state))).hexdigest()


class SyntheticBatchExecutor:
    """Bounded software-correctness executor; it cannot run the study plan."""

    def __init__(
        self,
        *,
        model: IntegratedNPSA,
        optimizer: torch.optim.Optimizer,
        paired_run_seed: int,
        arm: ArmName,
        authorization: ExecutionAuthorization,
    ) -> None:
        require_authorization(ExecutionMode.SYNTHETIC, authorization)
        _validate_registered_model_runtime(model)
        self.model = model
        self.optimizer = optimizer
        self.authorization = authorization
        self.clock = EncoderVersionClock(
            model, paired_run_seed=paired_run_seed, arm=arm
        )
        self._synthetic_updates = 0

    def _forward(
        self, token_ids: Tensor, *, session_prefix: str
    ) -> tuple[IntegratedOutput, tuple[Any, ...]]:
        _validate_token_batch(token_ids)
        version = self.clock.current.value
        session_ids = tuple(
            f"{session_prefix}/episode-{index}" for index in range(REGISTERED_BATCH_SIZE)
        )
        stores = tuple(
            self.model.create_store(session_id=session_id, encoder_version=version)
            for session_id in session_ids
        )
        if any(store.snapshot(expected_encoder_version=version).root.store_version != 0 for store in stores):
            raise RuntimeError("episode store was not fresh")
        output = self.model(
            token_ids,
            encoder_version=version,
            session_ids=session_ids,
            stores=stores,
            source_id="wp4-synthetic-fixture",
        )
        _validate_registered_logits(output.logits)
        self.clock.assert_unchanged(self.model)
        if any(
            trace.final_store_version != 3 or len(trace.blocks) != 3
            for trace in output.session_traces
        ):
            raise RuntimeError("episode did not use exactly three isolated routing blocks")
        return output, stores

    def train_one_synthetic_step(
        self,
        token_ids: Tensor,
        *,
        batch_indices: Sequence[int],
    ) -> SyntheticTrainStepResult:
        if self._synthetic_updates != 0:
            raise PermissionError("synthetic executor permits exactly one optimizer update")
        if len(batch_indices) != REGISTERED_BATCH_SIZE:
            raise ContractValidationError("batch_indices must contain exactly eight values")
        before = self.clock.current
        self.optimizer.zero_grad(set_to_none=True)
        output, stores = self._forward(token_ids, session_prefix="synthetic-train")
        loss = registered_next_token_loss(output.logits, token_ids)
        if not bool(torch.isfinite(loss)) or not _all_finite(
            [output.logits, output.pre_fusion_hidden, output.fused_hidden]
        ):
            raise FloatingPointError("non-finite forward state or loss")
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in self.model.parameters()
            if parameter.grad is not None
        ]
        if not gradients or not _all_finite(gradients):
            raise FloatingPointError("missing or non-finite gradients")
        self.optimizer.step()
        if not _all_finite(parameter.detach() for parameter in self.model.parameters()):
            raise FloatingPointError("non-finite parameter after optimizer update")
        after = self.clock.advance_after_successful_update(self.model)
        for store in stores:
            try:
                store.snapshot(expected_encoder_version=after.value)
            except StoreVersionError:
                pass
            else:
                raise RuntimeError("stale episode store accepted the new encoder version")
        self._synthetic_updates += 1
        return SyntheticTrainStepResult(
            loss=float(loss.detach()),
            encoder_version_before=before,
            encoder_version_after=after,
            batch_row_sha256=hashlib.sha256(
                canonical_json_bytes(list(batch_indices))
            ).hexdigest(),
            logical_kia_access_bytes=_access_bytes(output),
        )

    def evaluate_synthetic_batch(
        self,
        token_ids: Tensor,
        *,
        run_id: str,
        result_id: str,
        split: str,
        step: int,
        episode_ids: Sequence[int],
        episode_sha256: Sequence[str],
    ) -> SyntheticEvaluationResult:
        if len(episode_ids) != REGISTERED_BATCH_SIZE or len(episode_sha256) != REGISTERED_BATCH_SIZE:
            raise ContractValidationError("synthetic evaluation metadata must contain eight rows")
        model_before = self.clock.current.model_state_sha256
        optimizer_before = _optimizer_fingerprint(self.optimizer)
        python_before = random.getstate()
        numpy_before = _numpy_global_fingerprint()
        torch_before = torch.random.get_rng_state().clone()
        with torch.no_grad():
            output, _ = self._forward(token_ids, session_prefix="synthetic-eval")
            if not bool(torch.isfinite(output.logits).all()):
                raise FloatingPointError("non-finite evaluation logits")
            log_probabilities = F.log_softmax(output.logits, dim=-1)
            token_losses = -log_probabilities[:, :23, :].gather(
                -1, token_ids[:, 1:24].unsqueeze(-1)
            ).squeeze(-1)
        records = []
        for row in range(REGISTERED_BATCH_SIZE):
            full_total = 0.0
            for position in range(REGISTERED_TRANSITIONS):
                full_total += float(token_losses[row, position])
            answer_loss = float(token_losses[row, ANSWER_LOGIT_POSITION])
            prediction = int(torch.argmax(output.logits[row, ANSWER_LOGIT_POSITION]))
            target = int(token_ids[row, ANSWER_TARGET_POSITION])
            records.append(
                PredictionRecord(
                    run_id=run_id,
                    result_id=result_id,
                    step=step,
                    split=split,
                    episode_id=episode_ids[row],
                    episode_sha256=episode_sha256[row],
                    encoder_version=self.clock.current.value,
                    target=target,
                    prediction=prediction,
                    correct=target == prediction,
                    answer_loss_hex=answer_loss.hex(),
                    full_transition_loss_total_hex=full_total.hex(),
                )
            )
        if self.clock.current.model_state_sha256 != model_before:
            raise RuntimeError("evaluation changed model parameters")
        if _optimizer_fingerprint(self.optimizer) != optimizer_before:
            raise RuntimeError("evaluation changed optimizer state")
        if random.getstate() != python_before:
            raise RuntimeError("evaluation changed Python RNG state")
        if _numpy_global_fingerprint() != numpy_before:
            raise RuntimeError("evaluation changed NumPy global RNG state")
        if not torch.equal(torch.random.get_rng_state(), torch_before):
            raise RuntimeError("evaluation changed Torch RNG state")
        return SyntheticEvaluationResult(
            output=output,
            records=tuple(records),
            logical_kia_access_bytes=_access_bytes(output),
        )


__all__ = [
    "ANSWER_LOGIT_POSITION",
    "ANSWER_TARGET_POSITION",
    "REGISTERED_BATCH_SIZE",
    "REGISTERED_TRANSITIONS",
    "RunnerLifecycle",
    "SyntheticBatchExecutor",
    "SyntheticEvaluationResult",
    "SyntheticTrainStepResult",
    "WP4RunnerStateMachine",
    "registered_next_token_loss",
]
