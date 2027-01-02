"""Prospective CPU reference training engine; no automatic experiment authorization."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import os
import platform
import sys
from pathlib import Path
import re
import tempfile

import torch
from torch import nn

from npsa.experiments.causal_data import CausalSplit, run_causal_batch, validate_disjoint_splits
from npsa.model import IntegratedNPSA
from npsa.experiments.transformer_baseline import CausalTransformer, run_transformer_batch

ReferenceModel = IntegratedNPSA | CausalTransformer

CHECKPOINT_SCHEMA = "npsa-causal-training-v1"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _require_digest(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("invalid SHA-256 identity")


def _state_sha(state: dict) -> str:
    """Hash tensor names, shapes, dtypes and little-endian exact bytes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if tensor.device.type != "cpu" or tensor.layout != torch.strided:
            raise ValueError("only dense CPU state supported")
        array = tensor.detach().contiguous().numpy()
        raw = array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()
        header = _canonical([name, str(tensor.dtype), list(tensor.shape), len(raw)])
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(raw)
    return digest.hexdigest()


def model_state_sha256(model: ReferenceModel) -> str:
    return _state_sha(model.state_dict())


def architecture_sha256(model: ReferenceModel) -> str:
    """Bind scoped reference config, graph specs and linear map structure.

    Only built-in linear graph maps supported; arbitrary custom modules need a
    separate identity contract. Code revision is separately bound by the plan.
    """
    if type(model) is CausalTransformer:
        specification = {
            "kind": "independent-causal-transformer-v1",
            "config": asdict(model.config),
            "modules": [(name, type(m).__module__, type(m).__qualname__, m.extra_repr())
                        for name, m in model.named_modules()],
            "parameters": [(n, list(p.shape), str(p.dtype), p.requires_grad)
                           for n, p in model.named_parameters()],
            "buffers": [(n, list(p.shape), str(p.dtype)) for n, p in model.named_buffers()],
        }
        return _sha(_canonical(specification))
    if type(model) is not IntegratedNPSA:
        raise ValueError("unsupported reference model")
    graph = model.mreh.graph
    if any(type(m) is not nn.Linear for m in
           (*graph.observation_maps.values(), *graph.edge_predictors)):
        raise ValueError("unsupported custom graph map")
    specification = {
        "config": asdict(model.config),
        "nodes": [asdict(n) for n in graph.nodes],
        "edges": [asdict(e) for e in graph.edges],
        "mreh": {k: getattr(model.mreh, k)
                 for k in ("rounds", "step_size", "sparsity", "create_graph")},
        "modules": [(name, type(m).__module__, type(m).__qualname__, m.extra_repr())
                    for name, m in model.named_modules()],
        "parameters": [(n, list(p.shape), str(p.dtype), p.requires_grad)
                       for n, p in model.named_parameters()],
        "buffers": [(n, list(p.shape), str(p.dtype)) for n, p in model.named_buffers()],
    }
    return _sha(_canonical(specification))


@dataclass(frozen=True)
class TrainingPlan:
    run_id: str
    code_revision: str
    architecture_sha256: str
    initial_state_sha256: str
    train_manifest_sha256: str
    validation_manifest_sha256: str
    order_seed: int
    batch_size: int
    max_steps: int
    learning_rate: float
    weight_decay: float
    max_gradient_norm: float

    def __post_init__(self):
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("nonempty run ID required")
        if not isinstance(self.code_revision, str) or not re.fullmatch(
                r"[0-9a-f]{40}", self.code_revision):
            raise ValueError("full code revision required")
        for value in (self.architecture_sha256, self.initial_state_sha256,
                      self.train_manifest_sha256, self.validation_manifest_sha256):
            _require_digest(value)
        for field in (self.order_seed, self.batch_size, self.max_steps):
            if type(field) is not int or field < 0:
                raise ValueError("invalid integer plan field")
        if self.batch_size < 1 or self.max_steps < 1:
            raise ValueError("positive batch size and step budget required")
        for value in (self.learning_rate, self.weight_decay, self.max_gradient_norm):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("finite numeric plan field required")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.max_gradient_norm <= 0:
            raise ValueError("invalid optimizer/stop settings")

    @property
    def sha256(self) -> str:
        return _sha(_canonical({"schema": CHECKPOINT_SCHEMA, **asdict(self)}))


@dataclass(frozen=True)
class ExecutionPermit:
    plan_sha256: str
    scope: str
    record: str

    def __post_init__(self):
        _require_digest(self.plan_sha256)
        if self.scope not in ("fixture", "recorded-go"):
            raise ValueError("explicit execution scope required")
        if not isinstance(self.record, str) or not self.record.strip():
            raise ValueError("execution record required")


@dataclass(frozen=True)
class StepMetrics:
    step: int
    indices: tuple[int, ...]
    loss_sum: float
    target_count: int
    input_token_count: int
    gradient_norm: float
    absent_gradient_parameters: int
    zero_gradient_parameters: int
    encoder_before: str
    encoder_after: str

    @property
    def mean_loss(self) -> float:
        return self.loss_sum / self.target_count


@dataclass(frozen=True)
class ValidationMetrics:
    loss_sum: float
    target_count: int
    input_token_count: int
    encoder_version: str

    @property
    def mean_loss(self) -> float:
        return self.loss_sum / self.target_count


def _environment() -> dict:
    return {"torch": str(torch.__version__), "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "default_dtype": str(torch.get_default_dtype()),
            "python": platform.python_version(), "machine": platform.machine(),
            "system": platform.system(), "byteorder": sys.byteorder,
            "torch_build_sha256": _sha(torch.__config__.show().encode("utf-8"))}


def _require_environment():
    if (not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()
            or torch.get_num_threads() != 1 or torch.is_inference_mode_enabled()):
        raise ValueError("require deterministic CPU reference with one thread")


def _finite_state(model):
    for t in model.state_dict().values():
        if t.device.type != "cpu" or (t.is_floating_point() and t.dtype != torch.float64):
            raise ValueError("require CPU float64 model")
        if not torch.isfinite(t).all():
            raise FloatingPointError("nonfinite model state")


def _encoder(architecture: str, state: str) -> str:
    return f"causal-v1:{architecture}:{state}"


def _run_model_batch(model: ReferenceModel, split: CausalSplit, indices,
                     *, expected_manifest_sha256: str, encoder_version: str):
    if type(model) is IntegratedNPSA:
        adapter = run_causal_batch
    elif type(model) is CausalTransformer:
        adapter = run_transformer_batch
    else:
        raise ValueError("unsupported reference model")
    return adapter(model, split, indices,
                   expected_manifest_sha256=expected_manifest_sha256,
                   encoder_version=encoder_version)


class CausalTrainingEngine:
    """Own model/optimizer/cursor; caller must independently verify recorded GO.

    No model factory, CLI, GPU, LR schedule, test evaluation, or distributed mode.
    The fixture permit is limited to tiny fixture-only datasets. A recorded-go
    permit is a caller declaration, NOT authentication of maintainer approval.
    """

    _checkpoint_schema = CHECKPOINT_SCHEMA
    _require_runtime = staticmethod(_require_environment)
    _runtime_metadata = staticmethod(_environment)
    _validate_state = staticmethod(_finite_state)
    _state_digest = staticmethod(model_state_sha256)
    _batch = staticmethod(_run_model_batch)

    @staticmethod
    def _validate_adamw(state, groups, model, steps, *, checkpoint=False):
        _validate_optimizer(state, groups, model, steps)

    def _after_restore(self, steps):
        pass

    def _checkpoint_states(self):
        return self.model.state_dict(), self._optimizer.state_dict()

    def __init__(self, model: ReferenceModel, train: CausalSplit, validation: CausalSplit,
                 plan: TrainingPlan, permit: ExecutionPermit):
        self._require_runtime()
        if permit.plan_sha256 != plan.sha256:
            raise ValueError("permit does not bind plan")
        if train.split != "train" or validation.split != "validation":
            raise ValueError("require train and validation splits only")
        validate_disjoint_splits((train, validation))
        if permit.scope == "fixture" and (
                train.dataset_id != "fixture" or len(train.examples) > 16
                or len(validation.examples) > 16 or plan.max_steps > 10):
            raise ValueError("fixture permit cannot run real data or large runs")
        if (train.manifest_sha256 != plan.train_manifest_sha256
                or validation.manifest_sha256 != plan.validation_manifest_sha256):
            raise ValueError("split manifest does not bind plan")
        if architecture_sha256(model) != plan.architecture_sha256:
            raise ValueError("model architecture does not bind plan")
        if ((type(model) is IntegratedNPSA and not model.mreh.create_graph)
                or not any(p.requires_grad for p in model.parameters())):
            raise ValueError("training requires differentiable MREH and trainable parameters")
        self._validate_state(model)
        if self._state_digest(model) != plan.initial_state_sha256:
            raise ValueError("initial weights do not bind plan")
        for split in (train, validation):
            if any(len(e.token_ids) > model.config.max_sequence_length
                   or max(e.token_ids) >= model.config.vocab_size for e in split.examples):
                raise ValueError("split exceeds model token/position bounds")
        self.model, self.train, self.validation, self.plan, self.permit = (
            model, train, validation, plan, permit)
        self._optimizer = torch.optim.AdamW(model.parameters(), lr=plan.learning_rate,
                                           weight_decay=plan.weight_decay,
                                           foreach=False, fused=False)
        self._groups = deepcopy(self._optimizer.state_dict()["param_groups"])
        self._runtime = self._runtime_metadata()
        self._steps = 0
        self._state_sha = plan.initial_state_sha256
        self._failed = False
        self._epoch_cache = (-1, ())
        self._history: list[StepMetrics] = []

    @property
    def completed_steps(self) -> int:
        return self._steps

    @property
    def history(self) -> tuple[StepMetrics, ...]:
        return tuple(self._history)

    @property
    def encoder_version(self) -> str:
        return _encoder(self.plan.architecture_sha256, self._state_sha)

    def _check(self):
        self._require_runtime()
        if self._runtime_metadata() != self._runtime:
            raise RuntimeError("runtime environment changed")
        if self._failed:
            raise RuntimeError("engine stopped; resume a verified earlier checkpoint")
        if (architecture_sha256(self.model) != self.plan.architecture_sha256
                or self._state_digest(self.model) != self._state_sha):
            self._failed = True
            raise RuntimeError("model identity changed outside training engine")

    def _indices(self, step: int) -> tuple[int, ...]:
        count = len(self.train.examples)
        batches = (count + self.plan.batch_size - 1) // self.plan.batch_size
        epoch, batch = divmod(step, batches)
        if self._epoch_cache[0] != epoch:
            order = tuple(sorted(range(count), key=lambda index: (
                _sha(_canonical([self.plan.order_seed, epoch, index])), index)))
            self._epoch_cache = (epoch, order)
        begin = batch * self.plan.batch_size
        return self._epoch_cache[1][begin:begin + self.plan.batch_size]

    def step(self) -> StepMetrics:
        self._check()
        if self._steps >= self.plan.max_steps:
            raise RuntimeError("registered step budget exhausted")
        if not torch.is_grad_enabled():
            raise ValueError("training step requires enabled gradients")
        indices = self._indices(self._steps)
        before = self.encoder_version
        old_model = deepcopy(self.model.state_dict())
        old_optimizer = deepcopy(self._optimizer.state_dict())
        self.model.train()
        self._optimizer.zero_grad(set_to_none=True)
        try:
            batch = self._batch(self.model, self.train, indices,
                                     expected_manifest_sha256=self.plan.train_manifest_sha256,
                                     encoder_version=before)
            batch.mean_loss.backward()
            norm_squared = 0.0
            absent = zero = present = 0
            for p in self.model.parameters():
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    absent += 1
                    continue
                present += 1
                if not torch.isfinite(p.grad).all():
                    raise FloatingPointError("nonfinite gradient")
                if not torch.count_nonzero(p.grad):
                    zero += 1
                norm_squared += float(p.grad.detach().square().sum())
            norm = math.sqrt(norm_squared)
            if (not present or not math.isfinite(norm)
                    or norm > self.plan.max_gradient_norm):
                raise FloatingPointError("gradient stop condition")
            self._optimizer.step()
            self._validate_state(self.model)
            self._validate_adamw(self._optimizer.state_dict(),
                                self._groups, self.model, self._steps + 1)
            next_sha = self._state_digest(self.model)
            metrics = StepMetrics(self._steps + 1, indices, float(batch.loss_sum.detach()),
                                  batch.target_count, batch.input_token_count, norm, absent, zero,
                                  before, _encoder(self.plan.architecture_sha256, next_sha))
        except Exception:
            self.model.load_state_dict(old_model)
            self._optimizer.load_state_dict(old_optimizer)
            self._failed = True
            raise
        finally:
            self._optimizer.zero_grad(set_to_none=True)
        self._state_sha = next_sha
        self._steps += 1
        self._history.append(metrics)
        return metrics

    def evaluate_validation(self) -> ValidationMetrics:
        self._check()
        mode = self.model.training
        self.model.eval()
        total, targets, inputs = 0.0, 0, 0
        try:
            with torch.no_grad():
                for start in range(0, len(self.validation.examples), self.plan.batch_size):
                    indices = range(start, min(start + self.plan.batch_size,
                                               len(self.validation.examples)))
                    result = self._batch(
                        self.model, self.validation, indices,
                        expected_manifest_sha256=self.plan.validation_manifest_sha256,
                        encoder_version=self.encoder_version)
                    total += float(result.loss_sum)
                    targets += result.target_count
                    inputs += result.input_token_count
            self._check()
            if not math.isfinite(total):
                raise FloatingPointError("nonfinite validation loss")
            return ValidationMetrics(total, targets, inputs, self.encoder_version)
        except Exception:
            self._failed = True
            raise
        finally:
            self.model.train(mode)

    def save_checkpoint(self, path: str | Path) -> str:
        """Publish a new immutable file; return SHA-256 for external registration."""
        self._check()
        model_state, optimizer_state = self._checkpoint_states()
        payload = {
            "schema": self._checkpoint_schema, "plan": asdict(self.plan),
            "permit": asdict(self.permit), "environment": self._runtime_metadata(),
            "steps": self._steps, "state_sha256": self._state_sha,
            "model": model_state, "optimizer": optimizer_state,
            "history": [asdict(m) for m in self.history],
        }
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        raw = buffer.getvalue()
        path = Path(path)
        # Same-directory temporary file, fsync, atomic no-overwrite hard link.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                temp.write(raw)
                temp.flush()
                os.fsync(temp.fileno())
            except BaseException:
                temp_path.unlink(missing_ok=True)
                raise
        try:
            os.link(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
        return _sha(raw)

    @classmethod
    def resume(cls, model: ReferenceModel, train: CausalSplit, validation: CausalSplit,
               plan: TrainingPlan, permit: ExecutionPermit, path: str | Path,
               *, expected_checkpoint_sha256: str) -> CausalTrainingEngine:
        """Load a trusted pinned checkpoint into a fresh, initial-weight model."""
        _require_digest(expected_checkpoint_sha256)
        raw = Path(path).read_bytes()
        if _sha(raw) != expected_checkpoint_sha256:
            raise ValueError("checkpoint file digest mismatch")
        engine = cls(model, train, validation, plan, permit)
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if (type(payload) is not dict or set(payload) != {
                "schema", "plan", "permit", "environment", "steps", "state_sha256",
                "model", "optimizer", "history"}
                or payload["schema"] != engine._checkpoint_schema
                or payload["plan"] != asdict(plan) or payload["permit"] != asdict(permit)
                or payload["environment"] != engine._runtime_metadata()):
            raise ValueError("checkpoint metadata mismatch")
        steps = payload["steps"]
        if type(steps) is not int or not 0 <= steps <= plan.max_steps:
            raise ValueError("invalid checkpoint cursor")
        state = payload["model"]
        expected = model.state_dict()
        if (type(state) not in (dict, type(expected)) or set(state) != set(expected)
                or any(not isinstance(state[k], torch.Tensor)
                       or state[k].shape != v.shape or state[k].dtype != v.dtype
                       or not torch.isfinite(state[k]).all() for k, v in expected.items())
                or _state_sha(state) != payload["state_sha256"]):
            raise ValueError("checkpoint tensor state mismatch")
        engine._validate_adamw(payload["optimizer"],
                               engine._groups, model, steps, checkpoint=True)
        if type(payload["history"]) is not list:
            raise ValueError("checkpoint history must be a list")
        history = [StepMetrics(**entry) for entry in payload["history"]]
        previous = engine.encoder_version
        if len(history) != steps:
            raise ValueError("checkpoint history length mismatch")
        for index, metric in enumerate(history):
            indices = engine._indices(index)
            targets = sum(sum(train.examples[i].target_mask) for i in indices)
            inputs = sum(len(train.examples[i].token_ids) for i in indices)
            if (metric.step != index + 1 or metric.indices != indices
                    or metric.encoder_before != previous or metric.target_count != targets
                    or metric.input_token_count != inputs
                    or type(metric.absent_gradient_parameters) is not int
                    or type(metric.zero_gradient_parameters) is not int
                    or min(metric.absent_gradient_parameters, metric.zero_gradient_parameters) < 0
                    or metric.absent_gradient_parameters + metric.zero_gradient_parameters
                       > sum(p.requires_grad for p in model.parameters())
                    or not math.isfinite(metric.loss_sum)
                    or metric.loss_sum < 0 or not math.isfinite(metric.gradient_norm)
                    or not 0 <= metric.gradient_norm <= plan.max_gradient_norm
                    or not metric.encoder_after.startswith(f"causal-v1:{plan.architecture_sha256}:")):
                raise ValueError("checkpoint history mismatch")
            _require_digest(metric.encoder_after.rsplit(":", 1)[-1])
            previous = metric.encoder_after
        if previous != _encoder(plan.architecture_sha256, payload["state_sha256"]):
            raise ValueError("checkpoint final encoder mismatch")
        model.load_state_dict(state, strict=True)
        engine._optimizer.load_state_dict(payload["optimizer"])
        engine._after_restore(steps)
        engine._steps, engine._state_sha, engine._history = steps, payload["state_sha256"], history
        return engine


def _validate_optimizer(state, groups, model, steps, *, device=torch.device("cpu")):
    """Validate fixed AdamW groups and moment shapes; absent gradients are legal."""
    if (type(state) is not dict or set(state) != {"state", "param_groups"}
            or state["param_groups"] != groups or len(groups) != 1):
        raise ValueError("optimizer group mismatch")
    params = dict(zip(groups[0]["params"], model.parameters(), strict=True))
    if type(state["state"]) is not dict or not set(state["state"]) <= set(params):
        raise ValueError("optimizer parameter identity mismatch")
    for index, entry in state["state"].items():
        if set(entry) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("optimizer moment fields mismatch")
        step = entry["step"]
        if (not isinstance(step, torch.Tensor) or step.ndim != 0 or not step.is_floating_point()
                or not math.isfinite(float(step)) or not 1 <= float(step) <= steps
                or float(step) != int(float(step))):
            raise ValueError("optimizer step mismatch")
        for name in ("exp_avg", "exp_avg_sq"):
            moment = entry[name]
            if (not isinstance(moment, torch.Tensor) or moment.shape != params[index].shape
                    or moment.dtype != params[index].dtype or moment.device != device
                    or not torch.isfinite(moment).all()
                    or (name == "exp_avg_sq" and (moment < 0).any())):
                raise ValueError("optimizer moment mismatch")
