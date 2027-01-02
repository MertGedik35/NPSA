"""Prospective single-GPU FP32 fixture engine; real-data execution is disabled."""

from dataclasses import asdict, dataclass
import os

import torch

from npsa.experiments.causal_data import _run_causal_batch
from npsa.experiments.transformer_baseline import CausalTransformer, _run_transformer_batch
from npsa.experiments.causal_training import (
    CausalTrainingEngine, TrainingPlan, _canonical, _sha, _require_digest,
    _environment, _require_environment, _state_sha, _validate_optimizer,
)
from npsa.model import IntegratedNPSA

CUDA_SCHEMA = "npsa-cuda-training-fixture-v1"
DEVICE = torch.device("cuda:0")


def require_cuda_runtime():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback")
    _require_environment()
    if (os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8")
            or torch.cuda.current_device() != 0
            or torch.get_float32_matmul_precision() != "highest"
            or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu")):
        raise ValueError("require CUDA:0, strict FP32, no autocast, deterministic cuBLAS")


def cuda_runtime_metadata():
    require_cuda_runtime()
    props = torch.cuda.get_device_properties(DEVICE)
    return {**_environment(), "device": str(DEVICE), "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "gpu": props.name,
            "capability": list(torch.cuda.get_device_capability(DEVICE)),
            "total_memory": props.total_memory,
            "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "matmul_precision": torch.get_float32_matmul_precision(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32}


def cuda_runtime_sha256():
    return _sha(_canonical(cuda_runtime_metadata()))


def _portable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_portable(item) for item in value)
    return value


def _validate_cuda_state(model):
    for tensor in (*model.parameters(), *model.buffers(), *model.state_dict().values()):
        if tensor.device != DEVICE or (tensor.is_floating_point() and tensor.dtype != torch.float32):
            raise ValueError("require CUDA:0 float32 model")
        if not torch.isfinite(tensor).all():
            raise FloatingPointError("nonfinite model state")


def cuda_model_state_sha256(model):
    _validate_cuda_state(model)
    return _state_sha(_portable(model.state_dict()))


@dataclass(frozen=True)
class CudaTrainingPlan(TrainingPlan):
    runtime_sha256: str

    def __post_init__(self):
        super().__post_init__()
        _require_digest(self.runtime_sha256)

    @property
    def sha256(self):
        return _sha(_canonical({"schema": CUDA_SCHEMA, **asdict(self)}))


def _cuda_batch(model, split, indices, *, expected_manifest_sha256, encoder_version):
    if type(model) is IntegratedNPSA:
        adapter = _run_causal_batch
    elif type(model) is CausalTransformer:
        adapter = _run_transformer_batch
    else:
        raise ValueError("unsupported reference model")
    return adapter(model, split, indices, expected_manifest_sha256=expected_manifest_sha256,
                   encoder_version=encoder_version, device=DEVICE, dtype=torch.float32)


class CudaCausalTrainingEngine(CausalTrainingEngine):
    """Separate prospective GPU path, with device-bound plan and checkpoint.

    Only tiny fixture permits are accepted, even if caller declares recorded-go.
    No AMP, timing, speed comparison, real corpus, or cross-device resume.
    """
    _checkpoint_schema = CUDA_SCHEMA
    _require_runtime = staticmethod(require_cuda_runtime)
    _runtime_metadata = staticmethod(cuda_runtime_metadata)
    _validate_state = staticmethod(_validate_cuda_state)
    _state_digest = staticmethod(cuda_model_state_sha256)
    _batch = staticmethod(_cuda_batch)

    def __init__(self, model, train, validation, plan, permit):
        if type(plan) is not CudaTrainingPlan:
            raise ValueError("device-bound CUDA training plan required")
        if permit.scope != "fixture":
            raise ValueError("CUDA engine is fixture-only; real data disabled")
        if plan.runtime_sha256 != cuda_runtime_sha256():
            raise ValueError("runtime does not bind CUDA plan")
        super().__init__(model, train, validation, plan, permit)

    @staticmethod
    def _validate_adamw(state, groups, model, steps, *, checkpoint=False):
        _validate_optimizer(state, groups, model, steps,
                            device=torch.device("cpu") if checkpoint else DEVICE)
        # Noncapturable, nonfused AdamW has CPU step scalars.
        if any(entry["step"].device.type != "cpu" for entry in state["state"].values()):
            raise ValueError("AdamW step scalar must remain on CPU")

    def _after_restore(self, steps):
        self._validate_adamw(self._optimizer.state_dict(), self._groups, self.model, steps)

    def _checkpoint_states(self):
        return _portable(self.model.state_dict()), _portable(self._optimizer.state_dict())
