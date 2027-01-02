"""CPU-verifiable safety gates; no claim of CUDA execution from these tests."""
from dataclasses import asdict, replace

import pytest
import torch

from npsa.experiments.causal_training import ExecutionPermit
from npsa.experiments.cuda_training import (
    CudaCausalTrainingEngine, CudaTrainingPlan, require_cuda_runtime,
    _portable, _validate_cuda_state,
)
from test_causal_training import setup


def test_no_implicit_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no CPU fallback"):
        require_cuda_runtime()
    model, train, val, base, _ = setup()
    plan = CudaTrainingPlan(**asdict(base), runtime_sha256="1"*64)
    with pytest.raises(RuntimeError, match="no CPU fallback"):
        CudaCausalTrainingEngine(model, train, val, plan,
                                 ExecutionPermit(plan.sha256, "fixture", "test"))


def test_cuda_plan_domain_and_runtime_binding():
    _, _, _, base, _ = setup()
    plan = CudaTrainingPlan(**asdict(base), runtime_sha256="1"*64)
    assert plan.sha256 != base.sha256
    assert plan.sha256 != replace(plan, runtime_sha256="2"*64).sha256
    with pytest.raises(ValueError, match="SHA-256"):
        replace(plan, runtime_sha256="wrong")


def test_cuda_engine_rejects_nonfixture_even_before_cuda():
    model, train, val, base, permit = setup()
    with pytest.raises(ValueError, match="device-bound"):
        CudaCausalTrainingEngine(model, train, val, base, permit)
    plan = CudaTrainingPlan(**asdict(base), runtime_sha256="1"*64)
    with pytest.raises(ValueError, match="fixture-only"):
        CudaCausalTrainingEngine(model, train, val, plan,
                                 ExecutionPermit(plan.sha256, "recorded-go", "test"))


def test_portable_snapshot_independent_and_cpu_model_rejected():
    model, *_ = setup()
    with pytest.raises(ValueError, match="CUDA:0"):
        _validate_cuda_state(model)
    src = torch.ones(3, requires_grad=True)
    out = _portable({"x": [src]})["x"][0]
    assert out.device.type == "cpu" and not out.requires_grad
    out.zero_()
    assert torch.equal(src, torch.ones(3))
