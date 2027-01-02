"""Exercise the CUDA-only training/checkpoint path with fixed synthetic tokens."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import tempfile

import torch

from npsa.experiments.causal_data import CausalExample, CausalSplit
from npsa.experiments.causal_training import ExecutionPermit, architecture_sha256
from npsa.experiments.cuda_training import (
    CudaCausalTrainingEngine, CudaTrainingPlan, cuda_model_state_sha256,
    cuda_runtime_metadata, cuda_runtime_sha256,
)
from npsa.experiments.model_factory import (
    build_reference, parameter_budget, proposed_wikitext_reference, proposed_wikitext_grid,
)
from npsa.experiments.transformer_baseline import build_transformer


def fixtures():
    def row(name, digest, tokens, mask):
        return CausalExample(name, "doc-"+name, digest*64, tokens, mask)
    train = CausalSplit("fixture", "cuda-v1", "train", "toy", "a"*64, (
        row("a", "b", (1, 2, 3, 4), (False, True, True, True)),
        row("b", "c", (4, 0, 6, 7, 8), (False, False, True, True, True)),
        row("c", "d", (8, 9), (False, True)),
    ))
    val = replace(train, split="validation", examples=(
        row("v", "e", (1, 3, 5, 2), (False, True, False, True)),
        row("w", "f", (4, 2), (False, True)),
    ))
    return train, val


def check(condition, label):
    if not condition:
        raise RuntimeError("fixture failed: "+label)


def test_model(factory, revision):
    train, val = fixtures()
    def model():
        return factory().to(device="cuda:0", dtype=torch.float32)
    initial = model()
    plan = CudaTrainingPlan("synthetic-cuda-resume", revision, architecture_sha256(initial),
                            cuda_model_state_sha256(initial), train.manifest_sha256,
                            val.manifest_sha256, 123, 2, 4, .001, .01, 1000.,
                            cuda_runtime_sha256())
    permit = ExecutionPermit(plan.sha256, "fixture", "synthetic checkpoint test only")
    args = (train, val, plan, permit)
    uninterrupted = CudaCausalTrainingEngine(initial, *args)
    interrupted = CudaCausalTrainingEngine(model(), *args)
    for _ in range(2):
        check(uninterrupted.step() == interrupted.step(), "pre-resume exact history")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "step2.pt"
        digest = interrupted.save_checkpoint(path)
        del interrupted
        resumed = CudaCausalTrainingEngine.resume(model(), *args, path,
                                                    expected_checkpoint_sha256=digest)
        check(resumed.completed_steps == 2, "cursor")
        check(resumed.evaluate_validation() == uninterrupted.evaluate_validation(),
              "validation and mask")
        for _ in range(2):
            check(resumed.step() == uninterrupted.step(), "post-resume exact history")
        check(resumed.history == uninterrupted.history, "full history")
        check(resumed.encoder_version == uninterrupted.encoder_version, "model identity")
        a = resumed._optimizer.state_dict()["state"]
        b = uninterrupted._optimizer.state_dict()["state"]
        check(a.keys() == b.keys(), "optimizer keys")
        check(all(torch.equal(t, b[i][k]) for i, entry in a.items()
                  for k, t in entry.items()), "optimizer exact state")
        try:
            resumed.step()
        except RuntimeError as exc:
            check("budget" in str(exc), "budget guard")
        else:
            raise RuntimeError("step budget guard failed")
    validation = resumed.evaluate_validation()
    check(validation.target_count == 3 and validation.input_token_count == 6,
          "validation target and input counts")
    check(sum(m.target_count for m in resumed.history) == 14, "train target counts")
    return {"steps": resumed.completed_steps, "targets": 14,
            "validation_targets": validation.target_count,
            "exact_resume": True, "optimizer_exact": True, "budget_guard": True,
            "plan_sha256": plan.sha256, "final_state_sha256": cuda_model_state_sha256(resumed.model)}


def main():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                               text=True).strip():
        raise RuntimeError("tracked checkout must be clean")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = cuda_runtime_metadata()
    spec = proposed_wikitext_reference()
    def npsa():
        return build_reference(spec, seed=1)
    cfg = proposed_wikitext_grid(parameter_budget(npsa()).allocated).config
    def transformer():
        return build_transformer(cfg, seed=1)
    result = {"status": "CUDA_TRAINING_FIXTURE_PASS", "code_revision": revision,
              "runtime": runtime, "npsa": test_model(npsa, revision),
              "transformer": test_model(transformer, revision)}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
