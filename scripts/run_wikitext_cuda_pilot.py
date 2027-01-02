"""Prepare a paired GPU manifest, or execute an externally registered GO."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import time
import tempfile

import torch

from npsa.experiments.wikitext_cuda_runner import (
    ROLES, RegisteredCudaPilotEngine, RegisteredCudaPlan, authorize, check_digest,
    prepare_pair, quality_metrics, read_json,
)
from npsa.experiments.cuda_training import DEVICE


def write_new(path, value):
    # Same-directory atomic, exclusive publication; never overwrite evidence.
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                     delete=False) as stream:
        staging = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
    try:
        os.link(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def checkout_revision():
    value = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                               text=True).strip():
        raise RuntimeError("tracked checkout must be clean")
    return value


def execute(args, pair, models, train, validation, permit):
    arm = args.arm
    plan = RegisteredCudaPlan(**pair["plans"][arm])
    if args.segment_steps < 1:
        raise ValueError("positive segment budget required")
    torch.cuda.empty_cache()
    model = models[arm].to(DEVICE)
    engine_args = model, train, validation, plan, permit
    if args.resume:
        engine = RegisteredCudaPilotEngine.resume(*engine_args, args.resume,
                                                   expected_checkpoint_sha256=args.resume_sha256)
    else:
        engine = RegisteredCudaPilotEngine(*engine_args)
    start = engine.completed_steps
    if args.validate_only:
        if start != plan.max_steps:
            raise ValueError("validation recovery requires final registered checkpoint")
        out = args.output_dir / arm
        out.mkdir(parents=True, exist_ok=True)
        path = out / "validation-recovery.json"
        if path.exists():
            raise FileExistsError(path)
        v = engine.evaluate_validation()
        recovered = {"status": "FIXED_SAMPLE_VALIDATION_RECOVERED", "arm": arm,
                     "pair_sha256": pair["pair_sha256"], "plan_sha256": plan.sha256,
                     "go_file_sha256": permit.go_file_sha256,
                     "checkpoint_sha256": args.resume_sha256,
                     "fixed_sample_validation": {**asdict(v), **quality_metrics(v.loss_sum, v.target_count)},
                     "test_evaluation": "not performed"}
        write_new(path, recovered)
        print(json.dumps(recovered, indent=2, sort_keys=True, allow_nan=False))
        return
    if start >= plan.max_steps:
        raise ValueError("registered step budget exhausted; use explicit validation recovery if needed")
    stop = min(plan.max_steps, start + args.segment_steps)
    out = args.output_dir / arm
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / f"segment-{start:06d}-{stop:06d}.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    # Checkpoint each successful step; if interrupted, externally register its
    # displayed hash before resuming. No overwrite or automatic untrusted resume.
    checkpoints = []
    measurements = []
    if start == 0:
        ckpt = out / "step-000000.pt"
        digest = engine.save_checkpoint(ckpt)
        checkpoints.append({"file": ckpt.name, "sha256": digest})
        print(json.dumps(checkpoints[-1]), flush=True)
    for _ in range(start, stop):
        ckpt = out / f"step-{engine.completed_steps+1:06d}.pt"
        if ckpt.exists():
            raise FileExistsError(ckpt)
        torch.cuda.synchronize(DEVICE)
        torch.cuda.reset_peak_memory_stats(DEVICE)
        begin = time.perf_counter()
        metric = engine.step()
        torch.cuda.synchronize(DEVICE)
        elapsed = time.perf_counter() - begin
        measurements.append({"step": metric.step, "seconds": elapsed,
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated(DEVICE),
                             "peak_reserved_bytes": torch.cuda.max_memory_reserved(DEVICE),
                             **quality_metrics(metric.loss_sum, metric.target_count)})
        digest = engine.save_checkpoint(ckpt)
        checkpoints.append({"file": ckpt.name, "sha256": digest})
        print(json.dumps({"checkpoint": checkpoints[-1], "measurement": measurements[-1]}),
              flush=True)
    validation_result = None
    if stop == plan.max_steps:
        v = engine.evaluate_validation()
        validation_result = {**asdict(v), **quality_metrics(v.loss_sum, v.target_count)}
    segment = {"status": "ENGINEERING_PILOT_SEGMENT_COMPLETE", "arm": arm,
               "pair_sha256": pair["pair_sha256"], "plan_sha256": plan.sha256,
               "go_file_sha256": permit.go_file_sha256,
               "runtime": pair["runtime"], "start_step": start, "stop_step": stop,
               "history": [asdict(m) for m in engine.history[start:stop]],
               "measurements": measurements, "checkpoints": checkpoints,
               "fixed_sample_validation": validation_result,
               "test_evaluation": "not performed",
               "measurement_limit": "step wall time includes integrity, rollback snapshots and sync; engineering only"}
    write_new(report_path, segment)
    print(json.dumps(segment, indent=2, sort_keys=True, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--proposal", required=True, type=Path)
    parser.add_argument("--proposal-sha256", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--validation-windows", type=int, default=128)
    parser.add_argument("--validation-seed", type=int, default=456)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--arm", choices=ROLES)
    parser.add_argument("--pair", type=Path)
    parser.add_argument("--pair-sha256")
    parser.add_argument("--go", type=Path)
    parser.add_argument("--go-sha256")
    parser.add_argument("--segment-steps", type=int, default=10)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha256")
    args = parser.parse_args()
    execution_fields = (args.arm, args.pair, args.pair_sha256, args.go, args.go_sha256)
    if args.execute and not all(execution_fields):
        parser.error("execution requires arm, pinned pair and externally recorded pinned GO")
    if not args.execute and (any(execution_fields) or args.resume or args.resume_sha256):
        parser.error("preparation cannot accept execution or resume fields")
    if args.validate_only and (not args.execute or not args.resume):
        parser.error("validation recovery requires execute and pinned final checkpoint")
    if bool(args.resume) != bool(args.resume_sha256):
        parser.error("resume requires checkpoint and independently registered digest")
    permit = None
    if args.execute:
        registered = read_json(args.pair)
        # Fail before GPU/data allocation when no exact GO is present.
        permit = authorize(registered, expected_pair_sha256=args.pair_sha256,
                           go_file=args.go, expected_go_file_sha256=args.go_sha256,
                           arm=args.arm)
    configure()
    proposal = read_json(args.proposal)
    pair, models, train, validation = prepare_pair(
        args.directory, proposal, expected_proposal_sha256=args.proposal_sha256,
        code_revision=checkout_revision(), validation_windows=args.validation_windows,
        validation_seed=args.validation_seed)
    if not args.execute:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_new(args.output_dir / "paired-preparation.json", pair)
        print(json.dumps(pair, indent=2, sort_keys=True))
        return
    check_digest(pair, "pair_sha256", args.pair_sha256)
    if pair != registered:
        raise ValueError("fresh paired preparation differs from registered pair")
    execute(args, pair, models, train, validation, permit)


if __name__ == "__main__":
    main()
