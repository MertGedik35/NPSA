"""Reproducible equivalent of the Colab grouped-read diagnostic, no training.
Run outside the clean, pinned original checkout with its src on PYTHONPATH.
The candidate modules must be on the script path. Paths are explicit.
"""
import argparse
import collections
from contextlib import ExitStack, nullcontext
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from npsa.experiments.cuda_training import (
    DEVICE, _cuda_batch, cuda_model_state_sha256, cuda_runtime_sha256,
)
from npsa.experiments.model_factory import build_reference, proposed_wikitext_reference
from npsa.experiments.wikitext import load_wikitext_split
from npsa.kia.routing import KIAReference
from npsa.kia.records import ChunkRecord
from npsa.kia.store import StoreSnapshot
from kia_grouped_read_candidate import grouped_scope

LABELS = ("reference", "prior_best", "grouped")
ORDER = ("reference", "prior_best", "grouped", "grouped", "prior_best",
         "reference", "prior_best", "reference", "grouped")
CANDIDATE_REVISION = "0db9916d80d4038904fb74b173b8a08637982ee6"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def parity(a, b):
    assert torch.equal(a[0], b[0]) and a[2] == b[2] and len(a[1]) == len(b[1])
    assert all(torch.equal(x, y) for x, y in zip(a[1], b[1]))
    assert a[3].keys() == b[3].keys()
    for k, x in a[3].items():
        y = b[3][k]
        assert (x is None) == (y is None), k
        if x is not None:
            assert torch.equal(x, y), k

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "directory", "pair", "proposal", "segment", "summary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate-revision", default=CANDIDATE_REVISION)
    a = parser.parse_args()
    pair = json.loads(a.pair.read_text())
    proposal = json.loads(a.proposal.read_text())
    summary = json.loads(a.summary.read_text())
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=a.reference,
                                   text=True).strip() == pair["code_revision"]
    assert not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                       cwd=a.reference, text=True).strip()
    assert sha(a.segment) == summary["npsa"]["report_sha256"]
    history = json.loads(a.segment.read_text())["history"]
    p = pair["plans"]["npsa"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert cuda_runtime_sha256() == p["runtime_sha256"]
    settings = proposal["settings"]
    split = load_wikitext_split(a.directory, split="train", max_sequence_length=128,
                                 context_bytes=settings["context_bytes"],
                                 allow_repeated_train_titles=True).split
    assert split.manifest_sha256 == p["train_manifest_sha256"]
    model = build_reference(proposed_wikitext_reference(), seed=settings["seed"]).float().to(DEVICE).train()
    before = cuda_model_state_sha256(model)
    assert before == p["initial_state_sha256"]

    def run(label, row, detail=False):
        routes = []
        counts = collections.Counter()
        scope = nullcontext() if label == "reference" else grouped_scope(grouped=(label == "grouped"))
        with scope, ExitStack() as stack:
            if detail:
                for cls, name in ((StoreSnapshot, "get_record"),
                                  (StoreSnapshot, "validate_coherence"), (ChunkRecord, "validate")):
                    original = getattr(cls, name)
                    def counted(*args, _fn=original, _name=name, **kwargs):
                        counts[_name] += 1
                        return _fn(*args, **kwargs)
                    stack.enter_context(patch.object(cls, name, counted))
                original_read = KIAReference.read_prepared
                def captured(self, *args, **kwargs):
                    out = original_read(self, *args, **kwargs)
                    routes.append(tuple(getattr(out, f.name).detach().cpu()
                                        if isinstance(getattr(out, f.name), torch.Tensor)
                                        else getattr(out, f.name) for f in fields(out)))
                    return out
                stack.enter_context(patch.object(KIAReference, "read_prepared", captured))
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t = time.perf_counter()
            batch = _cuda_batch(model, split, row["indices"],
                                expected_manifest_sha256=p["train_manifest_sha256"],
                                encoder_version=history[0]["encoder_before"])
            torch.cuda.synchronize()
            f = time.perf_counter()
            batch.mean_loss.backward()
            torch.cuda.synchronize()
            b = time.perf_counter()
            values = (batch.loss_sum.detach().cpu(),
                      tuple(r.logits.detach().cpu() for r in batch.rows),
                      tuple((r.record_spans, r.record_token_ids) for r in batch.rows),
                      {k: None if v.grad is None else v.grad.detach().cpu()
                       for k, v in model.named_parameters()})
            assert batch.target_count == row["target_count"]
            if row["step"] == 1:
                torch.testing.assert_close(values[0], torch.tensor(row["loss_sum"]),
                                           rtol=1e-6, atol=1e-5)
        return {"forward_s": f-t, "backward_s": b-f, "total_s": b-t}, values, routes, dict(counts)

    row = history[0]
    _, expected, _, _ = run("reference", row)
    for label in LABELS[1:]:
        _, actual, _, _ = run(label, row)
        parity(expected, actual)
    timings = {label: [] for label in LABELS}
    for label in ORDER:
        metrics, actual, _, _ = run(label, row)
        parity(expected, actual)
        timings[label].append(metrics)
        print("TIMING", label, metrics, flush=True)
    medians = {k: {field: statistics.median(v[field] for v in rows)
                   for field in ("forward_s", "backward_s", "total_s")}
               for k, rows in timings.items()}
    counts_by_batch = []
    for row in (history[0], history[59]):
        _, expected, ref_routes, ref_counts = run("reference", row, detail=True)
        _, actual, grouped_routes, grouped_counts = run("grouped", row, detail=True)
        parity(expected, actual)
        assert len(ref_routes) == len(grouped_routes)
        for ar, br in zip(ref_routes, grouped_routes):
            for x, y in zip(ar, br):
                if isinstance(x, torch.Tensor):
                    assert torch.equal(x, y)
                else:
                    assert x == y
        counts_by_batch.append({"indices": row["indices"], "route_reads": len(ref_routes),
                                "reference": ref_counts, "grouped": grouped_counts})
        print("COUNTS_AND_PARITY", counts_by_batch[-1], flush=True)
    assert before == cuda_model_state_sha256(model)
    result = {
        "scope": "first registered batch 3 interleaved synchronized forward/backward runs per path; separate two-batch full route and access parity and call count instrumented runs; no optimizer",
        "reference_revision": pair["code_revision"], "candidate_revision": a.candidate_revision,
        "pair_sha256": pair["pair_sha256"], "initial_state_unchanged": before,
        "timings": timings, "medians": medians, "counts_by_batch": counts_by_batch,
        "speedups": {k: medians["reference"]["total_s"]/v["total_s"] for k, v in medians.items()},
        "grouped_speedup_vs_prior": medians["prior_best"]["total_s"]/medians["grouped"]["total_s"],
        "parity": "bit-exact logits, loss, all parameter gradients, spans/token IDs and complete KIAReadResult for both batches",
    }
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
    print("GROUPED_RESULT", a.output, sha(a.output), flush=True)

if __name__ == "__main__":
    main()
