"""Prospective device-parity fixture, not a benchmark or real-data trainer."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import os
import platform

import torch
from torch.nn import functional as F

from npsa.experiments.model_factory import (
    build_reference, proposed_wikitext_reference, proposed_wikitext_grid, parameter_budget,
)
from npsa.experiments.transformer_baseline import build_transformer
from npsa.kia.store import absolute_block_spans
from npsa.model import IntegratedNPSA

# Prospective diagnostic thresholds, NOT registered global FP32 tolerances.
ATOL = 1e-5
RTOL = 1e-4
ADAMW_EPS = 1e-6  # Fixture-only; near-zero gradients amplify roundoff at eps=1e-8.
SEED = 1
TOKENS = tuple((i * 13 + 7) % 257 for i in range(25))


@dataclass(frozen=True)
class Comparison:
    tensors: int
    max_abs_error: float


def compare_tensors(reference: dict, actual: dict, *, label: str) -> Comparison:
    if reference.keys() != actual.keys() or not reference:
        raise ValueError(f"{label}: tensor identities differ")
    maximum = 0.0
    compared = 0
    for name, left in reference.items():
        right = actual[name]
        if left is None or right is None:
            if left is not None or right is not None:
                raise ValueError(f"{label}: gradient presence differs: {name}")
            continue
        if left.shape != right.shape or not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise ValueError(f"{label}: invalid tensor: {name}")
        a, b = left.detach().cpu().double(), right.detach().cpu().double()
        if a.numel():
            maximum = max(maximum, float((a-b).abs().max()))
        torch.testing.assert_close(b, a, atol=ATOL, rtol=RTOL,
                                   msg=lambda message: f"{label}: {name}\n{message}")
        compared += 1
    if not compared:
        raise ValueError(f"{label}: no comparable tensors")
    return Comparison(compared, maximum)


def _state(model):
    return {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}


def _forward(model, tokens):
    if isinstance(model, IntegratedNPSA):
        store = model.create_store(session_id="parity", encoder_version="fixture")
        out = model(tokens, encoder_version="fixture", session_ids=("parity",), stores=(store,))
        snapshot = store.snapshot(expected_encoder_version="fixture")
        snapshot.validate()
        if any(r.encoder_version != "fixture" or r.session_id != "parity" for r in snapshot.records):
            raise RuntimeError("record metadata mismatch")
        spans = tuple((r.token_start, r.token_end) for r in snapshot.records)
        ids = tuple(t for r in snapshot.records for t in r.token_ids.tolist())
        if spans != absolute_block_spans(tokens.shape[1], model.config.routing_block_size) or ids != tuple(tokens[0].tolist()):
            raise RuntimeError("exact record or span failure")
        trace = []
        tensors = {"logits": out.logits, "unfused": out.unfused_logits,
                   "pre_fusion": out.pre_fusion_hidden, "fused": out.fused_hidden}
        tensors.update({f"stage/{i}": t for i,t in enumerate(out.stage_hidden)})
        tensors.update({f"graph/{k}": t for k,t in out.graph_states.items()})
        for b in out.session_traces[0].blocks:
            if b.snapshot_version != b.chunk_id or b.published_version != b.chunk_id + 1:
                raise RuntimeError("atomic publication clock mismatch")
            selected = tuple(tuple(map(tuple, read.selected_chunk_ids.tolist())) for read in b.stage_reads)
            shortlist = tuple(b.prepared.shortlist_ids.tolist())
            if any(i >= b.chunk_id or i < 0 for i in shortlist) or any(
                    i >= b.chunk_id or i < 0 for stage in selected for row in stage for i in row):
                raise RuntimeError("current/future record visible")
            trace.append((b.chunk_id,b.token_start,b.token_end,b.snapshot_version,b.published_version,shortlist,selected))
            for i,read in enumerate(b.stage_reads):
                tensors[f"block/{b.chunk_id}/{i}/context"] = read.context_read
                tensors[f"block/{b.chunk_id}/{i}/weights"] = read.selected_weights
        return tensors, tuple(trace)
    return {"logits": model(tokens)}, ()


def _fixture(model):
    device = next(model.parameters()).device
    tokens = torch.tensor([TOKENS], dtype=torch.int64, device=device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0., eps=ADAMW_EPS, foreach=False, fused=False)
    tensors, trace = _forward(model, tokens)
    loss = F.cross_entropy(tensors["logits"][:, :-1].reshape(-1, model.config.vocab_size), tokens[:, 1:].reshape(-1))
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite fixture loss")
    tensors = {k:v.detach().cpu().clone() for k,v in tensors.items()}
    tensors["loss"] = loss.detach().cpu()
    # Future mutation before optimizer: prefix must not use future data.
    mutated = tokens.clone()
    mutated[:, -1] = (mutated[:, -1] + 1) % model.config.vocab_size
    other, mutated_trace = _forward(model, mutated)
    if trace[:-1] != mutated_trace[:-1]:
        raise RuntimeError("future mutation changed earlier routing")
    torch.testing.assert_close(other["logits"][:, :-1].detach().cpu(), tensors["logits"][:, :-1],
                               atol=ATOL, rtol=RTOL)
    loss.backward()
    gradients = {k: None if p.grad is None else p.grad.detach().cpu().clone() for k,p in model.named_parameters()}
    if not any(g is not None and torch.count_nonzero(g) for g in gradients.values()):
        raise RuntimeError("no nonzero gradients")
    if any(g is not None and not torch.isfinite(g).all() for g in gradients.values()):
        raise FloatingPointError("nonfinite gradients")
    opt.step()
    return tensors, trace, gradients, _state(model)


def _compare_fixture(a,b):
    if a[1] != b[1]:
        raise ValueError("discrete routing or publication trace differs")
    return {label: asdict(compare_tensors(a[i], b[i], label=label))
            for i,label in ((0,"forward"),(2,"gradients"),(3,"post_update"))}


def _test_model(initial, target):
    # Generate once on CPU, then cast once; never independently initialize CUDA.
    cpu32 = deepcopy(initial).float()
    candidate = deepcopy(cpu32).to(target)
    transferred = _state(candidate)
    if any(not torch.equal(v, transferred[k]) for k,v in _state(cpu32).items()):
        raise RuntimeError("initial float32 transfer mismatch")
    ref64 = _fixture(initial)
    ref32 = _fixture(cpu32)
    actual = _fixture(candidate)
    return {"cpu64_to_cpu32": _compare_fixture(ref64, ref32),
            "cpu32_to_target": _compare_fixture(ref32, actual),
            "parameters": parameter_budget(candidate).allocated}


def run_preflight(*, device: str = "cuda", code_revision: str) -> dict:
    """Use only fixed toy tokens; no timing, no actual corpus, no authorization."""
    if len(code_revision) != 40 or any(c not in "0123456789abcdef" for c in code_revision):
        raise ValueError("full source revision required")
    if device not in ("cpu", "cuda"):
        raise ValueError("only cpu self-test or actual cuda preflight supported")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback")
    if device == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG before starting Python")
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError("strict deterministic algorithms required")
    if torch.get_num_threads() != 1:
        raise RuntimeError("one CPU thread required")
    if torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError("full float32 matmul precision required")
    if device == "cuda" and (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
        raise RuntimeError("TF32 must be disabled")
    initial = build_reference(proposed_wikitext_reference(), seed=SEED)
    baseline = build_transformer(proposed_wikitext_grid(parameter_budget(initial).allocated).config, seed=SEED)
    return {"status": "CUDA_FIXTURE_PASS" if device == "cuda" else "CPU_SELF_TEST_ONLY",
            "code_revision": code_revision, "device": device, "torch": str(torch.__version__),
            "python": platform.python_version(), "hardware": torch.cuda.get_device_name(0) if device == "cuda" else platform.machine(),
            "cuda_runtime": torch.version.cuda, "atol": ATOL, "rtol": RTOL,
            "adamw_eps": ADAMW_EPS, "seed": SEED, "token_count": len(TOKENS), "npsa": _test_model(initial, device),
            "transformer": _test_model(baseline, device)}
