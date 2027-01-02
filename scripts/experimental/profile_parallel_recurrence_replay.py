"""Reproducible equivalent of the Colab parallel-recurrence diagnostic, no training.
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
from parallel_recurrence_candidate import recurrence_scope
from npsa.model import stage
from npsa.mreh.reference import DenseMREHReference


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
    for name in ("reference", "directory", "pair", "proposal", "segment", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate-revision", required=True)
    a = parser.parse_args()
    pair = json.loads(a.pair.read_text())
    proposal = json.loads(a.proposal.read_text())
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=a.reference,
                                   text=True).strip() == pair["code_revision"]
    assert not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                       cwd=a.reference, text=True).strip()
    assert sha(a.segment) == "8aaf42c3563905f4dadf44f47d0439de7977206d2c571e2e631f117208c53014"
    prior = json.loads(a.segment.read_text())
    assert prior["pair_sha256"] == pair["pair_sha256"] == "9eebda5faef2dc961b9bfff6e0522788dbb63cae4be4e75b0ca137187cfa6f0f"
    indices = [x["indices"] for x in prior["checks"]["context"]]
    assert indices == [[22423,82824],[93114,78843]]
    history = [dict(step=1,indices=indices[0],target_count=192,loss_sum=1104.1085205078125,encoder_before="independent-initial-diagnostic"),dict(step=60,indices=indices[1],target_count=223)]
    p = pair["plans"]["npsa"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = cuda_runtime_sha256()
    assert torch.cuda.get_device_name(0) == "Tesla T4"
    print("RUNTIME", runtime, "matches_previous", runtime==p["runtime_sha256"], flush=True)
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
        host_seconds = collections.defaultdict(float)
        counts = collections.Counter()
        scope = nullcontext() if label == "reference" else recurrence_scope(mode=label)
        with scope, ExitStack() as stack:
            if detail:
                for cls, name in ((StoreSnapshot, "get_record"),
                                  (StoreSnapshot, "validate_coherence"), (ChunkRecord, "validate")):
                    original = getattr(cls, name)
                    def counted(*args, _fn=original, _name=name, **kwargs):
                        counts[_name] += 1
                        return _fn(*args, **kwargs)
                    stack.enter_context(patch.object(cls, name, counted))
                for obj, name in ((stage, "delta_memory_sequential"),(stage, "sequential_affine_scan"),
                                  (DenseMREHReference, "forward"),(StoreSnapshot, "validate_coherence"),
                                  (ChunkRecord, "validate")):
                    original = getattr(obj, name)
                    def timed(*args, _fn=original, _name=name, **kwargs):
                        start=time.perf_counter()
                        try: return _fn(*args, **kwargs)
                        finally: host_seconds[_name]+=time.perf_counter()-start
                    stack.enter_context(patch.object(obj,name,timed))
                original_read = KIAReference.read_prepared
                def captured(self, *args, **kwargs):
                    start=time.perf_counter()
                    out = original_read(self, *args, **kwargs)
                    host_seconds["read_prepared"]+=time.perf_counter()-start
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
        return {"forward_s": f-t, "backward_s": b-f, "total_s": b-t}, values, routes, dict(host_seconds)

    def compare(a,b,exact):
        assert a[2]==b[2] and a[3].keys()==b[3].keys() and len(a[1])==len(b[1])
        errors=[]
        def check(x,y):
            if exact: assert torch.equal(x,y)
            else: torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)
            if x.numel(): errors.append(float((x-y).abs().max()))
        check(a[0],b[0])
        for x,y in zip(a[1],b[1]): check(x,y)
        for k,x in a[3].items():
            y=b[3][k]; assert (x is None)==(y is None)
            if x is not None: check(x,y)
        return max(errors,default=0.)
    labels=['reference','context','delta','scan','both']; timings={k:[] for k in labels}; checks={k:[] for k in labels}; failed={}
    for row in (history[0],history[1]):
        _,expected,ref_routes,ref_scope=run('reference',row,detail=True)
        checks["reference"].append({"indices":row["indices"],"inclusive_host_s":ref_scope})
        for label in labels[1:]:
            if label in failed: continue
            try:
                _,actual,routes,scopes=run(label,row,detail=True)
                err=compare(expected,actual,label=='reference')
                assert len(ref_routes)==len(routes)
                for ar,br in zip(ref_routes,routes):
                    for x,y in zip(ar,br):
                        if isinstance(x,torch.Tensor):
                            if label=='reference' or not x.is_floating_point(): assert torch.equal(x,y)
                            else: torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)
                        else: assert x==y
                checks[label].append({'indices':row['indices'],'route_reads':len(routes),'max_abs_loss_logits_grad':err,'inclusive_host_s':scopes})
                print('PARITY',label,checks[label][-1],flush=True)
            except (AssertionError,RuntimeError) as e:
                failed[label]=str(e); print('REJECT',label,str(e),flush=True)
    row=history[0]; _,expected,_,_=run('reference',row)
    for label in ('reference','context','delta','scan','both','both','scan','delta','context','reference','delta','reference','both','context','scan'):
        if label in failed: continue
        metrics,actual,_,_=run(label,row)
        try: compare(expected,actual,label=='reference')
        except (AssertionError,RuntimeError) as e: failed[label]=str(e); print('REJECT',label,str(e),flush=True); continue
        timings[label].append(metrics); print('TIMING',label,metrics,flush=True)
    medians={k:{f:statistics.median(v[f] for v in rows) for f in ('forward_s','backward_s','total_s')} for k,rows in timings.items() if rows and k not in failed}
    assert before==cuda_model_state_sha256(model)
    result={'candidate_revision':a.candidate_revision,'reference_revision':pair['code_revision'],'pair_sha256':pair['pair_sha256'],'runtime_sha256':runtime,'matches_original_runtime':runtime==p['runtime_sha256'],'initial_state_unchanged':before,'checks':checks,'failed':failed,'timings':timings,'medians':medians,'scope':'Independent new session using two previously recorded train batch indices at verified initial weights, diagnostic encoder label, prior vector-result SHA verified; three interleaved repeats for accepted paths; no optimizer; candidate FP32 tolerance 1e-5 relative 1e-6 absolute, all discrete metadata exact'}
    output=a.output
    with output.open('x') as f: json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
    print('RECURRENCE_RESULT',hashlib.sha256(output.read_bytes()).hexdigest(),flush=True)
    print(output.read_text(),flush=True)
if __name__ == "__main__": main()
