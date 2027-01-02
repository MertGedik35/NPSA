"""Five-step disposable optimizer diagnostic, not registered pilot training.

Uses the frozen adapter and AdamW settings, with no checkpoint promotion,
validation, held-out access, or change to the reference or authorization gate.
"""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import fields
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from npsa.experiments.causal_training import _sha, _canonical, _encoder, architecture_sha256
from npsa.experiments.cuda_training import (
    DEVICE, _cuda_batch, cuda_model_state_sha256, cuda_runtime_sha256,
    CudaCausalTrainingEngine, _portable, _validate_cuda_state,
)
from npsa.experiments.wikitext_cuda_runner import check_digest
from npsa.experiments.model_factory import build_reference, proposed_wikitext_reference
from npsa.experiments.wikitext import load_wikitext_split
from npsa.kia.routing import KIAReference
from npsa.model.integrated import IntegratedNPSA
from combined_candidate import combined_scope
import deferred_late_fusion_candidate as deferred

RTOL, ATOL = 1e-5, 1e-6
STEPS = 5

def order(count, seed, batch_size, steps):
    ordered = sorted(range(count), key=lambda i: (_sha(_canonical([seed, 0, i])), i))
    if steps * batch_size > count:
        raise ValueError("diagnostic requires a single epoch")
    return [ordered[i*batch_size:(i+1)*batch_size] for i in range(steps)]

class Comparison:
    """Record every numerical failure; exact checks for discrete quantities."""
    def __init__(self):
        self.groups = {}
        self.structural = []
    def exact(self, name, a, b):
        if a != b:
            self.structural.append(name)
    def value(self, group, name, a, b):
        if a is None or b is None:
            self.exact(group+"/"+name, a is None, b is None)
            return
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if a.shape != b.shape or a.dtype != b.dtype:
                self.structural.append(group+"/"+name+":shape_or_dtype")
                return
            if not a.is_floating_point():
                self.exact(group+"/"+name, torch.equal(a,b), True)
                return
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                self.structural.append(group+"/"+name+":nonfinite")
                return
            d=(a.double()-b.double()).abs()
            limit = ATOL+RTOL*a.double().abs()
            ratio=d/limit
            high=float(d.max()) if d.numel() else 0.
            worst=float(ratio.max()) if d.numel() else 0.
            fail=int((ratio>1).sum())
            g=self.groups.setdefault(group, {"max_abs":0., "max_tolerance_ratio":0.,
                                "failing_elements":0, "failing_tensors":[]})
            if worst>g["max_tolerance_ratio"]:
                g["max_tolerance_ratio"]=worst; g["worst_tensor"]=name
            g["max_abs"]=max(g["max_abs"],high)
            g["failing_elements"]+=fail
            if fail:
                g["failing_tensors"].append({"name":name,"elements":fail,"max_abs":high,
                                             "max_tolerance_ratio":worst})
        else:
            self.exact(group+"/"+name,a,b)
    def mapping(self, group, a, b):
        self.exact(group+"/keys", set(a),set(b))
        for k in a.keys() & b.keys():
            self.value(group,str(k),a[k],b[k])
    def result(self):
        return {"pass":not self.structural and not any(g["failing_elements"] for g in self.groups.values()),
                "structural_failures":self.structural,"groups":self.groups}

def capture_step(model, opt, groups, split, indices, plan, step, mode):
    assert architecture_sha256(model)==plan["architecture_sha256"]
    before=cuda_model_state_sha256(model)
    encoder=_encoder(plan["architecture_sha256"],before)
    routes=[]; activations=[]; calls=[]
    def read(self,*args,**kwargs):
        out=original_read(self,*args,**kwargs)
        routes.append({f.name:_portable(getattr(out,f.name)) for f in fields(out)})
        return out
    def forward(self,*args,**kwargs):
        out=original_forward(self,*args,**kwargs)
        activations.append({**{n:_portable(getattr(out,n)) for n in ("pre_fusion_hidden","fused_hidden","unfused_logits")},
            **{f"stage:{i}":_portable(t) for i,t in enumerate(out.stage_hidden)},
            **{f"graph:{k}":_portable(t) for k,t in out.graph_states.items()}})
        return out
    def called(*args,**kwargs):
        calls.append(1)
        return original_deferred(*args,**kwargs)
    original_deferred=deferred._deferred_session
    model.train(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); t=time.perf_counter()
    scope=nullcontext() if mode=="reference" else combined_scope(mode)
    with scope:
        original_read=KIAReference.read_prepared
        original_forward=IntegratedNPSA.forward
        with patch.object(KIAReference,"read_prepared",read), patch.object(IntegratedNPSA,"forward",forward), patch.object(deferred,"_deferred_session",called):
            batch=_cuda_batch(model,split,indices,expected_manifest_sha256=plan["train_manifest_sha256"],encoder_version=encoder)
            batch.mean_loss.backward()
    assert len(calls)==(len(indices) if mode=="deferred" else 0)
    assert batch.encoder_version==encoder and batch.manifest_sha256==plan["train_manifest_sha256"]
    grads={}; norm2=0.; absent=zero=0
    for name,p in model.named_parameters():
        if not p.requires_grad: continue
        grads[name]=_portable(p.grad)
        if p.grad is None: absent+=1; continue
        if not torch.isfinite(p.grad).all(): raise FloatingPointError(name)
        zero+=int(not torch.count_nonzero(p.grad))
        norm2+=float(p.grad.detach().square().sum())
    norm=math.sqrt(norm2)
    if absent==len(grads) or not math.isfinite(norm) or norm>plan["max_gradient_norm"]:
        raise FloatingPointError("gradient stop")
    opt.step()
    _validate_cuda_state(model)
    CudaCausalTrainingEngine._validate_adamw(opt.state_dict(),groups,model,step)
    after=cuda_model_state_sha256(model)
    torch.cuda.synchronize()
    metrics={"before":before,"after":after,"encoder_before":encoder,
             "encoder_after":_encoder(plan["architecture_sha256"],after),
             "loss_sum":float(batch.loss_sum.detach()),"target_count":batch.target_count,
             "input_token_count":batch.input_token_count,"grad_norm":norm,"absent":absent,
             "zero":zero,"route_reads":len(routes),"deferred_sessions":len(calls),
             "instrumented_seconds":time.perf_counter()-t}
    result={"metrics":metrics,"loss":_portable(batch.loss_sum),"logits":[_portable(r.logits) for r in batch.rows],
            "records":[(r.example_id,r.session_id,r.record_spans,r.record_token_ids,r.target_count) for r in batch.rows],
            "routes":routes,"activations":activations,"grads":grads,
            "weights":_portable(model.state_dict()),"optimizer":_portable(opt.state_dict())}
    opt.zero_grad(set_to_none=True)
    return result

def compare(a,b):
    c=Comparison()
    for k in ("target_count","input_token_count","absent","zero","route_reads"):
        c.exact(k,a["metrics"][k],b["metrics"][k])
    c.exact("exact_record_spans_tokens_and_session",a["records"],b["records"])
    c.value("loss","sum",a["loss"],b["loss"])
    c.value("gradient_norm","norm",torch.tensor(a["metrics"]["grad_norm"],dtype=torch.float64),torch.tensor(b["metrics"]["grad_norm"],dtype=torch.float64))
    for group in ("logits","routes","activations"):
        c.exact(group+"/count",len(a[group]),len(b[group]))
        for i,(x,y) in enumerate(zip(a[group],b[group])):
            if isinstance(x,dict):
                c.exact(group+"/"+str(i)+"/keys",set(x),set(y))
                for k in x.keys() & y.keys(): c.value(group,f"{i}/{k}",x[k],y[k])
            else: c.value(group,str(i),x,y)
    c.mapping("gradients",a["grads"],b["grads"])
    c.mapping("parameters_buffers",a["weights"],b["weights"])
    x,y=a["optimizer"],b["optimizer"]
    c.exact("optimizer_groups",x["param_groups"],y["param_groups"])
    c.exact("optimizer_state_keys",set(x["state"]),set(y["state"]))
    for k in x["state"].keys() & y["state"].keys():
        xa,xb=x["state"][k],y["state"][k]
        c.exact("optimizer_step/"+str(k),float(xa["step"]),float(xb["step"]))
        for m in ("exp_avg","exp_avg_sq"): c.value(m,str(k),xa[m],xb[m])
    return c.result()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","directory","pair","proposal","prior","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--candidate-revision",required=True)
    a=parser.parse_args()
    pair=json.loads(a.pair.read_text()); proposal=json.loads(a.proposal.read_text())
    check_digest(pair,"pair_sha256","9eebda5faef2dc961b9bfff6e0522788dbb63cae4be4e75b0ca137187cfa6f0f")
    check_digest(proposal,"proposal_sha256",pair["proposal_sha256"])
    assert hashlib.sha256(a.prior.read_bytes()).hexdigest()=="ce023e075fc96d9f50d07b0909cf3829d8b714ad6c4ee71d155b0e6c513f79b9"
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=a.reference,text=True).strip()==pair["code_revision"]
    assert not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=a.reference,text=True).strip()
    plan=pair["plans"]["npsa"]
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    runtime=cuda_runtime_sha256()
    assert runtime==plan["runtime_sha256"]
    print("RUNTIME",runtime,flush=True)
    split=load_wikitext_split(a.directory,split="train",max_sequence_length=128,
      context_bytes=proposal["settings"]["context_bytes"],allow_repeated_train_titles=True).split
    assert split.manifest_sha256==plan["train_manifest_sha256"]
    batches=order(len(split.examples),plan["order_seed"],plan["batch_size"],STEPS)
    assert batches[0]==[22423,82824]
    modes=("reference","context","deferred")
    models={m:build_reference(proposed_wikitext_reference(),seed=proposal["settings"]["seed"]).float().to(DEVICE) for m in modes}
    assert all(cuda_model_state_sha256(m)==plan["initial_state_sha256"] for m in models.values())
    opts={k:torch.optim.AdamW(m.parameters(),lr=plan["learning_rate"],weight_decay=plan["weight_decay"],foreach=False,fused=False) for k,m in models.items()}
    groups={k:deepcopy(o.state_dict()["param_groups"]) for k,o in opts.items()}
    rows=[]
    for step,indices in enumerate(batches,1):
        vals={k:capture_step(models[k],opts[k],groups[k],split,indices,plan,step,k) for k in modes}
        comparisons={k:compare(vals[x],vals[y]) for k,x,y in (
            ("reference_context","reference","context"),("reference_deferred","reference","deferred"),("context_deferred","context","deferred"))}
        row={"step":step,"indices":indices,"metrics":{k:v["metrics"] for k,v in vals.items()},"comparisons":comparisons}
        rows.append(row)
        print("STEP", step, json.dumps({"indices":indices,"metrics":row["metrics"],"comparisons":{k:{"pass":v["pass"],"structural":v["structural_failures"],"failures":{g:s["failing_elements"] for g,s in v["groups"].items() if s["failing_elements"]}} for k,v in comparisons.items()}},sort_keys=True),flush=True)
        if not all(c["pass"] for c in comparisons.values()): break
    result={"status":"PASS" if len(rows)==STEPS and all(c["pass"] for row in rows for c in row["comparisons"].values()) else "STOP_TOLERANCE_OR_CONTRACT",
            "reference_revision":pair["code_revision"],"candidate_revision":a.candidate_revision,"runtime_sha256":runtime,
            "pair_sha256":pair["pair_sha256"],"prior_sha256":hashlib.sha256(a.prior.read_bytes()).hexdigest(),
            "planned_steps":STEPS,"rtol":RTOL,"atol":ATOL,"rows":rows,
            "scope":"Disposable AdamW trajectory; exact original step order, independent per-arm encoder digests and optimizer state; strict stop; train only, no checkpoint or validation; instrumented time not a benchmark."}
    with a.output.open("x") as f: json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
    print("TRAJECTORY_RESULT",hashlib.sha256(a.output.read_bytes()).hexdigest(),result["status"],flush=True)
    print(a.output.read_text(),flush=True)
if __name__=="__main__": main()
