"""Independent five-step fallback screen and first-step coordinate replay.

Original trajectory and its strict stop remain unchanged. Context and rank
are separate trajectories: a failed arm is discarded immediately. Rank also
requires bitwise identity to reference, not just elementwise tolerance.
No corpus benchmark, validation, test, checkpoints, or optimizer tuning.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import optimizer_trajectory as original
from kia_vector_read_candidate import vector_scope
import torch

PRIOR = "26248ab2a6a8a8f61205043426ebd0b793972d913fb9a2cc5e1682b0fb88a7f6"
STEPS = original.STEPS
ORIGINAL_SCOPE = original.combined_scope

def scope(mode):
    return vector_scope(mode="rank") if mode=="rank" else ORIGINAL_SCOPE(mode)

def equal_tree(a,b):
    """Exact tensor identity and recursive structure, excluding timing metadata."""
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b)
    if type(a) is not type(b): return False
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b

def exact_result(a,b):
    fields=("loss","logits","records","routes","activations","grads","weights","optimizer")
    return {k:equal_tree(a[k],b[k]) for k in fields} | {
        "model_digest":a["metrics"]["after"]==b["metrics"]["after"],
        "encoder_before":a["metrics"]["encoder_before"]==b["metrics"]["encoder_before"],
        "encoder_after":a["metrics"]["encoder_after"]==b["metrics"]["encoder_after"]}

def coordinate_replay(initial, values, *, lr, weight_decay, eps, betas):
    """First-step failed parameter coordinates, predicted AdamW update and residual.

    Formula is real-valued first-step AdamW, not a claim of bitwise FP32 replay.
    """
    r=values["reference"]["weights"]; d=values["deferred"]["weights"]
    rows=[]
    for name,a in r.items():
        b=d[name]
        if not a.is_floating_point(): continue
        diff=(a.double()-b.double()).abs()
        tolerance=original.ATOL+original.RTOL*a.double().abs()
        for coord in (diff>tolerance).nonzero().tolist():
            i=tuple(coord); start=float(initial[name][i]); item={}
            for label,v in values.items():
                grad=float(v["grads"][name][i]); actual=float(v["weights"][name][i])
                predicted=start*(1-lr*weight_decay)-lr*grad/(abs(grad)+eps)
                item[label]={"gradient":grad,"after":actual,"delta":actual-start,
                             "predicted_fp64_first_step":predicted,"prediction_residual":actual-predicted}
            rows.append({"parameter":name,"coordinate":coord,"initial":start,
                         "absolute_difference":float(diff[i]),"tolerance":float(tolerance[i]),"arms":item})
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","directory","pair","proposal","prior","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--candidate-revision",required=True)
    a=parser.parse_args()
    prior_hash=hashlib.sha256(a.prior.read_bytes()).hexdigest()
    assert prior_hash==PRIOR
    previous=json.loads(a.prior.read_text())
    assert previous["status"]=="STOP_TOLERANCE_OR_CONTRACT" and len(previous["rows"])==1
    pair=json.loads(a.pair.read_text()); proposal=json.loads(a.proposal.read_text())
    original.check_digest(pair,"pair_sha256",previous["pair_sha256"])
    original.check_digest(proposal,"proposal_sha256",pair["proposal_sha256"])
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=a.reference,text=True).strip()==pair["code_revision"]
    assert not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=a.reference,text=True).strip()
    plan=pair["plans"]["npsa"]
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    runtime=original.cuda_runtime_sha256()
    assert runtime==plan["runtime_sha256"]==previous["runtime_sha256"]
    print("RUNTIME",runtime,flush=True)
    split=original.load_wikitext_split(a.directory,split="train",max_sequence_length=128,
        context_bytes=proposal["settings"]["context_bytes"],allow_repeated_train_titles=True).split
    assert split.manifest_sha256==plan["train_manifest_sha256"]
    batches=original.order(len(split.examples),plan["order_seed"],plan["batch_size"],STEPS)
    assert batches[0]==previous["rows"][0]["indices"]==[22423,82824]
    labels=("reference","context","rank","deferred")
    models={k:original.build_reference(original.proposed_wikitext_reference(),seed=proposal["settings"]["seed"]).float().to(original.DEVICE) for k in labels}
    assert all(original.cuda_model_state_sha256(m)==plan["initial_state_sha256"] for m in models.values())
    initial=original._portable(models["reference"].state_dict())
    opts={k:torch.optim.AdamW(m.parameters(),lr=plan["learning_rate"],weight_decay=plan["weight_decay"],foreach=False,fused=False) for k,m in models.items()}
    groups={k:deepcopy(o.state_dict()["param_groups"]) for k,o in opts.items()}
    settings=groups["reference"][0]
    active={"context","rank"}; status={k:"PENDING" for k in active}; rows=[]; replay=None
    with patch.object(original,"combined_scope",scope):
        for step,indices in enumerate(batches,1):
            run_labels=["reference", *[k for k in ("context","rank") if k in active]]
            if step==1: run_labels.append("deferred")
            vals={k:original.capture_step(models[k],opts[k],groups[k],split,indices,plan,step,k) for k in run_labels}
            comparisons={k:original.compare(vals["reference"],vals[k]) for k in run_labels if k!="reference"}
            exact={k:exact_result(vals["reference"],vals[k]) for k in comparisons}
            if step==1:
                replay={"prior_digests_match":{k:vals[k]["metrics"]["after"]==previous["rows"][0]["metrics"][k]["after"] for k in ("reference","context","deferred")},
                        "coordinates":coordinate_replay(initial,vals,lr=settings["lr"],weight_decay=settings["weight_decay"],eps=settings["eps"],betas=settings["betas"]),
                        "optimizer":{"lr":settings["lr"],"eps":settings["eps"],"weight_decay":settings["weight_decay"],"betas":settings["betas"]}}
                assert all(replay["prior_digests_match"].values()),"failure replay differs from previous"
                assert not comparisons["deferred"]["pass"] and replay["coordinates"]
            for k in tuple(active):
                if not comparisons[k]["pass"] or (k=="rank" and not all(exact[k].values())):
                    status[k]="STOP_AT_STEP_"+str(step); active.remove(k)
                elif step==STEPS:
                    status[k]="PASS_5_STEPS"
            row={"step":step,"indices":indices,"metrics":{k:v["metrics"] for k,v in vals.items()},
                 "comparisons":comparisons,"exact":exact}
            rows.append(row)
            print("STEP",step,json.dumps({"indices":indices,"status":status,
                  "losses":{k:v["metrics"]["loss_sum"] for k,v in vals.items()},
                  "exact_rank":exact.get("rank"),
                  "failures":{k:{g:s["failing_elements"] for g,s in v["groups"].items() if s["failing_elements"]} for k,v in comparisons.items()},
                  "structural":{k:v["structural_failures"] for k,v in comparisons.items()}},sort_keys=True),flush=True)
            if not active: break
    result={"status":status,"reference_revision":pair["code_revision"],"candidate_revision":a.candidate_revision,
            "runtime_sha256":runtime,"pair_sha256":pair["pair_sha256"],"prior_sha256":prior_hash,
            "planned_steps":STEPS,"rtol":original.RTOL,"atol":original.ATOL,"replay":replay,"rows":rows,
            "scope":"Independent reference/context/rank trajectories, deferred first-step replay only; context uses strict original tolerance, rank additionally bitwise exact. No validation/test or benchmark. First-step analytical FP64 AdamW prediction is approximate."}
    with a.output.open("x") as f: json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
    print("FALLBACK_RESULT",hashlib.sha256(a.output.read_bytes()).hexdigest(),json.dumps(status,sort_keys=True),flush=True)
    print("REPLAY",json.dumps(replay,sort_keys=True),flush=True)

if __name__=="__main__": main()
