"""Engineering-only optimizer/checkpoint fixtures; no dataset experiment."""

from dataclasses import replace
import hashlib
import io
import math

import pytest
import torch

from integrated_helpers import make_integrated_model
from npsa.experiments.causal_data import CausalExample, CausalSplit, run_causal_batch
from npsa.experiments.causal_training import (
    CausalTrainingEngine, ExecutionPermit, TrainingPlan, architecture_sha256,
    model_state_sha256,
)


def splits():
    train = CausalSplit("fixture", "rev1", "train", "tok", "a"*64, (
        CausalExample("a","doc-a","b"*64,(1,2,3),(False,True,True)),
        CausalExample("b","doc-b","c"*64,(4,0,6,7),(False,False,True,True)),
        CausalExample("c","doc-c","d"*64,(8,9),(False,True)),
    ))
    validation = replace(train, split="validation", examples=(
        CausalExample("v","doc-v","e"*64,(1,3,5,2),(False,True,False,True)),
        CausalExample("w","doc-w","f"*64,(4,2),(False,True)),
    ))
    return train, validation


def setup(**changes):
    model = make_integrated_model()
    train, validation = splits()
    plan = TrainingPlan("unit-test", "1"*40, architecture_sha256(model),
                        model_state_sha256(model), train.manifest_sha256,
                        validation.manifest_sha256, 123, 2, 4, 0.001, 0.01, 1000.0)
    plan = replace(plan, **changes)
    return model, train, validation, plan, ExecutionPermit(plan.sha256,"fixture","pytest")


def engine(**changes):
    return CausalTrainingEngine(*setup(**changes))


def assert_state_equal(left,right):
    assert left.keys() == right.keys()
    for k in left:
        assert torch.equal(left[k],right[k]),k


def test_one_step_matches_manual_adamw_and_exact_identity():
    model,train,val,plan,permit = setup()
    manual = make_integrated_model()
    opt = torch.optim.AdamW(manual.parameters(),lr=plan.learning_rate,
                            weight_decay=plan.weight_decay,foreach=False,fused=False)
    runner = CausalTrainingEngine(model,train,val,plan,permit)
    version = runner.encoder_version
    metric = runner.step()
    batch = run_causal_batch(manual,train,metric.indices,
                             expected_manifest_sha256=train.manifest_sha256,
                             encoder_version=version)
    batch.mean_loss.backward()
    opt.step()
    assert_state_equal(model.state_dict(),manual.state_dict())
    assert metric.mean_loss == float(batch.mean_loss.detach())
    assert metric.encoder_before == version
    assert metric.encoder_after == runner.encoder_version != version
    assert metric.encoder_after.endswith(model_state_sha256(model))
    assert metric.target_count == batch.target_count
    assert all(p.grad is None for p in model.parameters())


def test_resume_exact_weights_optimizer_order_and_metrics(tmp_path):
    uninterrupted = engine()
    interrupted = engine()
    for _ in range(2):
        assert uninterrupted.step() == interrupted.step()
    path = tmp_path / "step2.pt"
    digest = interrupted.save_checkpoint(path)
    with pytest.raises(FileExistsError):
        interrupted.save_checkpoint(path)
    resumed = CausalTrainingEngine.resume(*setup(),path,expected_checkpoint_sha256=digest)
    assert resumed.completed_steps == 2
    assert resumed.history == uninterrupted.history
    assert resumed.evaluate_validation() == uninterrupted.evaluate_validation()
    for _ in range(2):
        assert resumed.step() == uninterrupted.step()
    assert_state_equal(resumed.model.state_dict(),uninterrupted.model.state_dict())
    assert resumed.history == uninterrupted.history
    for i,state in resumed._optimizer.state_dict()["state"].items():
        assert_state_equal(state,uninterrupted._optimizer.state_dict()["state"][i])
    assert sorted(uninterrupted.history[0].indices+uninterrupted.history[1].indices) == [0,1,2]
    assert sorted(uninterrupted.history[2].indices+uninterrupted.history[3].indices) == [0,1,2]
    with pytest.raises(RuntimeError,match="budget"):
        resumed.step()


def test_step_zero_checkpoint(tmp_path):
    runner = engine()
    path = tmp_path/"zero.pt"
    sha = runner.save_checkpoint(path)
    resumed = CausalTrainingEngine.resume(*setup(),path,expected_checkpoint_sha256=sha)
    assert resumed.completed_steps == 0 and resumed.history == ()
    assert resumed.step() == runner.step()


def test_validation_token_weighting_and_no_mutation():
    runner = engine()
    before = runner.encoder_version
    runner.model.train()
    result = runner.evaluate_validation()
    with torch.no_grad():
        manual = run_causal_batch(runner.model,runner.validation,(0,1),
                                  expected_manifest_sha256=runner.plan.validation_manifest_sha256,
                                  encoder_version=before)
    assert result.mean_loss == float(manual.mean_loss)
    assert result.target_count == 3
    assert runner.encoder_version == before
    assert runner.completed_steps == 0 and runner.model.training


@pytest.mark.parametrize("field,value", [
    ("learning_rate",float("nan")),("weight_decay",-1),("max_gradient_norm",0),
    ("max_steps",True),("batch_size",0),("code_revision","main"),
])
def test_bad_plan(field,value):
    with pytest.raises(ValueError):
        setup(**{field:value})


def test_permit_split_architecture_and_initial_identity_guards():
    model,train,val,plan,permit = setup()
    with pytest.raises(ValueError,match="permit"):
        CausalTrainingEngine(model,train,val,plan,replace(permit,plan_sha256="0"*64))
    with pytest.raises(ValueError,match="fixture"):
        CausalTrainingEngine(model,replace(train,dataset_id="real"),
                             replace(val,dataset_id="real"),plan,permit)
    with pytest.raises(ValueError,match="train and validation"):
        CausalTrainingEngine(model,train,replace(val,split="test"),plan,permit)
    with pytest.raises(ValueError,match="manifest"):
        CausalTrainingEngine(model,replace(train,examples=train.examples[::-1]),val,plan,permit)
    with pytest.raises(ValueError,match="architecture"):
        CausalTrainingEngine(make_integrated_model(k=1),train,val,plan,permit)
    with pytest.raises(ValueError,match="initial weights"):
        CausalTrainingEngine(make_integrated_model(seed=22),train,val,plan,permit)


def test_nonfinite_gradient_stops_and_does_not_update(tmp_path):
    runner = engine()
    p = runner.model.vocabulary_head.weight
    p.register_hook(lambda grad: torch.full_like(grad,float("nan")))
    before = model_state_sha256(runner.model)
    with pytest.raises(FloatingPointError,match="nonfinite gradient"):
        runner.step()
    assert runner.completed_steps == 0
    assert model_state_sha256(runner.model) == before
    with pytest.raises(RuntimeError,match="stopped"):
        runner.save_checkpoint(tmp_path/"bad.pt")


def test_gradient_limit_stops_without_clipping():
    runner = engine(max_gradient_norm=1e-30)
    before = runner.encoder_version
    with pytest.raises(FloatingPointError,match="gradient stop"):
        runner.step()
    assert runner.encoder_version == before and runner.completed_steps == 0


def test_nonfinite_post_step_rolls_back_model_and_optimizer(monkeypatch):
    runner = engine()
    runner.step()
    before = runner.encoder_version
    saved = runner._optimizer.state_dict()
    saved = {i:{k:v.clone() for k,v in entry.items()} for i,entry in saved["state"].items()}
    step = runner._optimizer.step
    def fail():
        step()
        with torch.no_grad():
            runner.model.vocabulary_head.weight.fill_(float("inf"))
    monkeypatch.setattr(runner._optimizer,"step",fail)
    with pytest.raises(FloatingPointError,match="nonfinite model"):
        runner.step()
    assert runner.completed_steps == 1 and runner.encoder_version == before
    for i,state in runner._optimizer.state_dict()["state"].items():
        assert_state_equal(state,saved[i])
    assert before.endswith(model_state_sha256(runner.model))


def test_external_mutation_is_rejected():
    runner = engine()
    with torch.no_grad():
        runner.model.vocabulary_head.weight.add_(1)
    with pytest.raises(RuntimeError,match="outside"):
        runner.step()


@pytest.mark.parametrize("kind",["file","cursor","state","optimizer","history","plan"])
def test_invalid_checkpoint_rejected(tmp_path,kind):
    runner = engine()
    runner.step()
    path = tmp_path/"step.pt"
    digest = runner.save_checkpoint(path)
    if kind == "file":
        with pytest.raises(ValueError,match="file digest"):
            CausalTrainingEngine.resume(*setup(),path,expected_checkpoint_sha256="a"*64)
        return
    payload = torch.load(path,weights_only=True)
    if kind == "cursor":
        payload["steps"] = -1
    elif kind == "state":
        payload["model"]["vocabulary_head.weight"][0,0] += 1
    elif kind == "optimizer":
        next(iter(payload["optimizer"]["state"].values()))["exp_avg"].fill_(float("nan"))
    elif kind == "history":
        payload["history"][0]["target_count"] += 1
    elif kind == "plan":
        payload["plan"]["order_seed"] += 1
    serialized = io.BytesIO()
    torch.save(payload,serialized)
    raw = serialized.getvalue()
    path.write_bytes(raw)
    fresh = setup()
    before = model_state_sha256(fresh[0])
    with pytest.raises(ValueError):
        CausalTrainingEngine.resume(*fresh,path,expected_checkpoint_sha256=hashlib.sha256(raw).hexdigest())
    assert model_state_sha256(fresh[0]) == before
