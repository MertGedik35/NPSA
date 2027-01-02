"""No real-data training or performance timing; fixture and manifest gates."""
from dataclasses import asdict, replace
from pathlib import Path
import json

import pytest
import torch

import rank_pilot_runner as r
from npsa.experiments.causal_training import ExecutionPermit, CausalTrainingEngine, architecture_sha256
from npsa.experiments.cuda_training import CudaCausalTrainingEngine, CudaTrainingPlan, cuda_runtime_sha256
from npsa.kia.routing import KIAReference
from test_causal_training import setup, assert_state_equal

BASE = Path(__file__).resolve().parents[2] / "reports/WIKITEXT_CUDA_PAIRED_PREPARATION_2027-01-02.json"


def pair():
    return r.bind_pair(r.read_json(BASE), "2"*40, {"runner": "3"*64})


def test_new_identity_and_same_budget():
    base = r.read_json(BASE)
    p = pair()
    assert p["pair_sha256"] != base["pair_sha256"]
    for arm in r.ROLES:
        new = p["plans"][arm]
        assert new["backend"] == r.BACKENDS[arm]
        for key in ("initial_state_sha256", "architecture_sha256", "train_manifest_sha256",
                    "validation_manifest_sha256", "max_steps", "order_seed", "batch_size",
                    "learning_rate", "weight_decay", "runtime_sha256"):
            assert new[key] == base["plans"][arm][key]
        assert p["plan_sha256"][arm] != base["plan_sha256"][arm]
    assert p["validation_indices"] == base["validation_indices"]


def test_new_go_only(tmp_path):
    p = pair()
    go = {"schema": r.GO_SCHEMA, "decision": "GO", "scope": "rank-kia-paired-engineering-pilot",
          "record": "synthetic authorization fixture", "pair_sha256": p["pair_sha256"],
          "plan_sha256": p["plan_sha256"]}
    path = tmp_path / "fixture-go.json"
    def authorize(value):
        path.write_text(json.dumps(value))
        return r.authorize(p, expected_pair_sha256=p["pair_sha256"], go_file=path,
                           expected_go_file_sha256=r._sha(path.read_bytes()), arm="npsa")
    assert type(authorize(go)) is r.RankPermit
    for modifications in ({"schema": "npsa-wikitext-pilot-go-v1"},
                          {"scope": "paired-engineering-pilot"},
                          {"pair_sha256": r.PREVIOUS_PAIR}, {"decision": "NO_GO"},
                          {"plan_sha256": {"npsa": p["plan_sha256"]["npsa"]}}):
        with pytest.raises(ValueError, match="new GO"):
            authorize({**go, **modifications})
    with pytest.raises(ValueError, match="digest"):
        r.authorize(p, expected_pair_sha256=p["pair_sha256"], go_file=path,
                    expected_go_file_sha256="0"*64, arm="npsa")


def fixture_args(cuda):
    model, train, val, base, _ = setup()
    if cuda:
        model = model.float().cuda()
        from npsa.experiments.cuda_training import cuda_model_state_sha256
        base = replace(base, initial_state_sha256=cuda_model_state_sha256(model), architecture_sha256=architecture_sha256(model))
        runtime = cuda_runtime_sha256()
    else:
        runtime = "1"*64
    plan = r.RankPlan(**asdict(base), runtime_sha256=runtime, proposal_sha256="2"*64,
                     arm="npsa", reference_revision=r.REFERENCE,
                     implementation_sha256="3"*64, backend="rank-kia")
    return model, train, val, plan, ExecutionPermit(plan.sha256, "fixture", "pytest")


class CPURankFixture(r.RankStepMixin, CausalTrainingEngine):
    _checkpoint_schema = r.RUN_SCHEMA


class CUDARankFixture(r.RankStepMixin, CudaCausalTrainingEngine):
    _checkpoint_schema = r.RUN_SCHEMA
    def __init__(self, *args):
        CausalTrainingEngine.__init__(self, *args)


@pytest.mark.parametrize("cuda", [False, pytest.param(True, marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_step_resume_validation_and_rollback(cuda, tmp_path, monkeypatch):
    r.frozen_cli.configure()
    rank_type = CUDARankFixture if cuda else CPURankFixture
    ref_type = CudaCausalTrainingEngine if cuda else CausalTrainingEngine
    args = fixture_args(cuda)
    if cuda:
        model, train, val, plan, _ = fixture_args(cuda)
        base = CudaTrainingPlan(**{k:v for k,v in asdict(plan).items() if k in CudaTrainingPlan.__dataclass_fields__})
        ref = ref_type(model, train, val, base, ExecutionPermit(base.sha256, "fixture", "pytest"))
    else:
        ref = ref_type(*setup())
    rank = rank_type(*args)
    original = KIAReference.read_prepared
    assert rank.step() == ref.step()
    assert KIAReference.read_prepared is original
    ckpt = tmp_path / "step1.pt"
    digest = rank.save_checkpoint(ckpt)
    resumed = rank_type.resume(*fixture_args(cuda), ckpt, expected_checkpoint_sha256=digest)
    assert resumed.evaluate_validation() == ref.evaluate_validation()
    assert resumed.step() == rank.step() == ref.step()
    assert_state_equal(resumed.model.state_dict(), ref.model.state_dict())
    for i, state in resumed._optimizer.state_dict()["state"].items():
        assert_state_equal(state, ref._optimizer.state_dict()["state"][i])
    before = resumed.encoder_version
    def fail(*args, **kwargs):
        assert KIAReference.read_prepared is not original
        raise RuntimeError("injected fixture failure")
    monkeypatch.setattr(resumed, "_batch", fail)
    with pytest.raises(RuntimeError, match="injected"):
        resumed.step()
    assert resumed.encoder_version == before and resumed.completed_steps == 2
    assert_state_equal(resumed.model.state_dict(), rank.model.state_dict())
    assert KIAReference.read_prepared is original
    with pytest.raises(RuntimeError, match="engine stopped"):
        resumed.step()
