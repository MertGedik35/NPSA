"""CPU-verifiable registration guards; no real training or CUDA evidence."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from npsa.experiments.causal_training import _canonical, _sha, ExecutionPermit
from npsa.experiments import wikitext_cuda_runner as r
from test_causal_training import setup


def pair_fixture():
    _, _, _, base, _ = setup()
    plans = {name: r.RegisteredCudaPlan(**asdict(replace(base, run_id=name)),
                                        runtime_sha256="2"*64, proposal_sha256="3"*64,
                                        arm=name) for name in r.ROLES}
    pair = {"schema": r.PAIR_SCHEMA, "status": "PREPARED_NO_GO",
            "plans": {name: asdict(p) for name, p in plans.items()},
            "plan_sha256": {name: p.sha256 for name, p in plans.items()}}
    pair["pair_sha256"] = _sha(_canonical(pair))
    return pair, plans


def go_file(tmp_path, pair, **changes):
    value = {"schema": r.GO_SCHEMA, "decision": "GO",
             "scope": "paired-engineering-pilot", "pair_sha256": pair["pair_sha256"],
             "plan_sha256": pair["plan_sha256"], "record": "fixture-only test record"}
    value.update(changes)
    raw = _canonical(value)
    path = tmp_path / "go.json"
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def test_pair_authorization_binds_both_arms(tmp_path):
    pair, plans = pair_fixture()
    path, digest = go_file(tmp_path, pair)
    for arm in r.ROLES:
        permit = r.authorize(pair, expected_pair_sha256=pair["pair_sha256"],
                             go_file=path, expected_go_file_sha256=digest, arm=arm)
        assert permit.plan_sha256 == plans[arm].sha256
        assert permit.pair_sha256 == pair["pair_sha256"]
        assert permit.go_file_sha256 == digest


@pytest.mark.parametrize("changes", [
    {"decision": "NO_GO"}, {"scope": "benchmark"}, {"record": ""},
    {"plan_sha256": {"npsa": "a"*64}}, {"pair_sha256": "0"*64},
])
def test_wrong_or_partial_go_rejected(tmp_path, changes):
    pair, _ = pair_fixture()
    path, digest = go_file(tmp_path, pair, **changes)
    with pytest.raises(ValueError, match="GO does not authorize"):
        r.authorize(pair, expected_pair_sha256=pair["pair_sha256"],
                    go_file=path, expected_go_file_sha256=digest, arm="npsa")


def test_bad_digests_and_duplicate_json_rejected(tmp_path):
    pair, _ = pair_fixture()
    path, digest = go_file(tmp_path, pair)
    with pytest.raises(ValueError, match="digest mismatch"):
        r.authorize(pair, expected_pair_sha256=pair["pair_sha256"],
                    go_file=path, expected_go_file_sha256="0"*64, arm="npsa")
    pair["status"] = "tampered"
    with pytest.raises(ValueError, match="pair_sha256 mismatch"):
        r.authorize(pair, expected_pair_sha256=pair["pair_sha256"],
                    go_file=path, expected_go_file_sha256=digest, arm="npsa")
    path.write_text('{"decision":"GO","decision":"NO_GO"}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        r.read_json(path)


def test_registered_and_fixture_permits_not_interchangeable(tmp_path):
    model, train, val, _, _ = setup()
    pair, plans = pair_fixture()
    plan = plans["npsa"]
    with pytest.raises(ValueError, match="externally verified"):
        r.RegisteredCudaPilotEngine(model, train, val, plan,
                                    ExecutionPermit(plan.sha256, "recorded-go", "fake"))
    path, digest = go_file(tmp_path, pair)
    permit = r.authorize(pair, expected_pair_sha256=pair["pair_sha256"],
                         go_file=path, expected_go_file_sha256=digest, arm="npsa")
    with pytest.raises(ValueError, match="only pinned WikiText"):
        r.RegisteredCudaPilotEngine(model, train, val, plan, permit)
    with pytest.raises(ValueError, match="device-bound"):
        r.CudaCausalTrainingEngine(model, train, val, plan, permit)


def test_validation_sample_stable_order_and_scope():
    _, train, val, *_ = setup()
    subset, indices = r.select_validation(val, 1, 456)
    assert (subset, indices) == r.select_validation(val, 1, 456)
    assert subset.examples == tuple(val.examples[i] for i in indices)
    assert subset.manifest_sha256 != val.manifest_sha256
    with pytest.raises(ValueError):
        r.select_validation(train, 1, 456)
    with pytest.raises(ValueError):
        r.select_validation(val, len(val.examples)+1, 456)


def test_byte_metric_units_and_bad_inputs():
    import math
    result = r.quality_metrics(math.log(2)*10, 10)
    assert result["bits_per_byte"] == pytest.approx(1.)
    assert result["byte_perplexity"] == pytest.approx(2.)
    with pytest.raises(ValueError):
        r.quality_metrics(float("nan"), 10)
    with pytest.raises(ValueError):
        r.quality_metrics(0., 0)


def test_cli_no_go_fails_before_checkout_gpu_or_data(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/run_wikitext_cuda_pilot.py"
    result = subprocess.run([sys.executable, str(script), "--execute",
                             "--directory", str(tmp_path/"missing"),
                             "--proposal", str(tmp_path/"missing.json"),
                             "--proposal-sha256", "0"*64,
                             "--output-dir", str(tmp_path/"output")],
                            text=True, capture_output=True)
    assert result.returncode != 0
    assert "externally recorded pinned GO" in result.stderr
    assert not (tmp_path/"output").exists()


def test_prepare_pair_cpu_simulated_transfer_no_forward(tmp_path, monkeypatch):
    from test_wikitext_pilot import provider_fixture
    from npsa.experiments.wikitext_pilot import prepare_proposal
    from npsa.model import IntegratedNPSA
    from npsa.experiments.transformer_baseline import CausalTransformer
    from npsa.experiments.causal_training import model_state_sha256
    directory = provider_fixture(tmp_path, monkeypatch)
    proposal = prepare_proposal(directory, code_revision="1"*40)
    monkeypatch.setattr(r, "cuda_runtime_metadata", lambda: {"test": "CPU simulation only"})
    monkeypatch.setattr(r, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(r, "cuda_model_state_sha256", model_state_sha256)
    def forbid(*args, **kwargs):
        raise AssertionError("preparation cannot forward or step")
    monkeypatch.setattr(IntegratedNPSA, "forward", forbid)
    monkeypatch.setattr(CausalTransformer, "forward", forbid)
    monkeypatch.setattr(torch.optim.AdamW, "step", forbid)
    kwargs = dict(expected_proposal_sha256=proposal["proposal_sha256"],
                  code_revision="2"*40, validation_windows=1)
    pair, models, train, validation = r.prepare_pair(directory, proposal, **kwargs)
    assert pair["status"] == "PREPARED_NO_GO"
    assert set(models) == set(r.ROLES)
    assert train.split == "train" and validation.split == "validation"
    assert len(validation.examples) == 1
    assert all(p["validation_manifest_sha256"] == validation.manifest_sha256
               for p in pair["plans"].values())
    assert pair["plans"]["npsa"]["order_seed"] == pair["plans"]["transformer"]["order_seed"]
    r.check_digest(pair, "pair_sha256", pair["pair_sha256"])
    # A different initialization cannot silently replace the reviewed proposal.
    proposal["models"]["npsa"]["initial_state_sha256"] = "0"*64
    proposal["proposal_sha256"] = _sha(_canonical(
        {k:v for k,v in proposal.items() if k != "proposal_sha256"}))
    with pytest.raises(ValueError, match="initialization differs"):
        r.prepare_pair(directory, proposal, **{**kwargs,
                       "expected_proposal_sha256": proposal["proposal_sha256"]})
