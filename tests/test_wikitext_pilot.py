"""Provider-shaped preparation tests; never run training."""
from dataclasses import replace
import hashlib

import pytest
import torch

from npsa.experiments import wikitext, wikitext_pilot
from npsa.experiments.causal_training import _canonical, _sha


def provider_fixture(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pins = []
    for name, _ in wikitext.SPLIT_FILES:
        file = tmp_path / f"{name}-00000-of-00001.parquet"
        pq.write_table(pa.table({"text": [f" = {name} = \n", "Türkçe text\n"]}), file)
        pins.append((name, hashlib.sha256(file.read_bytes()).hexdigest()))
    monkeypatch.setattr(wikitext, "SPLIT_FILES", tuple(pins))
    return tmp_path


def test_proposal_repeatable_no_forward_or_optimizer(tmp_path, monkeypatch):
    from npsa.model import IntegratedNPSA
    from npsa.experiments.transformer_baseline import CausalTransformer
    def forbidden(*args, **kwargs):
        raise AssertionError("preparation must never execute a model or optimizer")
    monkeypatch.setattr(IntegratedNPSA, "forward", forbidden)
    monkeypatch.setattr(CausalTransformer, "forward", forbidden)
    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden)
    directory = provider_fixture(tmp_path, monkeypatch)
    kwargs = {"code_revision": "1"*40}
    proposal = wikitext_pilot.prepare_proposal(directory, **kwargs)
    assert proposal == wikitext_pilot.prepare_proposal(directory, **kwargs)
    assert proposal["status"] == "PROPOSAL_ONLY_NO_GO"
    assert proposal["proposal_sha256"] == _sha(_canonical(
        {k: v for k, v in proposal.items() if k != "proposal_sha256"}))
    assert list(proposal["models"]) == ["npsa", "transformer"]
    assert proposal["allocated_parameter_relative_gap"] <= .01
    assert [s["split"] for s in proposal["splits"]] == ["train", "validation", "test"]
    assert all(s["source_bytes"] == s["target_bytes"] for s in proposal["splits"])
    assert proposal["comparison"]["authorization"] == "not granted"
    assert proposal["proposal_sha256"] != wikitext_pilot.prepare_proposal(
        directory, **kwargs, settings=replace(wikitext_pilot.PilotSettings(),
                                               max_steps=101))["proposal_sha256"]


@pytest.mark.parametrize("field,value", [("seed",True),("context_bytes",128),
    ("batch_size",0),("max_steps",False),("learning_rate",float("nan"))])
def test_invalid_settings(field, value):
    with pytest.raises(ValueError):
        replace(wikitext_pilot.PilotSettings(), **{field:value})


def test_corrupt_file_fails_closed(tmp_path, monkeypatch):
    directory = provider_fixture(tmp_path, monkeypatch)
    (directory/"train-00000-of-00001.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        wikitext_pilot.prepare_proposal(directory, code_revision="1"*40)
