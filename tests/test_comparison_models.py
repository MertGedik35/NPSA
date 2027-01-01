"""Construction, causal forward and small engineering-only baseline fixtures."""
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from integrated_helpers import make_integrated_model
from test_causal_training import setup
from npsa.experiments.model_factory import (
    ReferenceModelSpec, build_reference, build_paired_controls, parameter_budget,
    match_transformer, proposed_wikitext_reference, proposed_wikitext_grid,
)
from npsa.experiments.transformer_baseline import (
    TransformerConfig, build_transformer, run_transformer_batch,
)
from npsa.experiments.causal_training import (
    CausalTrainingEngine, ExecutionPermit, architecture_sha256, model_state_sha256,
)


def spec():
    reference = make_integrated_model()
    return ReferenceModelSpec(reference.config, reference.mreh.graph.nodes,
                              reference.mreh.graph.edges, reference.mreh.rounds,
                              reference.mreh.step_size, reference.mreh.sparsity)


def baseline_config():
    return TransformerConfig(17,16,12,3,2,24)


def test_factory_reproducible_no_global_rng_change():
    cfg = spec()
    before = torch.random.get_rng_state().clone()
    a = build_reference(cfg,seed=7)
    b = build_reference(cfg,seed=7)
    c = build_reference(cfg,seed=8)
    assert torch.equal(before,torch.random.get_rng_state())
    assert architecture_sha256(a) == architecture_sha256(b) == architecture_sha256(c)
    assert model_state_sha256(a) == model_state_sha256(b) != model_state_sha256(c)
    assert len(a.stages) == 2 and a.mreh.create_graph
    assert cfg.sha256 != replace(cfg,rounds=3).sha256


def test_factory_reuses_reference_parameter_layout():
    ref = make_integrated_model(seed=4107)
    model = build_reference(spec(),seed=4107)
    assert model_state_sha256(ref) == model_state_sha256(model)
    assert architecture_sha256(ref) == architecture_sha256(model)


def test_controls_paired_states_and_parameter_counts():
    cfg = spec()
    controls = build_paired_controls(cfg,seed=2)
    full = controls["full"]
    graph_off = controls["graph_readout_off"]
    relation_off = controls["relation_weights_zero"]
    kia_off = controls["kia_top_k_zero"]
    assert model_state_sha256(full) == model_state_sha256(relation_off) == model_state_sha256(kia_off)
    assert len({architecture_sha256(x) for x in controls.values()}) == 4
    for name,p in full.state_dict().items():
        if name == "relational_output_projection.weight":
            assert not torch.count_nonzero(graph_off.state_dict()[name])
        else:
            assert torch.equal(p,graph_off.state_dict()[name])
    assert not graph_off.relational_output_projection.weight.requires_grad
    assert all(e.weight == 0 for e in relation_off.mreh.graph.edges)
    assert kia_off.config.top_k == 0
    assert len({parameter_budget(m).allocated for m in controls.values()}) == 1
    assert parameter_budget(graph_off).frozen == full.relational_output_projection.weight.numel()


def test_controls_forward_and_prefix_causality():
    models = build_paired_controls(spec(),seed=2)
    ids = torch.tensor([[1,2,3,4,5,6]])
    changed = ids.clone()
    changed[0,-1] = 7
    with torch.no_grad():
        for name,model in models.items():
            a = model(ids,encoder_version="fixture")
            b = model(changed,encoder_version="fixture")
            torch.testing.assert_close(a.logits[:,:-1],b.logits[:,:-1],rtol=1e-11,atol=1e-12)
            if name == "graph_readout_off":
                assert torch.equal(a.logits,a.unfused_logits)
            if name == "kia_top_k_zero":
                assert all(block.prepared.root_only and
                           all(read.selected_chunk_ids.numel() == 0 for read in block.stage_reads)
                           for block in a.session_traces[0].blocks)


@pytest.mark.parametrize("cfg", [
    TransformerConfig(17,16,12,3,2,24),TransformerConfig(257,128,16,4,1,64),
    TransformerConfig(17,8,9,3,3,10),
])
def test_baseline_analytic_count(cfg):
    before = torch.random.get_rng_state().clone()
    model = build_transformer(cfg,seed=2)
    assert parameter_budget(model).allocated == cfg.parameter_count
    assert torch.equal(before,torch.random.get_rng_state())
    assert model_state_sha256(model) == model_state_sha256(build_transformer(cfg,seed=2))


def test_match_grid_deterministic_and_fail_closed():
    config = baseline_config()
    match = match_transformer(config.parameter_count,vocab_size=17,max_sequence_length=16,
                              widths=(12,8),heads=(3,4),layers=(2,1),
                              ff_multipliers=(2,4),max_relative_gap=0)
    assert match.config.parameter_count == config.parameter_count
    assert match.relative_gap == 0
    assert match == match_transformer(config.parameter_count,vocab_size=17,max_sequence_length=16,
                                      widths=(8,12),heads=(4,3),layers=(1,2),
                                      ff_multipliers=(4,2),max_relative_gap=0)
    with pytest.raises(ValueError,match="tolerance"):
        match_transformer(1,vocab_size=17,max_sequence_length=16,widths=(12,),
                          heads=(3,),layers=(2,),ff_multipliers=(2,),max_relative_gap=0)


@pytest.mark.parametrize("eval_mode",[False,True])
def test_baseline_causality_and_batch_isolation(eval_mode):
    model = build_transformer(baseline_config(),seed=5)
    model.train(not eval_mode)
    ids = torch.tensor([[1,2,0,4,5]])
    changed = ids.clone()
    changed[0,-1] = 7
    with torch.set_grad_enabled(not eval_mode):
        a = model(ids)
        b = model(changed)
        c = model(torch.cat((ids,changed)))
    torch.testing.assert_close(a[:,:-1],b[:,:-1],rtol=1e-11,atol=1e-12)
    torch.testing.assert_close(a,c[:1],rtol=1e-11,atol=1e-12)


def test_baseline_mask_and_loss_matches_manual():
    _,train,_,_,_ = setup()
    model = build_transformer(baseline_config(),seed=3)
    result = run_transformer_batch(model,train,(0,1,2),
                                   expected_manifest_sha256=train.manifest_sha256,
                                   encoder_version="fixture")
    losses = []
    for example,row in zip(train.examples,result.rows):
        for i,mask in enumerate(example.target_mask):
            if mask:
                losses.append(-F.log_softmax(row.logits[i-1],dim=-1)[example.token_ids[i]])
    torch.testing.assert_close(result.mean_loss,torch.stack(losses).mean(),rtol=1e-12,atol=1e-12)
    assert result.target_count == 5 and result.input_token_count == 9


def baseline_setup():
    _,train,val,plan,_ = setup()
    model = build_transformer(baseline_config(),seed=3)
    plan = replace(plan,architecture_sha256=architecture_sha256(model),
                   initial_state_sha256=model_state_sha256(model))
    return model,train,val,plan,ExecutionPermit(plan.sha256,"fixture","pytest")


def test_baseline_same_engine_order_counts_checkpoint_and_validation(tmp_path):
    reference = CausalTrainingEngine(*setup())
    baseline = CausalTrainingEngine(*baseline_setup())
    first, other = reference.step(),baseline.step()
    assert (first.indices,first.target_count,first.input_token_count) == (
        other.indices,other.target_count,other.input_token_count)
    path = tmp_path/"baseline.pt"
    digest = baseline.save_checkpoint(path)
    resumed = CausalTrainingEngine.resume(*baseline_setup(),path,expected_checkpoint_sha256=digest)
    assert resumed.evaluate_validation() == baseline.evaluate_validation()
    assert resumed.step() == baseline.step()
    assert model_state_sha256(resumed.model) == model_state_sha256(baseline.model)
    with pytest.raises(ValueError,match="metadata"):
        CausalTrainingEngine.resume(*setup(),path,expected_checkpoint_sha256=digest)


def test_proposed_byte_pilot_count_and_forward():
    cfg = proposed_wikitext_reference()
    model = build_reference(cfg,seed=1)
    match = proposed_wikitext_grid(parameter_budget(model).allocated)
    comparator = build_transformer(match.config,seed=1)
    assert match.relative_gap <= 0.01
    assert match.config.layers == 2
    assert model.config.vocab_size == comparator.config.vocab_size == 257
    assert model.config.max_sequence_length == comparator.config.max_sequence_length == 128
    ids = torch.tensor([[256,0,65,66,67,68,69,70,71,72]])
    with torch.no_grad():
        a = model(ids,encoder_version="fixture").logits
        b = comparator(ids)
    assert a.shape == b.shape == (1,10,257)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()


def test_controls_preserve_interventions_through_fixture_optimizer_step():
    _,train,val,plan,_ = setup()
    models = build_paired_controls(spec(),seed=5)
    observed = []
    for name,model in models.items():
        arm_plan = replace(plan,architecture_sha256=architecture_sha256(model),
                           initial_state_sha256=model_state_sha256(model))
        runner = CausalTrainingEngine(model,train,val,arm_plan,
                                      ExecutionPermit(arm_plan.sha256,"fixture","pytest"))
        metric = runner.step()
        observed.append((metric.indices,metric.target_count,metric.input_token_count))
        if name == "graph_readout_off":
            assert not torch.count_nonzero(model.relational_output_projection.weight)
            assert not model.relational_output_projection.weight.requires_grad
        if name == "relation_weights_zero":
            assert all(e.weight == 0 for e in model.mreh.graph.edges)
        if name == "kia_top_k_zero":
            assert model.config.top_k == 0
    assert len(set(observed)) == 1
