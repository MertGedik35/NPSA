"""Deterministic gradient/observation checks; no optimizer step or training."""
import pytest
import torch
from torch.nn import functional as F

from integrated_helpers import make_integrated_model
from kia_helpers import ENCODER_VERSION, MODEL_DIM, make_module, populated_store

DT = torch.float64
TOKENS = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])


def _loss(out, tokens):
    return F.cross_entropy(out.logits[:, :-1].reshape(-1, out.logits.shape[-1]),
                           tokens[:, 1:].reshape(-1))


def _norm(parameter):
    if parameter.grad is None:
        return None
    assert bool(torch.isfinite(parameter.grad).all())
    return parameter.grad.norm().item()


@pytest.mark.parametrize("k,length,width,cards,score_signal", [
    (0, 8, 3, [0, 0, 0, 0], "absent"),
    (1, 8, 3, [0, 1, 1, 1], "zero"),
    (2, 4, 3, [0, 1], "zero"),
    (2, 8, 1, [0, 1, 1, 1], "zero"),
    (2, 8, 3, [0, 1, 2, 2], "positive"),
])
def test_integrated_score_gradient_depends_on_actual_selection_cardinality(
    k, length, width, cards, score_signal
):
    model = make_integrated_model(k=k, width=width)
    tokens = TOKENS[:, :length]
    out = model(tokens, encoder_version="review")
    for s in (0, 1):
        assert [b.stage_reads[s].selected_chunk_ids.shape[-1]
                for b in out.session_traces[0].blocks] == cards
    _loss(out, tokens).backward()
    for parameter in (model.kia.block_projection.weight, model.kia.key_projection.weight):
        n = _norm(parameter)
        if score_signal == "absent":
            assert n is None
        elif score_signal == "zero":
            assert n == 0.
        else:
            assert n is not None and n > 0.
    # Token query has a root path, summary has a root/payload path.
    assert _norm(model.kia.token_projection.weight) > 0.
    assert _norm(model.kia.summary_projection.weight) > 0.
    if k:
        assert _norm(model.kia.chunk_projection.weight) > 0.
    else:
        assert _norm(model.kia.chunk_projection.weight) is None


def test_actual_ancestor_scores_not_posthoc_stacked_trace_tensors():
    module = make_module()
    snapshot = populated_store(module, 4).snapshot(expected_encoder_version=ENCODER_VERSION)
    prepared = module.prepare_block(snapshot, expected_encoder_version=ENCODER_VERSION,
                                    width=3, k=2)
    read = module.read_prepared(prepared, torch.randn(2, MODEL_DIM, dtype=DT),
                               execution_chunk_size=1)
    loss = read.context_read[0].square().sum()
    g, candidate, selected = torch.autograd.grad(
        loss, (prepared.block_scores, read.candidate_scores, read.selected_scores),
        allow_unused=True)
    ids = read.selected_chunk_ids[0].tolist()
    assert candidate is None and selected is None  # sibling stacks, not ancestors
    assert g is not None
    assert all(g[i] != 0 for i in ids)
    assert all(g[i] == 0 for i in range(4) if i not in ids)
    # This includes one excluded by W and one by K, for this loss row.


def test_mreh_create_graph_false_preserves_forward_but_not_training_derivatives():
    full = make_integrated_model(create_graph=True)
    detached = make_integrated_model(create_graph=False)
    a = full(TOKENS, encoder_version="review")
    b = detached(TOKENS, encoder_version="review")
    torch.testing.assert_close(a.logits, b.logits, rtol=0, atol=0)
    _loss(a, TOKENS).backward()
    _loss(b, TOKENS).backward()
    assert _norm(full.mreh.graph.edge_predictors[0].weight) > 0
    assert _norm(full.relational_cue["root"].weight) > 0
    assert _norm(detached.mreh.graph.edge_predictors[0].weight) is None
    assert _norm(detached.relational_cue["root"].weight) is None
    assert _norm(detached.relational_initial["root"].weight) > 0
    assert _norm(detached.relational_output_projection.weight) > 0
    assert not torch.equal(full.relational_initial["root"].weight.grad,
                           detached.relational_initial["root"].weight.grad)


def test_inactive_proximal_groups_can_silence_relational_gradient():
    # Deliberately extreme fixed threshold for a boundary check; not a
    # recommended hyperparameter or a tuned run.
    model = make_integrated_model(sparsity=1e6)
    out = model(TOKENS, encoder_version="review")
    for name, z in out.graph_states.items():
        initial = model.relational_initial[name](out.pre_fusion_hidden)
        torch.testing.assert_close(z, initial, rtol=1e-12, atol=1e-12)
    _loss(out, TOKENS).backward()
    assert _norm(model.mreh.graph.edge_predictors[0].weight) == 0.
    assert _norm(model.relational_cue["root"].weight) == 0.
    assert _norm(model.relational_output_projection.weight) > 0.
    assert _norm(model.relational_initial["root"].weight) > 0.


def _observe_detached_stage_inputs(model):
    """Test-only hooks, no tensor modification or graph retention."""
    events = [[] for _ in model.stages]
    handles = []
    for i, stage in enumerate(model.stages):
        raw = {}

        def capture(name, raw):
            def hook(_module, _input, output):
                raw[name] = output.detach().clone()
            return hook

        for name in ("fast_key", "fast_query", "fast_value", "fast_gate"):
            handles.append(getattr(stage, name).register_forward_hook(capture(name, raw)))

        def capture_stage(i, raw):
            def hook(_module, _input, output):
                events[i].append((dict(raw), output.memory_read.detach().clone(),
                                  output.state.fast_memory.detach().clone()))
                raw.clear()
            return hook

        handles.append(stage.register_forward_hook(capture_stage(i, raw)))
    return events, handles


def test_observation_preserves_forward_gradient_record_hash_and_sharp_bound():
    plain = make_integrated_model()
    observed = make_integrated_model()
    plain_store = plain.create_store(session_id="session-0", encoder_version="review")
    observed_store = observed.create_store(session_id="session-0", encoder_version="review")
    expected = plain(TOKENS, encoder_version="review", stores=[plain_store])
    events, handles = _observe_detached_stage_inputs(observed)
    try:
        actual = observed(TOKENS, encoder_version="review", stores=[observed_store])
    finally:
        for h in handles:
            h.remove()
    torch.testing.assert_close(expected.logits, actual.logits, rtol=0, atol=0)
    for a, b in zip(expected.session_traces[0].blocks, actual.session_traces[0].blocks):
        assert [x.content_hash for x in a.prepared.snapshot.records] == [
            x.content_hash for x in b.prepared.snapshot.records]
    assert [r.content_hash for r in plain_store.snapshot(expected_encoder_version="review").records] == [
        r.content_hash for r in observed_store.snapshot(expected_encoder_version="review").records]
    _loss(expected, TOKENS).backward()
    _loss(actual, TOKENS).backward()
    for (an, a), (bn, b) in zip(plain.named_parameters(), observed.named_parameters(), strict=True):
        assert an == bn
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        if a.grad is None:
            assert b.grad is None
        else:
            assert b.grad is not None
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)

    for stage_index, stage_events in enumerate(events):
        assert len(stage_events) == 4
        all_keys, all_gates = [], []
        for trace, (raw, read, final) in zip(actual.session_traces[0].blocks, stage_events):
            initial = trace.stage_initial_states[stage_index].fast_memory.detach().clone()
            mem = initial
            keys = F.normalize(raw["fast_key"], dim=-1, eps=observed.config.norm_epsilon)
            queries = F.normalize(raw["fast_query"], dim=-1, eps=observed.config.norm_epsilon)
            vals = raw["fast_value"]
            gates = raw["fast_gate"].sigmoid().squeeze(-1)
            all_keys.append(keys)
            all_gates.append(gates)
            for t, (k, q, v, beta) in enumerate(zip(keys, queries, vals, gates, strict=True)):
                # Read before write, key prediction distinct from query read.
                torch.testing.assert_close(mem @ q, read[t], rtol=1e-12, atol=1e-12)
                y = mem @ k
                d = 2 - beta * k.square().sum()
                new = mem + (beta * (v-y)).unsqueeze(-1) * k.unsqueeze(0)
                delta = new.square().sum() - mem.square().sum()
                exact = beta/d * v.square().sum() - beta*d*(y - (d-1)/d*v).square().sum()
                torch.testing.assert_close(delta, exact, rtol=1e-11, atol=1e-12)
                assert delta <= beta/d * v.square().sum() + 1e-12
                mem = new
            torch.testing.assert_close(mem, final, rtol=1e-12, atol=1e-12)
            gram = keys.T @ (gates[:, None] * keys)
            assert torch.linalg.matrix_rank(gram) <= len(keys) < observed.config.fast_dim
        keys, gates = torch.cat(all_keys), torch.cat(all_gates)
        gram = keys.T @ (gates[:, None] * keys)
        assert torch.linalg.eigvalsh(gram)[0] >= -1e-12


def test_padding_suffix_does_not_change_prefix_but_is_stored_as_real_tokens():
    # Reference accepts only rectangular IDs; pad ID is an ordinary ID here.
    model = make_integrated_model()
    short = torch.tensor([[1, 2, 3]])
    padded = torch.tensor([[1, 2, 3, 0, 0, 0]])
    store_short = model.create_store(session_id="session-0", encoder_version="review")
    store_padded = model.create_store(session_id="session-0", encoder_version="review")
    with torch.no_grad():
        a = model(short, encoder_version="review", stores=[store_short])
        b = model(padded, encoder_version="review", stores=[store_padded])
    torch.testing.assert_close(a.logits, b.logits[:, :3], rtol=1e-12, atol=1e-12)
    x = store_short.snapshot(expected_encoder_version="review")
    y = store_padded.snapshot(expected_encoder_version="review")
    assert x.records[-1].token_ids.tolist() == [3]
    assert y.records[1].token_ids.tolist() == [3, 0]
    assert y.records[-1].token_ids.tolist() == [0, 0]
    assert x.records[-1].content_hash != y.records[1].content_hash


def test_auxiliary_score_supervision_is_distinct_from_missing_main_score_gradient():
    # A mathematical gradient check on a hypothetical labeled visible record,
    # not an implemented auxiliary objective, model update, or data experiment.
    module = make_module()
    snapshot = populated_store(module, 3).snapshot(expected_encoder_version=ENCODER_VERSION)
    prepared = module.prepare_block(snapshot, expected_encoder_version=ENCODER_VERSION,
                                    width=1, k=1)
    out = module.read_prepared(prepared, torch.randn(2, MODEL_DIM, dtype=DT),
                              execution_chunk_size=1)
    main = out.context_read.square().sum()
    weights = module.block_projection.weight
    g_main, = torch.autograd.grad(main, weights, retain_graph=True)
    assert torch.count_nonzero(g_main) == 0
    # Hypothetical target absent from the shortlist, still visible to the
    # full block score vector. Not supplied to the forward routing policy.
    excluded = next(i for i in range(3) if i not in prepared.shortlist_ids.tolist())
    aux = F.cross_entropy(prepared.block_scores.unsqueeze(0), torch.tensor([excluded]))
    g_scores, g_aux = torch.autograd.grad(aux, (prepared.block_scores, weights))
    target = F.one_hot(torch.tensor(excluded), 3).to(DT)
    torch.testing.assert_close(g_scores, prepared.block_scores.softmax(0) - target)
    assert g_aux.norm() > 0
    # Logical bytes are a hard discrete bookkeeping quantity, not an
    # autograd objective by themselves.
    assert type(out.access_bytes.access_bytes) is int
    assert not torch.tensor(out.access_bytes.access_bytes, dtype=DT).requires_grad
