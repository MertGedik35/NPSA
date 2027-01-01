"""Deterministic mathematical review checks; not training or a new reference."""
import pytest
import torch
from torch import nn

from npsa.core.memory import delta_memory_chunkwise, delta_memory_sequential
from npsa.core.scan import associative_prefix, structured_affine_maps
from npsa.kia.routing import stable_topk
from npsa.kia.store import absolute_block_spans
from npsa.model.stage import NPSAStage
from npsa.mreh.graph import DenseMREHGraph, EdgeSpec, NodeSpec
from npsa.mreh.reference import DenseMREHReference, group_soft_threshold
from integrated_helpers import make_integrated_model

DT = torch.float64


def test_triangular_product_bound_and_general_bottom_left():
    n, rho, b = 16, 0.8, 0.5
    a = torch.full((n, 1), rho, dtype=DT)
    c, bias = structured_affine_maps(a, torch.full_like(a, b), a, torch.zeros_like(a))
    prefix, _ = associative_prefix(c, bias)
    t = torch.arange(1, n + 1, dtype=DT)
    torch.testing.assert_close(prefix[:, 0, 0], rho**t)
    torch.testing.assert_close(prefix[:, 0, 1], t * b * rho**t)
    torch.testing.assert_close(prefix[:, 0, 2], rho**t)
    assert prefix[3, 0, 1] > prefix[3, 0, 0]  # ratio exceeds one-step tanh range


def test_bounded_delta_targets_do_not_imply_uniform_memory_bound():
    n, beta = 64, 0.5
    m = torch.zeros(2, dtype=DT)
    keys = []
    for i in range(n):
        k = torch.tensor([1., 0.], dtype=DT) if i == 0 else torch.stack((-m[1], m[0])) / m.norm()
        keys.append(k)
        m = m + beta * k  # construct all keys before invoking reference
    keys = torch.stack(keys)
    values = torch.ones(n, 1, dtype=DT)
    rates = torch.full((n,), beta, dtype=DT)
    initial = torch.zeros(1, 2, dtype=DT)
    reads, end = delta_memory_sequential(initial, keys, values, rates)
    parallel_reads, parallel_end = delta_memory_chunkwise(initial, keys, values, rates, chunk_size=7)
    torch.testing.assert_close(reads, torch.zeros_like(reads), atol=1e-12, rtol=0)
    torch.testing.assert_close(end.square().sum(), torch.tensor(n * beta**2, dtype=DT))
    torch.testing.assert_close(parallel_reads, reads, atol=1e-12, rtol=0)
    torch.testing.assert_close(parallel_end, end)


def test_hard_selection_conditional_derivative_and_discontinuity():
    values = torch.tensor([0., 1., 4.], dtype=DT)
    scores = torch.tensor([2., 1., -1.], dtype=DT, requires_grad=True)
    ids = torch.arange(3)
    selected = stable_topk(scores, ids, 2)
    weights = scores[selected].softmax(0)
    result = (weights * values[selected]).sum()
    grad, = torch.autograd.grad(result, scores)
    expected = torch.zeros_like(scores)
    expected[selected] = weights * (values[selected] - result)
    torch.testing.assert_close(grad, expected)
    top_one = stable_topk(scores, ids, 1)
    g, = torch.autograd.grad((scores[top_one].softmax(0) * values[top_one]).sum(), scores)
    torch.testing.assert_close(g, torch.zeros_like(g))
    for perturbation, expected_value in [(1e-9, 0.), (0., 0.), (-1e-9, 1.)]:
        top = stable_topk(torch.tensor([perturbation, 0.], dtype=DT), ids[:2], 1)
        assert values[top].item() == expected_value


def test_prox_jacobian_away_from_threshold():
    x = torch.tensor([3., 4.], dtype=DT)
    threshold = 2.
    jac = torch.autograd.functional.jacobian(lambda y: group_soft_threshold(y, threshold), x)
    r = x.norm()
    expected = (1 - threshold / r) * torch.eye(2, dtype=DT) + threshold / r**3 * torch.outer(x, x)
    torch.testing.assert_close(jac, expected)
    jac_inactive = torch.autograd.functional.jacobian(lambda y: group_soft_threshold(y, 6.), x)
    torch.testing.assert_close(jac_inactive, torch.zeros_like(jac))


def test_fixed_graph_descent_is_not_unconditional():
    graph = DenseMREHGraph([NodeSpec("a", 1, cue_dim=1)], [], {"a": nn.Identity()}, [])
    initial = {"a": torch.ones(1, 1, dtype=DT)}
    cues = {"a": torch.zeros(1, 1, dtype=DT)}
    for eta, expected in [(0.5, 0.125), (3., 2.)]:
        ref = DenseMREHReference(graph, rounds=1, step_size=eta, sparsity=0.)
        with torch.no_grad():
            out = ref(initial, cues)
        assert graph.smooth_energy(out, cues).item() == expected
    assert graph.smooth_energy(initial, cues).item() == 0.5


def test_switching_nonnegative_graph_weight_changes_objective():
    states = {"a": torch.zeros(1, 1, dtype=DT), "b": 2 * torch.ones(1, 1, dtype=DT)}
    nodes = [NodeSpec("a", 1), NodeSpec("b", 1)]
    energies = []
    for weight in (0., 1.):
        graph = DenseMREHGraph(nodes, [EdgeSpec("a", "b", weight)], {}, [nn.Identity()])
        energies.append(graph.smooth_energy(states, {}).item())
    assert energies == [0., 2.]


def test_state_dependent_weight_requires_product_rule():
    z = torch.tensor(1., dtype=DT, requires_grad=True)
    actual, = torch.autograd.grad(0.5 * z.exp() * z.square(), z)
    frozen = z.detach().exp() * z.detach()
    torch.testing.assert_close(actual, 1.5 * frozen)
    assert actual > frozen


def _depth_oracle(model, tokens, stages):
    """Test-only fixed-D composition; never a production alternative."""
    config = model.config
    embedded = model.token_embedding(tokens) + model.position_embedding(torch.arange(1, len(tokens) + 1))
    store = model.create_store(session_id="session-0", encoder_version="review")
    states = [stage.initial_state(embedded) for stage in stages]
    previous = None
    outputs, logits = [], []
    for i, (start, end) in enumerate(absolute_block_spans(len(tokens), config.routing_block_size)):
        snapshot = store.snapshot(expected_encoder_version="review")
        assert snapshot.root.store_version == i
        prepared = model.kia.prepare_block(snapshot, expected_encoder_version="review",
            width=config.shortlist_width, k=config.top_k, previous_hidden=previous, policy="kia")
        h = embedded[start - 1:end]
        for j, stage in enumerate(stages):
            read = model.kia.read_prepared(prepared, h, execution_chunk_size=config.execution_chunk_size)
            result = stage(h, read.context_read, snapshot.root.root_summary, states[j])
            states[j], h = result.state, result.hidden
        graph = model.mreh.graph
        initial = {name: model.relational_initial[name](h) for name in graph.node_order}
        cues = {name: model.relational_cue[name](h) for name in graph.observed_node_order}
        fused = h + model.relational_output_projection(graph.concatenate(model.mreh(initial, cues)))
        outputs.append(h)
        logits.append(model.vocabulary_head(fused))
        key, summary = model.kia.encode_completed_block(h)
        store.publish(store.stage_chunk(base_version=i, chunk_id=i, token_start=start,
            token_end=end, token_ids=tokens[start - 1:end], tokenizer_version="review",
            source_id=f"review:{i}", key=key, summary=summary))
        previous = h[-1]
    return torch.cat(outputs), torch.cat(logits)


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_fixed_depth_composition_prefix_and_frozen_d2_limit(depth):
    model = make_integrated_model()
    stages = list(model.stages[:depth])
    for _ in range(depth - len(stages)):
        stages.append(NPSAStage(model.config, dtype=DT))
    tokens = torch.tensor([1, 2, 3, 4, 5, 6])
    with torch.no_grad():
        h, logits = _depth_oracle(model, tokens, stages)
        changed = tokens.clone()
        changed[3:] = torch.tensor([7, 8, 9])
        h2, logits2 = _depth_oracle(model, changed, stages)
        torch.testing.assert_close(h[:3], h2[:3], rtol=0, atol=0)
        torch.testing.assert_close(logits[:3], logits2[:3], rtol=0, atol=0)
        if depth == 2:
            frozen = model(tokens.unsqueeze(0), encoder_version="review")
            torch.testing.assert_close(h, frozen.pre_fusion_hidden[0], rtol=0, atol=0)
            torch.testing.assert_close(logits, frozen.logits[0], rtol=0, atol=0)
