"""Deterministic reference checks for #45; no optimizer, dataset or benchmark."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
import math

import pytest
import torch

from integrated_helpers import make_integrated_model
from npsa.core.memory import delta_memory_chunkwise, delta_memory_sequential
from npsa.model import IntegratedNPSA

DT = torch.float64


def _squared_norm(n, rule):
    if rule == "repeat":
        return (1 - 2.0**(-n))**2
    return 0.0 if n == 0 else (4*n - 1)/12 if rule == "maximum" else n/4


def _prescribed_rows(n, rule):
    """Construct keys and queries offline, independently of reference execution."""
    m = torch.zeros(2, dtype=DT)
    keys, queries = [], []
    for t in range(n):
        r = m.norm()
        q = m/r if t else torch.tensor([1., 0.], dtype=DT)
        if t == 0 or rule == "repeat":
            k = torch.tensor([1., 0.], dtype=DT)
        else:
            c = (1/3 if rule == "maximum" else 0)/r
            perpendicular = torch.stack((-q[1], q[0]))
            k = c*q + torch.sqrt(1-c*c)*perpendicular
        keys.append(k)
        queries.append(q)
        m = m + 0.5*(1 - m@k)*k
    return torch.stack(keys), torch.stack(queries)


def test_completed_square_exact_rational_vector_identity():
    # Independent grid of exact rational matrices, including short/zero keys.
    F = Fraction
    matrices = (((F(2, 3), F(-1)), (F(1, 4), F(3))),
                ((F(0), F(0)), (F(0), F(0))))
    keys = ((F(0), F(0)), (F(1), F(0)), (F(3, 5), F(4, 5)),
            (F(1, 3), F(-1, 3)))
    values = ((F(1), F(0)), (F(3, 5), F(-4, 5)), (F(0), F(0)))
    gates = (F(0), F(1, 4), F(1, 2), F(3, 4), F(1))
    for m, k, v, beta in product(matrices, keys, values, gates):
        y = [sum(a*b for a, b in zip(row, k)) for row in m]
        new = [[a + beta*(v[i]-y[i])*b for a, b in zip(row, k)]
               for i, row in enumerate(m)]
        d = 2 - beta*sum(a*a for a in k)
        delta = sum(a*a for row in new for a in row) - sum(a*a for row in m for a in row)
        predicted = beta/d*sum(a*a for a in v) - beta*d*sum(
            (a-(d-1)/d*b)**2 for a, b in zip(y, v))
        assert delta == predicted


@pytest.mark.parametrize("rule", ["maximum", "perpendicular", "repeat"])
@pytest.mark.parametrize("n", [64, 257])
def test_sharp_growth_and_read_chronology(rule, n):
    keys, queries = _prescribed_rows(n, rule)
    values, gates = torch.ones(n, 1, dtype=DT), torch.full((n,), .5, dtype=DT)
    m0 = torch.zeros(1, 2, dtype=DT)
    norms = torch.tensor([_squared_norm(t, rule) for t in range(n+1)], dtype=DT)
    expected_read = norms[:-1].sqrt().unsqueeze(-1)
    reads, final = delta_memory_sequential(m0, keys, values, gates, queries)
    same, same_final = delta_memory_sequential(m0, keys, values, gates)
    torch.testing.assert_close(reads, expected_read, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(final.square().sum(), norms[-1])
    torch.testing.assert_close(final, same_final, rtol=0, atol=0)
    expected_same = (expected_read if rule == "repeat" else
                     torch.full_like(same, 1/3 if rule == "maximum" else 0))
    expected_same[0] = 0
    torch.testing.assert_close(same, expected_same, atol=1e-11, rtol=1e-11)
    for size in (1, 7, 64):
        chunk_reads, chunk_final = delta_memory_chunkwise(
            m0, keys, values, gates, queries, chunk_size=size)
        torch.testing.assert_close(chunk_reads, reads, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(chunk_final, final, atol=1e-11, rtol=1e-11)


@pytest.mark.integration
@pytest.mark.parametrize("rule", ["maximum", "perpendicular"])
@pytest.mark.parametrize("value_scale", [1., 3.])
def test_first_stage_growth_through_actual_integrated_forward(rule, value_scale):
    # Finite learned absolute positions, not an online state-dependent key generator.
    n = 64
    keys, queries = _prescribed_rows(n, rule)
    ones = torch.ones(n, dtype=DT)
    rows = torch.stack((ones, -ones, keys[:, 0], -keys[:, 0], keys[:, 1],
                        -keys[:, 1], queries[:, 0], -queries[:, 0],
                        queries[:, 1], -queries[:, 1]), dim=-1)
    seed_model = make_integrated_model()
    config = replace(seed_model.config, model_dim=10, fast_dim=2, value_dim=1,
                     max_sequence_length=n, routing_block_size=7)
    model = IntegratedNPSA(config, seed_model.mreh, dtype=DT).eval()
    stage = model.stages[0]
    with torch.no_grad():
        model.token_embedding.weight[1].zero_()
        model.position_embedding.weight[1:n+1].copy_(rows)
        stage.input_norm.weight.fill_(1)
        stage.input_norm.bias.zero_()
        scale = math.sqrt(.6 + stage.input_norm.eps)
        for linear in (stage.fast_key, stage.fast_query, stage.fast_value, stage.fast_gate):
            linear.weight.zero_()
        stage.fast_key.weight[0, 2] = stage.fast_key.weight[1, 4] = scale
        stage.fast_query.weight[0, 6] = stage.fast_query.weight[1, 8] = scale
        stage.fast_value.weight[0, 0] = scale*value_scale
        stage.fast_gate.bias.zero_()
        captured = []
        hook = stage.register_forward_hook(lambda module, inputs, result: captured.append(result))
        try:
            result = model(torch.ones((1, n), dtype=torch.int64), encoder_version="delta-review")
        finally:
            hook.remove()
    expected = torch.tensor([_squared_norm(t, rule) for t in range(n)], dtype=DT).sqrt()
    reads = torch.cat([out.memory_read for out in captured]).squeeze(-1)
    torch.testing.assert_close(reads, value_scale*expected, atol=1e-11, rtol=1e-11)
    for trace in result.session_traces[0].blocks:
        end = trace.stage_final_states[0].fast_memory
        expected_norm = value_scale**2*_squared_norm(trace.token_end, rule)
        torch.testing.assert_close(end.square().sum(), torch.tensor(expected_norm, dtype=DT))
    assert torch.isfinite(result.logits).all()


def test_block_coverage_sufficient_contraction():
    # Full coverage verified from Gram eigenvalue, not from count of unique keys.
    g = torch.tensor([[.5, .2], [.1, .7], [-.4, .2], [.6, -.3]], dtype=DT)
    w = len(g)
    alpha = torch.linalg.eigvalsh(g.T@g).min()
    assert alpha > 0
    assert (g.norm(dim=1) <= 1).all()
    a = torch.eye(2, dtype=DT)
    for row in g:
        a = (torch.eye(2, dtype=DT) - torch.outer(row, row))@a
    rho = torch.sqrt(1-2*alpha/(w*(w+1)))
    assert torch.linalg.matrix_norm(a, ord=2) <= rho
    # A rank-deficient repeated-key sequence is nevertheless bounded (not necessary).
    keys, _ = _prescribed_rows(257, "repeat")
    assert torch.linalg.eigvalsh(keys.T@keys).min() == 0
    _, end = delta_memory_sequential(torch.zeros(1, 2, dtype=DT), keys,
                                    torch.ones(257, 1, dtype=DT), torch.full((257,), .5, dtype=DT))
    assert end.norm() <= 1
