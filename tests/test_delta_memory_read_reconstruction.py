"""Observation-only read reconstruction checks (#50); no model or optimizer change."""
import torch
import pytest
from torch.nn import functional as F

from integrated_helpers import make_integrated_model
from npsa.core.memory import delta_memory_sequential, delta_memory_chunkwise

DT = torch.float64
TOL = dict(rtol=1e-11, atol=1e-12)


def _reverse(keys, gates, query):
    z = query.clone()
    coeff = torch.empty_like(gates)
    energy = query.new_zeros(())
    for i in range(len(keys)-1, -1, -1):
        p = keys[i] @ z
        coeff[i] = gates[i]*p
        energy += gates[i]*(2-gates[i]*keys[i].square().sum())*p.square()
        z = z - coeff[i]*keys[i]
    return coeff, z, energy


def _check_window(boundary, keys, values, gates, query, expected):
    c, z, energy = _reverse(keys, gates, query)
    # A separate dense affine-product oracle for each signed coefficient.
    tail = torch.eye(query.numel(), dtype=DT)
    for i in range(len(keys)-1, -1, -1):
        torch.testing.assert_close(c[i], gates[i]*(keys[i]@tail@query), **TOL)
        tail = (torch.eye(query.numel(), dtype=DT)-gates[i]*torch.outer(keys[i], keys[i]))@tail
    torch.testing.assert_close(z, tail@query, **TOL)
    torch.testing.assert_close(boundary@z + c@values, expected, **TOL)
    torch.testing.assert_close(energy+z.square().sum(), query.square().sum(), **TOL)
    b = gates.max().item() if len(gates) else 0.
    assert c.square().sum() <= b/(2-b)*energy + 1e-12
    B = (c.abs()*values.norm(dim=-1)).sum()
    assert (c@values).norm() <= B + 1e-12
    ratio = (c@values).norm()/B if B > 0 else None
    if ratio is not None:
        assert ratio <= 1 + 1e-12
    return c, z, ratio


def _probe(initial, keys, values, gates, query, future_value=0.):
    # Append a query token with a nonzero gate: the future value must not affect its read.
    k = torch.cat((keys, query[None]))
    v = torch.cat((values, torch.full_like(values[:1], future_value)))
    b = torch.cat((gates, gates.new_tensor([.5])))
    q = torch.cat((keys, query[None]))
    reads, _ = delta_memory_sequential(initial, k, v, b, q)
    for chunk in (1, 2, 7):
        parallel, _ = delta_memory_chunkwise(initial, k, v, b, q, chunk_size=chunk)
        torch.testing.assert_close(reads, parallel, **TOL)
    return reads[-1]


@pytest.mark.parametrize("case,expected,weights", [
    ("original", 7/25, [-3/25, 2/5]),
    ("flipped", 13/25, [-3/25, 2/5]),
    ("initial", 38/25, [-3/25, 2/5]),
    ("reset", 2/5, [2/5]),
    ("reversed", 2/5, [2/5, 0]),
])
def test_two_write_signed_order_and_reset(case, expected, weights):
    k = torch.tensor([[1., 0.], [.6, .8]], dtype=DT)
    v = torch.ones(2, 1, dtype=DT)
    M = torch.zeros(1, 2, dtype=DT)
    q = torch.tensor([0., 1.], dtype=DT)
    if case == "flipped":
        v[0] = -1
    if case == "initial":
        M[0] = torch.tensor([1., 2.], dtype=DT)
    if case == "reversed":
        k = k.flip(0)
    if case == "reset":
        k, v = k[1:], v[1:]
    b = torch.full((len(k),), .5, dtype=DT)
    read = _probe(M, k, v, b, q)
    torch.testing.assert_close(read, torch.tensor([expected], dtype=DT), **TOL)
    torch.testing.assert_close(read, _probe(M, k, v, b, q, future_value=99.), **TOL)
    c, z, _ = _check_window(M, k, v, b, q, read)
    torch.testing.assert_close(c, torch.tensor(weights, dtype=DT), **TOL)
    if case == "original":
        torch.testing.assert_close(z, torch.tensor([-3/25,17/25], dtype=DT), **TOL)
        torch.testing.assert_close(c.square().sum(), torch.tensor(109/625, dtype=DT), **TOL)


@pytest.mark.parametrize("zero", ["none", "query", "values", "gates"])
def test_vector_windows_actual_radii_and_joint_witness(zero):
    gen = torch.Generator().manual_seed(5063)
    keys = F.normalize(torch.randn(8, 3, dtype=DT, generator=gen), dim=-1)
    keys[1].zero_()
    keys[3] *= .2
    gates = torch.tensor([.5, 1., 0., 1e-14, .7, .1, .5, 1.], dtype=DT)
    values = torch.randn(8, 2, dtype=DT, generator=gen)*3
    query = F.normalize(torch.randn(3, dtype=DT, generator=gen), dim=0)
    M = torch.randn(2, 3, dtype=DT, generator=gen)
    if zero == "query":
        query.zero_()
    if zero == "values":
        values.zero_()
    if zero == "gates":
        gates.zero_()
    read = _probe(M, keys, values, gates, query)
    for s in range(len(keys)+1):
        boundary = M if s == 0 else delta_memory_sequential(M, keys[:s], values[:s], gates[:s])[1]
        c, z, ratio = _check_window(boundary, keys[s:], values[s:], gates[s:], query, read)
        if zero != "none" or s == len(keys):
            assert ratio is None
        if s == len(keys):
            continue
        direction = boundary@z
        direction = direction/direction.norm() if direction.norm() else torch.tensor([1., 0.], dtype=DT)
        B = (c.abs()*values[s:].norm(dim=-1)).sum()
        witness = (c.sign()*values[s:].norm(dim=-1))[:,None]*direction
        torch.testing.assert_close(_probe(boundary,keys[s:],witness,gates[s:],query).norm(),
                                   (boundary@z).norm()+B, **TOL)
        if c.norm() > 0:
            error = (c/c.norm())[:,None]*direction
            changed = _probe(boundary,keys[s:],values[s:]+error,gates[s:],query)
            torch.testing.assert_close((changed-read).norm(), c.norm(), **TOL)


@pytest.mark.parametrize("rule", ["perpendicular", "maximum", "repeat"])
@pytest.mark.parametrize("aligned", [False, True])
def test_64th_read_fixed_trajectory_cancellation(rule, aligned):
    m = torch.zeros(2, dtype=DT)
    keys = []
    for i in range(64):
        e = m/m.norm() if i else torch.tensor([1.,0.],dtype=DT)
        if i == 0 or rule == "repeat":
            k = torch.tensor([1.,0.],dtype=DT)
        else:
            a = (1/(3*m.norm())) if rule == "maximum" else m.new_zeros(())
            k = a*e + torch.sqrt(1-a*a)*torch.stack((-e[1],e[0]))
        if i == 63:
            break
        keys.append(k)
        m = m + .5*(1-m@k)*k
    q = e if aligned else k
    keys = torch.stack(keys)
    v = torch.ones(63,1,dtype=DT)
    b = torch.full((63,),.5,dtype=DT)
    M = torch.zeros(1,2,dtype=DT)
    read = _probe(M, keys, v, b, q)
    c, _, ratio = _check_window(M, keys, v, b, q, read)
    signs = torch.where(c<0,-1.,1.).to(DT)[:,None]
    witness = _probe(M, keys, signs, b, q)
    table = {("perpendicular",False):(0.,1.766183,.577350),
             ("perpendicular",True):(3.968627,3.971028,.577350),
             ("maximum",False):(1/3,1.556446,.577330),
             ("maximum",True):(4.573474,4.573474,.576487),
             ("repeat",False):(1.,1.,.577350),("repeat",True):(1.,1.,.577350)}
    expected = torch.tensor(table[rule,aligned],dtype=DT)
    torch.testing.assert_close(torch.stack((read[0],c.abs().sum(),c.norm())),expected,rtol=0,atol=6e-7)
    torch.testing.assert_close(witness[0], c.abs().sum(), **TOL)
    if rule == "perpendicular" and not aligned:
        assert ratio < 1e-12


@pytest.mark.integration
def test_integrated_observation_preserves_forward_gradients_and_records():
    model = make_integrated_model(block_size=2)
    tokens = torch.tensor([[1,2,3,4,5,6,7]])
    def run():
        model.zero_grad(set_to_none=True)
        store = model.create_store(session_id="read-replay", encoder_version="read-v1")
        out = model(tokens,encoder_version="read-v1",session_ids=("read-replay",),stores=(store,))
        out.logits.square().mean().backward()
        grads = {n: p.grad.clone() if p.grad is not None else None for n,p in model.named_parameters()}
        snap = store.snapshot(expected_encoder_version="read-v1")
        snap.validate()
        return out,grads,snap
    baseline, grads, records = run()
    histories = [[],[]]
    checked = []
    def hook(idx):
        def capture(stage, args, result):
            with torch.no_grad():
                hidden, _, _, state = args
                h = stage.input_norm(hidden)
                k = F.normalize(stage.fast_key(h),dim=-1,eps=stage.config.norm_epsilon)
                q = F.normalize(stage.fast_query(h),dim=-1,eps=stage.config.norm_epsilon)
                v = stage.fast_value(h)
                b = torch.sigmoid(stage.fast_gate(h)).squeeze(-1)
                memory = state.fast_memory.detach().clone()
                history = histories[idx]
                for j in range(len(k)):
                    # Save pre-write boundary and recorded tuples. Never cross session resets.
                    history.append((memory,k[j],v[j],b[j]))
                    end = len(history)-1
                    s = max(0,end-3)
                    if s == end:
                        ks,vs,bs = k[:0],v[:0],b[:0]
                    else:
                        ks,vs,bs = (torch.stack([row[l] for row in history[s:end]]) for l in (1,2,3))
                    _check_window(history[s][0],ks,vs,bs,q[j],result.memory_read[j])
                    checked.append((idx,end,s))
                    _,memory = delta_memory_sequential(memory,k[j:j+1],v[j:j+1],b[j:j+1],q[j:j+1])
                torch.testing.assert_close(memory,result.state.fast_memory,**TOL)
        return capture
    handles = [stage.register_forward_hook(hook(i)) for i,stage in enumerate(model.stages)]
    try:
        observed, actual, after = run()
    finally:
        for handle in handles:
            handle.remove()
    assert len(checked)==14
    assert any(end==4 and s==1 for _,end,s in checked)  # crosses routing boundaries
    assert torch.equal(observed.logits,baseline.logits)
    for name, before in grads.items():
        if before is None:
            assert actual[name] is None
        else:
            assert torch.equal(before,actual[name])
    assert after.root.store_version == records.root.store_version
    assert [r.content_hash for r in after.records] == [r.content_hash for r in records.records]
