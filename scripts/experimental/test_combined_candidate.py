"""Full model comparison, including exact byte publications and causality."""
from unittest.mock import patch
import pytest
import torch
from combined_candidate import combined_scope, MODES
from test_deferred_late_fusion_candidate import DEVICES, model, run, compare
import deferred_late_fusion_candidate as deferred
import mreh_batched_finite_candidate as mreh
import kia_bulk_integrity_candidate as bulk

def evaluate(m,t,mode):
    with combined_scope(mode):
        o,h=run(m,t)
        grads=torch.autograd.grad(o.logits.square().mean()+o.unfused_logits.square().mean(),
                        tuple(m.parameters()),allow_unused=True)
    return o,h,grads

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",[torch.float64,torch.float32])
@pytest.mark.parametrize("sparsity",[0.,0.1])
def test_composition_matches_context_and_deferred(device,dtype,sparsity):
    m=model(device,dtype); m.mreh.sparsity=sparsity
    t=torch.arange(19,device=device).unsqueeze(0)
    a,h,ga=evaluate(m,t,"context")
    b,j,gb=evaluate(m,t,"deferred")
    compare(a,b,dtype); assert h==j
    for mode in MODES[2:]:
        with patch.object(deferred,"_ORIGINAL_SESSION",side_effect=AssertionError("unexpected fallback")), \
             patch.object(mreh,"_flush",wraps=mreh._flush) as flush, \
             patch.object(bulk,"validate_records_bulk",wraps=bulk.validate_records_bulk) as packed:
            c,k,gc=evaluate(m,t,mode)
        assert flush.called == (mode in ("finite_deferred","combined"))
        assert packed.called == (mode in ("snapshot_deferred","combined"))
        compare(a,c,dtype); assert h==k
        assert torch.equal(b.logits,c.logits)
        assert torch.equal(b.unfused_logits,c.unfused_logits)
        for name in b.graph_states: assert torch.equal(b.graph_states[name],c.graph_states[name])
        for x,y,z in zip(ga,gb,gc):
            if x is None or y is None or z is None: assert x is y is z
            else:
                torch.testing.assert_close(x,z,rtol=1e-5,atol=1e-6)
                assert torch.equal(y,z)

@pytest.mark.parametrize("device",DEVICES)
def test_composed_causal_prefix(device):
    m=model(device,torch.float32)
    t=torch.arange(19,device=device).unsqueeze(0); u=t.clone(); u[:,12:]=29
    with combined_scope("combined"):
        a,_=run(m,t); b,_=run(m,u)
    assert torch.equal(a.logits[:,:12],b.logits[:,:12])

def test_invalid_mode():
    with pytest.raises(ValueError):
        with combined_scope("invalid"): pass
