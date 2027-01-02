import pytest
import torch
from unittest.mock import patch
from npsa.experiments.model_factory import build_reference, proposed_wikitext_reference
import deferred_late_fusion_candidate as candidate
from deferred_late_fusion_candidate import deferred_scope

DEVICES=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))]

def model(device, dtype):
    return build_reference(proposed_wikitext_reference(),seed=42).to(device=device,dtype=dtype)

def run(m,tokens):
    store=m.create_store(session_id="test",encoder_version="e")
    out=m(tokens,encoder_version="e",session_ids=("test",),stores=(store,))
    snapshot=store.snapshot(expected_encoder_version="e")
    return out,tuple((r.content_hash,r.record_nbytes,r.token_start,r.token_end) for r in snapshot.records)

def compare(a,b,dtype):
    tol=dict(rtol=1e-11,atol=1e-12) if dtype==torch.float64 else dict(rtol=1e-5,atol=1e-6)
    for n in ("logits","unfused_logits","fused_hidden"):
        torch.testing.assert_close(getattr(a,n),getattr(b,n),**tol)
    assert torch.equal(a.pre_fusion_hidden,b.pre_fusion_hidden)
    for x,y in zip(a.stage_hidden,b.stage_hidden): assert torch.equal(x,y)
    for name in a.graph_states: torch.testing.assert_close(a.graph_states[name],b.graph_states[name],**tol)
    for x,y in zip(a.session_traces[0].blocks,b.session_traces[0].blocks):
        assert x.access_bytes==y.access_bytes
        assert x.published_version==y.published_version
        for r,s in zip(x.stage_reads,y.stage_reads):
            assert torch.equal(r.selected_chunk_ids,s.selected_chunk_ids)
            assert torch.equal(r.context_read,s.context_read)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",[torch.float64,torch.float32])
@pytest.mark.parametrize("sparsity",[0.,0.1])
def test_full_forward_backward_and_exact_records(device,dtype,sparsity):
    m=model(device,dtype); m.mreh.sparsity=sparsity
    t=torch.arange(19,device=device).unsqueeze(0)
    a,h=run(m,t)
    ga=torch.autograd.grad(a.logits.square().mean()+a.unfused_logits.square().mean(),tuple(m.parameters()),allow_unused=True)
    with deferred_scope(), patch.object(candidate,"_ORIGINAL_SESSION",side_effect=AssertionError("fallback")):
        b,j=run(m,t)
    gb=torch.autograd.grad(b.logits.square().mean()+b.unfused_logits.square().mean(),tuple(m.parameters()),allow_unused=True)
    compare(a,b,dtype); assert h==j
    for x,y in zip(ga,gb):
        if x is None or y is None: assert x is y
        else: torch.testing.assert_close(x,y,rtol=1e-5 if dtype==torch.float32 else 1e-10,atol=1e-6 if dtype==torch.float32 else 1e-12)

@pytest.mark.parametrize("device",DEVICES)
def test_future_mutation_and_short_tail(device):
    m=model(device,torch.float32)
    t=torch.arange(19,device=device).unsqueeze(0); u=t.clone(); u[:,12:]=29
    with deferred_scope(), patch.object(candidate,"_ORIGINAL_SESSION",side_effect=AssertionError("fallback")):
        a,_=run(m,t); b,_=run(m,u)
    assert torch.equal(a.pre_fusion_hidden[:,:12],b.pre_fusion_hidden[:,:12])
    torch.testing.assert_close(a.logits[:,:12],b.logits[:,:12],rtol=0,atol=0)

@pytest.mark.parametrize("device",DEVICES)
def test_external_store_and_hooks_fallback(device):
    m=model(device,torch.float32)
    t=torch.arange(10,device=device).unsqueeze(0)
    store=m.create_store(session_id="external",encoder_version="e")
    with deferred_scope(),patch.object(candidate,"_deferred_session",side_effect=AssertionError("unsafe deferral")):
        m(t,encoder_version="e",session_ids=("external",),stores=(store,))
        handle=m.vocabulary_head.register_forward_hook(lambda *args:None)
        try: run(m,t)
        finally: handle.remove()
