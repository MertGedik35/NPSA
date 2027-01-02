"""Rank exact parity and context numerical parity; no optimizer."""
from dataclasses import replace, fields
import pytest
import torch
from kia_vector_read_candidate import vector_scope
from test_kia_grouped_read_candidate import setup, DEVICES

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ("rank", "context"))
@pytest.mark.parametrize("limit", (0, 1, 3))
def test_vector_parity(device,mode,limit):
    s,m,p,h=setup(device)
    # Force identical scores for every candidate to test ascending-ID tie break.
    p=replace(p,candidate_keys=torch.zeros_like(p.candidate_keys),
              candidate_block_scores=torch.zeros_like(p.candidate_block_scores), selected_limit=limit)
    reference=m.read_prepared(p,h,execution_chunk_size=2)
    a=torch.autograd.grad(reference.context_read.sum(),tuple(m.parameters()),allow_unused=True,retain_graph=True)
    with vector_scope(mode=mode):
        actual=m.read_prepared(p,h,execution_chunk_size=2)
        b=torch.autograd.grad(actual.context_read.sum(),tuple(m.parameters()),allow_unused=True)
    for f in fields(reference):
        x,y=getattr(reference,f.name),getattr(actual,f.name)
        if mode=="context" and f.name=="context_read":
            torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)
        elif isinstance(x,torch.Tensor): assert torch.equal(x,y),f.name
        else: assert x==y,f.name
    for x,y in zip(a,b):
        assert (x is None)==(y is None)
        if x is not None:
            if mode=="rank": assert torch.equal(x,y)
            else: torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)
