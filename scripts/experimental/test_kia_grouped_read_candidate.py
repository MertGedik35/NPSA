"""CPU/CUDA direct tests for call-local selected-record grouping."""
from dataclasses import replace, fields
from unittest.mock import patch

import pytest
import torch

from npsa.kia import KIAReference, StoreSnapshot
from npsa.kia.records import RecordIntegrityError, StoreVersionError
from kia_grouped_read_candidate import grouped_scope, read_prepared_grouped
from test_kia_exact_read_candidate import DEVICES, make_snapshot

def setup(device, *, policy="full"):
    s = make_snapshot(device)
    dtype = torch.float64 if device == "cpu" else torch.float32
    torch.manual_seed(56)
    m = KIAReference(model_dim=5, route_dim=3, summary_dim=4,
                     context_dim=6, vocab_size=128, dtype=dtype).to(device)
    p = m.prepare_block(s, expected_encoder_version="v1", width=3, k=3, policy=policy)
    hidden = torch.arange(40, device=device, dtype=dtype).reshape(8,5)/40
    return s, m, p, hidden

def parity(a, b):
    for field in fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, torch.Tensor):
            assert torch.equal(x, y), field.name
        else:
            assert x == y, field.name

@pytest.mark.parametrize("device", DEVICES)
def test_grouped_reuses_only_selected_record_and_counts_logical_access(device):
    s,m,p,h = setup(device)
    counts = []
    original = StoreSnapshot.get_record
    def counted(self, *a, **kw):
        counts.append(a[0])
        return original(self,*a,**kw)
    with patch.object(StoreSnapshot,"get_record",counted):
        reference=m.read_prepared(p,h,execution_chunk_size=2)
        assert len(counts)==24
        counts.clear()
        with grouped_scope():
            grouped=m.read_prepared(p,h,execution_chunk_size=2)
            assert len(counts)==3 and set(counts)=={0,1,2}
            counts.clear()
            again=m.read_prepared(p,h,execution_chunk_size=8)
            assert len(counts)==3
    parity(reference,grouped)
    parity(reference,again)

@pytest.mark.parametrize("device", DEVICES)
def test_grouped_rejects_selected_corruption_and_stale_but_not_unselected(device):
    s,m,p,h=setup(device)
    # Limit selected set to exactly record zero (with coherent prepared metadata).
    zero=(p.shortlist_ids==0).nonzero().flatten()
    q=replace(p,shortlist_ids=p.shortlist_ids[zero],
              candidate_keys=p.candidate_keys[zero],
              candidate_block_scores=p.candidate_block_scores[zero],selected_limit=1)
    ref=m.read_prepared(q,h,execution_chunk_size=2)
    with grouped_scope():
        # Unselected payload corruption is not opened.
        untouched=s.records[2]
        untouched.token_ids[0]+=1
        parity(ref,m.read_prepared(q,h,execution_chunk_size=2))
        # A selected record changed after earlier call must be rehashed.
        s.records[0].token_ids[0]+=1
        with pytest.raises(RecordIntegrityError,match="content hash mismatch"):
            m.read_prepared(q,h,execution_chunk_size=2)
        with pytest.raises(StoreVersionError,match="stale encoder"):
            m.read_prepared(replace(q,expected_encoder_version="old"),h,execution_chunk_size=2)

@pytest.mark.parametrize("device", DEVICES)
def test_grouped_tracks_in_call_mutation(device):
    s,m,p,h=setup(device)
    fired=False
    def mutate(_module,_args,_output):
        nonlocal fired
        if not fired:
            fired=True
            s.records[0].token_ids[0]+=1
    hook=m.chunk_projection.register_forward_hook(mutate)
    try:
        with grouped_scope():
            with pytest.raises(RecordIntegrityError,match="snapshot mutated|content hash mismatch"):
                m.read_prepared(p,h,execution_chunk_size=2)
        assert fired
    finally:
        hook.remove()

@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gradients_bit_exact(device):
    _,m,p,h=setup(device)
    # Rebuild independent graph for each mode; retain store graph from fixture.
    reference=m.read_prepared(p,h,execution_chunk_size=2)
    a=torch.autograd.grad(reference.context_read.sum(),tuple(m.parameters()),allow_unused=True,retain_graph=True)
    with grouped_scope():
        actual=m.read_prepared(p,h,execution_chunk_size=2)
        b=torch.autograd.grad(actual.context_read.sum(),tuple(m.parameters()),allow_unused=True)
    parity(reference,actual)
    for x,y in zip(a,b):
        assert (x is None)==(y is None)
        if x is not None: assert torch.equal(x,y)
