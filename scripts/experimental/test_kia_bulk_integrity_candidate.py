"""Exact-byte, boundary and negative cases for packed integrity."""
from dataclasses import replace
import pytest
import torch
from npsa.kia.records import RecordIntegrityError, _record_hash_preimage
from kia_bulk_integrity_candidate import validate_records_bulk, bulk_scope
from test_kia_grouped_read_candidate import setup, DEVICES, parity

@pytest.mark.parametrize("device",DEVICES)
def test_packed_exact_and_corruption(device):
    s,m,p,h=setup(device)
    validate_records_bulk(s.records)
    for i in range(len(s.records)):
        r=s.records[i]
        variants=[replace(r,token_ids=r.token_ids.clone()+1),
                  replace(r,record_nbytes=r.record_nbytes+1),
                  replace(r,content_hash=b'x'*32),
                  replace(r,key=r.key*2),
                  replace(r,summary=r.summary*float('nan')),
                  replace(r,token_start=0)]
        for bad in variants:
            with pytest.raises(RecordIntegrityError) as expected:
                bad.validate()
            with pytest.raises(RecordIntegrityError) as actual:
                validate_records_bulk((*s.records[:i],bad,*s.records[i+1:]))
            assert str(actual.value)==str(expected.value)

@pytest.mark.parametrize("device",DEVICES)
def test_bulk_integrated_read(device):
    s,m,p,h=setup(device)
    with bulk_scope("context"):
        ref=m.read_prepared(p,h,execution_chunk_size=2)
        a=torch.autograd.grad(ref.context_read.sum(),tuple(m.parameters()),allow_unused=True,retain_graph=True)
    for mode in ("single","snapshot","bulk"):
        with bulk_scope(mode):
            s.validate()
            actual=m.read_prepared(p,h,execution_chunk_size=2)
            b=torch.autograd.grad(actual.context_read.sum(),tuple(m.parameters()),allow_unused=True,retain_graph=True)
        parity(ref,actual)
        for x,y in zip(a,b):
            assert (x is None)==(y is None)
            if x is not None: assert torch.equal(x,y)

@pytest.mark.parametrize("device",DEVICES)
def test_signed_zero_and_noncontiguous(device):
    import hashlib
    s,_,_,_=setup(device)
    r=s.records[0]
    backing=torch.zeros(r.summary.numel()*2,device=device,dtype=r.summary.dtype)
    summary=backing[::2]
    summary[0]=-0.
    altered=replace(r,summary=summary)
    altered=replace(altered,content_hash=hashlib.sha256(_record_hash_preimage(altered)).digest())
    altered.validate()
    validate_records_bulk((altered,))
    # Numeric equality cannot conceal changed sign bit.
    summary[0]=0.
    with pytest.raises(RecordIntegrityError,match="content hash mismatch"):
        validate_records_bulk((altered,))
