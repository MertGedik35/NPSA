"""Direct parity/negative tests for experimental paths (CPU and CUDA if available)."""
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from npsa.kia import KIAReference
from npsa.kia.records import ChunkRecord
from npsa.kia.store import StoreSnapshot
import kia_exact_read_candidate as candidate

DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))]

def make_snapshot(device):
    torch.manual_seed(56)
    dtype = torch.float64 if device == 'cpu' else torch.float32
    model = KIAReference(model_dim=5, route_dim=3, summary_dim=4,
                         context_dim=6, vocab_size=128, dtype=dtype).to(device)
    store = model.create_store(session_id='exact-read-candidate', encoder_version='v1',
                               routing_block_size=4)
    for i in range(3):
        hidden = torch.arange(20, device=device, dtype=dtype).reshape(4,5)/20+i
        key, summary = model.encode_completed_block(hidden)
        staged = store.stage_chunk(
            base_version=i, chunk_id=i, token_start=i*4+1, token_end=i*4+4,
            token_ids=torch.arange(i*4+1,i*4+5,device=device,dtype=torch.int64),
            tokenizer_version='t1',source_id='test',key=key,summary=summary)
        store.publish(staged)
    return store.snapshot(expected_encoder_version='v1')

def outcome(snapshot, address, **kwargs):
    try:
        r=snapshot.get_record(address, **kwargs)
        return ('ok', r.chunk_id, r.content_hash, r.record_nbytes, r.token_ids.tolist())
    except Exception as exc:
        return (type(exc).__name__,str(exc))

def changed(tensor, index, value):
    clone=tensor.clone()
    clone[index]=value
    return clone

@pytest.mark.parametrize('device', DEVICES)
def test_exact_lookup_and_corruptions(device):
    s=make_snapshot(device)
    r=s.records[1]
    bad_roots=[
        replace(s.root, chunk_ids=changed(s.root.chunk_ids,1,9)),
        replace(s.root, token_span=changed(s.root.token_span,(1,0),99)),
        replace(s.root, record_store_version=changed(s.root.record_store_version,1,5)),
        replace(s.root, record_nbytes=changed(s.root.record_nbytes,1,0)),
        replace(s.root, store_key=changed(s.root.store_key,(1,0),float('nan'))),
        replace(s.root, chunk_summary=changed(s.root.chunk_summary,(1,0),float('nan'))),
        replace(s.root, root_summary=changed(s.root.root_summary,0,float('nan'))),
    ]
    bad_payloads=[
        replace(r, token_ids=changed(r.token_ids,0,99)),
        replace(r, content_hash=b'0'*32),
        replace(r, encoder_version='old'),
        replace(r, session_id='other'),
        replace(r, record_nbytes=r.record_nbytes+1),
        replace(r, store_version=99),
    ]
    cases=[(s,i,{}) for i in (0,1,2,-1,3,2**63,True,1.0)]
    cases += [(s,1,{'expected_store_version':2}),(s,1,{'expected_encoder_version':'old'})]
    cases += [(replace(s,root=root),1,{}) for root in bad_roots]
    cases += [(replace(s,records=(s.records[0],record,s.records[2])),1,{}) for record in bad_payloads]
    expected=[outcome(snapshot,address,**kwargs) for snapshot,address,kwargs in cases]
    assert all(v[0]=='ok' for v in expected[:3])
    assert all(v[0]!='ok' for v in expected[-len(bad_roots)-len(bad_payloads):])
    with candidate.candidate_scope():
        assert [outcome(snapshot,address,**kwargs) for snapshot,address,kwargs in cases]==expected

@pytest.mark.parametrize('device', DEVICES)
def test_serialization_once_and_no_cross_call_cache(device):
    r=make_snapshot(device).records[0]
    with patch.object(candidate,'_record_hash_preimage',wraps=candidate._record_hash_preimage) as count:
        candidate.validate_once(r)
        assert count.call_count==1
        candidate.validate_once(r)
        assert count.call_count==2
        r.token_ids[0]+=1
        with pytest.raises(Exception,match='content hash mismatch'):
            candidate.validate_once(r)
        assert count.call_count==3
