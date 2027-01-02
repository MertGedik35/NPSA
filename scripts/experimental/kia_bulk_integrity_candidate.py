"""Opt-in bulk exact-record validation; no persistent cache or skipped hash.

Each supported record is revalidated using an independent byte-for-byte CPU
image; original-device finite/norm predicates are retained. Unsupported layouts,
dtypes and invalid cases fall back to the previous exact validation path.
Assumes single-threaded execution without concurrent raw-storage mutation.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from unittest.mock import patch

import torch
from npsa.kia.records import ChunkRecord, RecordIntegrityError
from npsa.kia.store import StoreSnapshot
from kia_exact_read_candidate import validate_once
from kia_vector_read_candidate import vector_scope

def _supported(records):
    if not records or not all(type(r) is ChunkRecord for r in records):
        return False
    tensors=[t for r in records for t in (r.token_ids,r.key,r.summary)]
    return all(type(t) is torch.Tensor and t.layout == torch.strided and
               t.device == tensors[0].device and t.ndim==1 and
               t.dtype in (torch.int64,torch.float32,torch.float64,torch.float16) and
               not t.is_conj() and not t.is_neg() and not t.is_inference()
               for t in tensors) and all(
                   r.token_ids.dtype==torch.int64 and r.key.is_floating_point()
                   and r.summary.is_floating_point() for r in records)

def validate_records_bulk(records):
    """Verify every exact hash using one packed host transfer per supported group."""
    records=tuple(records)
    if not _supported(records):
        for r in records:
            validate_once(r)
        return
    tensors=[t for r in records for t in (r.token_ids,r.key,r.summary)]
    versions=[t._version for t in tensors]
    with torch.no_grad():
        # Byte reinterpretation, never numeric conversion or narrowing.
        raw=[t.detach().contiguous().view(torch.uint8).reshape(-1) for t in tensors]
        flags=[]
        for r in records:
            norm=torch.linalg.vector_norm(r.key)
            flags.extend((torch.isfinite(r.key).all(),torch.isfinite(r.summary).all(),
                          torch.isclose(norm,norm.new_tensor(1.0),rtol=1e-5,atol=1e-7)))
        packed=torch.cat((*raw,torch.stack(flags).to(torch.uint8))).cpu()
    if any(t._version!=v for t,v in zip(tensors,versions)):
        raise RecordIntegrityError("record tensor mutated during packed integrity read")
    offset=0
    shadows=[]
    for t in tensors:
        length=t.numel()*t.element_size()
        # Clone ensures alignment even between different tensor dtypes.
        shadows.append(packed[offset:offset+length].clone().view(t.dtype).reshape(t.shape))
        offset+=length
    if not bool(packed[offset:].all()):
        # Keep reference error ordering/type (including malformed metadata).
        for r in records:
            validate_once(r)
        return
    try:
        for i,r in enumerate(records):
            # Unchanged metadata and original serialization/hash algorithm. CPU
            # field predicates are additional; fallback if a boundary differs.
            validate_once(replace(r,token_ids=shadows[3*i],key=shadows[3*i+1],summary=shadows[3*i+2]))
    except (RecordIntegrityError, RuntimeError, ValueError, TypeError):
        for r in records:
            validate_once(r)
    if any(t._version!=v for t,v in zip(tensors,versions)):
        raise RecordIntegrityError("record tensor mutated during packed integrity read")

def validate_one_packed(self):
    validate_records_bulk((self,))

def validate_snapshot_packed(self):
    self.validate_coherence()
    validate_records_bulk(self.records)

@contextmanager
def bulk_scope(mode="bulk"):
    if mode not in ("context","single","bulk","snapshot"):
        raise ValueError("unknown integrity mode")
    with vector_scope(mode="context"), ExitStack() as stack:
        if mode in ("single","bulk"):
            stack.enter_context(patch.object(ChunkRecord,"validate",validate_one_packed))
        if mode in ("snapshot","bulk"):
            stack.enter_context(patch.object(StoreSnapshot,"validate",validate_snapshot_packed))
        yield
