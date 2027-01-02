"""Experimental alternative, not a replacement for frozen KIA reference.
No cache, no skipped hashes, no changed routing or payload.
Only use under single-threaded, no-concurrent-mutation reference execution.
"""
import torch
from npsa.kia.store import StoreSnapshot
from npsa.kia.records import StoreVersionError, RecordIntegrityError

_REFERENCE = StoreSnapshot.validate_coherence

def batched_validate_coherence(self: StoreSnapshot) -> None:
    """Validate all routing-visible metadata without opening exact payloads."""

    root = self.root
    n = len(self.records)
    if root.chunk_count != n:
        raise StoreVersionError("root chunk_count does not match payload count")
    if root.store_version != n:
        raise StoreVersionError(
            "root store_version does not match the append-only publication count"
        )
    expected_shapes = {
        "chunk_ids": (n,),
        "token_span": (n, 2),
        "record_store_version": (n,),
        "store_key": (n, root.store_key.shape[-1]),
        "chunk_summary": (n, root.root_summary.shape[-1]),
        "record_nbytes": (n,),
    }
    for name, shape in expected_shapes.items():
        if tuple(getattr(root, name).shape) != shape:
            raise StoreVersionError(f"root {name} has an incoherent shape")
    if root.chunk_ids.dtype != torch.int64:
        raise StoreVersionError("root chunk_ids must use int64")
    if root.token_span.dtype != torch.int64:
        raise StoreVersionError("root token_span must use int64")
    if root.record_store_version.dtype != torch.int64:
        raise StoreVersionError("root record_store_version must use int64")
    if root.record_nbytes.dtype != torch.int64:
        raise StoreVersionError("root record_nbytes must use int64")
    # Fall back on heterogeneous/nonstandard tensors; retain exact reference errors.
    if not all(t.device == root.chunk_ids.device and t.layout == torch.strided
               for t in (root.token_span, root.record_store_version, root.record_nbytes,
                         root.store_key, root.chunk_summary, root.root_summary)):
        return _REFERENCE(self)
    if any(r.key.shape != root.store_key[row].shape or
           r.summary.shape != root.chunk_summary[row].shape or
           r.key.dtype != root.store_key.dtype or
           r.summary.dtype != root.chunk_summary.dtype or
           r.key.device != root.store_key.device or
           r.summary.device != root.chunk_summary.device or
           r.key.layout != torch.strided or r.summary.layout != torch.strided
           for row, r in enumerate(self.records)):
        return _REFERENCE(self)
    with torch.no_grad():
        # One host transfer for all five integer columns.
        meta = torch.cat((root.chunk_ids[:, None], root.token_span,
                          root.record_store_version[:, None],
                          root.record_nbytes[:, None]), dim=1).cpu().tolist()
        # A second transfer for all exact key/summary row comparisons.
        if n:
            keys = torch.stack([r.key for r in self.records])
            summaries = torch.stack([r.summary for r in self.records])
            key_ok = (root.store_key == keys).reshape(n, -1).all(1)
            summary_ok = (root.chunk_summary == summaries).reshape(n, -1).all(1)
            matches = torch.stack((key_ok, summary_ok), dim=1).cpu().tolist()
        else:
            matches = []
    if [v[0] for v in meta] != list(range(n)):
        raise StoreVersionError("root chunk IDs violate the append-only sequence")

    ids = [record.chunk_id for record in self.records]
    if ids != sorted(ids) or len(ids) != len(set(ids)):
        raise StoreVersionError("chunk records must be strictly ordered by chunk_id")
    for row, record in enumerate(self.records):
        if record.session_id != root.session_id:
            raise StoreVersionError("root and payload session IDs differ")
        if record.encoder_version != root.encoder_version:
            raise StoreVersionError("mixed encoder versions are not readable")
        if record.store_version > root.store_version:
            raise StoreVersionError("record version is newer than its root")
        if record.chunk_id != row or record.store_version != row + 1:
            raise StoreVersionError(
                "payload records violate the append-only publication sequence"
            )
        if (
            meta[row][0] != record.chunk_id
            or meta[row][1] != record.token_start
            or meta[row][2] != record.token_end
        ):
            raise StoreVersionError("root metadata and exact record disagree")
        if meta[row][3] != record.store_version:
            raise StoreVersionError(
                "root metadata and exact record disagree: "
                "payload version differs from root index"
            )
        if meta[row][4] != record.record_nbytes:
            raise RecordIntegrityError(
                "root metadata and exact record disagree: "
                "payload byte size differs from root index"
            )
        if not matches[row][0]:
            raise StoreVersionError("root key and exact record key disagree")
        if not matches[row][1]:
            raise StoreVersionError("root summary row and record summary disagree")
    if n:
        expected_root = torch.stack([record.summary for record in self.records]).mean(0)
        if not torch.equal(root.root_summary, expected_root):
            raise StoreVersionError("root summary is not the deterministic running mean")
