"""Read-only correctness and accounting fixtures, not an access benchmark."""
from collections import Counter
from fractions import Fraction

import pytest
import torch

from npsa.kia import ChunkRecord, StoreSnapshot, tensor_nbytes
from npsa.kia import records as record_module
from kia_helpers import (
    BLOCK_SIZE, ENCODER_VERSION, MODEL_DIM, append_record, make_module,
    make_store, populated_store,
)

DT = torch.float64


def _instrument(monkeypatch):
    """Count actual calls and operand rows, never elapsed time or hardware bytes."""
    counts = Counter()
    coherence = StoreSnapshot.validate_coherence
    validate = ChunkRecord.validate
    preimage = record_module._record_hash_preimage

    def coherence_wrapper(snapshot):
        counts["coherence_calls"] += 1
        counts["coherence_record_rows"] += len(snapshot.records)
        return coherence(snapshot)

    def record_wrapper(record):
        counts["record_validations"] += 1
        return validate(record)

    def preimage_wrapper(record):
        result = preimage(record)
        counts["preimages"] += 1
        counts["preimage_bytes"] += len(result)
        return result

    monkeypatch.setattr(StoreSnapshot, "validate_coherence", coherence_wrapper)
    monkeypatch.setattr(ChunkRecord, "validate", record_wrapper)
    monkeypatch.setattr(record_module, "_record_hash_preimage", preimage_wrapper)
    return counts


@pytest.mark.parametrize("policy, width, k, selected", [
    ("kia", 2, 1, 1), ("flat", 2, 1, 1), ("full", 2, 1, 3),
    ("kia", 2, 0, 0), ("flat", 2, 0, 0),
])
def test_shared_block_read_audit_calls_are_not_the_routing_counter(
    monkeypatch, policy, width, k, selected
):
    module = make_module()
    snapshot = populated_store(module, 3).snapshot(expected_encoder_version=ENCODER_VERSION)
    hidden = torch.randn(2, MODEL_DIM, dtype=DT)
    counts = _instrument(monkeypatch)
    prepared = module.prepare_block(snapshot, expected_encoder_version=ENCODER_VERSION,
                                    width=width, k=k, policy=policy)
    total = prepared.access_bytes
    ids = []
    for _ in range(2):  # same snapshot, two stage reads, no training
        r = module.read_prepared(prepared, hidden, execution_chunk_size=1)
        total += r.access_bytes
        ids.extend(r.selected_chunk_ids.flatten().tolist())

    opens = 2 * len(hidden) * selected
    assert len(ids) == opens
    assert counts["coherence_calls"] == 1 + 2 + opens
    assert counts["coherence_record_rows"] == 3 * (1 + 2 + opens)
    assert counts["record_validations"] == opens
    assert counts["preimages"] == 2 * opens
    assert counts["preimage_bytes"] == 2 * sum(
        snapshot.records[i].record_nbytes - 32 for i in ids)
    # Independent A10 routing-only count for one shared block and two reads.
    root = snapshot.root
    index_row = 8 + root.store_key.shape[-1] * root.store_key.element_size()
    root_meta = 16 + 8 + len(root.session_id.encode()) + 8 + len(root.encoder_version.encode())
    n, w = root.chunk_count, (min(width, 3) if policy == "kia" else 3)
    if not selected:
        n = w = 0
    assert total.block_index_bytes == root_meta + n * index_row
    assert total.token_index_bytes == 2 * len(hidden) * w * index_row
    assert total.root_summary_bytes == (1 + 2 * len(hidden)) * tensor_nbytes(root.root_summary)
    assert total.record_index_bytes + total.chunk_summary_bytes + total.payload_bytes == sum(
        snapshot.records[i].record_nbytes for i in ids)


def test_publication_revalidates_old_records_and_recreates_index(monkeypatch):
    module = make_module()
    store = populated_store(module, 3)
    before = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    counts = _instrument(monkeypatch)
    append_record(module, store)
    after = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    assert counts["coherence_calls"] == 1
    assert counts["coherence_record_rows"] == 4
    # Creation validates new record once; publication validates all 4.
    assert counts["record_validations"] == 5
    # Creation builds two preimages, validates with two; publication uses 8.
    assert counts["preimages"] == 12
    assert counts["preimage_bytes"] == (
        4 * (after.records[-1].record_nbytes - 32)
        + 2 * sum(r.record_nbytes - 32 for r in after.records))
    # Old snapshot remains readable; new root is allocated, not a view.
    assert before.root.store_key.shape[0] == 3
    assert after.root.store_key.shape[0] == 4
    assert before.root.store_key.data_ptr() != after.root.store_key.data_ptr()
    assert before.records[0] is after.records[0]


def test_root_only_fixed_counter_does_not_imply_constant_validation(monkeypatch):
    module = make_module()
    snapshots = [populated_store(module, n).snapshot(expected_encoder_version=ENCODER_VERSION)
                 for n in (1, 3)]
    hidden = torch.zeros(2, MODEL_DIM, dtype=DT)
    counts = _instrument(monkeypatch)
    sizes, visits = [], []
    for snapshot in snapshots:
        counts.clear()
        out = module.read_block(snapshot, hidden, expected_encoder_version=ENCODER_VERSION,
                                width=2, k=0, execution_chunk_size=1)
        sizes.append(out.access_bytes.access_bytes)
        visits.append(counts["coherence_record_rows"])
    assert sizes[0] == sizes[1]
    assert visits == [2, 6]


def test_shortlist_can_miss_flat_winner_even_for_matched_k(monkeypatch):
    module = make_module()
    store = make_store(module)
    # First key wins the block-only score; second wins combined score.
    for key in ([1., 0., 0.], [0.6, 0.8, 0.]):
        append_record(module, store, key=torch.tensor(key, dtype=DT))
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    monkeypatch.setattr(module, "make_block_query",
                        lambda previous, summary: torch.tensor([1., 0., 0.], dtype=DT))
    monkeypatch.setattr(module, "make_route_query",
                        lambda hidden: torch.tensor([[0., 1., 0.]], dtype=DT).expand(len(hidden), -1))
    hidden = torch.zeros(1, MODEL_DIM, dtype=DT)
    def read(policy, width, k=1):
        return module.read_block(snapshot, hidden, expected_encoder_version=ENCODER_VERSION,
                                 width=width, k=k, execution_chunk_size=1, policy=policy)
    narrow, flat, wide = read("kia", 1), read("flat", 1), read("kia", 2)
    assert narrow.selected_chunk_ids.tolist() == [[0]]
    assert flat.selected_chunk_ids.tolist() == [[1]]
    torch.testing.assert_close(wide.context_read, flat.context_read, rtol=0, atol=0)
    assert wide.access_bytes == flat.access_bytes
    # W<K is not a matched opened-record budget when N>W.
    assert read("kia", 1, 2).selected_chunk_ids.shape[-1] == 1
    assert read("flat", 1, 2).selected_chunk_ids.shape[-1] == 2


def test_ordered_exact_records_can_share_direct_payload_context():
    module = make_module()
    summary = torch.zeros(module.summary_dim, dtype=DT)
    key = torch.tensor([1., 0., 0.], dtype=DT)
    query = torch.tensor([0., 1., 0.], dtype=DT)
    first = torch.tensor([10, 11, 12, 13])
    # Exact dyadic embeddings make pooling permutation invariance exact here.
    with torch.no_grad():
        v = torch.arange(module.token_embedding.weight.numel(), dtype=DT)
        module.token_embedding.weight.copy_(v.reshape_as(module.token_embedding.weight) / 256)
    records = []
    for ids in (first, first.flip(0)):
        store = make_store(module)
        staged = store.stage_chunk(base_version=0, chunk_id=0, token_start=1,
                                   token_end=BLOCK_SIZE, token_ids=ids,
                                   tokenizer_version="v", source_id="s", key=key, summary=summary)
        snap = store.publish(staged)
        record = snap.get_record(0)
        assert torch.equal(ids, record.token_ids)
        records.append(record)
    assert records[0].content_hash != records[1].content_hash
    contexts = [module.chunk_context(query, r.token_ids, r.summary) for r in records]
    torch.testing.assert_close(*contexts, rtol=0, atol=0)


def test_common_audit_cost_reduces_percent_savings_mathematically():
    # Hypothetical byte ledgers, not measured routing performance.
    flat, kia, audit = 1000, 850, 1000
    assert Fraction(flat - kia, flat) == Fraction(15, 100)
    assert Fraction(flat - kia, flat + audit) == Fraction(75, 1000)
    assert 10 * (flat - kia) >= flat
    assert 10 * (flat - kia) < flat + audit


def test_policy_specific_forward_paths_do_not_preserve_identical_store_keys():
    # Deterministic correctness fixture only. No accuracy, training, or timing.
    from integrated_helpers import make_integrated_model

    model = make_integrated_model(width=1, k=1)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    with torch.no_grad():
        kia = model(tokens, encoder_version="review", policy="kia")
        flat = model(tokens, encoder_version="review", policy="flat")
    left, right = (r.session_traces[0].blocks for r in (kia, flat))
    # Before the first nontrivial narrowing, the stores are identical.
    for i in (0, 1, 2):
        assert torch.equal(left[i].prepared.snapshot.root.store_key,
                           right[i].prepared.snapshot.root.store_key)
    # Different routes in block 2 change the next block's encoded metadata.
    a, b = left[3].prepared.snapshot, right[3].prepared.snapshot
    for ra, rb in zip(a.records, b.records, strict=True):
        assert torch.equal(ra.token_ids, rb.token_ids)
    assert not torch.equal(a.root.store_key, b.root.store_key)
    assert a.records[-1].content_hash != b.records[-1].content_hash
