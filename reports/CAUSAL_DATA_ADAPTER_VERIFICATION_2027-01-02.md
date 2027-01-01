# Pretokenized causal data adapter verification — 2027-01-02

## Scope

Prospective engineering support for #61 and #50, not an authorized dataset experiment. Base repository commit: `ab715bfb4cb3b84d6c463dcf4fb05c019a7670e4`. Tested adapter and test blobs committed at `371284fb5e46efef0dfd06db180ec2b6d7e67517`. Local test tree used a blob-verified extraction of the base, not a Git checkout. The selected regression paths exclude unrelated draft tests. No frozen model, contracts, registered experiment configuration or historical evidence changed.

## Boundary

- Strict UTF-8 JSONL rows with explicit example ID, group ID, declared source SHA-256, token IDs and target-position boolean mask. Exact input-file SHA-256 and ordered logical manifest SHA-256 are separate identities. The caller supplies pinned expected hashes.
- One independent store and forward per example, at its actual length. No padding, implicit truncation, token-zero special treatment or state carryover. Validate final exact records and one-based inclusive spans. Reject invalid indices, out-of-vocabulary IDs and overlength examples before forwarding.
- Target at position t is scored from logits at t-1. Aggregate summed cross-entropy by supervised token count, not by averaging unequal example means.
- Optional document-level disjointness checks reject cross-split example, document-group and declared source digest overlap. They do not detect semantic or near-duplicate leakage, prove raw source provenance, or validate the dataset provider. This policy is conservative and may not fit datasets with shared source documents.
- CPU float64 reference only; gradient-enabled calls require MREH create_graph=True. No optimizer update, no runtime performance inference, no persistent state. Caller-provided encoder version is not yet bound to weights. Tokenizer digest is a declaration; no tokenizer implementation or raw byte offsets are verified. The manifest is an in-memory, whole-split representation, not a scalable production streaming design.

## Evidence

Environment: Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.3.5, pytest 9.2.0. Deterministic CPU fixture tests with one Torch thread.

Executed from the extracted repository:

```sh
PYTHONPATH=src ../.audit-venv/bin/python -m pytest -q tests/test_causal_data_adapter.py
```

25 passed, 1 third-party pytest deprecation warning, 2.24s.

```sh
PYTHONPATH=src ../.audit-venv/bin/python -m pytest -q tests/test_causal_data_adapter.py tests/test_integrated_*.py tests/test_kia_bytes.py tests/test_kia_causality.py tests/test_kia_equivalence.py tests/test_kia_gradients.py tests/test_kia_routing.py tests/test_kia_store.py tests/test_mreh_causality.py tests/test_mreh_energy.py tests/test_mreh_gradients.py tests/test_mreh_reference.py tests/test_mreh_training.py tests/test_causality.py tests/test_dendrite.py tests/test_gradients.py tests/test_memory.py tests/test_scan.py tests/test_stability.py
```

196 passed, 1 third-party pytest deprecation warning, 4.55s. This is a scoped regression, not the entire experiment infrastructure suite. Timings are test-run observations, not performance benchmarks.

Mixed-length fixture verifies actual stored tokens (including token zero), partial final blocks, independent order-invariant forwards, unequal supervised counts, token-weighted loss against manually indexed log-softmax and gradients against independent reference calls. All model state_dict tensors remain unchanged after backward. Guard tests verify integrity and preflight rejection.

## Remaining gates

This adapter does not select, acquire, tokenize or train on a real dataset. Before a real benchmark: approve a dataset and registered split/license/revision; bind a reproducible tokenizer and raw source provenance; implement an authorized training runner with checkpoint, encoder-weight identity, optimizer and resume semantics; specify matched baselines, experimental metrics and compute budget; integrate review findings and record GO before execution. No new experimental authorization is implied.
