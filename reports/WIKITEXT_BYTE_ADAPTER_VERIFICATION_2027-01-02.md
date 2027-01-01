# WikiText-2 raw data integration — prospective verification (2027-01-02)

## Decision and scope

Recommend WikiText-2 Raw as a first real-text language-model engineering pilot, followed by QASPER for a separately designed question-answering/relational study. WikiText is not a graph-specific test and success would not demonstrate MREH-specific benefits. This is a proposal and fixture-tested offline implementation, not an experimental GO, completed acquisition or data registration. No actual provider files were downloaded or used, no optimizer step or benchmark was executed.

- Reference main: `ab715bfb4cb3b84d6c463dcf4fb05c019a7670e4`.
- Stacked dependency: draft PR #67 at `dad57d72c183f239919d87f45b0ff750117b6a84`.
- Tested code and test commit: `b97e0f65f6ce24a9cc10374d5f42b07b7a4e4a86`. Local tree was a blob-verified extraction with draft changes; the selected regression suite excludes unrelated local draft tests.
- Existing issues #61, #50, #35; no new issue or modification of frozen architecture, registered experiment or results.

## Source registration proposal

Provider: [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), config `wikitext-2-raw-v1`, [exact revision](https://huggingface.co/datasets/Salesforce/wikitext/commit/b08601e04326c79dfdd32d625aee71d232d685c3). English Wikipedia-derived text; provider exposes train, validation, test Parquet files. Approximately 7.75 MB compressed for this config. The card metadata lists CC-BY-SA-3.0 and GFDL, whereas its licensing prose mentions CC-BY-SA-4.0; record the discrepancy and verify applicable upstream attribution/redistribution terms before distributing derived corpora. Code only is committed.

Provider-published SHA-256 (not Xet hash), checked against the exact revision's file pages:

| Split | Exact SHA-256 | Pinned source |
|---|---|---|
| Train | `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7` | [file](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet) |
| Validation | `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` | [file](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet) |
| Test | `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` | [file](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet) |

QASPER ([Ai2 card](https://huggingface.co/datasets/allenai/qasper), CC BY 4.0 listed) is an information-seeking research-paper QA dataset. It needs a separately reviewed context/evidence policy, answer generation/evaluation, and controls; no QASPER data or adapter is included.

## Preparation contract

- Offline Parquet reader checks exact bytes before parsing (optional PyArrow; tested 25.0.1). No network, no dynamic source revisions, no arbitrary checksum override through the public loader. Provider text-column strings are grouped by exact top-level WikiText headings (heuristic format parser); nested headings and whitespace remain content; concatenation preserves all supplied row-string bytes, not necessarily original Wikipedia/archive bytes.
- UTF-8 byte tokenizer with 257 IDs (0–255 plus BOS=256), strict decoding, no normalization, no padding, no learned vocab or unknown ID. A stable mapping specification digest is exposed. Unicode windows may split a UTF-8 character; bytes are scored as bytes, not standalone strings.
- BOS is a context-only token at document start. For subsequent windows, a configurable number of preceding real bytes are context only. Each source byte contributes exactly one target, no artificial EOS, no cross-document context, no truncation. A new session per window means this is a bounded-context pilot, not unbounded-memory evidence.
- Official split names preserved. Exact heading-based group/source-digest overlaps fail closed; no automatic split movement, no semantic/near-duplicate guarantee. Parser and group policy require actual corpus verification before registration.
- PR #67 ordered logical SHA-256 is preserved byte-for-byte while hashing incrementally and caching per immutable split. Whole corpus is still stored in memory; this is not a scalable streaming trainer.
- Proposed pilot metric: negative log likelihood per supervised byte and bits per byte = summed natural-log loss / (number of supervised bytes × ln 2). Byte perplexity is not directly comparable with standard word/subword WikiText perplexity. Match tokenization, context/reset policy, training data and supervised-byte budgets across baselines. Report actual parameter count and compute separately. No benchmark protocol is frozen by this report.

## Local verification

Python 3.12.16, Torch 2.15.0+cpu, NumPy 2.3.5, PyArrow 25.0.1, pytest 9.2.0. Deterministic CPU float64 fixtures.

```sh
PYTHONPATH=src ../.audit-venv/bin/python -m pytest -q tests/test_wikitext_adapter.py tests/test_causal_data_adapter.py tests/test_integrated_*.py tests/test_kia_bytes.py tests/test_kia_causality.py tests/test_kia_equivalence.py tests/test_kia_gradients.py tests/test_kia_routing.py tests/test_kia_store.py tests/test_mreh_causality.py tests/test_mreh_energy.py tests/test_mreh_gradients.py tests/test_mreh_reference.py tests/test_mreh_training.py tests/test_causality.py tests/test_dendrite.py tests/test_gradients.py tests/test_memory.py tests/test_scan.py tests/test_stability.py
```

216 passed, 1 third-party pytest deprecation warning, 5.03s; includes 20 new provider/tokenizer tests and 25 prior causal-data tests. This is a scoped regression, not a full experiment-infrastructure suite. PyArrow was installed; no optional-dependency skips. Tests use fabricated rows/Parquet, including a three-split public-loader fixture with monkeypatched expected checksums. No official WikiText samples or real outcome measurement. Tests include multilingual byte roundtrip, exact target byte coverage including overlap and partial windows, wrong checksum/schema/null rejection, heading grouping, overlap rejection, digest compatibility, and untrained reference forward.

## Next execution gates

After approval, acquire the three pinned Parquet files using the provider's exact revision links above and place them together in a local directory. Install the tested optional PyArrow version if needed. Example preflight API (illustrative lengths only, not an approved experiment configuration):

```python
from npsa.experiments.wikitext import load_wikitext
for prepared in load_wikitext("local/wikitext-2-raw-v1",
                              max_sequence_length=128, context_bytes=64):
    print(prepared.split.split, prepared.parquet_sha256,
          prepared.document_count, prepared.source_byte_count,
          prepared.supervised_byte_count, prepared.split.manifest_sha256)
```

Record actual counts, approved context policy, model configuration and manifest digests. Real acquisition and corpus parsing/overlap checks remain unverified; if they fail, stop and independently review rather than weaken checks or drop rows. Implement a weight-bound runner/checkpoint/optimizer/resume contract next; keep test set out of model selection. Register matched baseline configurations, compute/seed budget and diagnostics, review #50/#45 and relevant draft PRs, then obtain recorded GO before outcome-bearing execution.
