# Official WikiText-2 pilot preparation — 2027-01-02

Refs #44, #50, #61, #73. Code preparation only; no experiment GO, corpus model forward, training, test evaluation or benchmark. GPU reference fixture readiness PRs #71 and #72 merged into main after successful required CI; strict historical Linux fingerprints remain separately red under #43. Frozen mathematical reference unchanged.

## Provider and first ingestion finding

Google Colab CPU Python 3.13.18, Torch 2.14.1+cpu, PyArrow 25.0.1. The exact code revision `524a2c9cb2f3fa4a9e6d58c93ad6e9272d5683bd` ran `python scripts/prepare_wikitext_pilot.py --directory /content/wikitext2-pinned --download`. All three downloaded provider Parquet files reached checksum verification; ingestion correctly stopped at repeated top-level title. Subsequent independent read-only diagnostic reverified each file and counted title occurrences and exact document SHA-256.

| Split | Rows | Parsed document occurrences | Repeated title groups | Excess title occurrences | Excess exact content occurrences |
|---|---:|---:|---:|---:|---:|
| train | 36,718 | 629 | 4 | 9 | 5 |
| validation | 3,760 | 60 | 0 | 0 | 0 |
| test | 4,358 | 62 | 0 | 0 | 0 |

All three split pairs had zero identical title groups and zero exact content SHA-256 overlaps. This is an exact-identity check, not proof of absence of semantic or near-duplicate leakage. Repeated train occurrences are retained exactly, with distinct repeated-content example identities and unchanged title/source groups. Strict-by-default loader compatibility is preserved; the proposal explicitly opts in for **train only**; validation and test remain strict and disjoint. The repeat policy is a prospective data preparation choice requiring review before registered training, not a hidden change to the architecture or dataset bytes.

## Successful preparation

Corrected code `32f6fe6e0cba66460d1fe650e82d3710f4e546dd` ran `python scripts/prepare_wikitext_pilot.py --directory /content/wikitext2-pinned` after exact checkout and re-verification of all bytes. Returned `PROPOSAL_ONLY_NO_GO`. The displayed JSON is transcribed into `WIKITEXT_PILOT_PROPOSAL_2027-01-02.json`; its canonical SHA-256 was independently recomputed locally and matches `c4edf62c6f08cf905128bd196cc0f9180df835f186c5b5b24a17b33afa2b003d`.

| Split | Examples | Input tokens incl. context | Scored source bytes |
|---|---:|---:|---:|
| train | 113,813 | 14,537,362 | 10,914,845 |
| validation | 11,932 | 1,524,212 | 1,144,248 |
| test | 13,423 | 1,715,270 | 1,287,656 |

Byte tokenizer vocab 257 (256 possible bytes + BOS), maximum sequence length 128, 32 context-only bytes, no byte dropped and no target double-scored beyond the official duplicate occurrences. The test split was read only to verify metadata, never passed into a model. Proposed model sizes: NPSA 42,563 allocated/trainable, independent Transformer 42,145 allocated/trainable, relative gap 0.982073632%. 84 candidates in the predeclared baseline grid, selected by allocated parameter count, not performance. This does not imply equal compute, memory, or quality.

Proposed engineering pilot only: 100 optimizer steps, batch size 2, seed 1, order seed 123, AdamW lr 0.001, weight decay 0.01, gradient stop 1000, full FP32; 200 selected windows, not a full corpus epoch. All settings are unapproved. Byte-level perplexity/bits-per-byte may be compared **within this tokenizer and split policy** but not to published word or subword perplexity. Full validation is potentially expensive (11,932 windows); register a fixed pilot validation budget and select it before training. Final broader benchmark needs multiple seeds, compute/time/memory instrumentation, exact matching of exposure and a held-out test protocol. CPU initialization hash must be verified on the actual CUDA runtime before run registration; no cross-build identity guarantee.

Local scoped command `PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_wikitext_pilot.py tests/test_wikitext_adapter.py tests/test_cuda_training.py tests/test_causal_training.py tests/test_comparison_models.py`: **67 passed, 0 skipped** (Python 3.12.16, torch 2.15.0+cpu). Initial full regression before repeat correction: 609 passed, two exact recorded historical Linux failures, zero skipped. Final full suite and hosted CI pending at writing. The production GPU runner still requires a reviewed execution permit and experiment card; CUDA engine deliberately remains fixture-only. No real training has started.
