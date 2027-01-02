# KIA exact-read optimization diagnostic — 2027-01-02

## Decision and scope
Continue the owner-authorized latency investigation without altering frozen reference source, architecture, optimizer, test split, or original registered run. Experimental candidate only, no merge. Reference `14f48eb4bf30062628592c3fcc473b0936a8db8f`; candidate source `8fd5cb9ae9dfa7a8ce764a575298c6059d58c0b7` and test bundle `f0d7213ba185a03038857e53b54969bb79b04714`; paired manifest SHA-256 `9eebda5faef2dc961b9bfff6e0522788dbb63cae4be4e75b0ca137187cfa6f0f`.

Candidates reuse the serialized bytes within a single validation/creation, not across calls. No hash or field checks removed. Direct addressing is limited to ordinary int64 Python integer IDs after coherence establishes the append-only row mapping; other addresses fall back to reference. All subsequent payload checks remain. Single-threaded, no concurrent mutation assumption.

## Actual T4 measurement
Same strict FP32 deterministic Tesla T4 runtime as paired pilot, torch 2.14.1+cu130, Python 3.13.18. Reverified runtime/train manifest, registered segment digest, clean pinned source and initial state digest. First registered training batch [22423, 82824], warmup each path, then 3 interleaved synchronized forward/backward repeats per path. No optimizer steps.

| Path | Median forward s | Median backward s | Median total s | Total speedup vs same-session reference |
|---|---:|---:|---:|---:|
| Reference | 4.394818 | 1.379785 | 5.779294 | 1.0000x |
| Batched coherence | 2.956253 | 1.774739 | 4.748816 | 1.2170x |
| Batched + single serialization | 2.770193 | 1.399841 | 4.170035 | 1.3859x |
| Batched + single serialization + direct address | 2.684951 | 1.396085 | 4.209963 | 1.3728x |

Batched+single serialization is the best observed median total (27.85% lower vs original, ~12.19% lower vs batched-only within this session). Direct addressing decreased median forward time slightly but did not improve median total; do not claim an incremental speedup. Three repetitions at one length are limited and medians of individual phases need not sum to median total.

Every timed repetition and warmup was checked against original for exact loss, logits, all parameter gradients (including absent-grad pattern), record spans and token IDs. Second registered batch [93114,78843] (history step 60, evaluated at initial weights, not its trained historical weights) verified exact parity on reference vs combined: 64 KIA read events including selected IDs, scores, weights, contexts, root versions and byte accounting. No timing claim for second batch. Initial state SHA-256 unchanged `60f9d005fd1f4700fc092cedfc85d08d29ae8029cfcf2539ecbd0903aa8c0627`.

Raw artifact `reports/WIKITEXT_T4_KIA_EXACT_READ_2027-01-02.json` copied byte-identically from Colab output, SHA-256 `736cf1882b118be2f0357ca9cca92b5cf6837e0798c44df2b5d1bb0d9d25821d`. Colab executed script `/content/kia-exact-read-experiment/profile_kia_exact_read.py` generated from preceding diagnostic, with cwd original checkout /content/npsa-wikitext-pilot and PYTHONPATH original src + candidate directory; exit 0. Standalone equivalent reproduction harness `scripts/experimental/profile_kia_exact_read.py` commit `d39545e8c7c5f9ec0e9e51f29ec3df29070d5052`, syntax-checked locally, not independently executed on GPU.

## Regression
Local torch 2.15.0+cpu, Python 3.12.16. Candidate-scoped original KIA and integrated suite: 45 passed. New explicit parity and corruption tests: 2 passed/2 CUDA skipped locally; same tests on T4: 4 passed, 2.23s (CPU and CUDA). Cases include invalid addresses, malformed root metadata, hash/payload corruption, stale metadata, and single-preimage call count with mutation between calls. 
```bash
PYTHONPATH=src:scripts/experimental python -m pytest -q scripts/experimental/test_kia_exact_read_candidate.py
PYTHONPATH=src:scripts/experimental python -m pytest -p pytest_kia_exact_read_candidate -q tests
```
Full combined candidate local regression: **622 passed, 2 failed** (79.56s). Failures in historical MREH isolation sealed fingerprints:
- initial-state: observed bd9d89684b74b6eec674016e2469fed7ef4383258f7754eadcabdaf982c09833 vs expected 3f4c736a8b924741ab80802bed6da3925368b4033aecc4a463d2dc09b1fcf786.
- graph-off-state: observed 26aa2286002b59aa91514259421356e0760d8fc42a0a3287b1e410229d8ef114 vs expected 87eb52c53571a8f0cc8cb0e0e262a7c6d610c1ed2116d39c02061e7867133aa4.

Unpatched reference targeted rerun via `PYTHONPATH=src python -m pytest -q tests/test_mreh_isolation_arms.py -k historical_sealed_fingerprint`: 2 failed, 2 passed, 7 deselected, with exactly identical observed/expected digests. Thus both failures reproduce independently of optimization under local environment. Do not update expected hashes or represent full suite as green. No new failure demonstrated by candidate within observed run.

## Next work
Keep batched+single-serialization as current fastest candidate, retain direct lookup as experimental only pending further repeats. Next use per-call selected-record retrieval/validation grouping within KIA read scope, preserve exact hashes, fail-closed behavior and every logical access byte. Explicit no-mutation proof/negative tests before acceptance. Then multiple lengths and batch sizes, environment-bound reference regression and eventually recorded paired full training-step benchmark. No claim of optimized training time or held-out generalization.
