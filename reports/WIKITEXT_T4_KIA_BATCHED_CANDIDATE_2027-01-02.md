# KIA batched coherence candidate — 2027-01-02

Status: **experimental candidate, not merged, not registered as a replacement for the frozen reference**.

Candidate commit `fa054aa0cf72251c29924c3bf8ff400d45b4983d`, opt-in pytest plugin `5e01d6f452054287b80e574a979999e3d67b154c`. Reference `14f48eb4bf30062628592c3fcc473b0936a8db8f`. Same T4 runtime, paired pilot SHA `9eebda5faef2dc961b9bfff6e0522788dbb63cae4be4e75b0ca137187cfa6f0f`, exact first batch [22423, 82824], 192 target bytes. Original record hash verification, root mean, stale metadata, exact payload semantics remain unchanged. Candidate replaces only the row-wise coherence checks with batched metadata transfer and row equality; no cross-call cache, no training, no optimizer steps or held-out test.

## CPU regression
Run in local mirror with torch 2.15 CPU:
```bash
PYTHONPATH=src:scripts/experimental python -m pytest -p pytest_kia_batched_candidate -q tests/test_kia_store.py tests/test_kia_bytes.py tests/test_kia_routing.py tests/test_kia_equivalence.py tests/test_kia_gradients.py tests/test_kia_causality.py tests/test_integrated_contract.py tests/test_integrated_gradients.py tests/test_integrated_causality.py
```
45 passed, 1 pytest deprecation warning in 1.60s. This is a targeted candidate run, not complete CI.

## T4 comparison
Separate script /content/profile_kia_batched_candidate.py; candidate loaded from exact Git commit using git show, original runner checkout clean, PYTHONPATH=/content/npsa-wikitext-pilot/src:/content. Runtime and train manifest verified; segment hash and initial weights verified. One warmup per path, then alternating reference/candidate/candidate/reference/reference/candidate. Every repetition verified bit-exact loss, full row logits, all parameter gradients (including absent-gradient pattern), record spans and token IDs relative to reference. Unchanged model state hash `60f9d005fd1f4700fc092cedfc85d08d29ae8029cfcf2539ecbd0903aa8c0627`.

| path | forward s | backward s | total s |
|---|---:|---:|---:|
| reference 1 |4.150081476|1.384700272|5.534781748|
| candidate 1 |3.349298672|1.631515512|4.980814184|
| candidate 2 |2.933523428|1.401383323|4.334906751|
| reference 2 |4.112124042|1.773877185|5.886001227|
| reference 3 |4.446149284|1.409971246|5.856120530|
| candidate 3 |2.929215692|1.394409348|4.323625040|
| reference median |4.150081476|1.409971246|5.856120530|
| candidate median |2.933523428|1.401383323|4.334906751|

Forward 1.414708823x; total 1.350921915x (25.98% lower median total). This is first-batch forward/backward only, **not** an improved registered optimizer step or benchmark result. The three repetitions are not a statistical generalization. Raw JSON runtime path /content/npsa-wikitext-t4-kia-batched-candidate.json SHA-256 `52775b6655a5e256f6d5c01101de6691cd66ef66685cec52527f5d9d4e8fc877`. Exit code 0.

## Next
Retain candidate isolated until direct GPU negative tests (corrupt metadata/hash/stale versions), multiple batches/sequence lengths, full reference regressions and exact routing/access-accounting parity. Investigate duplicate hash-preimage serialization and vectorized exact indexed record retrieval without reducing integrity checks. Then paired optimizer-step and validation benchmarks under new recorded GO. Do not change mathematics or claim end-to-end speed improvement yet.
