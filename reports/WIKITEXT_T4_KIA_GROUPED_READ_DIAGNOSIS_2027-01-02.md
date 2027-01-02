# KIA call-local grouped exact reads — 2027-01-02

Experimental latency diagnostic under owner-authorized optimization work. Frozen reference source, mathematical architecture, registered pilot and parameters unchanged. No optimizer/training step or test split. Reference revision `14f48eb4bf30062628592c3fcc473b0936a8db8f`; grouped source `95aeb27f206fbc80f1dd9c7f574250e859cd7323`, test bundle `0db9916d80d4038904fb74b173b8a08637982ee6`; pair SHA-256 `9eebda5faef2dc961b9bfff6e0522788dbb63cae4be4e75b0ca137187cfa6f0f`.

## Candidate and integrity scope
Compose prior batched coherence plus single serialization (no direct-address option) with call-local selected record reuse within one stage read. Validate selected records using original get_record at first access, retain exact original scoring, stable ties, softmax, context computation and per-logical-access counters. Revalidate snapshot coherence and selected payload hashes at end, guard snapshot metadata/identity and tracked PyTorch tensor version changes. Unselected payloads remain unopened. No persistent cache across stages, blocks or sessions; no embedding/context reuse. Scoped single-threaded execution with no concurrent writes; unsafe transient .data or foreign raw-storage mutations are not proven detectable; subclasses and inference tensors fall back to reference. This candidate intentionally changes duplicate validation frequency, not hash format or logical bytes. Not suitable for merge solely on these results.

## Actual T4 benchmark
Strict deterministic FP32 Tesla T4, torch 2.14.1+cu130, Python 3.13.18. Verified clean pinned original source, runtime digest, train manifest, segment digest, unchanged initial model SHA-256 `60f9d005fd1f4700fc092cedfc85d08d29ae8029cfcf2539ecbd0903aa8c0627`. First registered batch [22423,82824], one warmup each, three interleaved synchronized forward/backward timed repetitions per path.

| path | median forward s | median backward s | median total s | speedup vs same-session reference |
|---|---:|---:|---:|---:|
| reference |4.194554134|1.392040932|5.573491940|1.0000x|
| prior best (batched + single serialization) |3.014923738|1.672532661|4.900242356|1.1374x|
| grouped |1.984643063|1.387449470|3.372092533|1.6528x|

Grouped: 39.50% lower median total than reference and 31.18% lower than prior best in this same session (1.4532x). These are engineering forward/backward, not registered full optimizer-step results. Prior-best times vary across sessions; compare only the interleaved same-session controls. Small repeat count, no statistical generalization.

Additional separate instrumented runs on two registered train batches, both evaluated at initial weights. Compared reference and grouped all KIAReadResult fields (including routes, scores, weights, contexts, version and logical access-byte accounting), loss, all logits and parameter gradients incl. absent-gradient pattern, exact record spans/token IDs. Bit-exact equality on both batches, 64 read events each. Instrumentation not used for timing comparisons.

| batch | get_record calls ref/grouped | validate_coherence ref/grouped | ChunkRecord.validate ref/grouped |
|---|---:|---:|---:|
| [22423,82824] |928 / 204|1060 / 400|1264 / 744|
| [93114,78843] |928 / 205|1060 / 401|1264 / 746|

Raw JSON `reports/WIKITEXT_T4_KIA_GROUPED_READ_2027-01-02.json` commit `a395982f5a88925e3109d3098645f9b527686375`, byte-identical to Colab output SHA-256 `55e7417cfa3ae34257acc025a2f036426f0eeabbc867db36df837a33caf96cca`. Actual Colab script `/content/kia-grouped-read-experiment/profile_kia_grouped_read.py` executed from pinned checkout with PYTHONPATH reference src + candidate dir; exit 0. Standalone equivalent harness `scripts/experimental/profile_kia_grouped_read.py` commit `0ccb0a5220e3737f78303e69ea4f473ae18ffdc5` syntax-checked but not independently run.

## Tests
Local torch 2.15 CPU/Python 3.12.16:
```bash
PYTHONPATH=src:scripts/experimental python -m pytest -p pytest_kia_grouped_candidate -q tests/test_kia_store.py tests/test_kia_bytes.py tests/test_kia_routing.py tests/test_kia_equivalence.py tests/test_kia_gradients.py tests/test_kia_causality.py tests/test_integrated_contract.py tests/test_integrated_gradients.py tests/test_integrated_causality.py
PYTHONPATH=src:scripts/experimental python -m pytest -q scripts/experimental/test_kia_grouped_read_candidate.py
```
45 existing tests passed (1.79s), 4 new CPU tests passed/4 CUDA skipped locally. On T4, `python -m pytest -q test_kia_grouped_read_candidate.py test_kia_exact_read_candidate.py` with candidate and reference src on PYTHONPATH returned 12 passed in 3.14s (CPU and CUDA). Tested fresh call revalidation, selected corruption, stale encoder, unselected corruption unopened, mid-call mutation, logical byte accounting, execution chunk-size parity and exact gradients. No full grouped-candidate suite executed in this turn; earlier full prior-candidate suite had 622 passed and the two existing reference fingerprint failures reproduced independently, see preceding report.

## Next decision
Keep grouped candidate isolated as new fastest observed path. Next profile grouped path to identify remaining bottleneck; investigate vectorized score and payload context operations with stable-tie, causal, gradient and accounting parity before considering any performance claim. Retain reference fallback, no promotion or full training rerun without new recorded GO.
