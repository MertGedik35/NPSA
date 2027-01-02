# WikiText-2 T4 first-batch latency diagnosis — 2027-01-02

## Scope
Engineering-only, authorized follow-up to completed paired pilot. No optimizer steps, no test split, no source modifications or frozen-contract changes. Exact registered source `14f48eb4bf30062628592c3fcc473b0936a8db8f`; pair SHA-256 `9eebda5faef2dc961b9bfff6e0522788dbb63cae4be4e75b0ca137187cfa6f0f`. Tesla T4, strict deterministic FP32, torch 2.14.1+cu130, Python 3.13.18. First registered batch indices 22423, 82824, 192 target bytes. Verified exact initial model state digest before and after, runtime digest, train manifest, segment hashes, clean pinned source, and registered first loss. One warmup then three synchronized repetitions, plus one scoped repeat. No optimizer state or weight updates.

## Actual timings (seconds)
| arm | forward repeats | backward repeats | total repeats | median total |
|---|---|---|---|---:|
| NPSA | 4.234781, 4.680701, 4.257438 | 1.439988, 1.556792, 1.423146 | 5.674769, 6.237492, 5.680585 | 5.680585 |
| Transformer | .006336, .004973, .005997 | .006002, .006088, .006199 | .012339, .011061, .012196 | .012196 |

The forward/backward-only ratio (~466x) is not the earlier full-step ratio (~98x). The latter includes integrity, optimizer and rollback checks in both arms. The first-batch result does not generalize to other lengths or batches.

## NPSA instrumented forward (4.659728 s, backward 1.720657 s)
Inclusive host elapsed intervals, nested and asynchronous; **do not sum** or interpret as exclusive CUDA kernel time. No added synchronizations within these scopes.
| scope | calls | inclusive host seconds |
|---|---:|---:|
| KIAReference.read_prepared |64|3.486685|
| StoreSnapshot.get_record |928|2.697552|
| StoreSnapshot.validate_coherence |1060|1.884181|
| ChunkRecord.validate |1264|1.013545|
| DenseMREHReference.forward |32|.388225|
| SessionStore.publish |32|.293228|
| NPSAStage.forward |64|.275761|
| DenseMREHGraph.smooth_energy |64|.194379|
| delta_memory_sequential |64|.082535|
| KIAReference.prepare_block |32|.073165|
| sequential_affine_scan |64|.067268|
| SessionStore.stage_chunk |32|.057771|
| KIAReference.encode_completed_block |32|.010626|
| SessionStore.snapshot |36|.000172|

NPSA loss sum 1104.1085205078125, Transformer loss sum 1104.54443359375. NPSA initial state SHA-256 60f9d005fd1f4700fc092cedfc85d08d29ae8029cfcf2539ecbd0903aa8c0627; Transformer 71e2528fca1539f2c8bd7b9d169e310b330d35e4d18567a1bad7f4738a4f817c. Raw JSON in Colab `/content/npsa-wikitext-t4-profile.json` SHA-256 `86fb876a04c73dca8f744c8581b466fc77fd0e834c2981cc6f9125e862d82474`. Script `/content/profile_wikitext_t4_reference.py` executed with PYTHONPATH=/content/npsa-wikitext-pilot/src and cwd=/content/npsa-wikitext-pilot. Exit code 0. No pytest claim for this diagnostic.

## Decision
First investigate exact KIA integrity and routing implementation, not architecture changes. Existing frozen reference stays unchanged. Candidate ideas: reuse the exact serialized preimage within a single validation (not cross-call caching); batch metadata checks/device transfers while preserving fail-closed semantics; eventually vectorize selected-record reads with exact parity and preserve access accounting. Validate outputs, selected IDs, scores, gradients, record hash/bytes, stale/corrupt inputs and causal invariants before accepting any separate optimized implementation. No speedup established yet. No test-set evaluation or general quality claim.

## Evidence preservation
On Colab both segment report SHA-256 values and all 202 checkpoints verified; archive `/content/NPSA_WIKITEXT_T4_PILOT_EVIDENCE_2027-01-02.zip` SHA-256 `d4c1d23c2c01971ad174d1e6ed022b2ab4cc80c97edd30ca0b9e621040bd14af` (1,336,915 bytes), with raw segments/logs, GO/proposal/pair/summary, and four endpoint checkpoints. Intermediate checkpoints remain in volatile runtime. Download attempt timed out; external archive persistence not verified.
