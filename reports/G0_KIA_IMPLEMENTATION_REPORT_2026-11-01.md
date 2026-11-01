# NPSA G0-KİA implementation report — 2026-11-01

## Scope and decision boundary

This report records the CPU correctness result for the frozen G0-KİA contract in
`docs/spec/NPSA_v1.4.1_ADDENDUM.md`. It does not report MREH, late-fusion
integration, model training, G1, GPU performance, semantic recall quality or a
new mathematical method.

**Scoped decision: GO for G0-KİA reference review only.** All 12 mandatory
G0-KİA conditions passed and the original 75 G0-Core tests remained green.
There is **NO-GO for G1, MREH, integration or training** under this report.

## Exact tested revision and environment

| Field | Recorded value |
|---|---|
| Branch | `feat/g0-kia-reference` |
| Baseline | `32738e18ddb167060949110fe46dcee283541ad9` |
| Exact implementation commit under test | `7e3b338767ca496323885ece9636db948fe97808` |
| Date / timezone | 2026-11-01 / Europe/Istanbul |
| OS | Windows 11 `10.0.26200` |
| CPU | AMD Ryzen 7 3750H with Radeon Vega Mobile Gfx |
| Python | 3.13.5 |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.5.4 |
| pytest | 9.2.0 |
| Reference device / dtype | CPU / float64 |
| Determinism | `torch.manual_seed(0)`, deterministic algorithms, one pytest thread |
| Registered FP32 tolerance | `abs(delta) <= 1e-5 + 1e-4 * abs(reference)` where applicable |

The implementation commit was clean before this report was added. Frozen v1.4,
v1.4.1, the historical G0-Core report, `src/npsa/core/`, and the original six
G0-Core test files were not modified.

## Implementation modules and equation-to-code map

| Contract | Implementation |
|---|---|
| A1 causal block-start query | `KIAReference.make_block_query` in `src/npsa/kia/routing.py` |
| A2 root plus exact chunk snapshot | `RootRecord`, `StoreSnapshot`, `SessionStore` in `src/npsa/kia/store.py` |
| Exact record, span, SHA-256 and byte format | `ChunkRecord` and `create_chunk_record` in `src/npsa/kia/records.py` |
| A3 key and summary after block completion | `KIAReference.encode_completed_block` |
| A4 deterministic root mean | `SessionStore.publish` |
| A5 StableTopW over all visible keys | `stable_topk` and the block-score path in `KIAReference.read_block` |
| A6 token StableTopK and selected-score softmax | token loop in `KIAReference.read_block` |
| A7 root plus weighted exact-chunk read | `root_context`, `chunk_context`, and `read_block` |
| A8 conditional gradient boundary | ordinary gather/Top-K plus selected softmax path; tests disclose zero excluded-score gradient |
| A9 flat reference work | `policy="kia"`, `"flat"`, and `"full"` correctness policies; no speed claim |
| A10 logical access bytes | `RecordByteBreakdown` and `AccessByteCount` |
| Absolute block clock and atomic visibility | `absolute_block_spans`, `stage_chunk`, `publish`, and `run_kia_session` |

The store has exactly two persistent logical levels. The shortlist is an
ephemeral tensor of chunk identifiers. `run_kia_session` uses caller-supplied
causal final-stage hidden states, captures one store snapshot per absolute
routing block, performs all reads against that snapshot, and publishes the
completed exact record only after the block readout is complete.

The deterministic record serializer uses little-endian signed int64 values,
unsigned uint64 lengths, explicit UTF-8/tensor dtype and shape headers, and
contiguous tensor payload bytes. `record_nbytes` excludes its own field. The
SHA-256 content hash covers the mandatory exact fields and derived metadata and
is verified on read.

## Mandatory Section 10 checks

| # | Mandatory condition | Evidence | Outcome |
|---:|---|---|---|
| 1 | Future mutation cannot alter the block query, shortlist or earlier token results | `test_future_token_mutation_preserves_block_query_shortlist_and_earlier_reads` | PASS |
| 2 | `B_exec` cannot redefine absolute `B_route` results | `test_execution_chunk_size_does_not_redefine_routing_results`; `test_full_session_execution_partition_invariance` | PASS |
| 3 | Selected IDs return exact spans/hashes; missing, corrupt and stale reads fail | exact-record and fail-closed tests in `test_kia_store.py` | PASS |
| 4 | Current block is invisible until publish and visible next block | staging/publication test and session-clock test | PASS |
| 5 | Root, index and payload versions cannot be mixed | stale-stage and mixed-version tests | PASS |
| 6 | StableTopW/StableTopK tie handling is deterministic | duplicate-score routing test, repeated ten times | PASS |
| 7 | Weights are selected final-score softmax; `K=0` is root-only | routing weight and root-only tests | PASS |
| 8 | Selected continuous gradients match finite differences; excluded score gradients are zero | three tests in `test_kia_gradients.py` | PASS |
| 9 | `W=N` equals flat Top-K; `W=N,K=N` equals full scan | three equivalence tests, including FP32 tolerance | PASS |
| 10 | Logical access-byte counters match independent counts | two tests in `test_kia_bytes.py` | PASS |
| 11 | Empty/one-record/short/duplicate/invalid cases are covered | routing, store and session edge-case tests | PASS |
| 12 | Existing 75 G0-Core tests remain unchanged and pass | isolated original-suite run | PASS |

Additional fail-closed coverage rejects nonconforming route-key/summary shapes,
dtypes and non-unit route keys, prevents appending after a short final routing
block, and preserves the published version for an empty session execution.

## Executed commands and results

Preparation baseline at the requested baseline revision:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra tests/test_causality.py tests/test_dendrite.py tests/test_gradients.py tests/test_memory.py tests/test_scan.py tests/test_stability.py
```

Result: `75 passed in 14.82s`.

Exact implementation commit, complete suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result: `103 passed in 5.91s` — 75 original G0-Core tests plus 28 new
G0-KİA tests; 0 failed, 0 skipped, 0 xfailed.

Exact implementation commit, isolated original regression:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra tests/test_causality.py tests/test_dendrite.py tests/test_gradients.py tests/test_memory.py tests/test_scan.py tests/test_stability.py
```

Result: `75 passed in 3.17s`.

New-test collection check:

```powershell
.\.venv\Scripts\python.exe -m pytest --collect-only -q tests/test_kia_bytes.py tests/test_kia_causality.py tests/test_kia_equivalence.py tests/test_kia_gradients.py tests/test_kia_routing.py tests/test_kia_store.py
```

Result: `28 tests collected in 0.06s`.

## Numerical audit

A deterministic CPU/float64 diagnostic used `N=5`, `W=5`, `K=3`, six token
queries and `d_route=3`.

| Measurement | Observed value |
|---|---:|
| `W=N` KİA versus flat Top-K context maximum absolute error | `0.0` |
| `W=N,K=N` KİA versus full-scan context maximum absolute error | `0.0` |
| `B_exec=1` versus `B_exec=6` context maximum absolute error | `0.0` |
| Selected-score autograd versus central finite-difference maximum error | `1.0249455451027956e-10` |
| Unselected-score maximum absolute autograd derivative | `0.0` |
| Unselected-score maximum absolute finite-difference derivative | `0.0` |
| Representative logical `index_bytes` | `6049` |
| Representative logical `summary_bytes` | `800` |
| Representative logical `payload_bytes` | `576` |
| Representative total `access_bytes` | `7425` |

The byte result is a correctness fixture, not a performance or benefit claim.
Repeated logical reads remain counted even if data could be resident in a
physical cache.

## Remaining limitations

- This is a single-session, correctness-oriented reference. It does not claim
  optimized batching, latency, byte savings or favorable asymptotic lookup.
- Block scoring is the contractually honest flat `O(N * d_route)` scan.
- `encoder_version` is an explicit caller-managed parameter-snapshot identifier;
  the reference validates it but does not fingerprint optimizer state.
- Ordinary hard TopW/TopK gives no primary selection gradient to excluded
  candidates. No straight-through estimator, exploration or auxiliary router is
  present.
- Default session execution preserves exact token IDs and spans. Byte-exact
  source reconstruction is claimed only when optional source bytes and offsets
  are supplied together.
- Frozen dataclasses are logically immutable; attempted tensor-content
  corruption is detected by hash/integrity validation on read rather than by
  operating-system memory protection.
- The caller supplies causal hidden states. This milestone does not integrate
  KİA into a D=2 trainable network and does not run MREH, late fusion or G1.

## Final G0-KİA decision

**GO for review of the G0-KİA reference.** The exact implementation revision
passes all mandatory v1.4.1 checks, preserves the original G0-Core regression,
and has no known remaining mathematical-contract violation in G0-KİA scope.

**NO-GO for G1 or subsequent architecture stages under this report.** Review and
merge are intentionally separate decisions; passing numerical G0-KİA does not
establish recall quality, speed, energy efficiency or scientific novelty.
