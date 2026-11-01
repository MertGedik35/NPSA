# NPSA G0 Integration — Preregistered Experiment Card (draft)

**Card ID:** `NPSA-G0-INT-EXP-001`<br>
**Created:** 2026-11-01<br>
**Status:** UNRUN / awaiting contract review and implementation<br>
**Contract:** `docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md`<br>
**Scientific inputs:** frozen v1.4/v1.4.1 and research note MREH v0.3.1<br>
**Repo baseline HEAD inspected:** `27b6978e1c8327b57f0acb9efda0ce125e215481` (may change; always record HEAD at execution)

## 1. Milestone and stop conditions

This card preregisters **correctness and first trainability** only: existing G0-Core regressions; v1.4.1 G0-KIA's 12 checks; dense MREH mathematical checks; and a first integrated causal next-token learning smoke test. It is **not** a G1, large-model, benchmark, speed or energy test.

**Mandatory stop:** Any failure of source fidelity, stale metadata handling, earlier-token causality, tensor correctness, reference numerical equivalence or unrolled gradient integrity blocks an integrated-G0 PASS and training beyond local diagnostics.

## 2. Environment, reproducibility and tolerances

- Platform: CPU; `torch.float64` for reference correctness, `torch.float32` for registered v1.4 numerical-equivalence comparisons.
- Suggested deterministic seeds: `0, 1, 7, 42`; exact exercised seeds and available hardware must be logged before running.
- Float32 sequential-versus-reference operator agreement: `abs(actual-reference) <= 1e-5 + 1e-4 * abs(reference)` elementwise.
- Float64 reference agreement: proposed `rtol=1e-10`, `atol=1e-11`, except gradient checks where record `eps=1e-6`, `atol=1e-5`, `rtol=1e-4` away from proximal kinks. If this differs from existing G0-Core tests, retain those tests' registered thresholds; do not retroactively change them.
- Record Python, PyTorch, NumPy, pytest, OS, dtype, exact command, warnings, elapsed time, Git commit SHA, and result tables for every run.

## 3. Reference configuration to freeze before first new test

Record actual values in the implementation PR and **do not alter after seeing results without a new registered run**:

| Field | Proposed value (not yet executed) | Invariant |
|---|---:|---|
| `D` | 2 | v1.4 fixed processing stages |
| `L_store` | 2 | root + immutable exact chunk records |
| `L_graph` | 2 | ephemeral coarse/fine graph states, NOT store levels |
| `d_model` | 32 (small G0) | projection dimensions consistent |
| `B_route` | 4 | storage=route absolute block boundary |
| `B_exec` | 2 and 4 | must not change results of KIA |
| `W` | 2 | `0 <= K <= W <= N_visible` when enough chunks |
| `K` | 1 | include control `K=0`, `W=N`, `K=N` |
| `R` | 2 | finite, synchronous MREH rounds |
| `eta` | 0.1 | fixed; do not infer global descent without assumptions |
| `lambda` | 0 and 0.1 | zero and positive group shrinkage cases |
| prototypes | `alpha_v=0` | disabled in first integration |
| MREH graph | one coarse node, two fine nodes, cross-scale links | finite fixed node ordering; include heterogeneous widths in shape tests |
| `d_v` | 4 coarse; 3/5 fine | explicit edge maps; test unequal widths |
| batch/sequence | batch 1–2, `T=8..16` | check final short routing block separately |

For `N_visible<W`, the shortlist uses `min(W,N_visible)`; do not invent unseen chunks. A `K=0` case means root-only KIA. Record tokenizer/version/hash conventions and store serialization format per v1.4.1 before testing exact-byte metrics.

## 4. Test inventory (not yet implemented)

| Group | Test IDs | Required evidence |
|---|---|---|
| Unchanged G0-Core | `CORE-REGRESSION` | historical 75 tests rerun, no failures |
| Frozen G0-KIA | `KIA-01..KIA-12` | every numbered check in v1.4.1 Sec. 10; no conditions weakened |
| Dense MREH | `MREH-00..MREH-04` | dimensions, gradient, proximal equivalence, future-token causality, nondegenerate graph gradient path |
| Integrated path | `INT-00..INT-06` | head/shape, clock and records, future/chunk invariance, graph-off equivalence, gradient flow, encoder rebuild/version failure, tiny training & masked relation recall |

Do not infer that all tests pass merely because the original 75 passed. Do not count experiment definitions as test results.

## 5. Training smoke test design

1. **Overfit check:** tiny synthetic deterministic autoregressive sequences; track step, train loss, initial loss, final loss, and compare with untrained initialization. Same seed and token sequence for graph-on/graph-off controls.
2. **Relational recall:** give only a cue key in the visible prefix and put the answer in a prior causally visible record. Prevent any answer/value from appearing in the current-token input; record exact-match accuracy and which memory path could have supplied the answer.
3. **Ablations:** graph projection disabled (`P_rel=0`), edge relations removed while preserving parameter-count reporting, and full graph. Do not interpret a reduction in loss as proving graph-dependent recall without controlled differences.
4. **Learning gradient:** use a nonzero `P_rel` and a nondegenerate example to test finite nonzero gradient to an edge-map parameter, cue/initialization projection and output head. Verify no future-token leakage.
5. **Encoder freshness:** rebuild task-local records after optimizer steps; forced stale encoder version must raise explicit error rather than returning a result.

**Initial objective:** demonstrate the model can train, not establish superiority. No fixed arbitrary “% better than Transformer” threshold is registered. A practical smoke-test PASS requires: all mandatory correctness gates pass; training loss is finite and falls below the same-run initial loss on the registered synthetic sample; the relational recall condition and ablation results are reported transparently even if the intended mechanism has not yet learned useful relations. If relation recall fails, mark *learning hypothesis unconfirmed*, do not silently count it as a successful recall result.

## 6. Final reporting template — fill only after actual execution

```text
Date/time:
HEAD commit:
Commands:
Versions/hardware:
Original G0-Core: collected=?, passed=?, failed=?
G0-KIA: collected=?, passed=?, failed=?
G0-MREH: collected=?, passed=?, failed=?
G0-Integrated: collected=?, passed=?, failed=?
Max float32 scan/delta numerical errors:
Float64/gradient numerical errors:
Causality and source fidelity:
Training loss initial/final:
Masked relation recall, graph-off/edges-off/full:
Known caveats and warnings:
Scoped decision: GO/NO-GO for [exact milestone]; reasons:
```

**No results are claimed by this experiment card.**
