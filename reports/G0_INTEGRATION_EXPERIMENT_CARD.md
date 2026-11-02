# NPSA G0 Integration — Preregistered Experiment Card

**Card ID:** `NPSA-G0-INT-EXP-001`<br>
**Created:** 2026-11-01<br>
**Status:** EXECUTED / first frozen run complete; final clean-commit reproduction recorded below<br>
**Contract:** `docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md`<br>
**Scientific inputs:** frozen v1.4/v1.4.1 and research note MREH v0.3.1<br>
**Repo baseline HEAD inspected:** `30077eb53b145478481b5e60e970aa1bec5826da`<br>
**Contract freeze commit:** `39d1075dad89065ebb3d4f01a079a1be7cdcc45e`<br>
**Pre-training correctness evidence:** 154 baseline tests passed before implementation; 169 total tests (154 existing + 15 integrated) passed before any learning run. Exact final HEAD and rerun are recorded after implementation commits.

## 1. Milestone and stop conditions

This card preregisters **correctness and first trainability** only: existing G0-Core regressions; v1.4.1 G0-KIA's 12 checks; dense MREH mathematical checks; and a first integrated causal next-token learning smoke test. It is **not** a G1, large-model, benchmark, speed or energy test.

**Mandatory stop:** Any failure of source fidelity, stale metadata handling, earlier-token causality, tensor correctness, reference numerical equivalence or unrolled gradient integrity blocks an integrated-G0 PASS and training beyond local diagnostics.

## 2. Environment, reproducibility and tolerances

- Platform: CPU; `torch.float64` for reference correctness, `torch.float32` for registered v1.4 numerical-equivalence comparisons.
- Suggested deterministic seeds: `0, 1, 7, 42`; exact exercised seeds and available hardware must be logged before running.
- Float32 sequential-versus-reference operator agreement: `abs(actual-reference) <= 1e-5 + 1e-4 * abs(reference)` elementwise.
- Float64 reference agreement: proposed `rtol=1e-10`, `atol=1e-11`, except gradient checks where record `eps=1e-6`, `atol=1e-5`, `rtol=1e-4` away from proximal kinks. If this differs from existing G0-Core tests, retain those tests' registered thresholds; do not retroactively change them.
- Record Python, PyTorch, NumPy, pytest, OS, dtype, exact command, warnings, elapsed time, Git commit SHA, and result tables for every run.

## 3. Reference configuration frozen before first learning run

Record actual values in the implementation PR and **do not alter after seeing results without a new registered run**:

| Field | Frozen training value | Invariant |
|---|---:|---|
| `D` | 2 | v1.4 fixed processing stages |
| `L_store` | 2 | root + immutable exact chunk records |
| `L_graph` | 2 | ephemeral coarse/fine graph states, NOT store levels |
| `d_model` | 12 | projection dimensions consistent |
| `B_route` | 4 | storage=route absolute block boundary |
| `B_exec` | 2 and 4 | must not change results of KIA |
| `W` | 2 | `0 <= K <= W <= N_visible` when enough chunks |
| `K` | 2 | nondegenerate selected-score path when two records are visible; correctness controls include `K=0`, `W=N`, `K=N` |
| `R` | 2 | finite, synchronous MREH rounds |
| `eta` | 0.05 | fixed; do not infer global descent without assumptions |
| `lambda` | 0 for training | positive group shrinkage remains covered by standalone correctness tests |
| prototypes | `alpha_v=0` | disabled in first integration |
| MREH graph | one coarse node, two fine nodes, cross-scale links | finite fixed node ordering; include heterogeneous widths in shape tests |
| `d_v` | 4 coarse; 3/5 fine | explicit edge maps; test unequal widths |
| batch/sequence | batch 4; `T=8` overfit, `T=6` recall | recall has one complete source block and one short cue block |

Additional frozen dimensions: `d_fast=8`, `d_value=8`, `d_state=8`, `d_route=6`, `d_summary=8`, `d_context=8`, two dendritic branches of width 6, `T_max=8`, `B_exec=2`. Dendritic activation is `tanh`; `epsilon_a=1e-4`; fast query/key normalization uses `eps=1e-12`.

The fixed graph node order is `root, part_a, part_b`, with state widths `4,3,5`; every node is observed with cue width 3. Directed cross-scale edges are `root->part_a`, `root->part_b`, `part_a->root`, `part_b->root`, each with weight `0.5` in the graph-on condition. The relation-disabled condition retains the same predictor modules and parameter count but fixes all four edge weights to zero.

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

### 5.1 Frozen executable run

- Runtime: CPU, `torch.float64`, deterministic algorithms enabled.
- Optimizer: Adam; no scheduler, clipping, weight decay or mid-run hyperparameter changes.
- Overfit seed/data: seed `0`; four deterministic length-8 cyclic sequences; 40 updates; learning rate `0.02`; CE over all seven next-token positions.
- Recall seed/data: seed `7`; four length-6 sequences `[key, value, PAD, PAD, key, value]`, keys `1..4`, values `8..11`; 60 updates per condition; learning rate `0.015`; CE over all five next-token positions. Recall is argmax at the second key position, whose next-token target is the value; that value is absent from the current-block input at prediction time and is present in the already-published first exact record.
- Conditions: full graph; graph-off with `P_rel` exactly zero and frozen; relation-disabled with all edge weights zero. Each starts from the same seed and otherwise identical parameter initialization.
- Store/version discipline: every forward creates a fresh session-local store; the encoder version is unique to the optimizer step; an optimizer update occurs only after the complete forward/backward.
- Recorded outputs: initial/final CE, recall exact-match, total/trainable parameter counts, first-step gradient presence, total parameter update norm, and wall-clock duration. No result-dependent rerun or configuration change is permitted without a new card.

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

The template above made no result claim before execution; the append-only
section below records the subsequently observed first run.

## 7. First frozen run results (append-only)

The configuration above was frozen before execution. No values were changed
after observing these results.

```text
Execution date: 2026-11-02 (Europe/Istanbul)
Command: .\.venv\Scripts\python.exe scripts\run_g0_integrated_experiment.py
Clean reproduction commit: 0232e8610eb666431ac79090e20c27612088419d
Python 3.13.5; PyTorch 2.15.0+cpu; NumPy 2.5.4; pytest 9.2.0
Windows 11 10.0.26200; CPU; torch.float64; deterministic algorithms; one thread
Full suite on the same commit: 170 collected, 170 passed, 0 failed, 0 skipped (7.52s)
```

| Run | Initial CE | Final CE | Initial recall | Final recall | Update L2 | First-step diagnostic |
|---|---:|---:|---:|---:|---:|---|
| overfit, full graph | 2.4055776781 | 0.0000007326 | n/a | n/a | 12.3897628 | head, A/Q, edge, P_rel gradients nonzero |
| recall, full graph | 2.6335104704 | 0.0000798340 | 0/4 | 4/4 | 11.3709282 | head, A/Q, edge, P_rel gradients nonzero |
| recall, graph-off | 2.6184054387 | 0.0038182060 | 1/4 | 4/4 | 10.8502038 | head gradient nonzero; graph paths correctly inactive |
| recall, relations-off | 2.6354218571 | 0.0000826174 | 0/4 | 4/4 | 11.1176494 | head, A/Q, P_rel nonzero; edge gradient correctly zero |

All losses were finite and decreased. All trained conditions predicted recall
targets `[8,9,10,11]` exactly. Because graph-off and relation-disabled controls
also reached 4/4, this run demonstrates small-model trainability but does **not**
identify a graph-dependent or relation-edge-dependent recall benefit. The
graph-specific learning hypothesis remains unconfirmed by this diagnostic.

The script created a new store on every forward, used a unique encoder version
per optimizer step, and updated parameters only after the complete session
forward/backward. Total parameter count was 4,580 in every condition; graph-off
froze the 144-parameter `P_rel` map and therefore had 4,436 trainable parameters.
