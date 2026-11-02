# G0-Integrated post-merge verification

**Report ID:** `NPSA-G0-INT-MERGE-001`<br>
**Date:** 2026-11-02 (Europe/Istanbul)<br>
**Repository:** `MertGedik35/NPSA`<br>
**Pull request:** `#3 — Implement first trainable G0-Integrated NPSA reference`<br>
**Reviewed PR HEAD:** `e530ac529c506edc848fdafa9462b684a8a42421`<br>
**Squash merge commit / verified code HEAD:** `cf13c5c28cb5c8768be35b3c5e44c956dd2e69c3`<br>

## Milestone status

**G0-Integrated: MERGED and verified.**

**MREH-specific relational benefit: NOT YET DEMONSTRATED.**

**G1 and performance optimization: NOT AUTHORIZED.**

This was a release and verification operation. It introduced no new
architecture, mathematical operator, objective, optimization, or experiment.

## Pre-merge gates

- PR #3 was `OPEN`, non-draft, `MERGEABLE`, `CLEAN`, and targeted `main`.
- GitHub PR HEAD exactly matched the expected
  `e530ac529c506edc848fdafa9462b684a8a42421`.
- Both review threads were resolved and outdated after their fixes.
- The final Codex review completed on that exact HEAD with
  `has_any_findings=false` and `has_unresolved_findings=false`.
- The working tree was clean.
- Contract v0.2 retained the frozen v1.4 Eq. 30 write residual
  `value - M_fast,t-1 @ k_fast` while the separately exposed read remained
  `M_fast,t-1 @ q_fast`.
- The fast query, key, and value projections retained `bias=False`; the gate's
  explicitly contracted `b_beta` bias remained present.
- The deterministic `q_fast != k_fast` test continued to distinguish query
  reads from key-based write residuals.

Pre-merge command and result:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
# 171 collected; 171 passed; 0 failed; 0 skipped in 7.20s
```

## Merge evidence

PR #3 was squash-merged through GitHub without bypassing protection or force
updating a branch. GitHub reported:

```text
PR state: MERGED
Merged PR head: e530ac529c506edc848fdafa9462b684a8a42421
Squash merge commit: cf13c5c28cb5c8768be35b3c5e44c956dd2e69c3
Remote main: cf13c5c28cb5c8768be35b3c5e44c956dd2e69c3
```

Local `main` was synchronized using a fast-forward from `origin/main`. The
merged tree contains `src/npsa/model/`, the shared two-stage KIA preparation,
the scoped late-fusion integration, contract corrections, and all integrated
tests.

## Post-merge verification

Executed from synchronized local `main`:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result:

```text
171 collected
171 passed
0 failed
0 skipped
8.73s
```

Environment:

| Field | Value |
|---|---|
| OS | Windows 11 `10.0.26200-SP0` |
| Python | `3.13.5` |
| PyTorch | `2.15.0+cpu` |
| pytest | `9.2.0` |
| Device | CPU; CUDA unavailable |
| Reference dtype | deterministic float64 where registered; frozen float32 tolerances unchanged |

No test warnings, failures, or skips were reported. The working tree was clean
at the verified merge commit.

## CI status

No `.github/` directory or workflow exists in the merged repository. GitHub's
Actions API reported zero workflows, and PR #3 had an empty check rollup. The
171-pass evidence above is therefore a local `.venv` verification, not a
fabricated GitHub Actions result.

Adding a minimal CPU pytest workflow is a recommended separate engineering
improvement. It is not part of this scientific merge and is not implemented in
this report.

## Scientific integrity and remaining limitations

- The original full training/ablation run occurred before the final removal of
  uncontracted fast-projection biases. Its results remain historical and MUST
  NOT be presented as measurements of the final bias-free merged model.
- The final bias-free model's deterministic I6 trainability regression passed.
  This is evidence that the integrated computation can receive updates and
  reduce its tiny registered loss; it is not evidence for MREH-specific benefit.
- The earlier full, graph-output-disabled, and relation-edge-disabled controls
  all learned the small recall mapping. Parametric memorization, fast memory,
  and exact KIA access were not isolated from relational graph computation.
- Hard Top-W/Top-K routes retain the documented zero primary derivative for
  excluded candidates.
- Execution remains a CPU correctness reference. No language-model quality,
  generalization, speed, energy, GPU, or G1 claim follows from this merge.

## Proposed next milestone: preregistered MREH mechanism isolation

This proposal is documentation only. Implementation and execution require a
separate explicit GO decision and a new preregistered experiment card.

### Question

Does the existing finite-round MREH relation computation improve relational
generalization on unseen combinations or held-out graph structures beyond what
the same NPSA stream, KIA records, fast memory, and parametric maps can learn?

### Frozen comparison arms

1. Full integrated NPSA with existing MREH relation edges and nonzero `P_rel`.
2. Graph-output-disabled control with `P_rel=0` fixed.
3. Relation-disabled control with the same graph modules present but all edge
   weights fixed to zero.
4. A memorization diagnostic evaluated on seen training pairs separately from
   every generalization split; it is an analysis stratum, not a new model.

The same architecture, non-ablation initialization tensors, optimizer, update
count, batch order, KIA/store construction, routing settings, MREH rounds,
dtype, and evaluation code must be used wherever mathematically applicable.
Total and active trainable parameter counts must be disclosed for every arm;
inactive parameters must not be replaced with unregistered capacity.

### Data and leakage controls

- Construct multiple session-local key/value relation episodes rather than one
  fixed global key-to-value table.
- Hold out key–value combinations while retaining the component symbols in
  training, so success cannot be attributed to an unseen-token artifact.
- Add a stricter held-out relational-structure split containing graph motifs or
  relation compositions absent from training but expressible by the unchanged
  graph contract.
- Keep exact targets absent from the current causal block at prediction time;
  publish only permitted prior-block source records.
- Prohibit overlap through token sequence, source ID, record hash, episode
  template, or deterministic target shortcut. Audit these fields before the
  first run.
- Report seen-pair, unseen-combination, and held-out-structure metrics
  separately. Never average them into one score that hides memorization.

### Reproducibility and budget controls

- Freeze datasets, split hashes, seeds, learning rate, optimizer, step budget,
  checkpoint selection, and stopping rule before observing results.
- Use at least five registered seeds and paired seeds across arms.
- Give every arm the same number of examples and optimizer updates; report wall
  time only descriptively because this is not a performance benchmark.
- Rebuild versioned task-local stores after every optimizer update and retain
  all existing causality, integrity, and gradient stop conditions.

### Proposed acceptance criteria

Experiment-completion PASS requires all existing 171 correctness tests plus
new leakage/split-integrity checks to pass, every registered seed to finish,
and all prespecified arm results to be reported even when null.

An MREH-specific relational-generalization claim is allowed only if, on both
unseen-combination and held-out-structure splits:

- full MREH exceeds each ablation by a preregistered minimum of 10 percentage
  points in exact-match accuracy;
- the paired-seed 95% confidence interval for each full-minus-control
  difference excludes zero;
- full MREH is above the preregistered chance baseline;
- training/seen-pair performance is reported and does not reveal a gross budget
  or convergence mismatch that explains the comparison; and
- all causal leakage, version, and exact-record integrity checks remain green.

If these criteria are not met, the correct conclusion is **mechanism-specific
benefit not demonstrated**. The architecture and thresholds must not be changed
post hoc to convert a null result into a success.

## Decision

The G0-Integrated release gate is complete. Further mechanism research remains
separately gated. G1 and performance work remain NO-GO until explicitly
authorized after a new scientific review.
