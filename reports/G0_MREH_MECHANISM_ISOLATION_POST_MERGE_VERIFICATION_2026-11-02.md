# G0-MREH Mechanism-Isolation Contract Post-Merge Verification

**Report ID:** `NPSA-G0-MREH-ISO-MERGE-001`<br>
**Date:** 2026-11-02 (Europe/Istanbul)<br>
**Repository:** `MertGedik35/NPSA`<br>
**Pull request:** [#4 — docs: preregister G0-MREH mechanism isolation](https://github.com/MertGedik35/NPSA/pull/4)<br>
**Reviewed PR HEAD:** `e2bb3fc6dd62660e7b81d192bb3968bd5ec25708`<br>
**Squash merge commit / tested merged code HEAD:** `5d2b9ad4800617a5021b43c0cb7859f5c7a53f09`

## Milestone status

**PR #4: MERGED.**

**G0-MREH research contract integration: PASS.**

**G0-Integrated: implemented, merged and verified.**

**MREH-specific relational learning benefit: NOT YET DEMONSTRATED.**

**Experiment-support code implementation: PENDING SEPARATE GO.**

**Outcome-bearing dataset generation, training and scientific evaluation: NO-GO.**

**G1, GPU/performance optimization and architecture expansion: NO-GO.**

This operation integrated reviewed documentation only. It did not implement or
execute the mechanism-isolation experiment, generate an outcome-bearing
manifest, train a model, change frozen mathematics, alter the G0-Integrated
architecture, or rewrite historical evidence.

## Pre-merge evidence

GitHub and local verification established all mandatory gates before merge:

- PR #4 was `OPEN`, non-draft, `MERGEABLE`, `CLEAN`, and targeted `main`.
- Its HEAD exactly matched
  `e2bb3fc6dd62660e7b81d192bb3968bd5ec25708`.
- Exactly two files changed:
  - `docs/spec/NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md`
  - `reports/G0_MREH_MECHANISM_ISOLATION_EXPERIMENT_CARD.md`
- All eight review threads were resolved.
- The final Codex review completed on the exact reviewed HEAD with
  `has_any_findings=false` and `has_unresolved_findings=false`.
- The working tree was clean.
- No source, test, frozen specification or historical report was changed.

The documents were directly checked for complete four-token FACT records, the
24-token/three-block causal layout, `ANSWER=20`, target position 21,
deterministic manifests and splits, A/B/C interventions, locked paired-seed
statistics, exhaustive outcome classifications, metadata-shortcut safeguards,
fixed-graph and active-capacity claim limits, CPU float64 preflight, and
separate implementation/execution authorization gates.

Pre-merge command:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result on reviewed PR HEAD:

```text
171 collected
171 passed
0 failed
0 skipped
8.24s
```

## Merge evidence

PR #4 was squash-merged through GitHub with the expected HEAD supplied to the
merge operation. No protection was bypassed and no force push was used.

```text
GitHub PR state: MERGED
Merged at: 2026-11-02T14:58:36Z
Reviewed PR HEAD: e2bb3fc6dd62660e7b81d192bb3968bd5ec25708
Squash merge commit: 5d2b9ad4800617a5021b43c0cb7859f5c7a53f09
```

Local `main` was switched from the feature branch and fast-forwarded to
`origin/main`. Both reviewed documents exist in the merged tree.

## Post-merge verification

Executed from synchronized `main` at the squash merge commit:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Actual result:

```text
171 collected
171 passed
0 failed
0 skipped
8.11s
```

No test warnings were reported. Environment:

| Field | Value |
|---|---|
| OS | Windows 11 `10.0.26200-SP0` |
| Python | `3.13.5` |
| PyTorch | `2.15.0+cpu` |
| pytest | `9.2.0` |
| Device | CPU; CUDA unavailable |
| Test command | `.\.venv\Scripts\python.exe -m pytest -ra` |
| Local/remote alignment before this report | `main == origin/main == 5d2b9ad4800617a5021b43c0cb7859f5c7a53f09` |
| Working tree before this report | clean |

This report is intentionally committed after the squash merge and therefore
creates a subsequent documentation-only `main` HEAD. The squash merge commit
above is the exact code/document state on which the post-merge suite ran. The
commit containing this report changes only this new report; its exact final
`main` SHA is recorded in the task handoff and is discoverable with
`git log -1 -- reports/G0_MREH_MECHANISM_ISOLATION_POST_MERGE_VERIFICATION_2026-11-02.md`.

## CI status

The merged repository contains no `.github/workflows` directory. GitHub
reported no Actions workflows and no checks for PR #4. The 171-pass evidence is
therefore a local project-`.venv` verification, not a fabricated CI result.

A CPU pytest workflow remains a separate engineering improvement. It is not
introduced by this research-contract merge.

## Contract status and scientific limitations

The merged contract now fixes the data grammar and evaluation clock:

- facts are complete `[FACT, subject, relation, object]` records; no partial
  record is permitted;
- each episode is 24 tokens across three absolute eight-token blocks;
- both direct and two-hop queries score the position-20 logit against the
  position-21 target;
- the current query block remains causally invisible to KIA reads;
- full A, graph-output-disabled B, and relation-edge-disabled C are the only
  model arms; memorization is a diagnostic, not a fourth model;
- split identity, semantic overlap, hashes, shortcut audits, paired seeds,
  confidence intervals, exact sign-flip tests, Holm correction and scientific
  classifications are preregistered.

Remaining limitations are deliberate claim and execution boundaries:

1. The fixed root/part MREH graph is a latent computation, not an explicit
   symbolic knowledge graph. The contract cannot demonstrate unseen graph
   topology or human-interpretable node semantics.
2. B and C have fewer active gradient paths than A. The study may attribute a
   result only to enabling the registered full path relative to its ablations;
   it cannot claim capacity-normalized superiority, efficiency or unique
   causation.
3. CPU float64 feasibility is not established. The shape-only preflight must
   pass the frozen 72-hour, 16-GiB RSS and 20-GiB artifact ceilings before any
   outcome-bearing execution.
4. Dataset correctness is not established until generated manifests pass the
   registered balance, semantic-disjointness, hash, causality and metadata
   shortcut gates.
5. Ten paired seeds may still produce broad intervals; the registered outcome
   is then inconclusive, not permission for post-hoc seed or budget expansion.
6. Historical tiny recall/trainability results do not measure the final
   mechanism-isolation task and do not demonstrate MREH-specific benefit.

## Next engineering handoff — independently reviewable work packages

The packages below are a plan only. None is authorized or implemented by this
report. Each package requires review before the next dependent package begins.

### WP1 — Deterministic episode generator and manifests

**Prerequisites:** merged contract/card; explicit implementation GO; no
outcome-bearing generation.<br>
**Proposed modules:** `src/npsa/experiments/mreh_isolation/schema.py`,
`generator.py`, `serialization.py`, `manifests.py`.<br>
**Expected tests:** exact token IDs and positions; T0/T1 complete-fact layouts;
byte-for-byte regeneration; canonical JSON; SHA-256 fixtures; fixed split and
relation-pair allocation; 256/256 memorization selection.<br>
**Deliverables:** generator API, schema/version constants, small hand-authored
non-outcome fixtures, manifest/checksum formats and reproducibility docs.<br>
**Stop conditions:** any partial FACT, target-position mismatch, nondeterminism,
ambiguous path, mutable serialization or contract drift.

### WP2 — Dataset integrity, anti-shortcut and causality validators

**Prerequisites:** reviewed WP1 fixtures and schema.<br>
**Proposed modules:** `validation.py`, `overlap.py`, `shortcut_audit.py`,
`causal_audit.py` under the same experiment package.<br>
**Expected tests:** semantic-key disjointness; intentional memorization
exception; target/relation/template balance; fold assignment independent of
semantic labels; conditional-mode fixtures; permutation/MI/Holm fixtures;
prefix invariance and current-block invisibility.<br>
**Deliverables:** fail-closed validators, structured audit output and precise
error taxonomy.<br>
**Stop conditions:** split leakage, hash mismatch, score above 20/512,
significant adjusted metadata MI, future-token access or a validator that can
silently skip a failed field.

### WP3 — Exact A/B/C construction and capacity accounting

**Prerequisites:** reviewed dataset-independent fixtures; unchanged merged
G0-Integrated implementation.<br>
**Proposed modules:** `arms.py`, `capacity.py`; no changes to core equations.<br>
**Expected tests:** cloned initialization equality; A unchanged; B has fixed
zero `P_rel`; C has exactly zero relation-edge weights; B logits cannot depend
on graph output; C relation gradients are zero while cue paths remain; total,
trainable, optimizer-included and nonzero-gradient counts are exact.<br>
**Deliverables:** arm factory, machine-readable parameter diff and capacity
manifest.<br>
**Stop conditions:** any unregistered arm difference, hidden replacement
capacity, changed graph topology, recurrent graph feedback or frozen-math
change.

### WP4 — Reproducible CPU float64 runner and failure logging

**Prerequisites:** reviewed WP1–WP3; explicit support-code implementation GO.<br>
**Proposed modules:** `runner.py`, `environment.py`, `logging.py`,
`checkpoints.py`; CLI entry point under `npsa.experiments.mreh_isolation`.<br>
**Expected tests:** paired batch streams; session/store reset; encoder version
discipline; no in-episode update; fixed 600-step budget; final-checkpoint
selection; interruption/failure fixtures; non-finite fail-closed behavior;<br>
environment and artifact hashes.<br>
**Deliverables:** dry-run runner, immutable configuration record, JSONL metrics,
failure log and exact command documentation.<br>
**Stop conditions:** state crossing episodes, selective rerun, early stopping,
budget divergence, stale metadata, non-finite values or incomplete failure
artifacts.

### WP5 — Locked paired-seed statistical analysis

**Prerequisites:** reviewed result schema; synthetic hand-computed result
fixtures only.<br>
**Proposed modules:** `analysis.py`, `classify.py`; no model execution.<br>
**Expected tests:** PCG64 bootstrap indices and linear percentiles; all `2^10`
sign flips with inclusive ties; Holm ordering and monotonic adjustment;
positive, inconclusive, evidence-against and harm fixture classifications;
missing/duplicate seed rejection.<br>
**Deliverables:** locked analysis CLI, per-seed effect table, machine-readable
summary and independently checkable fixtures.<br>
**Stop conditions:** dependence on result-driven options, unclassified valid
outcome, episode-level pseudoreplication or mismatch with the registered
formulae.

### WP6 — Shape-only CPU feasibility preflight

**Prerequisites:** reviewed WP3–WP5 runner path; no outcome manifest or
scientific labels.<br>
**Proposed modules:** `preflight.py` plus resource-report schema.<br>
**Expected tests:** five warm-ups/20 timed updates per arm; two timed dummy
evaluation passes per domain shape; exact projection formula; one-thread
float64 enforcement; RSS and artifact-size fixtures; ceiling boundary cases.<br>
**Deliverables:** non-outcome timing/resource report and explicit PASS/FAIL.<br>
**Stop conditions:** projected time over 72 hours, RSS over 16 GiB, artifacts
over 20 GiB, use of outcome-bearing data, GPU substitution or unregistered
optimization.

## Authorization handoff

The next permissible action is an explicit human GO for **WP1–WP6
experiment-support implementation only**, preferably in a dedicated branch and
PR with no outcome-bearing manifests. That GO does not authorize scientific
execution.

A later, separate execution GO requires all implementation reviews, the full
regression suite, a passing WP6 preflight, and passing frozen dataset audits.
Until then, training and scientific evaluation remain NO-GO.
