# G0-MREH — PR #17 Documentation-Only Post-Merge Verification

Date: 2026-11-04  
Repository: `MertGedik35/NPSA`  
Pre-merge baseline `main`: `77740e3cc4e641c502d9a2ff2d08277b9f07c41e`  
Active normative contract: `0.1.3-draft` (unchanged)

This report is documentation-only. Its containing commit is intentionally
distinct from the squash merge below. After this file is committed, the
resulting report-commit SHA is the final handoff `main` SHA and must not be
confused with the squash commit.

## Merged pull request

| PR | Reviewed HEAD | Squash SHA | State |
|---|---|---|---|
| [#17](https://github.com/MertGedik35/NPSA/pull/17) | `b97e3eb8bdb174fa6e08241fb4b1b3285dab0290` | `b566e5e28aba01c09facda3a2705f8cd4f704b00` | MERGED |

No other PRs were merged in this GO.

Merged path (sole file in squash):

`docs/proposals/NPSA_G0_MREH_CARD_A_C2_VS_C3_SCIENTIFIC_COVERAGE_DESIGN.md`

## Phase 1 verification (pre-merge)

Confirmed before squash-merge:

- PR #17 OPEN, `MERGEABLE` / `CLEAN`, head exactly `b97e3eb8…`.
- Base `main` exactly `77740e3…`.
- Diff documentation-only: one file under `docs/proposals/`.
- Algorithm **B** proposed / **not adopted**; `k` **unresolved**.
- Hash ranking does **not** claim to remove structural template/relation
  parity residue absence; memorization content-hash selection bias disclosed.
- C2/C3 are empirical under the registered +1 operator — not universal
  causality proofs / not mutation-exhaustive.
- Card 4 independently gated (Option 2); interim **C4 retained**; Decision
  Card A freeze **NO-GO**.
- Active `0.1.3-draft`, `CONTRACT_VERSION`, source code, and experimental rules
  untouched in the PR diff.

### Review limitations (disclose accurately)

| Source | Status |
|---|---|
| GitHub Codex code review | **Completed** on first PR commit `d97638fe…` only — **no findings**. Did **not** re-run on final reviewed HEAD `b97e3eb8…`. Not human approval. |
| GitHub Actions / checks | none reported |
| Cursor Task reviews | two methodology reviews recorded in the proposal (§11.1, §11.2); AI-assisted only |

Do not claim Codex approved the final HEAD. Do not treat AI reviews as human
peer review.

## Phase 2–3 post-merge tree checks

On squash tip `b566e5e` (before this report commit):

- PR #17 MERGED.
- `git diff 77740e3..b566e5e --name-only` lists only the proposal file above.
- Contract header remains `0.1.3-draft`.
- `runner_config.CONTRACT_VERSION == "0.1.3-draft"`.
- No source-code changes.
- `git diff --check` clean.
- local `main` fast-forwarded to `origin/main` at `b566e5e` before this report
  commit.

## Regression

Environment: Windows 11 `10.0.26200`; Python `3.13.5`; NumPy `2.5.4`;
PyTorch `2.15.0+cpu`; pytest `9.2.0`.

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
```

Results on `b566e5e`:

- **360 passed**, 0 failed, 0 skipped in 246.88s
- `compileall` exit 0
- `git diff --check` clean

Passing tests verify the documentation merge did not disturb WP1–WP5 software.
They are not evidence of MREH mechanism benefit.

## Explicit non-execution / non-activation

No Decision Card A freeze, no `0.1.4-draft` activation, no production
validators, no WP6, no Section 7.2 preflight, no outcome-bearing datasets, no
training/evaluation/analysis, no G1/PRE work.

## Remaining blockers

1. Decision Card A remains **OPEN-SCIENTIFIC** (interim C4 / production
   `missing` for coverage-dependent gates).
2. Prospective `0.1.4-draft` erratum remains documentation only — not active.
3. `k`, required-cell set, and C2-vs-C3 choice remain unfrozen.
4. Card 4 independent PASS predicate / writer / evidence schema still OPEN.
5. Section 9 verifier cards remain incomplete for coverage-dependent items.

## Milestone status

| Item | Status |
|---|---|
| WP1–WP5 | MERGED AND VERIFIED |
| PR #14–#16 documentation | MERGED |
| PR #17 Card A C2/C3 design | MERGED (docs only; **not adopted**) |
| Active contract | `0.1.3-draft` |
| Decision Card A freeze | **NO-GO** |
| Interim C4 | **RETAIN** |
| `0.1.4-draft` / validators / WP6 / preflight / science | **NO-GO** |

---

## Decision Card A freeze handoff register

**Purpose:** concise inputs for a **separately authorized** freeze review.  
**Not** a freeze, not a second design PR, not an automatic `k` selection.

### Candidate policies (still open)

| ID | Policy | Status |
|---|---|---|
| C2+B | Stratified sample over legal ≤12 cells; preregistered hash ranking B (`card-a/c2/v2-hash`); `k` **unresolved** | Design recommended structure if C2 chosen; **not adopted** |
| C3 | Full registered evaluation census (`E = 2048` entries across four eval domains) | Stronger empirical coverage alternative; **not adopted** |
| Interim C4 | Production Card A gate remains non-`pass` / missing | **RETAIN** until freeze GO |

### Accepted scope of empirical assurance (either C2 or C3)

- Exact registered operator only: `audit_integrated_causality`, 4 forwards,
  cuts 21 / 8 / 16, mutation `+1 mod vocab`.
- Empirical prefix equality + auditor structural trace checks on audited
  `(episode, arm, seed, state)` tuples.
- **Not** universal causality proof, **not** exhaustive future-token
  verification, **not** a structural proof beyond audited traces.

### Required legal cells and occupancy (freeze must declare)

- Legal mask ≤12 from `REGISTERED_SPLIT_SPECS` (exclude structurally zero
  `seen_composition`/`heldout_composition × direct`).
- Freeze must name the **required-cell set**, including whether all memorization
  `template × family` joints are mandatory (memorization exempt from
  template-balance gates).
- For every required cell: `|S| ≥ k` (C2) or full census (C3). Empty/undersized
  required cell ⇒ **FAIL** (no silent `k` drop / algorithm swap).

### Arms, seeds, states (recommended freeze default)

- Arms **A, B, C**; all ten `REGISTERED_PAIRED_RUN_SEEDS` (`R = 30`).
- States: reconstructible step-0 bound to recorded `u=000` identity + sealed
  step-600 checkpoint (`S = 2`).
- No intermediate weight checkpoints under active contract.

### Mutation operator

- Existing fixed auditor only — no new mutation without separate scientific GO.

### Independent Card 4

- Gate: `kia_current_block_exact_record_encoder_version`.
- Separate structural / exact-record / encoder-version PASS; **not** granted from
  Card A samples.
- Still needs: frozen PASS text, result schema, audited session/state set,
  production writer, FAIL/MISSING precedence, separate authorizing GO.

### Future PASS / FAIL / MISSING (Card A empirical)

| Outcome | Requirement sketch |
|---|---|
| PASS | Frozen policy identity (C2+B+`k`+mask+required cells **or** C3) + dataset digests + full arm/seed/state coverage + auditor success under registered operator + reconstructible evidence |
| FAIL | Auditor failure; digest/manifest/mask/occupancy mismatch; wrong model/checkpoint identity; corrupted evidence |
| MISSING | Required artifact absent; **FAIL ≻ MISSING** |
| Until freeze | Interim **C4** — production must not be `pass` |

### Static workload (`forwards = E × 240` with `S=2`, `R=30`)

| Policy | `E` | Forwards |
|---|---|---|
| C2 `k` unresolved | `≤ 12k` | `≤ 2880k` |
| C3 eval census | 2048 | 491520 |

No wall-clock feasibility claim without §7.2 (still NO-GO).

### Scientific risk of smaller samples

Choosing small `k` (especially `{1,2}`) under C2+B accepts high miss probability
for rare within-stratum violations **even under optimistic SRS toy assumptions**
(see proposal §2.5). That is a smoke-test / wiring floor, not absence-of-leakage
assurance. Ascending-ID selection is **not** the recommended C2 design because
of within-parity low-residue bias; hash ranking does not restore
opposite-parity residues absent from a template cell.

### Smallest next scientific decision requiring authorization

A **Decision Card A freeze GO** that explicitly chooses among:

1. **C2+B with a justified frozen `k` and required-cell set**, or  
2. **C3**, or  
3. **Continue interim C4**

…and freezes PASS/FAIL/MISSING + Card 4 independence text — **before**
outcome-bearing audits. Evidence remains insufficient to auto-select `k` or to
grant a production PASS policy; **interim C4 retained**.
