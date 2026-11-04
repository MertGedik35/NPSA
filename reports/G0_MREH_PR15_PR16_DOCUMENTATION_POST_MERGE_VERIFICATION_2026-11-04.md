# G0-MREH — PR #15 / PR #16 Documentation-Only Post-Merge Verification

Date: 2026-11-04
Repository: `MertGedik35/NPSA`
Pre-merge baseline `main`: `6f58fe855226a08a70641a96bc2e677baa734b96`
Active normative contract: `0.1.3-draft` (unchanged)

This report is documentation-only. Its containing commit is intentionally
distinct from the squash merges below. After this file is committed, the
resulting report-commit SHA is the final handoff `main` SHA and must not be
confused with either squash commit.

## Merged pull requests

| PR | Reviewed HEAD | Squash SHA | State |
|---|---|---|---|
| [#15](https://github.com/MertGedik35/NPSA/pull/15) | `c42998ca10ca0809f0d54f9dcd501cd9002317f1` | `b5e2953aacf7f4467d81906693d2db8b6bfb6a57` | MERGED |
| [#16](https://github.com/MertGedik35/NPSA/pull/16) | `0bdb60a8ef3448704de407aa774d33a34e0693b3` | `eda98039efbb09ce6074d1237288fa10f91af8d0` | MERGED |

Merge order: #15 then #16. No other PRs were merged.

## Phase 1 verification (pre-merge)

Confirmed before merge:

- Exact HEADs matched the expected commits.
- Both PRs OPEN, non-draft, `MERGEABLE` / `CLEAN` (PR #16 briefly `UNKNOWN`
  after #15 landed, then recalculated `MERGEABLE` / `CLEAN`).
- Diffs documentation-only under `docs/proposals/` (2 files in #15; 1 file in #16).
- No edits to active contract, `CONTRACT_VERSION`, Python sources, budgets,
  seeds, or Section 8/9 scientific predicates.
- PR #15 marks `0.1.4-draft` **PROSPECTIVE — NOT ACTIVE**; Card A
  **OPEN-SCIENTIFIC**; verifier cards **COMPLETE 0/12**.
- PR #16 recommends **interim C4** only; Decision Card A remains
  **OPEN-SCIENTIFIC** / not adopted; freeze **NO-GO**.
- Neither asserts MREH mechanism benefit.
- Inline review comments: `0` on both PRs.

### Review limitations (disclose accurately)

| Source | Status |
|---|---|
| GitHub Codex on PR #15 | **FAILED** (usage limits) on `c42998c` — not approval |
| GitHub Codex on PR #16 | **FAILED** (usage limits) on `0bdb60a` — not approval |
| GitHub Actions / checks | none reported on either branch |
| Cursor Task reviews | recorded inside the proposal documents; AI-assisted only |

Do not claim Codex approved these PRs. Do not treat AI reviews as human peer
review.

## Phase 3 post-merge tree checks

On squash tip `eda9803` (before this report commit):

- Both PRs MERGED.
- Contract header remains `0.1.3-draft`.
- `runner_config.CONTRACT_VERSION == "0.1.3-draft"`.
- `git diff 6f58fe8..eda9803 --name-only` lists only the three proposal files.
- No source-code changes.

## Regression

Environment: Windows 11 `10.0.26200`; Python `3.13.5`; NumPy `2.5.4`;
PyTorch `2.15.0+cpu`; pytest `9.2.0`.

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
```

Results on `eda9803`:

- **360 passed**, 0 failed, 0 skipped in 245.21s
- `compileall` exit 0
- `git diff --check` clean
- local `main` == `origin/main` at `eda9803` before this report commit
- worktree clean except this report file before its commit

Passing tests verify documentation merges did not disturb WP1–WP5 software.
They are not evidence of MREH mechanism benefit.

## Explicit non-execution / non-activation

No Decision Card A freeze, no `0.1.4-draft` activation, no production
validators, no WP6, no Section 7.2 preflight, no outcome-bearing datasets, no
training/evaluation/analysis, no G1/PRE work.

## Remaining blockers

1. Decision Card A remains **OPEN-SCIENTIFIC** (interim C4 / production
   `missing` for coverage-dependent gates).
2. Prospective `0.1.4-draft` erratum is documentation only — not active.
3. Section 9 verifier cards: **0 COMPLETE / 12**.
4. Engineering freeze candidates E1–E9 accepted only as prospective text.
5. Separate GOs still required for: Card A freeze; normative activation;
   validators; scientific execution.

## Milestone status

| Item | Status |
|---|---|
| WP1–WP5 | MERGED AND VERIFIED |
| PR #14 design proposal | MERGED |
| PR #15 prospective erratum docs | MERGED (docs only) |
| PR #16 Card A scientific assessment | MERGED (docs only) |
| Active contract | `0.1.3-draft` |
| `0.1.4-draft` activation | NO-GO |
| Decision Card A freeze | NO-GO |
| Production validators / WP6 / preflight / science | NO-GO |

## Phase 4 — Next scientific-design authorization (handoff only)

**Recommended next scoped GO (design only):** specify a reproducible,
scientifically justified **candidate C2** policy and compare it to **C3**,
without selecting or freezing either.

The authorization should require explicit treatment of:

1. **Nonempty template × split × query-family strata** (T0/T1 × primary splits ×
   direct/composition) — do not collapse to template-only C1.
2. **Deterministic, outcome-independent episode selection** (e.g. ascending
   episode SHA / ID rules; no accuracy-based picking).
3. **All A/B/C arms and all ten registered paired seeds** as mandatory audit
   identity axes (or an explicit scientific justification for any reduction).
4. **Initial and trained model-state coverage** (at least step-0 / registered
   init identity and final checkpoint) — fixture-init software tests are not
   enough.
5. **Exact existing causal mutation operator** (`+1 % vocab` at cuts 8/16/21 in
   `audit_integrated_causality`) and an explicit claim bound that this is **not**
   exhaustive future-token verification.
6. **Structural invariants vs sampled empirical checks** (snapshot/shortlist/KIA
   ID rules vs prefix tensor equality).
7. **Card 4 KIA audit compatibility** — shared census vs independent
   non-coverage predicate.
8. **Fail-closed PASS/FAIL/MISSING** requirements under prospective evidence
   schemas.
9. **Static resource budget** in forward counts (and optionally §7.2 timing only
   if separately authorized — not under a design-only GO).

**Do not** freeze a sample count, run experiments, or implement the candidate in
that handoff GO. Retain interim C4 until a later explicit freeze GO.

Documentation acceptance is not MREH mechanism benefit.
