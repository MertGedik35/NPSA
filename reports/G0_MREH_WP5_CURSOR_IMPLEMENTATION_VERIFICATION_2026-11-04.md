# G0-MREH Mechanism Isolation — WP5 Cursor Implementation Verification

Date: 2026-11-04  
Repository: `MertGedik35/NPSA`  
Branch: `cursor/g0-mreh-isolation-wp5`  
Authoritative baseline: `fc605132b297403c39849f5b8401e2d6b51bbee7`  
Implementation commit: `be2f333dba8935d789d1a4e8c07c243ff5349880`  
Normative contract: `0.1.3-draft`  
Predecessor Codex branch: `codex/g0-mreh-isolation-wp5` @ `2fcd4c5df97dfc4d491be065f2e0a8d4e9cba105`  
Predecessor open PR: <https://github.com/MertGedik35/NPSA/pull/12>

This report records the Cursor handoff reconciliation of the existing Codex WP5
support-code implementation. No registered dataset, preflight, model training,
scientific evaluation, actual-result analysis, WP6, G1, architecture change, or
performance optimization was executed.

## Handoff findings

1. Expected `main` baseline `fc60513` matched.
2. Contract version on `main` is `0.1.3-draft`.
3. Codex already implemented the five WP5 modules and open PR #12 against `main`.
4. The shared local `.venv` editable install had pointed at the Codex worktree;
   it was reinstalled against this workspace before verification.
5. Uncommitted Codex worktree fail-closed patches were inspected, reconciled,
   completed, and covered by regression tests on this Cursor branch.

## Changes relative to Codex HEAD `2fcd4c5`

- Bind `ValidatedStudyInput.study_id` to `build_study_id(...)`.
- Reject production Section 9 `PASS` evidence until a normative audit schema
  exists.
- Reject production dataset episode bindings until a source-byte schema exists.
- Prefer `FAILED_CORRECTNESS` over missing/blocked when any gate fails,
  including mixed FAIL+MISSING evidence.
- Require step-0 encoder state to match registered arm initialization.
- Require final evaluation encoder version to match checkpoint metadata.
- Require environment and run manifests to share one experiment commit.
- Validate analysis-summary `study_id` provenance on deserialize.
- Move serialization imports to module top level.
- Add synthetic regression coverage for forged study identity, production PASS
  blocking, production binding blocking, and mixed FAIL+MISSING priority.

## Verification environment

- Windows 11 `10.0.26200`
- Python `3.13.5`
- NumPy `2.5.4`
- PyTorch `2.15.0+cpu`
- pytest `9.2.0`
- Device/dtype reference: CPU / `torch.float64`

Commands:

```powershell
.\.venv\Scripts\python.exe -m pip install -e . --force-reinstall --no-deps
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
git status --short
```

Result after the Cursor reconciliation commit: **357 passed, 0 failed, 0 skipped**.
Historical baseline remains green (328). Codex WP5 added 27 tests; this branch
adds 2 further fail-closed regressions (355 → 357).

## Exact statistical references reconfirmed

| Contrast | First row | Matrix SHA-256 |
|---|---|---|
| A-B / unseen binding | `8,9,9,3,2,6,6,8,4,1` | `dae4b3852d2ee6a7c39fe9f1b59596f9f3be84af1c6b42cbcef2fb3d175539d5` |
| A-C / unseen binding | `4,4,9,7,4,9,0,8,1,0` | `5f763bb5acfe8655d8e1281f1ba53ef9d1c5d758f4af06f254328aa0bda2aabf` |
| A-B / held-out composition | `5,1,6,8,8,1,7,0,0,0` | `376197661cbca4a4ecc29a58f5727f64a7893ece05b060926bafac4c2bf306a2` |
| A-C / held-out composition | `0,1,0,7,9,1,7,2,5,7` | `86905cb76fe3dee74c42ee62a1da2fd677bef48d91e37c5fd90632c44e9e5b7a` |

Descriptive `ddof=1` fixture:
`[-5,-3,-1,0,1,2,4,6,8,10] / 512` → `0x1.3360b2acd9f15p-7`.

## Independent review status

1. Pre-fix Cursor review of Codex HEAD: **ACCEPT WITH FIXES**.
2. Post-commit Cursor review of `be2f333`: **ACCEPT**.
3. Resolved actionable items: study-id binding, production PASS/binding
   blocking, FAIL-before-MISSING priority, encoder/checkpoint/commit identity
   checks, forged-study-id deserialize rejection, and related synthetic tests.
4. Remaining low/non-blocking notes: dedicated unit tests for the three new
   encoder/commit checks are residual coverage only; experiment-card status
   text still describes WP5 as unimplemented (process drift, not a logic
   defect). Those were not treated as merge-blocking defects.

This is AI-assisted software review, not independent human scientific peer
review and not Codex review impersonation. Statistical software correctness is
not evidence of MREH benefit. Cursor Agent Review deeper IDE mode was not
separately available as a distinct product surface in this session; review was
performed via a fresh Cursor Task agent context.

## Explicit remaining normative ambiguities

1. Production Section 9 audit-evidence artifact schemas remain undefined.
2. Production dataset episode-binding source-byte schema remains undefined.
3. Scientific analysis of real outcomes remains unauthorized; there is no
   analysis CLI, and production PASS/binding construction remains blocked.
4. Median convention for even `n=10` follows NumPy default and is not separately
   frozen beyond that practical convention.

## Milestone decisions

| Milestone | Status |
|---|---|
| WP1–WP4 | MERGED AND VERIFIED |
| WP5 statistical contract `0.1.3-draft` | MERGED AND VERIFIED |
| WP5 support-code implementation | VERIFIED locally; open for external merge review |
| WP5 implementation merge | NOT AUTHORIZED |
| WP6 | NOT AUTHORIZED |
| Section 7.2 CPU preflight | NOT AUTHORIZED |
| Outcome-bearing dataset generation | NO-GO |
| Scientific model training | NO-GO |
| Scientific evaluation | NO-GO |
| G1/PRE implementation | NO-GO |
| Performance optimization | NO-GO |

**Recommendation:** WP5 support-code merge GO only after external review of this
PR; scientific execution remains NO-GO.
