# G0-MREH Mechanism Isolation — WP5 Support-Code Post-Merge Verification

Date: 2026-11-04  
Repository: `MertGedik35/NPSA`  
Pull request: <https://github.com/MertGedik35/NPSA/pull/13>  
Reviewed PR HEAD: `4147c42666761f44a08cc7ec05cc48919fc49289`  
Squash merge commit: `979889e077938a44f4014a64cf5ebab1dd90316b`  
Squash merge placed on `main` at: `979889e077938a44f4014a64cf5ebab1dd90316b`  
Expected pre-merge baseline `main`: `fc605132b297403c39849f5b8401e2d6b51bbee7`  
Normative contract: `0.1.3-draft`

This report is a documentation-only post-merge record. Its containing commit is
intentionally distinct from the squash merge commit above. After this file is
committed, the resulting report-commit SHA is the final handoff `main` SHA and
must not be confused with the squash commit.

## Scope and decision

PR #13 was squash-merged only after confirming:

- OPEN, non-draft, `MERGEABLE` / `CLEAN`
- exact reviewed HEAD `4147c42`
- base `main` `fc60513`
- complete PR #12 implementation content preserved in the final tree
- authorized WP5 support-code / synthetic-test / report scope only
- no frozen mathematical operator, architecture, optimizer, dataset generator or
  scientific-contract edits
- no unresolved review threads
- no unexpected commits after the reviewed HEAD
- pre-merge full regression green

Scoped decision: **WP5 SUPPORT-CODE MERGED AND VERIFIED**.

This is software-infrastructure verification only. It is not evidence of MREH
mechanism benefit and does not authorize scientific execution.

## Relationship to superseded PR #12

- PR #12 URL: <https://github.com/MertGedik35/NPSA/pull/12>
- PR #12 reviewed HEAD: `2fcd4c5df97dfc4d491be065f2e0a8d4e9cba105`
- PR #13 contained the complete PR #12 file set plus Cursor fail-closed
  provenance corrections and encoder/commit identity regressions.
- After successful squash-merge of PR #13, PR #12 was **closed without merge** as
  superseded.
- The original PR #12 Codex P1/P2 findings remain historically recorded on PR #12
  and were re-verified as corrected on PR #13 before merge.

Never merge both WP5 implementation PRs.

## Seven prior review findings and correction evidence

| ID | Finding | Correction evidence |
|---|---|---|
| P1 | Reject production Section 9 PASS without normative proof schemas | `analysis_schema.py` blocks non-synthetic PASS; `test_production_pass_evidence_is_blocked_without_normative_schema` |
| P1 | Block production episode bindings without verified source bytes | `analysis_validation.py` blocks non-synthetic bindings; validation tests |
| P1 | Final evaluation encoder equals diagnostic checkpoint | `analysis_validation.py` equality check; `test_final_evaluation_encoder_must_match_checkpoint` |
| P2 | Step-zero encoder equals registered WP3 arm initialization | `analysis_validation.py` compares to `post_state_sha256`; `test_step_zero_encoder_must_match_registered_arm_initialization` |
| P2 | Study ID derived from exact normative inputs | `ValidatedStudyInput` and analysis deserialize call `build_study_id`; forged-ID rejection test |
| P2 | Environment experiment commit matches run/study commit | `validate_completed_study_artifacts` compare; `test_environment_experiment_commit_must_match_run_commit` |
| P2 | Known FAIL precedes MISSING | `classification.py` checks `any_fail` first; mixed FAIL+MISSING test |

## Three semantic encoder/commit regressions

File: `tests/test_mreh_isolation_analysis_encoder_identity.py`

1. Step-zero encoder ≠ arm `post_state_sha256` with otherwise coherent metrics/artifacts.
2. Final evaluation encoder ≠ checkpoint encoder with recomputed checksums.
3. Environment payload commit ≠ run experiment commit while digests remain coherent.

These tests exercise the targeted semantic validators rather than earlier
malformed-artifact failures.

## Exact statistical reproducibility evidence

Reconfirmed on the reviewed tree / squash tree:

- Inferential unit: exactly the ten registered paired seeds  
  `101, 211, 307, 401, 503, 601, 701, 809, 907, 1009`
- Contrast order: A-B/unseen, A-C/unseen, A-B/heldout, A-C/heldout
- Descriptive SD: float64 `ddof=1`; fixture  
  `[-5,-3,-1,0,1,2,4,6,8,10]/512 → 0x1.3360b2acd9f15p-7`
- Single sequential `Generator(PCG64(314159))`
- Bootstrap matrix digests:

  1. `dae4b3852d2ee6a7c39fe9f1b59596f9f3be84af1c6b42cbcef2fb3d175539d5`
  2. `5f763bb5acfe8655d8e1281f1ba53ef9d1c5d758f4af06f254328aa0bda2aabf`
  3. `376197661cbca4a4ecc29a58f5727f64a7893ece05b060926bafac4c2bf306a2`
  4. `86905cb76fe3dee74c42ee62a1da2fd677bef48d91e37c5fd90632c44e9e5b7a`

- Percentile CI: NumPy `method="linear"` at 2.5 / 97.5
- Exact sign-flip: all 1,024 assignments; denominator fixed at 1,024
- Holm across four contrasts; significance strictly `adjusted_p < 0.05`
- Memorization / fit boundaries: `461/512` and `25/512`
- Synthetic fixtures remain marked; production PASS/bindings stay blocked

## Review evidence and limitations

| Review source | Scope / status |
|---|---|
| Cursor Task final review | **ACCEPT** on the tree that became reviewed HEAD `4147c42` (post-encoder-regression) |
| Cursor Bugbot | **no bugs**, reviewing the then-uncommitted encoder-identity regression diff that was subsequently committed as `4147c42` |
| GitHub Codex on PR #13 | **FAILED** due to usage limits; not a completed approval |
| GitHub Actions | no configured passing checks (`0` check-runs) |

Do not interpret AI-assisted software review as independent human scientific peer
review. Do not claim Codex approved PR #13.

## Verification environment

- Windows 11 `10.0.26200`
- Python `3.13.5`
- NumPy `2.5.4`
- PyTorch `2.15.0+cpu`
- pytest `9.2.0`
- Device/dtype reference: CPU / `torch.float64`

Commands:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
git status --short
```

### Pre-merge on reviewed HEAD `4147c42`

- **360 passed, 0 failed, 0 skipped** in 239.71s
- `compileall` clean
- clean worktree

### Post-merge on squash commit `979889e`

- **360 passed, 0 failed, 0 skipped** in 210.43s
- `compileall` clean
- local `main` and `origin/main` identical at `979889e`
- working tree clean except this documentation report file before its commit

## Explicit non-execution confirmation

No Section 7.2 CPU preflight, outcome-bearing dataset generation, model training,
scientific evaluation, actual-result analysis, WP6 work, G1/PRE work, architecture
expansion or performance optimization was executed by this merge process.

## Remaining normative blockers

1. Production Section 9 audit-evidence artifact schemas remain undefined.
2. Production dataset episode-binding source-byte schemas remain undefined.
3. Cryptographic binding of those artifacts to dataset/study/run/result identities
   remains pending normative design.
4. Fail-closed acceptance criteria for verified production evidence remain pending
   that design review.

Until those contracts exist, production scientific acceptance remains blocked by
construction.

## Milestone decisions

| Milestone | Status |
|---|---|
| WP1–WP4 | MERGED AND VERIFIED |
| WP5 statistical contract `0.1.3-draft` | MERGED AND VERIFIED |
| WP5 support code | MERGED AND VERIFIED |
| PR #12 | CLOSED AS SUPERSEDED |
| Production audit-evidence contract | PENDING DESIGN |
| Production episode-binding contract | PENDING DESIGN |
| WP6 | NOT AUTHORIZED |
| Section 7.2 CPU preflight | NOT AUTHORIZED |
| Outcome-bearing data generation | NO-GO |
| Scientific training/evaluation | NO-GO |
| Actual scientific-result analysis | NO-GO |
| G1/PRE and performance optimization | NO-GO |

## Next-stage handoff only

Recommended next normative-design work, requiring separate review and
authorization before implementation:

1. Define production Section 9 audit-evidence artifact schemas.
2. Define production dataset episode-binding source-byte schemas.
3. Require cryptographic binding of those artifacts to dataset, study, run and
   result identities.
4. Specify evidence verification and fail-closed acceptance criteria.

Do not implement those schemas, begin WP6, or execute any scientific workload
under this post-merge record.

Passing software tests does not demonstrate MREH mechanism benefit.
