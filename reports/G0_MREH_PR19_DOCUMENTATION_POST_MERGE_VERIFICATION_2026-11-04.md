# G0-MREH — PR #19 Documentation-Only Post-Merge Verification

Date: 2026-11-04  
Repository: `MertGedik35/NPSA`  
Pre-merge baseline `main`: `4b739478788edec656fb95f89791aed6f8b01ec6`  
Active normative contract: `0.1.3-draft` (unchanged)

This report is documentation-only. Its containing commit is intentionally
distinct from the squash merge below.

**This merge is not scientific acceptance** of universal causality, Card A
freeze, Card 4 PASS, or MREH mechanism benefit. H1 remains **CONDITIONAL**.

## Merged pull request

| PR | Reviewed HEAD | Squash SHA | State |
|---|---|---|---|
| [#19](https://github.com/MertGedik35/NPSA/pull/19) | `540c47f58c143c32fdce79e6b4612fe16a0d7404` | `f1d83887021383cf269d5ddc610048132ca8ea76` | MERGED |

Merged path (sole file):

`reports/G0_MREH_H1_STRUCTURAL_CAUSALITY_PROOF_OBLIGATIONS_2026-11-04.md`

## Pre-merge checks

- PR OPEN, `MERGEABLE` / `CLEAN`, head exactly `540c47f…`.
- Base `main` exactly `4b73947…`.
- Diff documentation-only under `reports/`.
- Document states P1–P7 **PROVED UNDER STATED ASSUMPTIONS** only; T-H1 scoped to
  registered A/B/C; H1 **CONDITIONAL**; Card A / Card 4 **NO-GO**.
- Codex review **Completed** on `540c47f` with **no findings** (AI-assisted;
  not human approval).
- Active `0.1.3-draft` / `CONTRACT_VERSION` untouched in the PR diff.

## Post-merge tree and regression

On squash tip `f1d8388` (before this report commit):

- `git diff 4b73947..f1d8388 --name-only` lists only the H1 proof report.
- `CONTRACT_VERSION == "0.1.3-draft"`.
- No source-code changes.

Environment: Windows 11 `10.0.26200`; Python `3.13.5`; NumPy `2.5.4`;
PyTorch `2.15.0+cpu`; pytest `9.2.0`.

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
```

Results on `f1d8388`:

- **360 passed**, 0 failed, 0 skipped in 259.79s
- `compileall` exit 0
- `git diff --check` clean

Passing tests verify the documentation merge did not disturb WP1–WP5 software.
They are not evidence of MREH mechanism benefit.

## Explicit non-activation

Decision Card A freeze **NO-GO**; interim **C4 RETAIN**; Card 4 PASS **NO-GO**;
`k=32` unadopted; `0.1.4-draft` / validators / WP6 / preflight / science
**NO-GO**.
