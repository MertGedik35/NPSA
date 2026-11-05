# G0-MREH — PR #23 Card 4 Freeze Candidate Post-Merge Verification

Date: 2026-11-05  
Repository: `MertGedik35/NPSA`  
Pre-merge baseline `main`: `b6d81b7df2efd2512c42b4d3e2dd76c2d935ef64`  
Reviewed HEAD: `ee3c32d7374d5479fc95f5b8e88d09b328eaeb4d`  
Active normative contract: `0.1.3-draft` (unchanged)

**This merge does not authorize Card 4 production PASS, predicate activation, or
`0.1.4-draft` activation.** Interim C4 remains RETAIN. The 720-cell census is a
proposed preregistered requirement, not proof that a sealed registered dataset
has already been verified.

## Merged pull request

| PR | Reviewed HEAD | Squash SHA | State |
|---|---|---|---|
| [#23](https://github.com/MertGedik35/NPSA/pull/23) | `ee3c32d7374d5479fc95f5b8e88d09b328eaeb4d` | `7289d5b7264b499740f31031b6ca34755a70dc89` | MERGED |

Three-file candidate scope:

- `docs/proposals/NPSA_G0_MREH_CARD4_SCIENTIFIC_FREEZE_CANDIDATE.md`
- `src/npsa/experiments/mreh_isolation/card4_freeze_candidate.py`
- `tests/test_mreh_isolation_card4_freeze_candidate.py`

## Pre-merge checks

- Exact HEAD match; sealed `GeneratedEpisode` + `MemorizationSelection == select_memorization_episodes`.
- Strict SHA/commit/bool validation; authority-backed identity; Boolean cannot grant production PASS.
- Independent merge-readiness review: MERGE-OK (no blockers).
- Focused candidate tests: 10 passed.

## Post-merge verification

| Check | Result |
|---|---|
| Final `main` tip after merge | `7289d5b7264b499740f31031b6ca34755a70dc89` |
| `python -m compileall -q src tests` | exit 0 |
| `python -m pytest -q` | **402 passed** |

## Boundaries retained

- H1: CONDITIONAL
- Card 4 production PASS: NO-GO
- Card 4 predicate activation: NO-GO
- Decision Card A: OPEN-SCIENTIFIC
- Interim C4: RETAIN
- `0.1.4-draft` activation: NO-GO
- WP6 / registered scientific experiments: NO-GO
