# G0-MREH — PR #25 Card A C3 Policy Post-Merge Verification

Date: 2026-11-05  
Repository: `MertGedik35/NPSA`  
Pre-merge baseline `main`: `64839b5372435401b29da18d64fac3fe68a3e6f6`  
Reviewed HEAD: `e5c7d08264293ee32af9479637e50af6b160d2cb`  
Active normative contract: `0.1.3-draft` (unchanged)

**This merge selects the Card A C3 scientific coverage policy only. It does not
authorize production PASS, registered dataset generation, CPU preflight
execution, or scientific training/evaluation.**

## Merged pull request

| PR | Reviewed HEAD | Squash SHA | State |
|---|---|---|---|
| [#25](https://github.com/MertGedik35/NPSA/pull/25) | `e5c7d08264293ee32af9479637e50af6b160d2cb` | `7d381994828c9de8fa5c03894835d587343ee4e1` | MERGED |

## Post-merge verification

| Check | Result |
|---|---|
| Final `main` tip after merge | `7d381994828c9de8fa5c03894835d587343ee4e1` |
| `python -m pytest -q` | **420 passed** |

## Boundaries retained

- Card A scientific policy: C3 selected
- Card A production PASS: NO-GO
- Card 4 production PASS: NO-GO
- Interim C4: RETAIN
- `0.1.4-draft`: NOT ACTIVE
- Official §7.2 preflight / registered dataset / 30-run study: NO-GO on this merge
