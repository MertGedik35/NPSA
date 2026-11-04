# G0-MREH — PR #22 Observer-Bound Card 4 Post-Merge Verification

Date: 2026-11-05  
Repository: `MertGedik35/NPSA`  
Pre-merge baseline `main`: `e35a825a5523d3179dae7ddd3d2e9026b16d1409`  
Active normative contract: `0.1.3-draft` (unchanged)

**This merge does not authorize Card 4 production PASS, predicate activation, or
`0.1.4-draft` activation.** Interim C4 remains RETAIN.

## Merged pull request

| PR | Reviewed HEAD | Squash SHA | State |
|---|---|---|---|
| [#22](https://github.com/MertGedik35/NPSA/pull/22) | `9ebd55419a384f9dd59ee0ca579171c8d52173fa` | `1faf07ff81dc4f4d6e06ee63585a72996d15df3b` | MERGED |

Six-file engineering scope:

- `src/npsa/model/observation.py`
- `src/npsa/model/integrated.py`
- `src/npsa/model/__init__.py`
- `src/npsa/experiments/mreh_isolation/card4_observer_bound_evidence.py`
- `src/npsa/experiments/mreh_isolation/card4_provisional_evidence.py`
- `tests/test_mreh_isolation_card4_observer_bound_evidence.py`

## Pre-merge checks

- Exact HEAD match; Codex P2 resolved; fresh Codex on `9ebd554` with no findings.
- Fail-closed `PREPARE → ENCODE → PUBLISH`; synthetic-only PASS; WP5 firewall intact.
- Explicit `expected_block_indices` required for synthetic PASS.

## Post-merge verification

| Check | Result |
|---|---|
| Final `main` tip after merge | `1faf07ff81dc4f4d6e06ee63585a72996d15df3b` |
| `python -m compileall -q src tests` | exit 0 |
| `python -m pytest -q` | **392 passed** |

## Boundaries retained

- H1: CONDITIONAL
- Card 4 production PASS: NO-GO
- Card 4 predicate activation: NO-GO
- Decision Card A: OPEN-SCIENTIFIC
- Interim C4: RETAIN
- `0.1.4-draft` activation: NO-GO
