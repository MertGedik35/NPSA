# G0-MREH — PR #21 Provisional Card 4 Evidence Post-Merge Verification

Date: 2026-11-04  
Repository: `MertGedik35/NPSA`  
Pre-merge baseline `main`: `55d301fc90dc6073de53bf6f463a23d151ba37e4`  
Active normative contract: `0.1.3-draft` (unchanged)

**This merge is not a frozen production evidence contract and does not authorize
Card 4 production PASS.** Schema status remains `PROSPECTIVE_NON_NORMATIVE`.

## Merged pull request

| PR | Reviewed HEAD | Squash SHA | State |
|---|---|---|---|
| [#21](https://github.com/MertGedik35/NPSA/pull/21) | `586d1174a6606dd1b649c75d4268e0f62cdc7188` | `f0dfa1ce9ffe756233424a468d37902f312ced10` | MERGED |

Merged paths:

- `src/npsa/experiments/mreh_isolation/card4_provisional_evidence.py`
- `tests/test_mreh_isolation_card4_provisional_evidence.py`

## Pre-merge checks

- Exact reviewed HEAD match; two-file engineering scope.
- Codex P2-A / P2-B addressed on `586d117`; review threads resolved with fix +
  regression references.
- Fresh Codex review on `586d117`: no major issues.
- Digest semantics: non-missing `artifact_sha256 == payload_sha256 ==
  SHA256(J(payload))` (E8-aligned provisional wording only; `0.1.4-draft` not
  activated).
- Production Card 4 PASS remains synthetic-only; WP5 `CorrectnessEvidence`
  production PASS firewall untouched.

## Post-merge verification

| Check | Result |
|---|---|
| Final `main` tip after merge | `f0dfa1ce9ffe756233424a468d37902f312ced10` |
| `python -m compileall -q src tests` | exit 0 |
| `python -m pytest -q` | **376 passed** |

## Boundaries retained

- H1: CONDITIONAL
- Card 4 production PASS: NO-GO
- Card 4 normative predicate freeze: NO-GO
- Decision Card A: OPEN-SCIENTIFIC
- Interim C4: RETAIN
- `0.1.4-draft` activation: NO-GO
- WP6 / CPU preflight / registered scientific runs: NO-GO
