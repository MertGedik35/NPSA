# G0-MREH — PR #24 Card 4 Encode Binding Post-Merge Verification

Date: 2026-11-05
Repository: `MertGedik35/NPSA`
Pre-merge baseline `main`: `dd66a9a9fba90fcefe8cb540f2e9561c586b4c6a`
Reviewed HEAD: `21fd7e86656177ac0a32d11b215104448c1ebaf9`
Active normative contract: `0.1.3-draft` (unchanged)

**This merge does not authorize Card 4 production PASS, Card A activation,
registered dataset generation, training, or WP6 preflight.**

## Merged pull request

| PR | Reviewed HEAD | Squash SHA | State |
|---|---|---|---|
| [#24](https://github.com/MertGedik35/NPSA/pull/24) | `21fd7e86656177ac0a32d11b215104448c1ebaf9` | `64839b5372435401b29da18d64fac3fe68a3e6f6` | MERGED |

## Pre-merge checks

- Exact HEAD match; Codex review on `21fd7e8` completed with no unresolved findings.
- Seven GitHub review threads replied with correction references and resolved.
- WP4 `execution_environment` provenance binding; sealed encode↔attestation links.
- Production PASS firewall remained closed.

## Post-merge verification

| Check | Result |
|---|---|
| Final `main` tip after merge | `64839b5372435401b29da18d64fac3fe68a3e6f6` |
| `python -m compileall -q src tests` | exit 0 |
| `python -m pytest -q` | **415 passed** |

## Boundaries retained

- H1: CONDITIONAL
- Card 4 production PASS: NO-GO
- Decision Card A: C3 scientific-policy selection authorized separately; production activation NO-GO
- Interim C4: RETAIN
- `0.1.4-draft` activation: NO-GO
- WP6 / registered scientific experiments: NO-GO
