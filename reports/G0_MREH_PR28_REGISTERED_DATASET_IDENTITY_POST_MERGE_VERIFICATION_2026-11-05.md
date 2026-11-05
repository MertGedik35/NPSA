# G0-MREH — PR #28 Registered Dataset Identity Post-Merge Verification

Date: 2026-11-05  
Repository: `MertGedik35/NPSA`  
Pre-merge baseline `main`: `90ea83ac4b742f2b82003e20f2ed5a7a599a9c32`  
Reviewed HEAD: `a29811613216d6c4f620f4310089c410013a7a3b`  
Active normative contract: `0.1.3-draft` (unchanged)

**This merge does not authorize registered scientific dataset generation,
official §7.2 preflight, training, evaluation, or Card A production PASS.**

## Merged pull request

| PR | Reviewed HEAD | Squash SHA | State |
|---|---|---|---|
| [#28](https://github.com/MertGedik35/NPSA/pull/28) | `a29811613216d6c4f620f4310089c410013a7a3b` | `9f7e528b20b9b17b686684ca929b1e9b89a39b9f` | MERGED |

## Post-merge verification

| Check | Result |
|---|---|
| Final `main` tip after merge | `9f7e528b20b9b17b686684ca929b1e9b89a39b9f` |
| `python -m pytest -q` | **447 passed** |

## Boundaries retained

- Registered scientific dataset generation: NO-GO
- Official §7.2 preflight: NO-GO
- Card A / Card 4 production PASS: NO-GO
- Developer laptop: software development/testing only
