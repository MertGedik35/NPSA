# Release rights inventory

Updated 22 December 2026. Owner confirmed authority to release original NPSA software under Apache-2.0 and original scientific materials under CC BY 4.0 on 21 December. See [operative licensing scope](../../LICENSING.md). This is a source inventory, not independent legal clearance.

## Current repository content

| Material at audited baseline | Treatment and provenance |
| --- | --- |
| 61 source files, 65 test files, 3 scripts and 1 example | Original NPSA implementation per owner confirmation; Apache-2.0. No vendored dependency directory or external dataset/model checkpoint found in the tree. |
| 45 docs paths and 37 reports | Original scientific materials under CC BY 4.0; preserve dated evidence, author and contributors; third-party quotations and citations retain their rights. |
| Four English PDFs and source files | NPSA-authored specifications and translations; exact identities in [publication index](PUBLICATION_INDEX.md). Drafts are not independently certified translations. |
| Five public branding/architecture assets | Original project branding and illustration materials per owner scope; Figure 1 is an author-selected AI-generated conceptual illustration. On 22 December 2026 the owner confirmed publication rights for the logo, main architecture figure and other drawings, and confirmed that they contain no unauthorized third-party material. This is owner attestation, not independent provenance certification. |
| Five technical draft figure PNGs and matching DOT sources | NPSA diagrams with editable sources; generated rendering outputs, not evidence of an experiment. |
| LICENSE and LICENSES/CC-BY-4.0.txt, historical license drafts | Canonical license texts or historical records, not relicensed as original research. |
| CI actions and external libraries | Separately obtained dependencies; upstream terms apply. |

## Named direct dependencies

| Dependency | Declared role/version range | Upstream principal license and source |
| --- | --- | --- |
| NumPy | Runtime, >=2.0 | BSD-3-Clause; [upstream license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| PyTorch | Runtime, >=2.2 | BSD-3-Clause; [upstream license](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [notices](https://github.com/pytorch/pytorch/blob/main/NOTICE) |
| pytest | Test extra, >=8.0 | MIT; [upstream license](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
| setuptools | Build, >=77 | MIT principal; [upstream license](https://github.com/pypa/setuptools/blob/main/LICENSE) |
| wheel | Build | MIT; [upstream license](https://github.com/pypa/wheel/blob/main/LICENSE.txt) |
| actions/checkout and actions/setup-python | CI, v6 | Upstream terms: [checkout](https://github.com/actions/checkout/blob/main/LICENSE), [setup-python](https://github.com/actions/setup-python/blob/main/LICENSE). |

This list is not an SBOM of a resolved environment. Distribution wheels may include separately licensed software. Retain corresponding notices; audit the exact resolved binaries and transitive dependencies before redistributing them. No bundled environment is staged in the repository.

## Supplemental provenance check — 22 December 2026

The supplied historical G0 package (November 2026, ten archive entries) was checked separately: eight text files were scanned for copyright, SPDX, copied/adapted/reproduced-from, permission and third-party markers. The sole match was a mathematical discussion of permission to skip gradient evaluation, not a rights notice. This package is not a current repository snapshot and contains no implementation source files. Default-branch connector searches for copyright, SPDX and copied/adapted/third-party markers returned no results, including terms known to exist in the rights inventory; these searches therefore provide no reliable negative evidence.

The owner attestations above and the earlier reachable-history inventory remain the basis for the release scope. No new third-party rights exception was established by this supplemental check. Independent source comparison and historical attribution clearance remain open.

## Remaining clearance

- Review any external copied text, code or data (including historical versions) and associated permissions; visual asset rights have been confirmed by the owner as above.
- Confirm all contributors' rights where applicable and preserve attribution. A filename inventory and selected provenance-marker scan cannot prove originality.
- Bibliography corrections and review boundaries are recorded in [editorial errata](EDITORIAL_ERRATA.md). Full source-to-claim review is pending.

See [#40](https://github.com/MertGedik35/NPSA/issues/40).
