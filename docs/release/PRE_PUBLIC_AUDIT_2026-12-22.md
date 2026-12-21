# Pre-public release audit — 22 December 2026

Scope: private repository snapshot `61998eb9d986dc1c6c2dfb0a3adc16b5eec8d5d7`. This is release-hygiene evidence, not experimental validation or an authorization to change visibility. Tracking: [#40](https://github.com/MertGedik35/NPSA/issues/40).

## Evidence and decisions

| Area | Result |
| --- | --- |
| Main tree | 233 file paths, complete recursive tree; 222 text paths read at matching blob SHA; 11 binary files downloaded and Git object hashes verified |
| Branch and commit coverage | 36 branch tips, 231 distinct reachable commits, 202 distinct commit trees (all fetched without truncation); 35 PR head commits all occur in that branch history; zero tag refs returned by matching-refs |
| Historical file coverage | 62 additional branch-tip text blobs and 239 additional historical text blobs read at matching SHA; one additional historical PDF downloaded and hash-verified |
| Unique content | 521 distinct text blobs and 12 binary blobs across those trees; selected credential/email/local-user-path patterns had no matches in text content |
| Community surfaces | 42 issue/PR bodies, 154 conversation comments and 142 inline PR comments reviewed with selected credential/email patterns; no matches; no open PR other than #33 |
| Artifact listing | Zero current Actions artifacts returned; no GitHub releases or tags |
| Current binaries | All four PDFs parsed and all seven image files passed format verification; no email-pattern matches in extracted PDF text/basic metadata or image metadata |
| Privacy | **BLOCKED pending owner decision.** 194 commits have at least one author/committer address outside GitHub noreply domains; 67 commit messages contain an email-shaped string. No addresses reproduced here. These are pattern counts, not a classification of individual addresses. |
| Scientific evidence | Latest completed audited CI run [50902501685](https://github.com/MertGedik35/NPSA/actions/runs/50902501685) at the baseline: Windows 492/492; Linux 490/492 in each of three jobs; examples succeed in all four. Two sealed state-digest mismatches remain open; no test changes or new scientific experiment. |
| Document integrity | Four PDF hashes/pages and source identifiers recorded in [publication index](PUBLICATION_INDEX.md); [editorial errata](EDITORIAL_ERRATA.md) records confirmed metadata errors and diagram interpretation boundaries. |
| Rights | [Current inventory](RIGHTS_INVENTORY.md) covers material categories and named direct dependencies. Independent item-level provenance, especially illustrations and third-party material, is not certified. |

The connector-based review cannot establish absence of secrets. It does not cover hidden/unreachable objects, GitHub server caches, commit-level comments (endpoint unavailable), all historical workflow log content, repository settings/private security advisories, or cryptographic verification of embedded credentials. It does cover the enumerated normal branch histories and known PR head commits at the inspected baseline. See [security review](SECURITY_REVIEW.md) for previous mirror evidence. No remote history was rewritten.

## Work coordination

Open issues #34–40 have distinct acceptance criteria: #34 replication/causal integrity and platform mismatch; #35 controlled relational protocol; #36 selective access protocol; #37 prospective region specification; #38 biological motivation/prior art; #39 compute collaboration; #40 release audit. Keep all seven open; no duplicate scope identified. PR #33 is unfinished protocol infrastructure, not a public-release dependency, and must not be merged or advertised as completed on this audit alone.

## Release gates

1. Resolve historical identity exposure: owner accepts the precise scope and residual exposure, or separately authorizes a sanitized-history migration with an independent verification of all relevant refs and server-side exposure. Preserve scientific tree and evidence identity mappings if migration is chosen. No deletion/force-push without separate approval.
2. Owner confirms illustration/third-party provenance and that any third-party rights are respected; independent bibliography and bilingual scientific review remain explicitly pending. Corrected versioned PDFs require their own rebuild and review, not silent replacement of historical sources.
3. Owner checks repository settings (private vulnerability reporting/contact channel and social preview), confirms public-facing research-draft positioning, and explicitly authorizes visibility change at a recorded candidate commit. No private payment details or unverified sponsorship link.
4. After authorization and publication only: verify anonymous README, license, figure, PDF and source access. Archive the specifically approved snapshot; record a DOI only if one is assigned.

No release date or public status is asserted. Scientific hypotheses, training, performance and protocol authorizations remain unchanged.

## Follow-up — owner privacy decision and visual alignment (22 December 2026)

The owner indicated that the reported historical email exposure is not a concern and accepts retaining history. This records the owner-decision portion of gate 1; third-party privacy and unavailable-surface limitations remain open. No change of visibility is authorized. Current README diagrams and the banner were restyled against Figure 1 without changing the stated scientific scope or the existing flow topology. See [visual standards](../../assets/VISUAL_STANDARDS.md). Historical PDFs and technical draft figures were not silently replaced.
