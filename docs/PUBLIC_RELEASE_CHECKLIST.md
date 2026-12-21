# Public release checklist

Tracking: [#40](https://github.com/MertGedik35/NPSA/issues/40).

## Rights and licensing
- [x] Record source/material inventory and named direct dependencies in [rights inventory](release/RIGHTS_INVENTORY.md).
- [x] Owner confirmed publication rights for logo, architecture figure and other drawings (22 December 2026).
- [ ] Review remaining third-party text, code, data and historical attribution exceptions.
- [x] Owner confirmed rights to release original code under Apache-2.0 and original scientific documents under CC BY 4.0.
- [x] Add canonical license texts, explicit scope and retained third-party notices.
- [x] Align README, CONTRIBUTING and package metadata.

## Privacy and security
- [x] Record preliminary connector-based credential-pattern review in [SECURITY_REVIEW.md](release/SECURITY_REVIEW.md). This is not the full audit.
- [x] Inventory normal branch refs, known PR heads, tag refs and reachable commit trees; run selected pattern checks over file contents and issue/PR comments.
- [x] Complete maintainer review of historical metadata and retain existing Git history (see [security review](release/SECURITY_REVIEW.md)).
- [ ] Resolve any independently identified third-party privacy issue and remaining full-surface review limitations.
- [x] Review current binary files, basic PDF/image metadata and current Actions artifact listing.
- [ ] Complete embedded metadata, historical logs and non-enumerable server-surface review where accessible.
- [ ] Rotate any exposed credentials before publication; document remediation without reproducing secrets.

## Scientific publication
- [x] Record PDF and source identities, inspect relative file targets and document confirmed [editorial errata](release/EDITORIAL_ERRATA.md).
- [x] Rebuild a separately versioned technical editorial draft for three confirmed bibliography corrections and five aligned diagrams.
- [ ] Complete independent bibliography, bilingual review and attribution.
- [x] English-only publication package staged on main: four English PDFs; Turkish originals retained privately.
- [x] Record historical evidence status and review-draft limitations in the publication index; final public release commit remains to be recorded.
- [ ] Deposit approved release in an archival service and record assigned DOI only after confirmation.

## Community and funding
- [x] Review existing issues for overlap with #34–40; distinct acceptance criteria retained.
- [x] Add issue templates, pull request template, conduct guidelines and contribution entry points.
- [x] Document research support and funding routes without unverified payment links.
- [ ] Enable Discussions if desired (optional; currently disabled).
- [ ] Confirm active sponsorship account and payment eligibility before adding FUNDING.yml.
- [x] Document research contact and security reporting guidance; provide non-confidential issue route.
- [ ] Owner verifies private reporting/contact availability and social preview settings.

## Publication approval
- [ ] Owner reviews audit evidence and authorizes visibility change.
- [ ] Verify anonymous access after publication.

This checklist is not an audit result. Selective memory evaluation and new training remain outside release preparation.

## Final preparation checkpoint — 2026-12-21

Inspected main at `4d831a5370b1a77e6d50fcd682f9d9ae995296b3`: four English PDFs, complete non-truncated tree, community files and research support documentation. PRs #41 and #42 merged as research review drafts. Independent bilingual, bibliography and third-party provenance reviews remain incomplete. Historical metadata and residual privacy considerations are addressed in the security review. No new experiments or full security certification are claimed. Discussions, payment enrollment and DOI are optional follow-up items, not scientific prerequisites. Owner must explicitly accept residual privacy and review limitations before changing visibility.

## Extended audit checkpoint — 2026-12-22

See [dated evidence and release gates](release/PRE_PUBLIC_AUDIT_2026-12-22.md). This extends—not replaces—the earlier checkpoint. The repository remains **private; visibility change is not authorized**. The maintainer subsequently reviewed historical metadata; existing Git history is retained. Remaining third-party privacy and full-surface review limitations are not waived. No verified credential finding requires rotation within the selected reviewed scope; do not claim universal absence. No DOI, funding account or public access verification is asserted. The current research reference continues to show the Linux sealed-fingerprint mismatch; keep #34 open, do not relax scientific tests or merge #33 as part of release preparation.

## Visual consistency checkpoint — 2026-12-22

- [x] Align the current public-facing SVG diagrams and banner with the Figure 1 scientific color palette and arrow conventions. See [visual standards](../assets/VISUAL_STANDARDS.md).
- [x] Add editable causal companion diagram and keep author-selected original Figure 1 intact.
- [ ] Independently review both views against the mathematical specification.
