# Public release checklist

Tracking: [#40](https://github.com/MertGedik35/NPSA/issues/40).

## Rights and licensing
- [ ] Inventory original and third-party code, figures, text, data and dependencies.
- [x] Owner confirmed rights to release original code under Apache-2.0 and original scientific documents under CC BY 4.0.
- [x] Add canonical license texts, explicit scope and retained third-party notices.
- [x] Align README, CONTRIBUTING and package metadata.

## Privacy and security
- [x] Record preliminary connector-based credential-pattern review in [SECURITY_REVIEW.md](release/SECURITY_REVIEW.md). This is not the full audit.
- [ ] Audit all branches, tags and reachable history for credentials, private identifiers and confidential material.
- [ ] Review generated artifacts, experiment logs and PDF metadata.
- [ ] Rotate any exposed credentials before publication; document remediation without reproducing secrets.

## Scientific publication
- [ ] Verify PDF/source versions, document links, bibliography and attribution.
- [x] English-only publication package staged on main: four English PDFs; Turkish originals retained privately.
- [x] Record historical evidence status and review-draft limitations in the publication index; final public release commit remains to be recorded.
- [ ] Deposit approved release in an archival service and record assigned DOI only after confirmation.

## Community and funding
- [ ] Review existing issues for overlap with #34–40.
- [x] Add issue templates, pull request template, conduct guidelines and contribution entry points.
- [x] Document research support and funding routes without unverified payment links.
- [ ] Enable Discussions if desired (optional; currently disabled).
- [ ] Confirm active sponsorship account and payment eligibility before adding FUNDING.yml.
- [ ] Verify public contact route and social preview.

## Publication approval
- [ ] Owner reviews audit evidence and authorizes visibility change.
- [ ] Verify anonymous access after publication.

This checklist is not an audit result. Selective memory evaluation and new training remain outside release preparation.

## Final preparation checkpoint — 2026-12-21

Inspected main at `4d831a5370b1a77e6d50fcd682f9d9ae995296b3`: four English PDFs, complete non-truncated tree, community files and research support documentation. PRs #41 and #42 merged as research review drafts. Independent bilingual, bibliography and third-party provenance reviews remain incomplete. Historical author email exposure remains because remote history was not rewritten; see the security review. No new experiments or full security certification are claimed. Discussions, payment enrollment and DOI are optional follow-up items, not scientific prerequisites. Owner must explicitly accept residual privacy and review limitations before changing visibility.
