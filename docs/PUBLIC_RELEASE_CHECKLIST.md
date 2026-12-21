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
- [ ] Publish approved English-language proposals only; retain Turkish originals privately.
- [ ] Record release commit and evidence status; do not imply peer review or independent replication.
- [ ] Deposit approved release in an archival service and record assigned DOI only after confirmation.

## Community and funding
- [ ] Review existing issues for overlap with #34–40.
- [ ] Enable Discussions if desired.
- [ ] Confirm active sponsorship account and payment eligibility before adding FUNDING.yml.
- [ ] Verify public contact route and social preview.

## Release gate
- [ ] Owner reviews audit evidence and authorizes visibility change.
- [ ] Verify anonymous access after publication.

This checklist is not an audit result. G1 and new training remain outside release preparation.
