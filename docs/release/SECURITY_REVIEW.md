# Preliminary public-release security review

Date: 2026-12-21
Baseline: `f47a81cdb54ca7b380456402c5bc655a17435814`
Status: **INCOMPLETE — not a release authorization**

## Recorded checks

- 195 current main text files, 50 additional branch-tip blobs, and 23 additional historical text blobs: no matches for the selected credential patterns.
- 76 main commit trees inspected; 33 non-main branch tips inventoried.
- 292 issue and pull-request comments inspected.
- 112 branch commit diff inspections covering 372 file-change records (inspection counts, not certified unique objects).
- Selected patterns: PEM private keys, GitHub tokens, AWS access-key identifiers, sk-prefixed tokens, and selected quoted credential assignments.

## Limitations and outstanding work

The checks are connector-based and pattern-limited. They do not establish absence of secrets. Diff completeness, all refs including tags and unreachable objects, commit comments, binary contents, personal information, historical identity metadata, and third-party rights have not been comprehensively verified. No independent scanner or product tests were executed. Historical counts are recorded from the review sessions, not an independently reproduced audit.

Before publication, run a full-ref secret scanner on a mirror clone, review personal data and PDF metadata, resolve findings, confirm rights and operative licenses, and record owner approval. Do not rewrite history or delete branches without separate authorization.

See issue #40 and the public release checklist.

## Local mirror follow-up (owner-reported terminal evidence)

- Original mirror: 1,315 objects verified; 34 branches.
- A separate local review copy covered 191 mapped commit trees and 34 branches; reported checks were confined to that copy.
- Gitleaks 8.30.1 full-history scan: 191 commits, one finding (`generic-api-key`, reports/G0_MREH_WP1_POST_MERGE_VERIFICATION_2026-11-02.md, line 95), classified as a scientific SHA-256 digest false positive after historical line verification.
- No remote history rewrite performed. Local scan results do not certify remote PR refs, PDFs or server caches.

## Extended connector audit — 22 December 2026

See the dated [pre-public audit](PRE_PUBLIC_AUDIT_2026-12-22.md) for full counts and scope. All 36 listed branch tips, 231 distinct reachable commits and 202 distinct commit trees were inventoried. All 35 known PR heads were in the reachable branch history; no tag refs were returned. 521 distinct text blobs and 12 binary blobs were covered by selected scans. All 296 issue/review comments and 42 issue/PR bodies were scanned for selected patterns. No selected credential-pattern matches were reported in inspected file text; this does not constitute secret absence certification. PDF and image checks are recorded in the publication index and audit.

**Historical metadata and privacy review.** The historical metadata review was completed within the enumerated scope. Personal-level details are not part of the public research record. Repository history is retained; residual third-party privacy and unavailable-surface review limitations are not waived. No remote history rewrite, credential rotation or deletion occurred.

## Publication privacy checkpoint — 22 December 2026

The maintainer reviewed the recorded privacy considerations. The existing repository history is retained. This decision does not establish consent for other people's personal data, certify inaccessible surfaces or authorize changing visibility. Independently identified third-party privacy issues must still be resolved.
