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

The checks are connector-based and pattern-limited. They do not establish absence of secrets. Diff completeness, all refs including tags and unreachable objects, commit comments, binary contents, personal information, author email exposure, and third-party rights have not been comprehensively verified. No independent scanner or product tests were executed. Historical counts are recorded from the review sessions, not an independently reproduced audit.

Before publication, run a full-ref secret scanner on a mirror clone, review personal data and PDF metadata, resolve findings, confirm rights and operative licenses, and record owner approval. Do not rewrite history or delete branches without separate authorization.

See issue #40 and the public release checklist.

## Local mirror follow-up (owner-reported terminal evidence)

- Original mirror: 1,315 objects verified; 34 branches.
- Separate sanitized mirror: 191 mapped commit trees unchanged, 34 branches retained; zero original-email matches in reachable author/committer fields, commit messages and text scan of 448 blobs.
- Gitleaks 8.30.1 full-history scan: 191 commits, one finding (`generic-api-key`, reports/G0_MREH_WP1_POST_MERGE_VERIFICATION_2026-11-02.md, line 95), classified as a scientific SHA-256 digest false positive after historical line verification.
- No remote history rewrite performed. Owner prefers retaining the existing repository and proceeding with release preparation. Historical email exposure remains a residual privacy risk; local scan results do not certify remote PR refs, PDFs or server caches.
