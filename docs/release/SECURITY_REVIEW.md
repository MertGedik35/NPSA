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

## Extended connector audit — 22 December 2026

See the dated [pre-public audit](PRE_PUBLIC_AUDIT_2026-12-22.md) for full counts and scope. All 36 listed branch tips, 231 distinct reachable commits and 202 distinct commit trees were inventoried. All 35 known PR heads were in the reachable branch history; no tag refs were returned. 521 distinct text blobs and 12 binary blobs were covered by selected scans. All 296 issue/review comments and 42 issue/PR bodies were scanned for selected patterns. No selected credential-pattern matches were reported in inspected file text; this does not constitute secret absence certification. PDF and image checks are recorded in the publication index and audit.

**Historical identity exposure remains unresolved.** At least one non-noreply author/committer email is present in 194 commits and an email-shaped string in 67 commit messages. The exact identifiers are intentionally not reproduced here. These counts are not a classification of individual addresses. No remote history rewrite, credential rotation or deletion occurred. Private visibility must remain until the owner resolves or explicitly accepts this exposure and confirms the residual review limits. The separate prior sanitized mirror is not the current remote.

## Owner decision — 22 December 2026

The owner explicitly indicated that historical email exposure is not a concern and accepts retaining the existing repository history on this basis. No history rewrite or deletion is planned for that reason. The decision concerns the previously reported exposure; it does not establish consent for other people's personal data, eliminate the residual risk, certify all inaccessible surfaces or authorize changing visibility. Any independently identified third-party privacy issue must still be resolved. The historical counts above remain unchanged.
