# G0-MREH Mechanism Isolation — Production Evidence Design Post-Merge Verification

Date: 2026-11-04  
Repository: `MertGedik35/NPSA`  
Pull request: <https://github.com/MertGedik35/NPSA/pull/14>  
Reviewed PR HEAD: `4b93902472fbac821166f5b42d323c8ce54a7b2f`  
Squash merge commit: `45920a6fc17235ccb58d603f647e56f8ffcd7a5e`  
Squash merge placed on `main` at: `45920a6fc17235ccb58d603f647e56f8ffcd7a5e`  
Expected pre-merge baseline `main`: `a130361db97faeb3174b7b6642762b323d479c1b`  
Active normative contract: `0.1.3-draft` (unchanged)

This report is a documentation-only post-merge record. Its containing commit is
intentionally distinct from the squash merge commit above. After this file is
committed, the resulting report-commit SHA is the final handoff `main` SHA and
must not be confused with the squash commit.

## Scope and decision

PR #14 was squash-merged only after confirming:

- OPEN, non-draft, `MERGEABLE` / `CLEAN`
- exact reviewed HEAD `4b93902`
- base `main` `a130361`
- diff changes **only**
  `docs/proposals/G0_MREH_PRODUCTION_EVIDENCE_AND_DATASET_BINDING_CONTRACT_DESIGN_0_1_4.md`
- active `0.1.3-draft` contract file and all Python/source trees untouched by the PR
- digest DAG remains acyclic (attestation does not embed registry digests)
- payload identity `SHA256(J(payload))` separated from optional `file_sha256`
- attestation uniqueness requires authoritative first-accept publication registry
- Section 13.2 normative-freeze blockers remain explicitly unresolved in the proposal
- `git diff --check` clean on `origin/main...HEAD`
- no GitHub review-comment threads (`0` review comments; `0` submitted reviews)

Scoped decision: **PRODUCTION EVIDENCE / DATASET-BINDING DESIGN PROPOSAL MERGED
(DOCUMENTATION ONLY)**.

This is not activation of `0.1.4-draft`, not production-validator authorization,
and not evidence of MREH mechanism benefit.

## Pre-merge gate evidence

| Gate | Result |
|---|---|
| PR open / non-draft / mergeable | PASS (`OPEN`, `isDraft=false`, `MERGEABLE`, `CLEAN`) |
| Reviewed HEAD | PASS `4b93902472fbac821166f5b42d323c8ce54a7b2f` |
| Baseline main | PASS `a130361db97faeb3174b7b6642762b323d479c1b` |
| Documentation-only file set | PASS (1 file under `docs/proposals/`) |
| Active contract unchanged by PR | PASS (`docs/spec/...CONTRACT.md` not in diff; `CONTRACT_VERSION = "0.1.3-draft"`) |
| Acyclic DAG / attestation↛registry | PASS (proposal §§3.3.2 rule 8, 5.1–5.2) |
| Payload vs file digests | PASS (proposal §§3.3.2, 4) |
| Registry uniqueness authority | PASS (proposal §3.3.4) |
| §13.2 freeze blockers open | PASS (proposal §13.2 B items 1,3,4,8,10,14 and validator items) |
| Unresolved PR review threads | PASS (`0` inline review comments) |
| `git diff --check` | PASS |

## Review evidence and limitations

| Review source | Scope / status |
|---|---|
| Cursor Task methodology reviews (recorded in proposal §§16.1–16.4) | ACCEPT WITH FIXES; actionable corrections incorporated before merge |
| GitHub Codex on PR #14 | **FAILED** (usage limits) on early commit `3b0449f`; **not** a completed review and **not** approval |
| GitHub Actions / status checks | none reported on the PR branch (`0` check-runs) |
| GitHub `reviewDecision` | empty (no approving review required/recorded) |

Do not interpret AI-assisted design review as independent human scientific peer
review. Do not claim Codex approved PR #14.

## Merge record

- Squash-merge performed for PR #14 only.
- Squash SHA: `45920a6fc17235ccb58d603f647e56f8ffcd7a5e`
- PR #14 state after merge: **MERGED**
- Local `main` fast-forwarded to `origin/main` at the squash SHA
- Worktree clean after sync (before this report file)

## Post-merge tree verification

On squash commit `45920a6`:

- Proposal present at
  `docs/proposals/G0_MREH_PRODUCTION_EVIDENCE_AND_DATASET_BINDING_CONTRACT_DESIGN_0_1_4.md`
- Active contract header remains `Contract version: 0.1.3-draft`
- `src/npsa/experiments/mreh_isolation/runner_config.py` retains
  `CONTRACT_VERSION = "0.1.3-draft"`
- `git diff a130361..45920a6 --name-only` lists only the proposal file
- No Python source, mathematical operator, dataset generator, arm definition,
  optimizer, budget, seed list or statistical threshold changed by the merge

## Verification environment

- Windows 11 `10.0.26200`
- Python `3.13.5` (`.venv`)
- NumPy `2.5.4`
- PyTorch `2.15.0+cpu`
- pytest `9.2.0`
- Device/dtype reference: CPU / `torch.float64`

Commands:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
git status --short
```

### Post-merge on squash commit `45920a6`

- **360 passed, 0 failed, 0 skipped** in 231.35s
- `compileall` clean
- local `main` and `origin/main` identical at `45920a6` before this report commit
- working tree clean except this documentation report file before its commit

Passing software tests verifies that the documentation-only merge did not disturb
the existing WP1–WP5 software tree. It does not demonstrate MREH mechanism benefit.

## Explicit non-execution confirmation

No `0.1.4-draft` activation, production-validator implementation, Section 7.2 CPU
preflight, outcome-bearing dataset generation, model training, scientific
evaluation, actual-result analysis, WP6 work, G1/PRE work, architecture expansion
or performance optimization was executed by this merge process.

## Remaining normative-freeze blockers (from proposal §13.2 B)

These remain explicitly unresolved and are **not** resolved by merging the
proposal:

1. Episode store layout (single JSONL per split vs sharded).
2. Minimum causal/prefix audit sample coverage for production PASS.
3. Study-wide gate `environment_sha256` embed vs bundle-only inherit.
4. Memorization source `split=train` vs prediction `split=memorization` freeze text.
5. Source-line → evaluation `episode_id` mapping vs generator assignment.
6. Production `validator.source_commit` pin (proposal A#14; freeze before `0.1.4`).
7. Complete twelve Section 9 verifier cards (implementation-gated; soft freeze annex).
8. Atomic WP5 digest-slot cutover tests (implementation-gated).
9. Publication-registry operational trust / ACL assumptions for normative freeze.

## Milestone decisions

| Milestone | Status |
|---|---|
| WP1–WP5 | MERGED AND VERIFIED |
| Production evidence / episode-binding **design proposal** (PR #14) | MERGED (docs only) |
| Active contract `0.1.3-draft` | UNCHANGED |
| Normative `0.1.4-draft` activation | NOT AUTHORIZED |
| Production validators | NOT AUTHORIZED |
| WP6 | NOT AUTHORIZED |
| Section 7.2 CPU preflight | NOT AUTHORIZED |
| Outcome-bearing data generation | NO-GO |
| Scientific training/evaluation/analysis | NO-GO |
| G1/PRE and optimization | NO-GO |

## Next-stage handoff — prioritized `0.1.4-draft` freeze decision register

Handoff only. Do **not** activate `0.1.4-draft` under this report.

Recommended normative wording below uses existing repository evidence. Items
marked **OPEN-SCIENTIFIC** must not be silently invented.

| Priority | Topic | Repo evidence | Classification | Recommended freeze wording (prospective) |
|---|---|---|---|---|
| 1 | Episode storage layout | WP1 `serialization.py` emits canonical JSONL episode lines; manifests consume sealed digests | Engineering | Freeze registered production layout as **one JSONL file per split** under `dataset/episodes/{split}.jsonl`, each line `serialize_episode` output. Sharding deferred unless a later erratum justifies it. |
| 2 | Episode ID mapping | Contract §5.4: IDs assigned before entity sampling; `memorization` keeps train `episode_id`; manifests key `(split, episode_id)` | Mostly frozen already | Binding records cite `source_line_index` into the split JSONL and preserve generator `episode_id`. Domain projection orders records by ascending `episode_id`. Do not renumber memorization IDs. |
| 3 | Memorization split semantics | Contract §5/§6; WP5 binding match on `(episode_id, episode_sha256, target)`; predictions use `split=memorization` | Ready to freeze | Identity match is `(episode_id, episode_sha256, target)` only. Binding source `split=train`; prediction `split=memorization`. Dual-family WP1 `MemorizationSelection` lists are authoritative. |
| 4 | Study-wide environment identity | WP4 result/run already carry `environment_sha256`; proposal requires bundle↔result equality | Ready to freeze (pick one) | **Recommended:** require `environment_sha256` in **every** gate artifact payload (study-wide and per-run) equal to `result_manifest.environment_sha256`. Avoid “recommended/optional” wording. |
| 5 | Validator commit pin | Study/run already bind `experiment_commit` | Ready to freeze | Production gate `validator.source_commit` must equal study `experiment_commit` (or a frozen allowlist entry with tree-byte proof). |
| 6 | Publication-registry trust | Proposal §3.3.4; `ExecutionAuthorization` already exists | Operational freeze | Normative text must state: uniqueness is first-accept registry by `study_id\|result_manifest_sha256`; write capability is ACL under the authorization **record**, not digest possession; missing registry ⇒ no production PASS; attestation must not embed registry digests. |
| 7 | Atomic WP5 digest-slot cutover | WP5 still equates two gate digests to binding/result digests for synthetic paths | Implementation + freeze note | `0.1.4-draft` must supersede those equalities for `synthetic_fixture=false` atomically; synthetic path retains old convention only while flagged synthetic. |
| 8 | Causal/prefix audit minimum coverage | Gate exists; `audit_integrated_causality` tests use fixtures; contract does not freeze production sample density | **OPEN-SCIENTIFIC** | Do not invent a count in the design merge. Freeze separately: either one sealed episode per registered template/layout, or a denser registered sample set, with explicit FAIL/MISSING semantics. |
| 9 | Twelve Section 9 verifier cards | `CORRECTNESS_GATES` tuple in `analysis_schema.py` (12 gates) | Annex before validators | Publish cards `(inputs, module, symbol, source_commit, accept predicate, result keys)` for all twelve; priority order already in the proposal §7. |

### Recommended next normative design task

Separate authorization to draft **`0.1.4-draft` provenance/evidence erratum text**
that:

1. Adopts the proposal schemas with the freeze choices above (items 1–7).
2. Leaves item 8 open until an explicit scientific sample-coverage decision.
3. Attaches verifier-card annex progress for item 9 without enabling scientific runs.
4. Does **not** implement production validators or WP6 in the same GO.

Proposal acceptance and software-test success are not evidence of MREH mechanism
benefit.
