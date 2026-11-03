# G0-MREH Mechanism Isolation — WP4 Support-Code Implementation Report

Date: 2026-11-03
Branch: `codex/g0-mreh-isolation-wp4`
Baseline `main`: `ea43b18210929f791db62b0e4dc020b7d7d461cb`
Normative contract: `0.1.2-draft`

## Scope

This milestone implements deterministic WP4 support infrastructure only. It does
not generate registered outcome-bearing datasets, execute the Section 7.2 timed
preflight, run the registered 600-step study, perform scientific evaluation, or
authorize WP5, WP6, G1, or performance optimization.

There is deliberately no production experiment CLI, resumable training loop, or
bulk registered-dataset entry point in this change.

## Implemented modules

| Module | Responsibility |
|---|---|
| `artifact_validation.py` | Strict canonical JSON/JSONL parsing, duplicate-key and non-canonical-byte rejection, path and digest validation, atomic no-clobber directory publication, quarantine on failure, and identity-bound quarantine inventories. |
| `batch_stream.py` | Domain-separated SHA-256 seed derivation, PCG64 raw draws, unbiased rejection sampling, explicit Fisher–Yates shuffling, and exact 4,800-index schedule artifacts. |
| `runner_config.py` | Frozen constants, execution authorization boundaries, identifier derivation, strict run/environment configuration, and encoder-version clock. |
| `runner_logging.py` | Exact prediction, metric, and failure schemas; canonical serialization; single-run identity and encoder-clock continuity; independent loss and accuracy reconstruction. |
| `checkpoint.py` | Diagnostic step-600 checkpoint schema, deterministic tensor paths, bundle-metadata coherence, and safe raw-tensor validation without pickle, `torch.load`, restore, or resume behavior. |
| `runner.py` | Monotone runner lifecycle, synthetic-only batch/evaluation executor, exact CPU-float64 next-token and answer losses, one-update test path, evaluation isolation, and stale-store checks. |
| `result_manifest.py` | Acyclic top-level result manifest construction and strict successful/terminal-failure completeness validation. |
| `runner_manifests.py` | Self-digested environment and A/B/C arm manifests with exact WP3 model/optimizer configuration, registered seed ordering and outcome-field rejection. |

## Contract-to-code compliance matrix

| Contract section | Implemented evidence |
|---|---|
| 6.4 artifact identity and hashes | Canonical UTF-8 JSON/JSONL, sibling self-digests, child-to-parent acyclic references, strict SHA-256 verification, and atomic final-manifest-last publication. |
| 7.3 batch stream | Exact SHA-256-derived PCG64 raw-draw stream, rejection limit, descending Fisher–Yates, two complete 2,048-item epochs plus 704 unique third-epoch exposures, identical schedules for A/B/C within a seed. |
| 7.4 encoder clock | Monotone version object; version advances only after a complete successful optimizer update; stale pre-update stores are rejected. |
| 7.5 CPU float64 execution | Strict registered runtime profile and one-thread environment validation; synthetic executor uses CPU float64 and does not claim cross-machine bit identity. |
| 7.6 evaluation isolation | No optimizer update during evaluation; model, optimizer, Python, NumPy, and Torch RNG state preservation is verified; deterministic lowest-token argmax. |
| 7.7 numerical reductions | Position-ordered float64 sums, 23-transition full loss, answer-position loss, integer accuracy counts, and independent reconstruction checks. |
| 7.8 artifacts and failure handling | Strict schemas, fail-closed parsing, no-clobber atomic publication, quarantine, terminal failure record, complete missing-run accounting, and no resume API. |
| 7.9 diagnostic checkpoint | Step-600-only diagnostic raw tensor files, allowlisted roles/dtypes, containment, exact file set/size/hash validation before tensor allocation, no executable deserialization. |

## Deterministic reference evidence

The WP4 tests fix the following independent reference vectors:

- batch seed for paired seed 101: `6548317713194260765`;
- schedule payload digest for paired seed 101:
  `9229d9c8553befb20d32c5f35b381b6a3111341257830bf520400490c2316298`;
- serialized schedule bytes SHA-256:
  `f2424e5497ff5cb93358d6298d70b30f556e4008e93bba8b9785490b0c8cc51c`;
- first batch: `(627, 899, 931, 490, 2035, 1144, 199, 1333)`;
- raw-draw rejection fixture: `2^64 - 1` is rejected for modulus 10 and
  the next draw `23` maps to `3`;
- Fisher–Yates swap fixture `(0, 0, 0)` transforms `(0, 1, 2, 3)` into
  `(1, 2, 3, 0)`.

All ten registered paired seeds produce distinct deterministic schedules. For a
given paired seed, the schedule artifact is byte-identical across arms A, B, and
C.

## Verification

Environment:

- Python `3.13.5`
- pytest `9.2.0`
- PyTorch `2.15.0+cpu`
- NumPy `2.5.4`
- Windows `11` (`10.0.26200`)

Commands and actual results:

```powershell
.\.venv\Scripts\python.exe -m pytest -q --disable-warnings tests/test_mreh_isolation_artifact_publication.py tests/test_mreh_isolation_batch_stream.py tests/test_mreh_isolation_checkpoint.py tests/test_mreh_isolation_result_manifest.py tests/test_mreh_isolation_runner.py tests/test_mreh_isolation_runner_config.py tests/test_mreh_isolation_runner_logging.py tests/test_mreh_isolation_runner_manifests.py
# 55 passed, 1 warning in 18.93s

.\.venv\Scripts\python.exe -m pytest -ra
# 326 passed, 1 warning in 57.73s

.\.venv\Scripts\python.exe -m compileall -q src tests
# exit 0

git diff --check
# exit 0
```

The warning is a sandbox-local `PytestCacheWarning` caused by Windows denying
creation of `.pytest_cache`; it is not a test skip or scientific result.

## PR review corrections

Independent Codex passes over the initial PR heads, beginning with commit
`d62bd633517b03eaba51483929b3da02ba2825b5`, identified four P1 and fifteen P2
fail-closed gaps. The branch now:

- parses every metric encoder version as the registered seed/arm/step/state-hash
  identity, verifies adjacent update continuity, and binds checkpoint
  evaluations to the post-update state;
- rejects any metric stream that mixes run, result, paired seed, or arm;
- rejects a non-finite value anywhere in the full evaluation logit tensor,
  including the final position outside the 23-transition loss slice.
- regenerates the complete normatively specified PCG64/Fisher–Yates schedule
  from the paired seed and rejects a structurally valid, self-consistent digest
  whose actual batch order differs.
- binds diagnostic checkpoint encoder metadata to seed, arm, step 600 and the
  exact declared model-state SHA-256;
- recomputes the study identity from dataset, authorization and experiment
  commit instead of trusting a prefix-only caller value;
- validates prediction encoder steps, enforces one version per checkpoint, and
  provides exact prediction-to-evaluation-metric identity/version/loss binding.
- preserves the exact `(episode_id, episode_sha256, target)` mapping across all
  seven evaluation checkpoints;
- binds every result-manifest schedule descriptor to the normatively regenerated
  seed-specific schedule digest, rejecting repeated or substituted digests.
- reserves each publication identity before staging and retains that reservation
  after interruption, preventing forbidden same-run retries;
- binds every train-step batch-row digest to the exact seed-derived normative
  schedule row and step;
- accepts bounded empty exception messages so terminal interruption evidence can
  faithfully represent exceptions whose string form is empty.
- quarantines populated staging evidence for `KeyboardInterrupt` and
  `SystemExit` as well as ordinary exceptions, while preserving the terminal
  reservation and re-raising the original process-control exception;
- rejects any top-level result manifest that reuses a `run_id` or `result_id`
  across different seed/arm descriptors.
- validates the arm manifest's nested model and Adam configurations against the
  exact outcome-free WP3 definitions;
- requires terminal manifests with completed runs to retain the environment,
  arm and corresponding seed-schedule dependencies;
- persists a canonical, publication-identity-bound inventory of quarantined
  relative paths, byte counts and SHA-256 values and exposes its digest on the
  re-raised terminal exception;
- rejects non-CPU or non-float64 model/logit execution before registered loss or
  evaluation calculations.
- requires every A/B/C arm descriptor to match the registered intervention,
  exact WP3 node/edge configuration and frozen capacity counts, preventing
  substituted graphs or outcome-bearing nested graph metadata.

Focused regressions reproduce each prior acceptance path and require rejection.
A fresh independent review is required on the correction commit before merge.

## Limitations and authorization state

- The support code has only been exercised with hand-authored synthetic fixtures.
- The registered outcome-bearing dataset and all scientific results remain
  ungenerated.
- CPU float64 and one-thread execution constrain the registered environment but
  do not establish bitwise portability across arbitrary hardware, OS, Python,
  NumPy, BLAS, or PyTorch builds.
- The diagnostic checkpoint is intentionally non-resumable.
- Passing these tests establishes contract-level infrastructure correctness, not
  MREH mechanism benefit, model quality, or statistical acceptance.

Scoped implementation status: **WP4 SUPPORT CODE VERIFIED LOCALLY; PR REVIEW AND
MERGE REMAIN SEPARATE GATES.**
