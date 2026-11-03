# G0-MREH Mechanism Isolation WP4 — Implementation Handoff Plan

Date: 2026-11-03  
Status: `0.1.2-draft` execution contract under independent review; WP4 implementation is not authorized

## Objective and boundaries

WP4 will eventually implement a reproducible CPU float64 runner and
fail-closed logging around the already frozen WP1-WP3 interfaces. It must not
change NPSA mathematics, A/B/C interventions, dataset distributions,
optimization settings, evaluation checkpoints or statistical criteria.

Normative runner details are contract Sections 7.3-7.9. This handoff is an
engineering map only; if it conflicts with those sections, the contract wins.

This handoff creates no runner, branch, scientific manifest, checkpoint or
outcome. It does not authorize the Section 7.2 preflight, registered dataset
generation, any optimizer update on scientific data, or evaluation.

## Required existing interfaces

- WP1: episode/schema types, canonical UTF-8 JSON serialization, dataset and
  run/result provenance, acyclic SHA-256 envelopes and registered seeds.
- WP2: manifest/split/balance/overlap/shortcut validators, causal
  prefix-invariance, exact-store and encoder-version audits.
- WP3: `construct_registered_arms`, `audit_arm_bundle`, model/configuration
  fingerprints and `probe_arm_capacity`.
- Frozen model: `IntegratedNPSA` with fresh session-local KIA, two stage-local
  fast memories and scans, and ephemeral finite-round MREH.

The runner must consume these interfaces rather than duplicate or weaken
their checks.

## Proposed support modules

The names below are an engineering partition, not new architecture:

- `runner_config.py`: immutable registered configuration and provenance
  validation;
- `batch_stream.py`: exact raw-PCG64 rejection sampler, Fisher-Yates epochs,
  canonical `(600, 8)` schedule and digest from contract Section 7.3;
- `runner.py`: explicit run-state machine and one-step/evaluation orchestration;
- `logging.py`: canonical JSONL records, atomic artifact publication and
  detached digest envelopes;
- `checkpoint.py`: safe raw-tensor step-600 diagnostic checkpoint validation;
  no restoration or resume API;
- `preflight.py`: shape-only dummy workload interface for the separately
  authorized Section 7.2 feasibility gate;
- focused tests using synthetic, non-outcome-bearing fixtures only.

No module may expose an unrestricted training CLI. Any future entry point must
require reviewed manifest hashes and a separate execution authorization flag
that cannot be enabled by the WP4 unit tests.

## Runner state machine

The future runner should use explicit monotone states:

1. validate immutable environment, source commit and dataset/run digests;
2. validate the complete dataset through WP2 before model construction;
3. construct one paired seed initialization and independently cloned A/B/C
   arms through WP3, then rerun the intervention audit;
4. materialize and hash the Section 7.3 `(600, 8)` without-replacement epoch
   schedule for the seed and require all three arms to consume the same bytes;
5. evaluate initialization without changing parameters or persistent state;
6. for each step 1-600, create fresh episode-local state for every batch
   member, compute all 23 causal next-token transitions, verify finite
   loss/state/gradient values, then perform exactly one registered Adam update;
7. evaluate after steps 100, 200, 300, 400, 500 and 600 without mutating
   training state;
8. emit only the final step-600 diagnostic checkpoint and atomically finalize
   exact-schema artifacts and checksum envelopes in child-to-parent order.

Any invalid hash, non-finite value, state reuse, stale encoder version,
unexpected parameter/configuration change, incomplete batch, log mismatch or
step-count deviation transitions directly to a terminal failure. It must
record the seed, arm, step, exception and last valid hashes and must not repair
and continue under the same run identity. Same-run resume is absent by design;
an infrastructure restart also requires a new authorization and a complete
30-run restart from initialization.

## Causal execution and loss contract

- Every batch contains eight complete 24-token episodes.
- Each member receives an independent session ID, KIA store, zero stage fast
  memories and zero scan states.
- Parameters and the arm/seed/step/state-hash encoder version are immutable
  throughout each complete episode; the version advances only after the full
  batch and successful Adam update. Publication follows the absolute 8-token
  block clock.
- The loss is ordinary next-token cross-entropy for
  `logits[:, 0:23, :]` against `tokens[:, 1:24]`, covering all 23 transitions.
- The answer diagnostic reads the position-20 logit against token position 21
  and never changes the training objective.
- MREH starts from the final causal D=2 state, runs two synchronous rounds and
  applies the WP3 arm-specific late-fusion rule without feedback.

Tests must prove session isolation, current-block invisibility, answer-prefix
invariance, fixed parameters within an episode, state reset between steps and
evaluation non-interference.

## Logging and artifact integrity

The future implementation must produce immutable run provenance referencing
the single WP1 dataset-manifest digest. It should use canonical compact JSON
payloads and JSONL records with exactly one LF, while preserving the frozen
acyclic hierarchy:

```text
dataset manifest digest -> run-manifest digest
run digest + exact artifact bytes -> result/checksum-manifest digest
```

Self-digests remain outside their own payloads. Each artifact is written to a
temporary file, flushed, hashed over exact stored bytes and atomically
published only after validation. Existing artifacts with the same run ID are
never silently overwritten.

Contract Section 7.7 supplies exact `v1` keys, record order, run/result ID
derivation, finite float64 hexadecimal strings, timestamp isolation and the
safe little-endian raw-tensor checkpoint format. Pickle and `torch.load`
restoration are prohibited. The result manifest is the final parent; its
absence means the attempt is incomplete.

The minimum future records are environment/configuration provenance,
pre/post-intervention fingerprints, batch-stream digest, step loss and finite
checks, evaluation integer counts, answer losses and per-episode 23-transition
loss totals, checkpoints, failures and the top-level checksum manifest. An
arm-independent study ID must exist before arm construction so pre-arm failures
can be identified without inventing A/B/C run IDs. Logged values must
distinguish support-code tests, shape-only preflight and outcome-bearing
execution.

## Required dry-run and fault-injection tests

Use only hand-authored synthetic token tensors and dummy manifest identities:

- repeated construction produces identical schedule, logs and hashes;
- A/B/C receive byte-identical batch-index streams;
- 23-transition loss and position-20 answer diagnostics use the correct shift;
- prediction records recompute both answer and full-transition aggregate loss;
- every episode and optimizer step starts with fresh state;
- evaluation leaves parameters, optimizer and training stream unchanged;
- step/checkpoint order is exactly `0,100,200,300,400,500,600`;
- only checkpoint 600 is selectable;
- NaN/Inf in loss, states, gradients or parameters fails closed;
- stale encoder metadata, shared session state and corrupt exact records fail;
- truncated/duplicated/out-of-order JSONL, checksum mismatch, stale checkpoint,
  arm/config drift and partial atomic publication fail;
- crash and correctness failures are terminal, quarantine partial files and
  expose no resume/restoration API;
- tests assert that no registered scientific dataset can be generated or run.

The full repository suite, `git diff --check`, independent review and the
shape-only preflight remain separate mandatory gates.

## Normative ambiguity resolutions in `0.1.2-draft`

| Prior ambiguity | Frozen rule | Scientific status |
|---|---|---|
| Batch-index algorithm | SHA-256-derived dedicated PCG64 stream; exact raw rejection/Fisher-Yates; without-replacement epochs; 4,800 row-major indices | Can materially change optimization versus with-replacement sampling; independent scientific acceptance required |
| Encoder-version clock | arm/seed/completed-step/state-hash identity; step-0 before updates; advance only after full successful update | Integrity clarification; stale metadata is a stop failure |
| Resume/restart | no same-run resume; step-600 diagnostic checkpoint only; infrastructure restart means newly authorized whole-study restart | Prevents selective replacement; affects operational cost/attrition |
| Evaluation/reduction | batch 8; fixed domain and episode order; fixed 23-transition and answer reductions; integer counts; lowest-ID ties | Can affect float64 low bits and boundary metrics |
| Schemas/hashes | exact v1 fields/order, float64 hex, safe raw tensors, acyclic child-to-parent digests, atomic last-parent publication | Primarily representational and integrity-bearing |
| CPU/RNG profile | one-thread CPU float64 deterministic-error mode; isolated RNGs; preflight freezes one exact environment digest | Backend differences can affect low bits and optimization |

These decisions change no frozen model, data distribution, loss, budget or
statistical criterion. The batch schedule and numerical runtime choices are
not described as scientifically neutral and cannot be changed after outcomes.

## WP4 acceptance gates

WP4 support code can be recommended for merge only when:

- the `0.1.2-draft` execution contract is independently reviewed and merged;
- all existing 271 tests and new synthetic runner/fault tests pass;
- no registered dataset or scientific result is produced;
- the final runner is independently reviewed;
- outcome-bearing execution and preflight remain blocked pending their own
  explicit authorizations.

After WP4 support code is reviewed and merged, the shape-only preflight may be
separately authorized. Its fixed 72-hour, 16-GiB and 20-GiB ceilings gate
outcome-bearing generation/execution, not support-code merge. No preflight has
been run in this documentation task.

Current decision: the WP4 runner contract is under independent review. WP4
implementation, shape-only preflight and outcome-bearing execution each remain
pending separate GO decisions.

