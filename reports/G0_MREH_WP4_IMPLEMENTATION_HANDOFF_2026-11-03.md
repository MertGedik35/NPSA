# G0-MREH Mechanism Isolation WP4 — Implementation Handoff Plan

Date: 2026-11-03  
Status: planning only; WP4 implementation is not authorized

## Objective and boundaries

WP4 will eventually implement a reproducible CPU float64 runner and
fail-closed logging around the already frozen WP1-WP3 interfaces. It must not
change NPSA mathematics, A/B/C interventions, dataset distributions,
optimization settings, evaluation checkpoints or statistical criteria.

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
- `batch_stream.py`: materialized paired batch-index schedule after its exact
  normative algorithm is frozen;
- `runner.py`: explicit run-state machine and one-step/evaluation orchestration;
- `logging.py`: canonical JSONL records, atomic artifact publication and
  detached digest envelopes;
- `checkpoint.py`: fail-closed checkpoint validation after restart semantics
  are frozen;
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
4. materialize and hash one `(600, 8)` batch-index stream for the seed and
   require all three arms to consume the same indices in the same order;
5. evaluate initialization without changing parameters or persistent state;
6. for each step 1-600, create fresh episode-local state for every batch
   member, compute all 23 causal next-token transitions, verify finite
   loss/state/gradient values, then perform exactly one registered Adam update;
7. evaluate after steps 100, 200, 300, 400, 500 and 600 without mutating
   training state;
8. select only the final step-600 checkpoint and atomically finalize artifacts
   and checksum envelopes.

Any invalid hash, non-finite value, state reuse, stale encoder version,
unexpected parameter/configuration change, incomplete batch, log mismatch or
step-count deviation transitions directly to a terminal failure. It must
record the seed, arm, step, exception and last valid hashes and must not repair
and continue under the same run identity.

## Causal execution and loss contract

- Every batch contains eight complete 24-token episodes.
- Each member receives an independent session ID, KIA store, zero stage fast
  memories and zero scan states.
- Parameters and encoder version are immutable throughout each complete
  episode; publication follows the absolute 8-token block clock.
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

The minimum future records are environment/configuration provenance,
pre/post-intervention fingerprints, batch-stream digest, step loss and finite
checks, evaluation integer counts and answer losses, checkpoints, failures and
the top-level checksum manifest. Logged values must distinguish support-code
tests, shape-only preflight and outcome-bearing execution.

## Required dry-run and fault-injection tests

Use only hand-authored synthetic token tensors and dummy manifest identities:

- repeated construction produces identical schedule, logs and hashes;
- A/B/C receive byte-identical batch-index streams;
- 23-transition loss and position-20 answer diagnostics use the correct shift;
- every episode and optimizer step starts with fresh state;
- evaluation leaves parameters, optimizer and training stream unchanged;
- step/checkpoint order is exactly `0,100,200,300,400,500,600`;
- only checkpoint 600 is selectable;
- NaN/Inf in loss, states, gradients or parameters fails closed;
- stale encoder metadata, shared session state and corrupt exact records fail;
- truncated/duplicated/out-of-order JSONL, checksum mismatch, stale checkpoint,
  arm/config drift and partial atomic publication fail;
- interruption/restart behavior matches the future frozen rule;
- tests assert that no registered scientific dataset can be generated or run.

The full repository suite, `git diff --check`, independent review and the
shape-only preflight remain separate mandatory gates.

## Implementation ambiguities requiring resolution

The frozen documents define the scientific design but do not yet uniquely
determine several byte- and execution-level runner choices. WP4 coding should
not silently choose among them:

1. **Batch-index algorithm:** the seed and shared stream are fixed, but the
   PRNG, with/without-replacement rule, shuffle/epoch behavior and exact index
   materialization algorithm are not specified.
2. **Encoder-version clock:** parameters must be fixed within an episode, but
   the exact version identifier and its advancement relative to step-0
   evaluation, optimizer update and later evaluation are undefined.
3. **Resume/restart policy:** the contract prohibits selective reruns but does
   not say whether a failed run may resume, which atomic boundary is valid, or
   which model/optimizer/RNG/log states a checkpoint must bind. The safest
   current behavior is fail-and-stop; resume must remain disabled until this
   is frozen.
4. **Batch/evaluation numerical order:** evaluation domains are fixed at 512
   episodes, but evaluation batch size, episode order and loss reduction order
   are not explicitly frozen. These can alter float64 low bits and artifact
   bytes.
5. **Result schemas:** required artifact names are listed, but exact JSONL field
   sets, field versions, float encoding, timestamps, run/result ID derivation
   and checkpoint serialization format are not bindingly defined.
6. **Execution determinism:** the preflight fixes one CPU thread, but the
   confirmatory run's thread count and complete PyTorch deterministic-settings
   profile are not stated.

These are engineering reproducibility blockers, not invitations to change the
scientific hypotheses. A minimal, independently reviewed contract/card
clarification should freeze them before WP4 implementation begins.

## WP4 acceptance gates

WP4 support code can be recommended for merge only when:

- every ambiguity above has a single reviewed answer;
- all existing 271 tests and new synthetic runner/fault tests pass;
- no registered dataset or scientific result is produced;
- the final runner is independently reviewed;
- the separately authorized shape-only CPU float64 preflight passes the
  72-hour, 16-GiB and 20-GiB ceilings;
- outcome-bearing execution remains blocked until a further explicit GO.

Current decision: WP4 implementation is pending separate GO and the listed
runner-contract clarifications.

