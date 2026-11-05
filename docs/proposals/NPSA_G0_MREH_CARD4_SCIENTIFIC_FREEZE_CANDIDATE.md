# G0-MREH — Card 4 Scientific Freeze Candidate

**Status:** DECISION-READY CANDIDATE — **NOT ADOPTED — NOT ACTIVATED**  
**Date:** 2026-11-05  
**Active contract:** `0.1.3-draft` (unchanged)  
**Gate:** `kia_current_block_exact_record_encoder_version`  
**Posture:** Option 2 — independent of Decision Card A sample density  
**Interim C4:** RETAIN until a separate normative freeze GO  
**Production PASS / `0.1.4-draft` activation:** NO-GO under this document alone

Machine-checkable companion (also non-activated):

`src/npsa/experiments/mreh_isolation/card4_freeze_candidate.py`

---

## 0. Scope and non-claims

This candidate freezes a **structural** Card 4 evidence predicate for the
registered G0-MREH isolation reference under T-H1 assumptions A0–A3 and A5.

It does **not** claim:

- universal causality for arbitrary MREH graphs;
- complete future-token invariance;
- correctness of unobserved sessions;
- training correctness;
- MREH mechanism benefit;
- Card A sample completeness.

Observer software merged in PR #22 is diagnostic infrastructure only.
Provisional / synthetic PASS must never be reclassified as production PASS.

---

## 1. Recommended identity census (bounded, preregistered)

### 1.1 Cell axes

| Axis | Frozen values | Count |
|---|---|---|
| Arm | `A`, `B`, `C` | 3 |
| Paired seed | `REGISTERED_PAIRED_RUN_SEEDS` = `(101, 211, 307, 401, 503, 601, 701, 809, 907, 1009)` | 10 |
| Model state | reconstructible **step-0** (`u=000`) and sealed **step-600** checkpoint | 2 |
| Diagnostic session stratum | sealed **memorization projection** of train × `(LayoutTemplate × QueryFamily)` = `T0×direct`, `T0×composition`, `T1×direct`, `T1×composition` | 4 |
| Routing blocks per session | all absolute blocks for registered episode length 24 / block size 8 | 3 |

Structural cell keys are only these axes (plus selected `episode_id` /
`episode_sha256`). Study/run/encoder/commit/model-state/session bindings are
**envelope/DAG fields** (`Card4CellBinding`), not additional census axes.

**Maximum identity cells (block attestations) when all four strata are available:**

`3 × 10 × 2 × 4 × 3 = 720`

**Maximum session envelopes:**

`3 × 10 × 2 × 4 = 240`

If a required stratum is empty in the sealed memorization projection, that
stratum is **not** substituted. The realized census shrinks via
`card4_census_counts(available_strata=…)`; the 720-cell figure is therefore a
**conditional maximum**, not an unconditional claim.

### 1.2 Why this census (and what it is not)

- Covers every registered arm and paired seed, both reconstructible initial and
  sealed terminal states, and every registered layout/family stratum that
  exercises the KIA store publication clock on registered 24-token episodes.
- Uses the WP1 **memorization projection** (deterministic train-hash subset) as
  the structural diagnostic pool. Source episodes retain `split=train`; they are
  **not** relabeled as newly generated memorization episodes.
- Card 4 is a store/publication/encoder integrity gate, not a primary-domain
  mechanism outcome gate; `unseen_binding` / `heldout_composition` are **not**
  required Card 4 strata under this candidate.
- Is **independent of Card A**: it does not inherit Card A `k`, C2/C3 densification,
  or prefix-equality mutation audits.
- Does **not** prove integrity for unobserved sessions outside the selected
  episodes per `(arm, seed, state)`.

### 1.3 Deterministic episode selection (fixed before outcomes)

Inputs:

1. Sealed **`GeneratedEpisode`** train episodes (original `split=train`
   identities). Caller-supplied flat mappings are rejected.
2. Explicit sealed **`MemorizationSelection`**. Raw hash sequences are rejected.
   The selection must equal `select_memorization_episodes(train, per_family=…)`
   for the supplied sealed train set (deterministic lowest-hash projection).

Procedure (`select_card4_diagnostic_episodes`):

1. Require each train input to be a `GeneratedEpisode`; run
   `validate_episode_contract` (structure + recomputed hashes).
2. Reject any source episode whose `split != train`.
3. Reject any `memorization_selection` that is not exactly the sealed
   deterministic train projection at the declared `per_family` width; also reject
   family↔train mismatches, duplicates, and unbound hashes.
4. Project eligible episodes = train episodes whose `episode_sha256` is in the
   memorization selection.
5. For each stratum `(template_id, query_family)`:
   - filter the projection;
   - sort by `(episode_sha256 ascending, episode_id ascending)`;
   - select the first episode;
   - if empty: record missing stratum (no silent substitution).
6. Algorithm id: `card4-kia-exact-record-v1`.

Complete census requires all four strata. Incomplete projections yield a reduced
census or fail-closed selection depending on caller policy
(`allow_incomplete_strata`).

Selection must be sealed into the study evidence package **before** inspecting
scientific outcome metrics for mechanism isolation.

### 1.4 Expected blocks

For each selected episode with registered `EPISODE_LENGTH=24` and
`ROUTING_BLOCK_SIZE=8`, expected blocks are exactly:

`expected_block_indices = (0, 1, 2)`

Authoritative derivation is:

`tuple(block.chunk_id for block in IntegratedSessionTrace.blocks)`

A count-only helper such as `range(len(blocks))` is **non-authoritative** for
production/freeze binding. A caller-supplied list is authoritative **only**
when identical to that trace-derived tuple and bound into the serialized
evidence under `expected_block_indices` + digest
(`bind_expected_blocks_to_session_trace`).

### 1.5 Required artifact links per cell

| Artifact | Binding |
|---|---|
| Study / dataset manifest | `study_id`, `dataset_manifest_sha256` |
| Run / arm descriptors | `arm`, `paired_run_seed`, arm-manifest fingerprint |
| Model state | `model_state_sha256`; step-0 reconstructible from seed+arm; step-600 from sealed checkpoint |
| Encoder version | registered WP4 encoder clock string including seed/arm/step/state |
| Execution commit | `experiment_commit` |
| Session / episode | `session_id`, `episode_id`, `episode_sha256` |
| Observer evidence | sealed Card 4 envelope + block attestations |
| Encode observation side-artifact | see §2.2 (required for production-grade PASS) |
| Expected-block census | trace-bound `(0,1,2)` + digest |

Absent required link for an included cell ⇒ **MISSING** (unless a verified
violation yields **FAIL**).

---

## 2. Provenance binding and remaining caller-controlled fields

### 2.1 Required bound fields (future production writer)

| Field | Source of truth |
|---|---|
| `arm`, `paired_run_seed` | registered run manifest |
| `study_id`, run ids | study/result manifests |
| `model_state_sha256` | reconstructed step-0 or checkpoint tensor digest |
| Checkpoint identity | sealed step-600 checkpoint schema only |
| `session_id`, `episode_id`, `episode_sha256` | selected census + store/session |
| `encoder_version` | WP4 encoder clock at audited step |
| `experiment_commit` | registered execution commit |
| Observed block trace | `IntegratedSessionTrace` |
| Expected-block census | derived from that trace; must match `(0,1,2)` |
| Snapshot / exact-record digests | copy-sealed prepare payloads |
| Published store versions | `observe_publish` / published root |
| Encode-from-`pre_fusion` | identity bind `id(encode_input)==id(pre_fusion)` and ≠ fused; **serialized** content digest required (§2.2) |

### 2.2 In-memory vs serialized encode evidence (critical gap)

**Current PR #22 observer** proves encode-from-`pre_fusion` at runtime and exposes
`encode_input_digest` / tensor ids via `observed_encode_records()`, but the sealed
`Card4BlockAttestation` currently stores only the string `encode_source`.

**Freeze requirement for production-grade PASS:**

Each block attestation (or a digest-bound sibling artifact) **must** serialize:

- `encode_input_digest`
- `encode_input_is_pre_fusion`
- `encode_input_is_not_fused`
- optional non-secret tensor-id equality booleans (not raw process ids as sole proof)

Raw Python `id()` values are process-local and **not** reconstructible across
reruns; they may appear only as diagnostic aids. Reconstructible PASS proof is
the content digest + observed equality-to-pre_fusion flag recorded at encode time
and sealed into the artifact DAG.

Until that serialization lands, this freeze candidate remains
**implementation-incomplete for production PASS** even if the census is accepted.

### 2.3 Identity-verification semantics

`Card4CellBinding` separates:

1. **Schema/format validity** — nonempty typed fields / hex widths (constructor).
2. **Field presence** — `required_fields_present()`.
3. **Verified authority equality** — `verify_against_authority(Card4IdentityAuthority)`.

Nonempty `study_id` / `session_id` / `model_state_sha256` / `experiment_commit`
do **not** prove verified identity binding. Without authoritative sealed
manifest/checkpoint inputs, verification returns `INCOMPLETE`, never an
unconditional True “bound” claim. Candidate PASS classification requires
`VERIFIED_AGAINST_AUTHORITY` (synthetic diagnostic) or remains MISSING.

This candidate does **not** implement a complete production manifest verifier.

### 2.4 Still caller-controlled today (must not be trusted as sole proof)

| Field | Status |
|---|---|
| Observer constructor `arm` / `paired_run_seed` / `model_state_sha256` / `study_id` | Optional; null if absent — must be filled from manifests for production |
| `expected_block_indices` argument | Must be trace-bound via chunk_id sequence; unbound caller lists and count-only `range(n)` helpers are non-authoritative |
| `production_eligibility_authorized` Boolean | **Non-authoritative**; cannot grant production PASS while `CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE` is false |
| Third-party `BlockEvidenceObserver` implementations | Not automatically noninterfering |
| Provisional `synthetic_fixture=True` PASS | Diagnostic only; never production |

---

## 3. Machine-checkable PASS / FAIL / MISSING

Precedence: **FAIL ≻ MISSING ≻ PASS**.

### 3.1 FAIL

Any **verified** violation on an included cell, including:

- encode/publish without prepare; publish without encode; duplicate/overwrite events;
- `chunk_id != block_index`; session/encoder/block identity disagreement when
  artifacts are present and disagree (`IdentityVerificationState.MISMATCH`);
- prepare snapshot not prefix `{0..c-1}`; current/future ids in shortlist/selected;
- exact-record corruption / **digest mismatch** against sealed bytes;
- published store version ≠ `block_index + 1` or ≠ prepare version + 1;
- encode input not bound to pre_fusion / aliased to fused (when encode evidence exists);
- expected-block census disagrees with executed session trace.

Absent sealed bytes are **not** FAIL via digest mismatch; they are MISSING.

### 3.2 MISSING

No verified violation, but required evidence absent/incomplete for an included
identity cell, including:

- missing stratum episode in the memorization projection;
- missing step-0 reconstruction proof or step-600 checkpoint;
- missing observer envelope / block attestation / encode side-artifact;
- incomplete `PREPARE→ENCODE→PUBLISH` chain when treated as absent evidence for a
  required cell (writer must not confuse this with a verified protocol FAIL once
  production packaging distinguishes “never observed” from “observed illegally”);
- missing or **incomplete** (unverified) manifest/commit/encoder/model-state/session
  bindings;
- production-path cells under the inactive candidate
  (`CARD4_NORMATIVE_PRODUCTION_PASS_ACTIVE=false`), even if a caller Boolean claims
  eligibility.

### 3.3 PASS

**Synthetic diagnostic PASS** may be returned only when all structural checks pass,
encode evidence is serialized, and identity verification is
`VERIFIED_AGAINST_AUTHORITY`, with `synthetic_fixture=true`.

**Production PASS** is **unreachable** in this candidate module. It would require,
in a future separate GO:

1. Every census cell present with complete sealed evidence;
2. All FAIL checks negative;
3. Digests reconstruct from sealed bytes;
4. Encode-from-pre_fusion proof serialized per §2.2;
5. Expected blocks trace-bound;
6. Normative schema activation **and** a verified authority path — **not** a freely
   supplied Boolean.

### 3.4 Section 9 integration

- Gate remains the 4th WP5 `CORRECTNESS_GATES` entry.
- Production `CorrectnessEvidence` PASS stays blocked until a normative production
  artifact schema + eligibility GO.
- Provisional / observer synthetic PASS must map to diagnostic fixtures only and
  must not fill WP5 production PASS slots.
- Prospective `0.1.4-draft` envelopes may later host the sealed artifacts; this
  candidate does **not** activate `0.1.4-draft`.

---

## 4. Resource / cost implications

| Item | Estimate |
|---|---|
| Session forwards | ≤240 (3×10×2×4) when all four strata are available |
| Block attestations | ≤720 (conditional maximum) |
| Step-0 cost | seed→arm reconstruct + forward; no checkpoint file |
| Step-600 cost | load sealed checkpoint + forward |
| CPU feasibility | Modest for a dedicated diagnostic pass; far smaller than Card A C2/C3 densified audits |
| Engineering before production PASS | serialize encode observation; bind manifests; WP5 eligibility wiring; normative schema activation GO |

---

## 5. Remaining engineering before a normative freeze GO can authorize PASS

1. Serialize encode-from-pre_fusion observation digests into sealed artifacts.
2. Writer path that binds observer output to registered study/run/checkpoint manifests.
3. Deterministic census materialization from sealed train episodes + memorization
   selection manifests (selection helper already proposed in code companion).
4. Production evidence schema placement (active `0.1.3` erratum or future `0.1.4` — separate activation GO).
5. WP5 production PASS eligibility unlock — separate GO; firewall remains closed here.

---

## 6. GO / NO-GO for a separate normative freeze authorization

| Question | Recommendation |
|---|---|
| Adopt this **census + predicate text** as the Card 4 freeze candidate? | **GO-candidate** — concrete, Option-2-independent, reconstructible |
| Activate production PASS now? | **NO-GO** |
| Activate `0.1.4-draft` now? | **NO-GO** |
| Proceed to WP6 / CPU preflight now? | **NO-GO** until encode serialization + manifest-bound writer exist and a freeze GO lands |
| Merge this proposal as active contract text? | **NO-GO** without an explicit normative freeze authorization |

**Smallest next authorization:** accept or amend this census/predicate as the
frozen Card 4 scientific target, then authorize encode-side-artifact +
manifest-bound writer engineering — still without production PASS.
