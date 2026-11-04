# NPSA G0-MREH 0.1.4-draft — Production Provenance and Evidence Normative Erratum

**Status:** **PROSPECTIVE — NOT ACTIVE — SCIENTIFIC FREEZE INCOMPLETE**
**Document ID:** `npsa-g0-mreh-0.1.4-draft-provenance-evidence-erratum-2026-11-04`
**Baseline `main`:** `6f58fe855226a08a70641a96bc2e677baa734b96`
**Active normative contract (unchanged; remains sole active version):** `0.1.3-draft`
**Prospective version (not activated by this document):** `0.1.4-draft`
**Design source (merged PR #14):**
`docs/proposals/G0_MREH_PRODUCTION_EVIDENCE_AND_DATASET_BINDING_CONTRACT_DESIGN_0_1_4.md`
**Post-merge decision register:**
`reports/G0_MREH_PRODUCTION_EVIDENCE_DESIGN_POST_MERGE_VERIFICATION_2026-11-04.md`
**Authorization:** SCOPED GO — prospective normative text drafting and review only.
No activation of `0.1.4-draft`, no `CONTRACT_VERSION` change, no validators, no
scientific execution, no merge of this draft PR under this authorization.

This document is **not** the active contract. It is a reviewable erratum draft
suitable for a later, separately authorized normative adoption. It carries
forward the merged PR #14 schemas without silently changing their meaning.
Section 8 statistical procedures and Section 9 scientific predicates of
`0.1.3-draft` are preserved bit-for-bit.

**Scientific freeze incomplete:** the minimum production coverage for causal /
prefix-invariance audits remains **OPEN-SCIENTIFIC** (Decision Card A). No
production PASS may depend on that unresolved criterion.

This draft is not evidence of MREH mechanism benefit.

---

## 0. Normative intent of prospective `0.1.4-draft`

If and only if separately authorized and activated, `0.1.4-draft` shall be a
**provenance/evidence erratum** that:

1. Adds reconstructive production schemas for dataset episode binding, Section 9
   gate evidence, evidence bundle, verification attestation, and publication
   registry.
2. Leaves Section 8 inferential rules and Section 9 scientific predicates of
   `0.1.3-draft` unchanged.
3. Changes study/run identity generation via `contract_version` already included
   in `build_study_id` (no silent reinterpretation of `0.1.3-draft` studies).
4. Does **not** change G0 equations, arms A/B/C, budgets, seeds, contrasts,
   dataset distribution rules, or stop conditions.

Until activation, loaders and `CONTRACT_VERSION` remain on `0.1.3-draft`.

---

## 1. Shared encoding and digest identities

Normative (prospective), identical meaning to PR #14 §§3.0, 3.3.2, 4:

| Symbol | Definition |
|---|---|
| `J(x)` | UTF-8 JSON, sorted object keys, compact separators, decimal integers, no insignificant whitespace, **no trailing LF** (`0.1.3-draft` §6.4) |
| Stored envelope file | `J({"<name>_sha256": identity, "payload": payload}) \|\| LF` (exactly one LF) |
| **Payload identity** | `identity = SHA256(J(payload))`; must equal envelope sibling digest |
| **File digest** | optional field named exactly `file_sha256 = SHA256(exact stored bytes)`; never substitutes for payload identity |
| Digests | lowercase hex SHA-256 |

**Rule:** field name `sha256` / `*_sha256` naming a binding, gate, bundle,
attestation, or registry **artifact identity** means payload identity unless
the field is explicitly `file_sha256` or an existing WP1/WP4 exact-byte child
digest (checksum artifact paths, episode line digests, split `file_sha256`).

---

## 2. Prospective artifact schemas (carried from PR #14)

Schema names and field meanings are normative for prospective `0.1.4-draft`.
Full field tables in the merged design proposal remain authoritative; this
erratum restates the binding contracts and resolves engineering decisions.

### 2.1 Dataset episode binding — `npsa-g0-mreh-dataset-episode-binding-v1`

Envelope sibling: `binding_sha256` (= payload identity; headers may cite
`dataset_episode_binding_sha256` as the same identity).

Payload requires exactly: `schema`, `contract_version`, `synthetic_fixture`,
`dataset_manifest_sha256`, `dataset_seed`, `generator_version`, `source_commit`,
`episode_store`, `domains` (length 4, registered order),
`memorization_selection`.

**Prospective engineering freeze E1 — episode store layout**

Registered production layout is **one JSONL file per registered split**:

```text
dataset/episodes/train.jsonl
dataset/episodes/seen_composition.jsonl
dataset/episodes/unseen_binding.jsonl
dataset/episodes/heldout_composition.jsonl
```

Each line is exactly WP1 `serialize_episode` output (`J(episode) || LF`).
`memorization` is **not** a separate generated split file.

See §3 decision E1 for evidence and compatibility.

**Prospective engineering freeze E2 — source line ↔ episode_id**

Each domain record cites `source_relative_path`, 0-based `source_line_index`,
generator-assigned `episode_id` (no renumbering), resealed
`episode_sha256` / `token_sha256` / `metadata_sha256`, `episode_line_sha256`,
and derived answer token `target ∈ [18,65]`.

Require:

```text
records[i].episode_sha256
  == episode_store.splits[split].ordered_episode_sha256[source_line_index]
```

Domain `records` ordered by ascending `episode_id`. See §3 E2.

**Prospective engineering freeze E3 — memorization projection**

`memorization_selection` uses WP1 dual lists:

```json
{
  "algorithm": "train-family-sha256-prefix-v1",
  "source_split": "train",
  "direct_count": 256,
  "composition_count": 256,
  "direct_episode_hashes": ["..."],
  "composition_episode_hashes": ["..."]
}
```

Must equal `select_memorization_episodes(train_episodes, per_family=256)`.
Binding source `split=train`; prediction rows use `split=memorization`.
Identity match: `(episode_id, episode_sha256, target)` only. See §3 E3.

Caller-supplied digests without verified source bytes are rejected for
production (`synthetic_fixture=false`).

**Binding reconstruction SHALL follow the merged design proposal
§§3.1.3–3.1.5 verbatim**, including: exact split `file_sha256`; JSONL line
parse; reseal of `episode_sha256` / `token_sha256` / `metadata_sha256`;
derived `target`; `episode_line_sha256` (line bytes including LF);
`ordered_episode_sha256` equality; split-manifest reconstruction; and
memorization dual-list equality to `select_memorization_episodes`.

### 2.2 Section 9 gate artifacts — `npsa-g0-mreh-section9-gate-<gate_id>-v1`

Envelope sibling: `artifact_sha256` = `SHA256(J(payload))`.

Common payload keys: `schema`, `gate`, `state` (`pass`|`fail` only),
`synthetic_fixture`, `contract_version`, `study_id`,
`dataset_manifest_sha256`, `execution_authorization_sha256`,
`experiment_commit`, **`environment_sha256` (mandatory for every gate)**,
`validator`, `inputs`, `result`, optional `scoped_children`.

**Prospective engineering freeze E4:** every gate payload embeds
`environment_sha256` equal to `result_manifest.environment_sha256`. See §3 E4.

**Prospective engineering freeze E5:** production
`validator.source_commit == experiment_commit` (or frozen allowlist + tree-byte
proof). See §3 E5.

Gate `inputs` may cite finalized WP4 digests and
`dataset_episode_binding_sha256`. Gate payloads must **never** cite
`evidence_bundle_sha256` or `verification_attestation_sha256` or any registry
digest.

### 2.3 Section 9 evidence bundle — `npsa-g0-mreh-section9-evidence-bundle-v1`

Envelope sibling: `evidence_bundle_sha256`.

Payload cites: study/auth/commit/env, `dataset_manifest_sha256`,
`result_manifest_sha256`, `dataset_episode_binding_sha256`, and `gates[]` in
exact `CORRECTNESS_GATES` order. Each `gates[]` entry MUST use exactly the
design §3.2.1 keys: `gate`, `state` ∈ {`pass`,`fail`,`missing`}, `scope`,
`artifact_sha256`, `artifact_relative_path`.

Aggregation: FAIL ≻ MISSING ≻ all-PASS (preserve `0.1.3-draft` / WP5
classification). Scoped children: any child FAIL ⇒ gate FAIL; else any MISSING
⇒ MISSING; else PASS.

### 2.4 Verification attestation — `npsa-g0-mreh-verification-attestation-v1`

Envelope sibling: `verification_attestation_sha256`.

Payload cites finalized `result_manifest_sha256`,
`dataset_episode_binding_sha256`, `section9_evidence_bundle_sha256`, identities,
and `artifact_inventory[]` with payload-identity `sha256` (+ optional
`file_sha256`).

**Forbidden in hashed attestation payload:** any registry digest or
`publication_registry_record` object (acyclic rule; PR #14 §3.3.2 rule 8).

Inventory verification: parse `J(envelope)||LF`, reconstruct
`SHA256(J(payload))`, require equality with envelope sibling, inventory
`sha256`, and corresponding header/bundle gate digests. Framing violations
reject even if a detached payload digest string matches.

### 2.5 Publication registry — `npsa-g0-mreh-attestation-publication-registry-v1`

**Prospective engineering freeze E6.** The merged design proposal §3.3.4 table
is incorporated by reference (common/refuse key sets, five-step verifier check,
directory-listing rejection, compromise residual). Summary:

- Append-only authoritative registry; publication key
  `study_id + "|" + result_manifest_sha256`.
- First `status=accepted` wins; duplicates append `refused_duplicate` records.
- Write capability = ACL principal bound to the `ExecutionAuthorization`
  **record** (not possession of the digest string). Current
  `ExecutionAuthorization` fields do **not** yet encode a principal; extending
  that record or adding a separate ACL binding is an **activation dependency**
  (implementation GO), not solved by citing the digest alone.
- Attestation does not embed registry digests; verifier looks up by key.
- Missing/unavailable registry ⇒ production acceptance cannot be PASS.
See §3 E6.

### 2.6 Acyclic publication order (normative DAG)

```text
[N 0.1.3] episodes → split/dataset manifests → study_id
         → env/arm/schedules → run_manifest → run artifacts → checksum
         → result_manifest                 [WP4 TERMINAL; IMMUTABLE]
[P 0.1.4] dataset_episode_binding
         → Section 9 gate artifacts
         → section9 evidence bundle
         → verification attestation
         → registry accepted record        [operational uniqueness]
```

**Forbidden:** checksum/result children that are binding or Section 9;
gate/bundle/result citing attestation or registry digests;
attestation citing registry digests; any self-digest inside hashed payload.

### 2.7 Synthetic / production separation and WP5 cutover

**Prospective engineering freeze E7.** For `synthetic_fixture=false`, WP5
transitional equalities are **superseded atomically**:

- gate digest ≠ binding digest substitute
- gate digest ≠ result-manifest digest substitute

Binding/result digests appear only as **child inputs**. Synthetic fixtures may
retain old equalities only while `synthetic_fixture=true`. Mixed synthetic child
under production parent ⇒ reject. See §3 E7.

### 2.8 Failure retention

Never rewrite result, checksum, accepted attestation, or accepted registry
record after publication. Refused duplicates append refuse records and retain
prior bytes (`0.1.3-draft` §7.5 / §10).

### 2.9 Production PASS eligibility (prospective)

**Until Decision Card A is frozen**, coverage-dependent gates
(`prefix_invariance_future_token_leakage`, and Card 4 if it inherits the same
sample rule) MUST remain `missing` (or use a separately frozen non-coverage
predicate). Therefore the study aggregate necessarily contains MISSING and
**cannot** be correctness-eligible. Inventing coverage to clear MISSING is
forbidden.

**After** Card A (and any other OPEN PASS cards required for the claimed gate
set) are frozen by separate GO, a study may become correctness-eligible under
prospective `0.1.4-draft` only if:

1. Result status is `completed` under unchanged WP4 rules.
2. Binding reconstructs from episode store bytes (design §§3.1.3–3.1.5).
3. All twelve gates independently reconstruct; aggregate has no FAIL and no
   MISSING.
4. Attestation inventory and headers reconstruct.
5. Registry has exactly one accepted record for the publication key matching the
   attestation identity.

---

## 3. Engineering decision register (prospective freeze candidates)

These are **proposed** normative choices for later adoption. They are **not**
already frozen merely because they appear in PR #14. None changes Section 8
thresholds or Section 9 scientific *predicates* of `0.1.3-draft`; they constrain
evidence *representation* and verification.

### E1 — One JSONL file per registered split

| Field | Content |
|---|---|
| Supporting evidence | WP1 `serialization.py` emits JSONL episode lines; manifests hash sealed episode content; design default one file/split |
| Normative wording | §2.1 layout paths above |
| Compatibility | Compatible with current sealing; no change to `episode_sha256` definition |
| Scientific predicate change? | No |
| Dependencies | Confirm before activation; sharding would require a later erratum |

### E2 — Source-line ↔ generator `episode_id`

| Field | Content |
|---|---|
| Supporting evidence | Contract §5.4 IDs assigned before entity sampling; manifests key `(split, episode_id)`; memorization keeps train IDs |
| Normative wording | §2.1 E2 equality + ascending `episode_id` domain order |
| Compatibility | Matches WP1/WP5 identity triples |
| Scientific predicate change? | No |
| Dependencies | Generator must not renumber across projections |

### E3 — Memorization projection semantics

| Field | Content |
|---|---|
| Supporting evidence | Contract §5.4 / §6.1; `select_memorization_episodes`; WP5 match on `(episode_id, episode_sha256, target)` |
| Normative wording | §2.1 E3 |
| Compatibility | Aligns binding with WP1 `MemorizationSelection` dual lists |
| Scientific predicate change? | No |
| Dependencies | Freeze text at activation |

### E4 — Environment digest on every gate

| Field | Content |
|---|---|
| Supporting evidence | WP4 result/run carry `environment_sha256`; PR #14 bundle equality |
| Normative wording | Every gate payload embeds `environment_sha256` == result manifest env |
| Compatibility | Tightens gate schema vs PR #14 “recommended for study_wide” wording; intentional engineering freeze candidate, **not** already frozen by PR #14 merge |
| Scientific predicate change? | No |
| Dependencies | Activation schema freeze |

### E5 — Validator source-commit pin

| Field | Content |
|---|---|
| Supporting evidence | Study/run bind `experiment_commit` |
| Normative wording | Production `validator.source_commit == experiment_commit` unless frozen allowlist + tree proof |
| Compatibility | Reconstructible verification tree |
| Scientific predicate change? | No |
| Dependencies | Allowlist empty by default at first activation |

### E6 — Registry first-accept uniqueness

| Field | Content |
|---|---|
| Supporting evidence | PR #14 §3.3.4; `ExecutionAuthorization` in `runner_config.py` |
| Normative wording | §2.5 |
| Compatibility | New operational artifact; WP4 unchanged |
| Scientific predicate change? | No (eligibility plumbing only) |
| Dependencies | Registry ACL implementation in a later GO |

### E7 — Atomic WP5 digest-slot supersession

| Field | Content |
|---|---|
| Supporting evidence | `analysis_validation.py` transitional equalities for synthetic/blocked paths |
| Normative wording | §2.7 |
| Compatibility | Synthetic tests keep old path behind `synthetic_fixture=true` |
| Scientific predicate change? | No |
| Dependencies | Validator implementation GO + negative tests |

### E8 — Payload identity vs `file_sha256`

| Field | Content |
|---|---|
| Supporting evidence | PR #14 correction; WP4 envelope pattern §7.7 |
| Normative wording | §1 |
| Compatibility | Aligns envelope artifacts; WP4 checksum children remain exact-byte digests |
| Scientific predicate change? | No |
| Dependencies | None beyond schema clarity |

### E9 — Attestation → registry dependency direction

| Field | Content |
|---|---|
| Supporting evidence | PR #14 cycle fix (attestation must not embed registry digests) |
| Normative wording | §2.4–2.6 |
| Compatibility | Acyclic with WP4 terminal `result_manifest` |
| Scientific predicate change? | No |
| Dependencies | None |

---

## 4. Decision Card A — Causal / prefix audit production coverage

**Status:** **OPEN-SCIENTIFIC**
**Gates affected:** primarily `prefix_invariance_future_token_leakage`; related
store/causal audits that would inherit the same sample-coverage rule.
**Rule:** no production PASS may depend on an unresolved coverage criterion.

### A.1 What exists today

- Active contract Section 9 lists the correctness gate and causal/prefix
  scientific intent without a registered **production PASS** sample
  cardinality (digest-frozen census).
- Active contract §11 item 5 requires a causal trace audit capability for at
  least one episode per template and split as an **implementation artifact**
  lower bound. That is **not** automatic adoption of candidate C1 as the
  production PASS census; registered digests/algorithm still require Card A GO.
- WP2/WP3 software: `audit_integrated_causality` and related tests exercise
  sealed fixture episodes (software correctness), not a frozen production audit
  census.
- Exhaustive verification over the full registered evaluation set (4×512) is
  finite in principle but not currently a registered production PASS density.

### A.2 Defensible candidate strategies (none selected)

| ID | Strategy | Correctness | Cost | Reproducibility |
|---|---|---|---|---|
| C1 | One sealed episode per registered template/layout class | Covers template axes; may miss rare interactions | Low | High if episode digests registered |
| C2 | Fixed denser registered sample set (explicit ID/digest list) | Stronger coverage | Medium | High if list frozen in contract |
| C3 | Full evaluation-domain census | Strongest among finite options | High | High |
| C4 | Keep gate MISSING until coverage frozen | Fail-closed; blocks production acceptance | None scientifically | N/A |

### A.3 Exhaustiveness

Token/episode spaces for the registered synthetic task are finite, so C3 is
possible. Infinite-family natural language exhaustiveness does **not** apply to
this scoped dataset. Choosing among C1–C3 is still a scientific design judgment
about risk vs cost, not a software default.

### A.4 Evidence required to freeze

1. Written scientific rationale selecting C1, C2, or C3 (or an explicitly
   justified variant).
2. Exact registered episode digests / selection algorithm.
3. PASS/FAIL/MISSING predicates referencing only those bytes.
4. Separate normative GO to amend this erratum before activation unlocks
   production PASS for coverage-dependent gates.

### A.5 Unresolved normative paragraph (must remain blank until freeze)

```text
[OPEN-SCIENTIFIC — NOT FOR ACTIVATION]
The registered production sample set for prefix_invariance_future_token_leakage
PASS evidence is: <UNRESOLVED>.
Until filled by a separate scientific-design GO, production state for this gate
shall not be pass.
```

---

## 5. Annex — Twelve Section 9 verifier cards

Card status legend:

- **PROVISIONAL:** structure usable for review; existing WP predicates largely
  citeable; still not an implementation and **not** activation-complete.
- **INCOMPLETE:** blocked on Decision Card A and/or PASS predicate / evidence
  shape still OPEN — **not activation-ready**.
- **COMPLETE:** none in this draft (`0 / 12`).

Shared production policy: `validator.source_commit` per E5;
`environment_sha256` per E4; `synthetic_fixture` agreement; FAIL≻MISSING;
reconstruct from bytes; no free-text/boolean-only PASS.

### Card 1 — `repository_test_suite` — INCOMPLETE

| Field | Content |
|---|---|
| Scope | study_wide |
| Source artifacts | pytest report (canonical summary digest recommended), command transcript digest, env versions |
| Input bindings | `experiment_commit`, `environment_sha256` |
| Existing verifier | repository pytest; production evidence writer **missing** |
| Result keys (min) | `command`, `report_digest`, `passed`, `failed`, `skipped`, `python`, `torch`, `numpy` |
| PASS | OPEN exact: all registered tests passed on pinned commit — **do not invent suite subset** |
| FAIL | any failed test or digest mismatch |
| MISSING | no reconstructible report |
| Reconstruction | re-run or verify sealed report bytes against digest |
| Fixtures | synthetic green report; forged digest; wrong commit |
| Sci. execution | no training |

### Card 2 — `dataset_determinism_balance_disjointness` — PROVISIONAL

| Field | Content |
|---|---|
| Scope | study_wide |
| Sources | dataset manifest, binding, WP2 balance/overlap/shortcut reports |
| Inputs | `dataset_manifest_sha256`, `dataset_episode_binding_sha256`, audit digests |
| Existing | WP2 auditors; production gate artifact writer **missing** |
| Result keys | `regen_equal`, `balance_digest`, `overlap_digest`, `shortcut_digest`, `binding_sha256` |
| PASS | audits pass and regen reproduces dataset digest (existing WP2 predicates) |
| FAIL | any audit fail or digest mismatch |
| MISSING | missing audit bytes |
| Reconstruction | reload episodes; reseal; re-run auditors |
| Fixtures | valid binding; substituted bytes; wrong manifest |
| Sci. execution | no training |

### Card 3 — `prefix_invariance_future_token_leakage` — INCOMPLETE

| Field | Content |
|---|---|
| Scope | study_wide |
| Sources | sealed episodes + causality audit outputs |
| Existing | `audit_integrated_causality` (software); production coverage **OPEN-SCIENTIFIC** |
| PASS | **blocked** until Decision Card A frozen; must not invent sample count |
| FAIL | OPEN once coverage frozen; leakage detection remains contract intent |
| MISSING | default production state until Card A resolved |
| Sci. execution | no training required for audit samples once registered |

### Card 4 — `kia_current_block_exact_record_encoder_version` — INCOMPLETE

| Field | Content |
|---|---|
| Scope | study_wide |
| Sources | store/causal audits, encoder version policy |
| Existing | store/causal audit utilities; production writer **missing** |
| Result keys | `store_snapshot_digest`, `publication_boundary_ok`, `encoder_policy` |
| PASS | OPEN — and **inherits Decision Card A** until a separate GO freezes an
explicit non-coverage production predicate with registered bytes independent of
the prefix census. Until then production state must not be `pass`. |
| FAIL | invisible current-block read / version mismatch when specified |
| MISSING | default production posture until PASS predicate frozen |
| Sci. execution | no training |

### Card 5 — `abc_intervention_integrity` — PROVISIONAL

| Field | Content |
|---|---|
| Scope | per_arm / study_wide |
| Sources | arm manifest, intervention audit fingerprints |
| Existing | `intervention_audit` / arm fingerprints; writer **missing** |
| Result keys | per-seed `pre_state_sha256`, `post_state_sha256`, config digests |
| PASS | fingerprints match registered arm construction |
| FAIL | mismatch |
| MISSING | absent fingerprints |
| Sci. execution | arm construction only |

### Card 6 — `graph_output_disabled_integrity` — PROVISIONAL

| Field | Content |
|---|---|
| Scope | per_arm (B) |
| Sources | arm B proofs bound to arm manifest |
| Existing | arm B checks; writer **missing** |
| Result keys | `arm`, `zero_influence_ok`, `arm_manifest_sha256` |
| PASS | registered B zero-influence predicates hold |
| FAIL/MISSING | as WP3 intent; exact numeric fields OPEN if not already in audit schema |
| Sci. execution | no full training required for integrity probes |

### Card 7 — `relation_edges_disabled_integrity` — PROVISIONAL

| Field | Content |
|---|---|
| Scope | per_arm (C) |
| Sources | arm C relation-energy proofs |
| Existing | arm C checks; writer **missing** |
| Result keys | `arm`, `zero_energy_ok`, `arm_manifest_sha256` |
| PASS | registered C predicates hold |
| FAIL/MISSING | analogous to Card 6 |
| Sci. execution | integrity probes |

### Card 8 — `ordinary_chunkwise_reference_equivalence` — INCOMPLETE

| Field | Content |
|---|---|
| Scope | study_wide |
| Sources | integrated reference comparison |
| Existing | reference tests; writer **missing** |
| Result keys | `max_abs_diff`, `tolerance`, `compared_commit` |
| PASS | OPEN exact tolerance citation to existing float policy — do not invent new tol |
| FAIL | exceeds registered tolerance |
| MISSING | no comparison artifact |
| Sci. execution | no |

### Card 9 — `numerical_finiteness` — PROVISIONAL

| Field | Content |
|---|---|
| Scope | per_run |
| Sources | metrics.jsonl finiteness flags |
| Existing | WP4 metrics schema requires finite flags |
| Result keys | `run_id`, `metrics_digest`, `all_finite` |
| PASS | all registered finite flags true for the run |
| FAIL | any false/non-finite |
| MISSING | metrics absent |
| Sci. execution | **yes** (requires run metrics) |

### Card 10 — `registered_budget_and_evaluation_completion` — PROVISIONAL

| Field | Content |
|---|---|
| Scope | per_run |
| Sources | metrics, predictions, checkpoint, run/checksum manifests |
| Existing | WP4 completion rules (600 steps, 7×4 evals) |
| Result keys | `update_steps`, `eval_counts`, `checkpoint_present`, `checksum_sha256` |
| PASS | matches frozen WP4 completion predicates |
| FAIL/MISSING | incomplete artifacts |
| Sci. execution | **yes** |

### Card 11 — `artifact_and_provenance_integrity` — PROVISIONAL

| Field | Content |
|---|---|
| Scope | study_wide |
| Sources | result manifest, checksums, binding (not evidence bundle) |
| Existing | WP4/WP5 validation paths; production composite artifact **missing** |
| Result keys | `result_manifest_sha256`, `binding_sha256`, `env_ok`, `arms_ok` |
| PASS | children reconstruct; gate digest is gate artifact identity (E7) |
| FAIL | mismatch |
| MISSING | binding/result absent |
| Sci. execution | after result+binding; before bundle |

### Card 12 — `training_evaluation_contamination_absence` — INCOMPLETE

| Field | Content |
|---|---|
| Scope | study_wide |
| Sources | schedules, split membership, train batch digests / logs |
| Existing | schedule plan checks; full contamination proof writer **missing** |
| Result keys | `schedule_digest`, `contamination_ok`, `method` |
| PASS | OPEN exact proof format — must show non-memorization eval episodes ∉ train batches without inventing stats |
| FAIL | contamination detected |
| MISSING | incomplete logs |
| Sci. execution | schedule-only partial; complete with run logs |

**Completeness summary**

| Gate | Card status |
|---|---|
| repository_test_suite | INCOMPLETE (PASS OPEN) |
| dataset_determinism_balance_disjointness | PROVISIONAL |
| prefix_invariance_future_token_leakage | INCOMPLETE (Card A) |
| kia_current_block_exact_record_encoder_version | INCOMPLETE (Card A inherit / PASS OPEN) |
| abc_intervention_integrity | PROVISIONAL |
| graph_output_disabled_integrity | PROVISIONAL |
| relation_edges_disabled_integrity | PROVISIONAL |
| ordinary_chunkwise_reference_equivalence | INCOMPLETE (tolerance OPEN) |
| numerical_finiteness | PROVISIONAL |
| registered_budget_and_evaluation_completion | PROVISIONAL |
| artifact_and_provenance_integrity | PROVISIONAL |
| training_evaluation_contamination_absence | INCOMPLETE (proof format OPEN) |

**COMPLETE: 0 / 12.** None invents scientific thresholds.

---

## 6. Compatibility and migration (prospective activation effects)

| Area | Effect of future `0.1.4-draft` activation |
|---|---|
| Study ID | New studies mint with `contract_version=0.1.4-draft` via existing `build_study_id` |
| Run/result IDs | Inherit new study identity; WP4 schemas otherwise unchanged |
| Dataset/split manifests | Unchanged core digests; binding is additive downstream |
| Execution authorization | Unchanged schema; registry ACL binds to authorization record |
| WP4 result/checksum | **Unchanged**; must not list binding/Section 9 as children |
| WP5 production validation | Replace blocked PASS with reconstructive loaders + E7 cutover |
| Synthetic fixtures | Remain valid under `synthetic_fixture=true` |
| Historical reports | Immutable; cite then-active `0.1.3-draft` |
| Experimental outcomes | None exist to migrate |

**Forbidden:** silent reinterpretation of `0.1.3-draft` studies as
production-accepted under `0.1.4-draft` without reminting identities.

---

## 7. Activation blockers (not claims of freeze)

Before any normative adoption GO:

1. Decision Card A resolved or production PASS for coverage-dependent gates
   remains explicitly unavailable.
2. Engineering decisions E1–E9 accepted in review.
3. Verifier cards promoted from PROVISIONAL/INCOMPLETE as required for claimed
   gates.
4. Separate authorization to edit active contract file and runtime
   `CONTRACT_VERSION`.
5. Separate validator implementation GO afterward.
6. No WP6 / preflight / scientific execution in the activation of text alone.

---

## 8. Independent review record

### 8.1 Cursor Task review (ACCEPT WITH FIXES)

Reviewer: Cursor Task agent (`1c8a254e-629a-490f-959c-5f92c3025ef0`), fresh
context, read-only. **Not** human peer review. **Not** activation approval.

| Severity | Finding | Resolution in this revision |
|---|---|---|
| HIGH | §2.9 item 3 vs Card A MISSING contradiction | Eligibility rewritten: until Card A frozen, study cannot be correctness-eligible |
| HIGH | OPEN PASS cards under-labeled PROVISIONAL | Cards 1,3,4,8,12 marked INCOMPLETE; COMPLETE = 0/12 |
| MEDIUM | Registry ACL thinned vs PR #14 §3.3.4 | §2.5 incorporates §3.3.4 by reference; ACL schema = activation dependency |
| MEDIUM | Source-byte steps omitted | SHALL follow design §§3.1.3–3.1.5 verbatim |
| MEDIUM | Card 4 vs Card A ambiguity | Card 4 INCOMPLETE; inherits Card A unless separate non-coverage GO |
| MEDIUM | Active §11.5 omitted from Card A | Documented as artifact lower bound, not silent C1 adoption |
| LOW | Bundle `gates[]` keys incomplete | Exact key set restated from design §3.2.1 |
| LOW | E4 vs PR #14 recommended wording | Labeled intentional prospective freeze, not already frozen |

**Disclaimer:** AI-assisted methodology review only. Not human peer review. Not
activation approval.

---

## 9. Recommendation

| Item | Recommendation |
|---|---|
| Review this prospective erratum draft | GO |
| Activate `0.1.4-draft` | NO-GO (this task) |
| Next scoped scientific-design GO | Resolve Decision Card A coverage |
| Next engineering GO after Card A + review | Normative adoption text finalize → then validators |

Software or documentation acceptance is not MREH mechanism benefit.
