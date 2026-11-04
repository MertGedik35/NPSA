# G0-MREH Production Evidence and Dataset Episode-Binding Contract Design

**Status:** NORMATIVE DESIGN PROPOSAL — UNDER REVIEW
**Proposal ID:** `npsa-g0-mreh-production-evidence-design-2026-11-04`
**Baseline `main`:** `a130361db97faeb3174b7b6642762b323d479c1b`
**Active normative contract (unchanged by this proposal):** `0.1.3-draft`
**Proposed prospective contract vehicle:** `0.1.4-draft` (prospective
provenance/evidence erratum; Section 8–9 scientific predicates unchanged; see §10)
**Authorization:** SCOPED GO — design documentation only. No production validator
implementation, no active-contract edit, no scientific execution.
**Design review status:** Prior Cursor Task reviews = ACCEPT WITH FIXES; cycle
fix via post-result attestation (§3.3); this revision separates payload-identity
vs file digests and defines attestation uniqueness via a publication registry
(§3.3.2–3.3.4). Not human peer review; not implementation approval. PR #14 merge
is not authorized by this design work.

This document is not evidence of MREH mechanism benefit. It proposes the missing
cryptographic provenance schemas required before production scientific acceptance
can become fail-closed and independently reconstructible.

**Critical correction (this revision):** requiring Section 9 evidence (or the
binding) as a child of the existing per-run checksum manifest / top-level
result manifest would create a cryptographic cycle, because
`artifact_and_provenance_integrity` and the evidence bundle must *refer to*
`result_manifest_sha256`. WP4 has no registered general-purpose top-level
checksum that can absorb post-result evidence. Logical association ≠ digest
membership. See §3.3 and §5.

---

## 1. Problem statement

WP5 support code can classify a completed study only when Section 9 correctness
evidence is present and reconstructible. Under `0.1.3-draft` and the merged WP5
implementation:

1. Production `CorrectnessEvidence` entries with `state=pass` are rejected until a
   normative audit-artifact schema exists.
2. Production `DatasetEpisodeBinding` objects are rejected until a source-byte
   binding schema exists.
3. Therefore a real completed study cannot yet be scientifically accepted, even
   if all statistical machinery is correct.

The current WP5 `DatasetEpisodeBinding` accepts caller-supplied
`(episode_id, episode_sha256, target)` triples and a detached
`binding_artifact_sha256`. That is adequate for synthetic software tests, but it
cannot certify that prediction targets belong to the registered dataset’s exact
serialized episode bytes. Likewise, a bare SHA-256 string beside a Section 9 gate
cannot establish PASS.

**Design goal:** define production schemas such that:

- every claimed episode identity reconstructs from exact stored episode bytes;
- every Section 9 PASS/FAIL reconstructs from exact audit-evidence bytes;
- all digests remain acyclic and bound to dataset, study, authorization,
  experiment commit and (where applicable) run/result identities;
- synthetic fixtures remain permanently distinguishable from production.

**Non-goals:** changing statistical thresholds, arm definitions, budgets,
equations, or implementing the validators in this PR.

---

## 2. Current implementation gaps

### 2.1 Dataset / episode stack (WP1–WP2)

| Existing capability | Gap for production binding |
|---|---|
| Canonical episode sealing (`token_sha256`, `metadata_sha256`, `episode_sha256`) | Binding layer does not require reloading those exact bytes |
| Split and dataset manifests with acyclic digests (contract §6.4) | No evaluation-domain projection artifact that cites exact episode source paths/bytes |
| Memorization selection from train by ascending episode SHA-256 | No production binding that proves the 512 memorization IDs are that exact subset |
| Balance / overlap / shortcut audits | Audit outputs are not yet a versioned PASS evidence schema |

### 2.2 Runner / provenance stack (WP4)

| Existing capability | Gap |
|---|---|
| Run/result checksum manifests over exact artifact bytes | Must **not** absorb binding/Section 9 as checksum children (cycle); post-result attestation binds them instead (§3.3) |
| Prediction records carry `episode_id`, `episode_sha256`, `target` | No mandatory reconstruction against a production binding root |
| Environment / authorization / study IDs | No Section 9 evidence envelope / attestation that binds those identities |

### 2.3 Analysis stack (WP5)

| Existing capability | Gap |
|---|---|
| Ordered `CORRECTNESS_GATES` (12 gates) | Production PASS blocked by design |
| `DatasetEpisodeBinding` shape for four domains × 512 | Production blocked; synthetic path still digest-string based |
| FAIL-before-MISSING classification | Must be preserved when production evidence is introduced |

---

## 3. Explicit field-level schemas

### 3.0 Shared conventions

- `J(x)` = UTF-8 JSON with sorted object keys, compact separators, decimal
  integers, no insignificant whitespace, **no trailing LF** (contract §6.4).
- JSONL stored records = `J(x) || LF` (exactly one LF).
- Digests = lowercase hex SHA-256 of stated bytes.
- Acyclic rule: parent payload may contain child digests; child payload must
  never contain parent digests.
- `synthetic_fixture` is mandatory boolean. Production requires `false`.
- `contract_version` in production artifacts must equal the **active** contract
  under which the study identity was formed (see §10 for migration).

Registered evaluation-domain order (immutable):

```text
memorization, seen_composition, unseen_binding, heldout_composition
```

### 3.1 Production dataset episode-binding schema

**Schema name:** `npsa-g0-mreh-dataset-episode-binding-v1`
**File suggestion:** `dataset_episode_binding.json` — on-disk bytes are
`J(envelope) || LF` (contract §7.7). The trailing LF is **outside** the hashed
payload. Optional sidecar digest files are also excluded from the hashed
payload.

#### 3.1.1 Envelope

```json
{
  "binding_sha256": "<sha256 of J(payload)>",
  "payload": { "...": "see 3.1.2" }
}
```

`binding_sha256` is **outside** the hashed payload. Digests never include the
trailing file LF.

#### 3.1.2 Payload keys (exact set)

| Key | Type | Constraint |
|---|---|---|
| `schema` | string | exactly `npsa-g0-mreh-dataset-episode-binding-v1` |
| `contract_version` | string | active contract version |
| `synthetic_fixture` | bool | production: `false` |
| `dataset_manifest_sha256` | sha256 | must equal the study’s dataset digest |
| `dataset_seed` | int | must match dataset manifest |
| `generator_version` | string | must match dataset manifest |
| `source_commit` | git sha1 | dataset generation commit |
| `episode_store` | object | see 3.1.3 |
| `domains` | array[4] | exact registered domain order |
| `memorization_selection` | object | see 3.1.5 |

Unknown keys: reject. Duplicate domain names: reject.

#### 3.1.3 Episode store descriptor

Authoritative source of episode bytes:

```json
{
  "layout": "split_jsonl_shards",
  "root_relative": "dataset/episodes",
  "splits": [
    {
      "split": "train",
      "relative_path": "dataset/episodes/train.jsonl",
      "episode_count": 2048,
      "file_sha256": "<sha256 of exact file bytes>",
      "ordered_episode_sha256": ["...", "..."]
    }
  ]
}
```

Required splits for a complete registered dataset: `train`,
`seen_composition`, `unseen_binding`, `heldout_composition`.
`memorization` is **not** a separate generated split file; it is a deterministic
projection of `train` (contract §5.4 / §6.1).

For each split file:

1. Read exact bytes; recompute `file_sha256`.
2. Parse JSONL lines; each line must be canonical `serialize_episode` output.
3. Re-seal each episode; require recomputed `episode_sha256` equals sealed hash.
4. Require `ordered_episode_sha256` equals the sequence of sealed digests in file
   order.
5. Require split-manifest reconstruction:
   `split_manifest_sha256 = SHA256(J({"episode_hashes": sorted(episode_sha256), "split": split}))`
   matches the dataset manifest descriptor (sorting rule remains the existing
   WP1/contract rule).

**Authoritative source for episode content:** the split JSONL file bytes.
**Authoritative source for `episode_sha256`:** resealed `J({metadata, token_ids})`.
Caller-supplied digests without those bytes are rejected.

`file_sha256` and `episode_line_sha256` are **binding-layer provenance digests**.
They are not inserted into the §6.4 dataset-manifest identity payload; dataset
identity continues to depend only on sealed episode content digests and the
existing split/dataset manifest construction.

#### 3.1.4 Domain projection records

Each `domains[i]` object:

| Key | Type | Constraint |
|---|---|---|
| `domain` | string | registered name at index `i` |
| `episode_count` | int | exactly `512` |
| `domain_binding_sha256` | sha256 | digest of `J(domain_records_payload)` |
| `records` | array[512] | ascending `episode_id` |

Each record (exact keys):

| Key | Type | Constraint |
|---|---|---|
| `episode_id` | int | non-negative; unique within domain; ascending |
| `split` | string | source split (`train` for memorization; else domain split) |
| `source_relative_path` | string | must match episode-store path for that split |
| `source_line_index` | int | 0-based index in that JSONL file |
| `episode_line_sha256` | sha256 | SHA-256 of exact JSONL line bytes including LF |
| `episode_sha256` | sha256 | resealed content digest (no LF) |
| `token_sha256` | sha256 | must match resealed episode |
| `metadata_sha256` | sha256 | must match resealed episode |
| `target` | int | scored answer **token ID** in `[ENTITY_MIN, ENTITY_MAX] = [18, 65]` (`E0..E47`). Must equal the **derived** `EpisodeSpec.target` / answer entity at `TARGET_POSITION` after reseal (metadata has no literal `target` field; derive from `query_family` / entity slots as in WP1 `schema.py`). Same field prediction records use. Optional documentation-only derived index: `entity_index = target - 18` ∈ `0..47` — not stored unless a future erratum adds it explicitly. Intentional `0.1.4` tightening vs WP5 synthetic `0..VOCAB_SIZE-1` range: production binding rejects non-entity targets |

`domain_records_payload` (hashed for `domain_binding_sha256`) contains only:

```json
{
  "domain": "...",
  "records": [ /* 512 records in order */ ]
}
```

Verification against the episode store (mandatory):

For each record `r` at domain-array index `i`:

1. `r.episode_sha256 == episode_store.splits[r.split].ordered_episode_sha256[r.source_line_index]`
2. resealed bytes at that line match `r.episode_sha256`, `token_sha256`, `metadata_sha256`, and derived `target`
3. `r.episode_line_sha256` equals SHA-256 of that exact JSONL line including LF

Verification against predictions (WP5 loader extension, future implementation):

For domain `D`, prediction file `predictions/D.jsonl` step groups must satisfy,
for the first 512 rows of each checkpoint group and for identity binding checks:

`(episode_id, episode_sha256, target)` equals the binding record.

#### 3.1.5 Memorization selection block

Align with WP1 `MemorizationSelection` / `select_memorization_episodes` (preferred;
do not invent a flat unordered hash list):

```json
{
  "algorithm": "train-family-sha256-prefix-v1",
  "source_split": "train",
  "direct_count": 256,
  "composition_count": 256,
  "direct_episode_hashes": ["...", "..."],
  "composition_episode_hashes": ["...", "..."]
}
```

Constraints:

1. Each family list length is exactly 256.
2. Each family list is strictly ascending by episode SHA-256 hex (WP1 rule).
3. Reconstruct via `select_memorization_episodes(train_episodes, per_family=256)`
   and require exact equality of both family tuples.
4. Emit memorization domain `records` in ascending `episode_id` order (not SHA
   order). Source `split=train`; prediction rows use `split=memorization`.
5. Identity matching is on `(episode_id, episode_sha256, target)`, not the split
   string. Contract prose “two-hop” ≡ code `QueryFamily.COMPOSITION`.

Mismatch ⇒ FAIL closed.

#### 3.1.6 Root binding digest

```text
binding_sha256 = SHA256(J(payload))
```

where `payload` includes all §3.1.2 keys and nested objects, including already
computed per-domain `domain_binding_sha256` values and episode-store file
digests, but **not** `binding_sha256` itself.

### 3.2 Section 9 production audit evidence schemas

**Bundle schema:** `npsa-g0-mreh-section9-evidence-bundle-v1`
**Per-gate artifact schema prefix:** `npsa-g0-mreh-section9-gate-<gate_id>-v1`

#### 3.2.1 Bundle envelope

```json
{
  "evidence_bundle_sha256": "<sha256 of J(payload)>",
  "payload": {
    "schema": "npsa-g0-mreh-section9-evidence-bundle-v1",
    "contract_version": "...",
    "synthetic_fixture": false,
    "study_id": "...",
    "dataset_manifest_sha256": "...",
    "execution_authorization_sha256": "...",
    "experiment_commit": "...",
    "environment_sha256": "...",
    "result_manifest_sha256": "...",
    "dataset_episode_binding_sha256": "...",
    "gates": [ /* exactly CORRECTNESS_GATES order */ ]
  }
}
```

`result_manifest_sha256` and `dataset_episode_binding_sha256` are **already
finalized child inputs**. The bundle must not be listed inside the result
manifest or any per-run checksum manifest (see §3.3 / §5).

Each `gates[]` entry (exact keys):

| Key | Type | Constraint |
|---|---|---|
| `gate` | string | exact `CORRECTNESS_GATES` member at that index |
| `state` | string | `pass` \| `fail` \| `missing` |
| `scope` | string | `study_wide` \| `per_arm` \| `per_run` \| `per_arm_seed` |
| `artifact_sha256` | sha256\|null | null iff `missing`; else digest of gate artifact bytes |
| `artifact_relative_path` | string\|null | null iff `missing` |

Bundle verification:

1. Gate order equals `CORRECTNESS_GATES`.
2. Reconstruct `study_id` via `build_study_id(...)`.
3. Require `bundle.environment_sha256 == result_manifest.environment_sha256`
   (and, for per-run child artifacts that embed env, equality with that run’s
   environment digest). `study_id` does **not** bind environment; this check is
   mandatory at the Section 9 layer.
4. For non-missing gates, load artifact, recompute digest from the declared
   preimage (§3.2.2), parse gate schema, re-run verification procedure.
5. Scope aggregation into the single bundle `state` per gate:
   - if any scoped child is `fail` ⇒ gate `fail`;
   - else if any scoped child is `missing` ⇒ gate `missing`;
   - else all scoped children `pass` ⇒ gate `pass`.
6. Study aggregate: any gate `fail` ⇒ FAILED; else any `missing` ⇒ BLOCKED;
   else all `pass` ⇒ correctness eligible.
7. Preserve FAIL-before-MISSING.

##### WP5 digest-slot supersession (normative for `0.1.4-draft`)

Under merged WP5 (`0.1.3-draft` support code), two transitional equalities exist
for synthetic/blocked production paths:

- `dataset_determinism_balance_disjointness.artifact_sha256 == binding_artifact_sha256`
- `artifact_and_provenance_integrity.artifact_sha256 == result_manifest_sha256`

Under this proposal those equalities are **superseded** for production via an
**atomic cutover** (no dual-meaning acceptance window):

- Each gate `artifact_sha256` is the digest of that gate’s **own** evidence
  artifact payload bytes (§3.2.2).
- The dataset-episode-binding digest and result-manifest digest appear as
  **child inputs** inside the corresponding gate artifact `inputs` / `result`
  objects (and in the Section 9 bundle headers), never as a substitute for the
  gate artifact digest itself.
- Gate artifacts must not embed `evidence_bundle_sha256` or any parent digest
  (acyclic rule).
- Production (`synthetic_fixture=false`) **forbids** the old equality.
- Synthetic fixtures may retain the older equality convention only while
  `synthetic_fixture=true`.
- Required negative tests: production PASS cannot use binding/result digests as
  gate digests.

Mapping into WP5 `CorrectnessEvidence`:
`gates[i].artifact_sha256 := section9_bundle.gates[i].artifact_sha256`
after independent verification succeeds.

#### 3.2.2 Common gate-artifact header and byte preimage

Every non-missing gate artifact uses the same envelope pattern as binding:

On-disk file = `J({"artifact_sha256": "...", "payload": {...}}) || LF`.
`artifact_sha256 = SHA256(J(payload))` — digest is **outside** the hashed
payload; trailing LF is outside the hashed envelope object as with §7.7 stored
JSON. Do **not** hash opaque whole-file bytes without a declared envelope, and
do not include the digest field inside `J(payload)`.

Every non-missing gate artifact payload begins with:

| Key | Requirement |
|---|---|
| `schema` | gate-specific schema id |
| `gate` | must match bundle entry |
| `state` | `pass` or `fail` only |
| `synthetic_fixture` | must be `false` for production |
| `contract_version` | active version |
| `study_id` | must match bundle |
| `dataset_manifest_sha256` | must match bundle |
| `execution_authorization_sha256` | must match bundle |
| `experiment_commit` | must match bundle |
| `environment_sha256` | must match bundle (mandatory in gate payload for `per_run` / `per_arm_seed` scopes; recommended for all scopes) |
| `validator` | `{ "module": "...", "symbol": "...", "source_commit": "..." }` with production rule `source_commit == experiment_commit` (or an explicit frozen allowlist entry plus tree-byte proof); verification re-executes that commit’s module |
| `inputs` | gate-specific declared inputs (digests/paths only; no parent self-digest) |
| `result` | gate-specific structured outcome |
| `scoped_children` | optional array when `scope` ≠ `study_wide`; each child carries arm/seed/run identity + local `state` |

Gate `inputs` may cite finalized WP4 digests (`result_manifest_sha256`,
per-run `checksum_manifest_sha256`, metrics/prediction digests, arm/env
digests) and `dataset_episode_binding_sha256`. Gate `inputs` must **never**
cite `evidence_bundle_sha256` or `verification_attestation_sha256`.

### 3.3 Post-result verification attestation (acyclic publication)

#### 3.3.1 Confirmed cycle in the prior proposal text

Under WP4 / contract §7.7.4 the only registered digest parents after run
artifacts are:

1. per-run `checksum_manifest` → child artifact path digests + `run_manifest_sha256`
2. top-level `result_manifest` → per-run `checksum_manifest_sha256` values (+ dataset/env/arm/schedules/failures)

There is **no** registered study-wide checksum inventory for later Section 9
artifacts. The prior proposal text (§10 item 5 / §13.2.6) required completed
studies to list the binding and Section 9 evidence bundle as checksum-manifest
children. That rule is **rejected** because:

```text
result_manifest_sha256
  ← (parent of) per-run checksum_manifest_sha256
      ← (if evidence were a child) evidence_bundle_sha256
          ← (parent of) gate artifact digests
              ← artifact_and_provenance_integrity.inputs.result_manifest_sha256
                  → CYCLE
```

Even without placing evidence inside the checksum, placing the evidence bundle
digest into the result-manifest payload would require rewriting the already
finalized result digest after gates that must cite that digest — the same
cycle class.

**Distinction:** directory co-location or a loader “knows these files belong
together” is *logical association*. Cryptographic membership means a parent
**payload field** contains a child digest that enters the parent’s SHA-256.
Only the latter participates in the DAG.

**Normative conflict:** forcing evidence into WP4 checksum/result children
would contradict §7.7.2–7.7.4 (fixed result payload keys; acyclic publication
order ending at `result_manifest`). Least-disruptive prospective correction:
keep WP4 result publication unchanged; add a **post-result** attestation
schema under `0.1.4-draft`.

#### 3.3.2 Attestation schema

**Schema:** `npsa-g0-mreh-verification-attestation-v1`
**File suggestion:** `verification_attestation.json` = `J(envelope) || LF`

```json
{
  "verification_attestation_sha256": "<sha256 of J(payload)>",
  "payload": {
    "schema": "npsa-g0-mreh-verification-attestation-v1",
    "contract_version": "...",
    "synthetic_fixture": false,
    "study_id": "...",
    "execution_authorization_sha256": "...",
    "experiment_commit": "...",
    "environment_sha256": "...",
    "dataset_manifest_sha256": "...",
    "dataset_episode_binding_sha256": "...",
    "result_manifest_sha256": "...",
    "section9_evidence_bundle_sha256": "...",
    "artifact_inventory": [
      {
        "role": "dataset_episode_binding",
        "relative_path": "...",
        "sha256": "<payload identity = SHA256(J(payload))>",
        "file_sha256": "<optional; SHA256(exact stored file bytes)>"
      },
      {
        "role": "section9_evidence_bundle",
        "relative_path": "...",
        "sha256": "<payload identity>",
        "file_sha256": "<optional>"
      },
      {
        "role": "section9_gate",
        "gate": "<gate_id>",
        "relative_path": "...",
        "sha256": "<payload identity>",
        "file_sha256": "<optional>"
      }
    ]
  }
}
```

**Forbidden in the hashed attestation payload:** any
`registry_record_sha256`, `publication_registry_record` object, or other
registry digest. The registry is strictly **downstream** of the attestation
(§3.3.3 step 10 / §5.2). Verifiers look up uniqueness by
`publication_key = study_id + "|" + result_manifest_sha256` in the authoritative
registry; they do not reconstruct uniqueness from a digest embedded inside the
attestation. An optional non-hashed operator hint file is allowed only if it is
excluded from attestation identity.

`artifact_inventory[].sha256` is **always** the canonical **payload identity**
`SHA256(J(payload))`. It must never be redefined as a whole-file digest.
Optional `file_sha256` is a separately named complete-file digest
(`SHA256(exact stored bytes including envelope + LF)`). Overloading `sha256`
to mean file bytes is forbidden.

##### Inventory verification procedure (binding, gates, bundle)

For every inventory row:

1. Read exact stored file bytes at `relative_path`.
2. Require framing: UTF-8 JSON object envelope + **exactly one** trailing LF
   (`J(envelope) || LF`); reject CRLF, missing LF, extra trailing bytes, or
   non-canonical JSON whitespace inside `J(...)`.
3. Parse envelope keys exactly `{<artifact>_sha256, payload}` (artifact-specific
   sibling digest name as in §3.1 / §3.2 / this section).
4. Reconstruct `identity = SHA256(J(payload))`.
5. Require `identity == envelope.<name>_sha256 == inventory.sha256`, where
   `<name>_sha256` is the artifact’s registered sibling field
   (`binding_sha256` for the dataset-episode-binding envelope — alias of
   `dataset_episode_binding_sha256` in headers —
   `artifact_sha256` for gates, `evidence_bundle_sha256` for the bundle).
6. Require `identity` equals the corresponding attestation/bundle header
   reference (`dataset_episode_binding_sha256`,
   `section9_evidence_bundle_sha256`, or `bundle.gates[gate].artifact_sha256`).
7. If `file_sha256` is present, require
   `file_sha256 == SHA256(exact stored file bytes)` **and** still require steps
   2–6. `file_sha256` alone never establishes identity.
8. Require exact coverage of all non-missing gates (no missing/extra gate rows).

Negative design case (required fixture): payload identity digest is correct in
headers, but stored bytes violate canonical framing (e.g. missing LF, double LF,
unsorted keys inside stored envelope) ⇒ **reject**, even if a caller-supplied
`sha256` string matches `SHA256(J(payload))`.

Rules:

1. Attestation is computed **after** `result_manifest_sha256`,
   `dataset_episode_binding_sha256`, and `section9_evidence_bundle_sha256` are
   finalized.
2. Attestation may reference those digests; **none** of those artifacts may
   reference `verification_attestation_sha256`.
3. Binding and Section 9 artifacts are **not** members of per-run checksum
   manifests and **not** fields of `result_manifest` payload.
4. Production completeness for scientific acceptance requires a verified
   attestation whose cited digests independently reconstruct **and** a verified
   authoritative publication-registry record for the attestation (§3.3.4).
   Missing attestation **or** missing/unavailable registry proof ⇒ cannot be
   scientific PASS (BLOCKED / reject).
5. At most one production attestation may be **accepted** for a given
   `(study_id, result_manifest_sha256)`. Uniqueness is **not** proved by the
   attestation JSON alone, a directory listing, or a caller-supplied claim; it
   is enforced by the publication registry (§3.3.4). Competing later attempts
   produce refusal records without rewriting the first accepted record.
6. Mixed `study_id` / `environment_sha256` / `execution_authorization_sha256` /
   `contract_version` / `experiment_commit` / `synthetic_fixture` across
   attestation, bundle, gates, binding, result, and runs ⇒ reject.
   Any child with `synthetic_fixture=true` cannot be accepted under a
   production (`synthetic_fixture=false`) attestation.
7. Inventory verification follows the payload-identity procedure above
   (never whole-file-bytes reinterpretation of `sha256`).
8. Attestation, bundle, gate, and result payloads must **never** contain
   `registry_record_sha256` or any other registry digest (acyclic rule).

#### 3.3.3 Publication order (topological)

```text
1. episode JSONL bytes + split/dataset manifests
2. study_id (dataset + authorization + experiment_commit + contract_version)
3. environment / arm / batch_schedule digests
4. per-run run_manifest → metrics/predictions/checkpoint → checksum_manifest
5. top-level result_manifest          [WP4 terminal; IMMUTABLE thereafter]
6. dataset_episode_binding            [after dataset; may precede or follow 5,
                                       but must precede 7 when cited by gates]
7. Section 9 gate artifacts           [cite finalized inputs from 1–6 only]
8. section9 evidence bundle           [cites gate digests + result + binding]
9. verification attestation           [cites result + binding + bundle]
10. attestation publication-registry record
    [unique key; first-accept-wins; cites attestation payload identity]
```

Steps 6–10 are proposed `0.1.4-draft` artifacts. Steps 1–5 remain normative
`0.1.3-draft` WP4.

#### 3.3.4 Attestation uniqueness — publication trust boundary

A self-contained attestation object can prove integrity of the artifacts it
cites. It **cannot** prove that no other attestation exists for the same study
result. Uniqueness is therefore an **operational publication** property, not a
pure cryptographic property of the attestation payload.

**Proposed mechanism (design only; not implemented here):** an authoritative,
append-only **attestation publication registry**
`npsa-g0-mreh-attestation-publication-registry-v1`.

| Element | Definition |
|---|---|
| Authorized publisher | An ACL principal authorized to publish under the study’s `ExecutionAuthorization` **record** (the record whose digest equals `execution_authorization_sha256`). Possession of the digest *string* alone is not a capability. Registry writes outside that write-capable authorization are rejected. |
| Publication key | Exact string `study_id + "\|" + result_manifest_sha256` |
| Common record keys | Exact set for every status: `schema`, `publication_key`, `study_id`, `result_manifest_sha256`, `verification_attestation_sha256`, `execution_authorization_sha256`, `experiment_commit`, `environment_sha256`, `synthetic_fixture`, `status`. Unknown keys ⇒ reject. |
| `status=accepted` keys | Common keys only (no prior-* fields). |
| `status=refused_duplicate` keys | Common keys plus exact `prior_registry_record_sha256`, `prior_attestation_sha256`. `verification_attestation_sha256` is the **rejected** attempt. |
| `status=refused_identity_mismatch` keys | Common keys plus exact `mismatch_field` (string). |
| Record identity | `registry_record_sha256 = SHA256(J(payload))`; stored as envelope + LF; **never** embedded in attestation/bundle/gate/result payloads |
| Atomic first publication | For a given `publication_key`, the first successfully committed `status=accepted` record wins. Implementation may use create-exclusive object storage / compare-and-swap / append-only log with monotonic sequence; the design requires **first-accept-wins**, not last-write-wins. |
| Competing attestations | A second payload for the same key does **not** replace the first. Append a `refused_duplicate` record. Retain both attestation byte blobs and both registry records. |
| Verifier check | Independently: (1) reconstruct attestation + inventory per §3.3.2; (2) look up registry by `publication_key` (not via a digest inside the attestation); (3) require exactly one `accepted` record; (4) require `registry.verification_attestation_sha256 ==` reconstructed attestation identity; (5) require auth/commit/env/synthetic agreement. |
| Replacement | Forbidden for production. No mutation of an `accepted` record’s payload. |
| Registry unavailable / empty | Production scientific acceptance is **BLOCKED**. Directory listing of attestation files, caller assertions, or “only one file present” are **not** uniqueness proofs. |
| Cryptography vs authorization | Payload digests prove *what* was attested. The registry + write-capable authorization prove *which* attestation is the accepted publication for that study/result. Compromise of the registry is an access-control failure; schema alone cannot heal it. |

Synthetic fixtures may use an in-memory registry double flagged
`synthetic_fixture=true`; it cannot authorize production PASS.

---

## 4. Canonical serialization and hash algorithms

| Digest | Bytes covered | Notes |
|---|---|---|
| Episode content `episode_sha256` | `J({metadata, token_ids})` (existing) | content identity |
| Episode line `episode_line_sha256` | exact JSONL line including terminating LF | line/file-class digest |
| Split file `file_sha256` | entire split JSONL file bytes | file-class digest |
| Domain binding | `J({domain, records})` | payload identity |
| Root binding (`dataset_episode_binding_sha256`) | `J(binding payload)` | payload identity; envelope sibling may be labeled `binding_sha256` |
| Per-run checksum | `J(payload_without_hash)` (existing WP1/WP4) | payload identity |
| Result manifest | `J(result payload)` | payload identity; digest outside envelope |
| Gate / bundle / attestation identity | `J(payload)` | **canonical DAG identity** |
| Optional inventory `file_sha256` | exact stored `J(envelope)\|\|LF` bytes | never substitutes for identity `sha256` |
| Registry record | `J(registry payload)` | payload identity |

**Uniform reconstructive rule for envelope artifacts (binding, gates, bundle,
attestation, registry records):**

```text
stored_bytes = J(envelope) || LF
envelope = { "<name>_sha256": identity, "payload": payload }
identity = SHA256(J(payload))
require identity == envelope["<name>_sha256"]
```

Hash algorithm: SHA-256 only. No truncated digests. No non-canonical JSON.
Never silently treat identity `sha256` as `SHA256(stored_bytes)`.

---

## 5. Artifact dependency graph

### 5.1 Field-level DAG (normative WP4 + proposed 0.1.4)

Legend: **N** = normative under `0.1.3-draft`; **P** = proposed under
`0.1.4-draft`. Edge = parent payload field contains child digest.

```text
[N] episode JSONL line bytes
      --(reseal)--> [N] episode_sha256
[N] ordered episode_sha256[] + split name
      --(J)--> [N] split_manifest_sha256
[N] split_manifest_sha256 map + dataset seed/generator
      --(J)--> [N] dataset_manifest_sha256

[N] dataset_manifest_sha256 + execution_authorization_sha256
    + experiment_commit + contract_version
      --(build_study_id)--> [N] study_id          (identity string, not a digest)

[N] environment payload --(J)--> [N] environment_sha256
[N] arm payload         --(J)--> [N] arm_manifest_sha256
[N] schedule payload    --(J)--> [N] batch_schedule_sha256

[N] run_manifest payload (embeds study_id, env, auth, commit, arm, schedule, …)
      --(sibling hash)--> [N] run_manifest_sha256
[N] metrics/predictions/checkpoint exact bytes
      --(path digests)--> [N] checksum.artifacts[].sha256
[N] checksum.payload_without_hash {run_manifest_sha256, artifacts[]}
      --(J)--> [N] checksum_manifest_sha256

[N] result.payload {
      dataset_manifest_sha256,
      environment_sha256,
      arm_manifest_sha256,
      schedules[].batch_schedule_sha256,
      runs[].checksum_manifest_sha256,
      failures_sha256, study_id, study_status, …
    } --(J)--> [N] result_manifest_sha256
    *** WP4 publication ends here. No back-edges allowed. ***

[P] binding.payload {
      dataset_manifest_sha256,
      episode_store.splits[].file_sha256,
      domains[].domain_binding_sha256,
      memorization_selection.*_episode_hashes, …
    } --(J)--> [P] dataset_episode_binding_sha256
    (reconstructed from episode store bytes; NOT a result_manifest child)

[P] gate.payload.inputs may cite:
      result_manifest_sha256, checksum_manifest_sha256,
      dataset_episode_binding_sha256, dataset/arm/env digests,
      metrics/prediction digests
    --(J)--> [P] gate.artifact_sha256
    FORBIDDEN in gate.payload: evidence_bundle_sha256, verification_attestation_sha256

[P] bundle.payload {
      result_manifest_sha256,
      dataset_episode_binding_sha256,
      study_id, auth, commit, env,
      gates[].artifact_sha256, …
    } --(J)--> [P] evidence_bundle_sha256

[P] attestation.payload {
      result_manifest_sha256,
      dataset_episode_binding_sha256,
      section9_evidence_bundle_sha256,
      study_id, auth, commit, env, dataset_manifest_sha256,
      artifact_inventory[].sha256   // payload identities only
    } --(J)--> [P] verification_attestation_sha256

[P] registry.payload {
      publication_key, study_id, result_manifest_sha256,
      verification_attestation_sha256, auth, commit, env, status, …
    } --(J)--> [P] registry_record_sha256
    FORBIDDEN: attestation/bundle/gate/result payloads citing registry digests
```

**Identity consistency:** every `*.sha256` edge above that names a binding,
gate, bundle, attestation, or registry artifact means
`SHA256(J(payload))` after canonical envelope+LF parse — not
`SHA256(stored_file_bytes)` unless the field is explicitly named `file_sha256`.

Validation reconstruction steps:

| Edge | Reconstructed by |
|---|---|
| episode → episode_sha256 | reseal `J({metadata,token_ids})` from JSONL bytes |
| episodes → split/dataset | existing WP1 manifest builders |
| run artifacts → checksum | `build_result_checksum_manifest` |
| checksums → result | `build_result_manifest` / deserialize equality |
| store → binding | §3.1 verification procedure |
| finalized inputs → gate | gate verifier card re-execution |
| gates → bundle | §3.2.1 bundle verification |
| inventory paths → payload identities | §3.3.2 envelope parse + `SHA256(J(payload))` |
| result+binding+bundle → attestation | §3.3.2 header/inventory payload-identity equality |
| attestation → registry accepted record | §3.3.4 verifier check |

### 5.2 Forbidden edges

- Any artifact → its own digest inside hashed payload
- checksum/result → binding or Section 9 digests (**corrected**)
- gate → evidence_bundle / attestation digests
- bundle → attestation digest
- child → parent digest in the WP4 chain (contract §7.7.4)
- synthetic_fixture=true artifacts → production attestation acceptance
- attestation/bundle/gate/result → registry digest (registry is downstream only)
- identity `sha256` field ← whole-file bytes (use `file_sha256` if needed)

### 5.3 Checksum membership semantics (resolved)

| Artifact | Per-run checksum child? | Result-manifest field? | Where bound |
|---|---|---|---|
| metrics / predictions / checkpoint | **yes (N)** | via checksum digest | WP4 |
| dataset_episode_binding | **no** | **no** | attestation + bundle/gate inputs |
| Section 9 gate artifacts | **no** | **no** | bundle + attestation inventory |
| Section 9 evidence bundle | **no** | **no** | attestation |
| verification attestation | **no** | **no** | registry + terminal cryptographic root of evidence |
| publication registry record | **no** | **no** | operational uniqueness authority (§3.3.4) |

**Computed first:** WP4 chain through `result_manifest_sha256`.
**Computed last (crypto evidence):** `verification_attestation_sha256`.
**Computed last (acceptance authority):** accepted registry record for the
publication key.
**Completeness:** independent reconstruction of attestation children **and**
verified registry acceptance; missing attestation, missing registry proof, or
unavailable registry ⇒ production acceptance blocked (cannot be PASS).
Known FAIL gate evidence still takes precedence over MISSING (FAIL≻MISSING).
**Study-wide vs per-run:** per-run evidence appears as `scoped_children` inside
study-wide gate artifacts and/or inventory rows; run bytes remain under WP4
checksums.
**Freeze / failure retention:** never rewrite result, checksum, accepted
attestation, or accepted registry record bytes after publication; refused
duplicates append refusal/registry records and retain prior immutable bytes
(§7.5 / §10).

---

## 6. Verification state machine

```text
LOAD result_manifest
  |-- status != completed => REJECT (incomplete study)
  v
VERIFY dataset_manifest bytes/digest
  v
VERIFY environment, arm, schedules, 30 runs (existing WP4/WP5)
  |-- includes encoder/commit identity checks already merged
  |-- result_manifest is IMMUTABLE input hereafter
  v
VERIFY dataset_episode_binding against episode store bytes
  |-- any mismatch => REJECT / FAIL dataset binding gate
  v
LOAD section9 evidence bundle
  |-- missing bundle => all gates MISSING => BLOCKED
  |-- result_manifest_sha256 / environment / auth / commit mismatch => REJECT
  v
FOR each gate in CORRECTNESS_GATES:
  MISSING -> record missing
  PASS/FAIL -> load artifact envelope, recompute J(payload) digest,
               independently verify against finalized inputs only,
               aggregate scoped_children
  v
LOAD verification_attestation
  |-- missing => production acceptance BLOCKED
  |-- inventory: parse envelope+LF; identity=SHA256(J(payload));
  |   mismatch vs header/bundle or bad framing => REJECT
  v
VERIFY publication registry for key study_id|result_manifest_sha256
  |-- unavailable / no accepted record => BLOCKED (not PASS)
  |-- accepted digest != attestation identity => REJECT
  |-- duplicate later records => ignore for acceptance; retain as refuse audit
  v
IF any FAIL -> FAILED_CORRECTNESS (precedence over MISSING)
ELSE IF any MISSING -> BLOCKED_MISSING_CORRECTNESS_EVIDENCE
ELSE -> correctness eligible -> interpretability + Section 8 stats
```

Immutable retention: on FAIL/REJECT, preserve input bytes and write a terminal
failure / refusal / registry refuse record; do not rewrite result, checksum,
binding, accepted attestation, or accepted registry record after outcomes are
visible (contract §7.5 / §10).

---

## 7. Section 9 gate-to-evidence mapping

| Gate | Scope | Existing / required validator | Can run without scientific training? | PASS evidence must include |
|---|---|---|---|---|
| `repository_test_suite` | study_wide | `pytest` on `experiment_commit` | yes | junit/canonical report digest, command, python/torch/numpy versions, pass counts, source commit |
| `dataset_determinism_balance_disjointness` | study_wide | WP2 balance, overlap, shortcut; determinism regen | yes | dataset digest, binding digest, balance/overlap/shortcut report digests, regen equality proof |
| `prefix_invariance_future_token_leakage` | study_wide (+ optional per-template samples) | `audit_integrated_causality` / prefix tests | yes (fixture or registered non-outcome samples) | audited episode digests, encoder/version policy, pass/fail matrix |
| `kia_current_block_exact_record_encoder_version` | study_wide | store/causal audits | yes (same) | store snapshot digests, publication boundary checks |
| `abc_intervention_integrity` | per_arm / study_wide | `intervention_audit` / arm fingerprints | yes (arm construction only) | pre/post fingerprints for all seeds, config digests |
| `graph_output_disabled_integrity` | per_arm (B) | arm B graph-output proofs | yes | B-specific zero-influence checks bound to arm manifest |
| `relation_edges_disabled_integrity` | per_arm (C) | arm C relation-energy proofs | yes | C-specific zero energy/grad checks bound to arm manifest |
| `ordinary_chunkwise_reference_equivalence` | study_wide | integrated reference comparison tests | yes | tolerance, compared commit, max abs diff |
| `numerical_finiteness` | per_run | metrics finiteness flags / scan | **no** (requires run metrics) | per-run metrics digest + assertion all finite |
| `registered_budget_and_evaluation_completion` | per_run | WP4 manifests/metrics | **no** | 600 updates, 7 eval steps × 4 domains, checkpoint present |
| `artifact_and_provenance_integrity` | study_wide | WP4 checksums + binding (not the evidence bundle) | after result+binding finalized; before bundle | result digest, binding digest, env/arm/checksum digests as **inputs**; gate digest ≠ result digest |
| `training_evaluation_contamination_absence` | study_wide | schedule + split membership audit | yes for schedule plan; complete with run logs | proof eval domains’ non-memorization episodes ∉ train batches |

**Rule:** a gate that cannot be reconstructed from declared inputs and bytes
cannot be PASS. Free-text or boolean-only artifacts are rejected.

**Implementation-GO freeze requirement:** before coding validators, each gate
must publish a minimum machine-readable verifier card:

1. declared input digests/paths;
2. deterministic verifier `(module, symbol, source_commit)`;
3. accept/fail predicate;
4. canonical `result` object key set.

Priority freeze order: dataset_determinism_balance_disjointness;
training_evaluation_contamination_absence;
registered_budget_and_evaluation_completion; numerical_finiteness;
artifact_and_provenance_integrity; then remaining gates.

---

## 8. Episode-to-prediction binding mapping

```text
For domain D in REGISTERED_EVALUATION_DOMAINS:
  binding_records = binding.domains[D].records  # 512, ascending episode_id
  For each evaluation step in REGISTERED_EVALUATION_STEPS:
    predictions = predictions[D] grouped by step (512 rows)
    Require:
      predictions[i].episode_id     == binding_records[i].episode_id
      predictions[i].episode_sha256 == binding_records[i].episode_sha256
      predictions[i].target         == binding_records[i].target
      predictions[i].split          == D
    Recompute metric aggregates from predictions (existing WP4 rules)
```

Authoritative target source: derived `EpisodeSpec.target` after reseal of the
episode JSONL line cited by the binding record — **not** the prediction file
alone and not a caller-supplied digest string.

---

## 9. Fail-closed and adversarial cases

| Attack / fault | Required rejection |
|---|---|
| Substituted episode bytes, same `episode_id` | `episode_line_sha256` / reseal mismatch |
| Forged target with matching digest claim | reseal metadata target ≠ record target |
| Wrong split/domain projection | domain/split membership or memorization algorithm mismatch |
| Missing episode in domain | count ≠ 512 or ID set incomplete |
| Wrong dataset manifest | binding `dataset_manifest_sha256` mismatch |
| Detached digest-only binding (no source bytes) | production binding rejected |
| Reused gate artifact from another study | `study_id` / auth / commit header mismatch |
| Incorrect source commit in evidence | header vs study experiment_commit mismatch |
| Mixed authorization | bundle vs run authorization mismatch |
| Forged PASS (random sha256) | artifact path missing or bytes don’t verify |
| Missing audit artifact | state must be `missing` (not silent PASS) |
| Mixed FAIL + MISSING | classification `FAILED_CORRECTNESS` |
| Hash-consistent but semantically invalid result | gate `result` re-execution fails predicate |
| Synthetic binding/evidence on production study | `synthetic_fixture` provenance disagree / blocked |
| Selective rerun evidence replacement post-outcome | new study identity required; old evidence not transferable |
| Cyclic digest (payload contains own digest) | schema reject |
| Evidence/binding inserted into result or per-run checksum | schema/publication reject (cycle class) |
| Attestation cites foreign study/result | identity mismatch reject |
| Second production attestation for same `(study_id, result_manifest_sha256)` | reject; retain first |

---

## 10. Normative version strategy

### Recommendation: prospective `0.1.4-draft` provenance/evidence erratum

This is **not** a typographical erratum. It is a prospective contract version that
adds production evidence/binding schemas while leaving Section 8 inferential
rules and Section 9 scientific predicates unchanged.

**Rationale**

- `study_id` / run IDs already incorporate `contract_version` (`build_study_id`).
- Unlocking production PASS/bindings is an identity-relevant provenance change,
  not a statistical-methodology change.
- A same-version silent schema addendum would allow ambiguous interpretation of
  whether `0.1.3-draft` studies may claim production PASS.

**`0.1.4-draft` must explicitly state**

1. Section 8 statistical rules remain bit-identical to `0.1.3-draft`.
2. Section 9 scientific predicates remain unchanged; only evidence *representation*
   and verification are specified.
3. No G0 equation, arm, budget, seed list or contrast changes.
4. Studies minted under `0.1.3-draft` remain valid historical software artifacts
   but cannot be production-accepted under `0.1.4-draft` without reminting
   identities (no scientific outcomes currently exist to migrate).
5. Production completeness is established by a post-result
   `verification_attestation` that cites finalized `result_manifest_sha256`,
   `dataset_episode_binding_sha256`, and `section9_evidence_bundle_sha256`.
   Binding and Section 9 artifacts must **not** become WP4 checksum or
   result-manifest children.
6. WP4 §7.7.2–7.7.4 publication ending at `result_manifest` remains intact;
   `0.1.4-draft` extends the DAG strictly downstream of that digest.

### Alternative considered and not preferred

A separately versioned addendum that leaves `CONTRACT_VERSION == 0.1.3-draft`
would still need an evidence-schema version inside study identity to avoid
ambiguous PASS. That duplicates version channels. Prefer a single prospective
contract version.

Inserting a new general-purpose top-level checksum that rewrites or replaces
`result_manifest` is also rejected: it would reopen WP4 identities and invite
the same cycle class.

### Effects on WP1–WP5 (implementation later)

| Area | Effect |
|---|---|
| WP1 manifests | unchanged core episode/split digests; add binding projection consumer |
| WP2 audits | emit versioned gate artifacts |
| WP3 arms | emit intervention gate artifacts |
| WP4 runner | unchanged result/checksum schemas; emit attestation only after result freeze |
| WP5 analysis | replace production blocks with reconstructive loaders + attestation check |
| Historical reports | remain immutable; cite `0.1.3-draft` as then-active |

**This design PR does not edit the active contract file.**

---

## 11. Migration and implementation plan (future authorization only)

1. Normative review/merge of `0.1.4-draft` text (separate GO).
2. Implement binding builder that reads episode JSONL bytes only.
3. Finalize WP4 result_manifest first; never rewrite it for evidence membership.
4. Implement Section 9 gate artifact writers for pre-training gates.
5. Implement post-training gate writers for finiteness/budget/provenance.
6. Implement evidence bundle + verification attestation writers.
7. Extend WP5 loader: production PASS/bindings allowed **only** via reconstructive
   verification ending at the attestation.
8. Add synthetic positive/negative tests from §12 (including cycle-rejection cases).
9. Do **not** enable scientific execution in the same authorization.

---

## 12. Required future synthetic design fixtures (not implemented here)

Hand-authored compact fixtures must cover:

1. Valid exact-byte episode provenance → binding PASS.
2. Substituted episode bytes → reject.
3. Forged target → reject.
4. Wrong split/domain → reject.
5. Missing episode → reject.
6. Wrong dataset manifest → reject.
7. Reused audit evidence (foreign `study_id`) → reject.
8. Incorrect source commit → reject.
9. Mixed authorization → reject.
10. Forged PASS digest without artifact bytes → reject.
11. Missing audit artifact → MISSING (not PASS).
12. Mixed FAIL+MISSING → `FAILED_CORRECTNESS`.
13. Hash-consistent semantically invalid gate result → FAIL.
14. Synthetic-to-production provenance substitution → reject.
15. Evidence listed as per-run checksum / result-manifest child → reject (cycle).
16. Attestation missing while gates claim PASS → production BLOCKED.
17. Attestation / bundle / result identity mix → reject.
18. Payload identity correct but stored file framing invalid (missing/extra LF,
    non-canonical envelope JSON) → reject.
19. Inventory `sha256` set to `SHA256(stored_file_bytes)` while payload identity
    differs → reject (forbidden overload).
20. Second attestation for same `(study_id, result_manifest_sha256)` without
    registry first-accept record → BLOCKED/reject; first accepted retained.
21. Caller uniqueness claim / directory listing without registry → not PASS.
22. Registry unavailable → production BLOCKED.
23. Attestation payload embeds `registry_record_sha256` / registry object →
    reject (cycle).

Each fixture should be ≤ a few episodes where possible, except where 512-domain
cardinality is essential (may use reduced synthetic schema flagged
`synthetic_fixture=true` and never production-accepted).

---

## 13. Scientific limitations and outstanding design decisions

### 13.1 Limitations

- Schemas enable trustworthy *eligibility* for Section 8 classification; they do
  not create mechanism evidence.
- Several gates still require future authorized training runs to emit complete
  per-run artifacts; pre-training gates alone never imply positive MREH benefit.
- Memorization fit gates remain interpretability, not Section 9 correctness.

### 13.2 Decision classifications

#### A. Resolved / must-preserve constraints (not open scientific choices)

| # | Constraint | Classification | Notes |
|---|---|---|---|
| 6 | Binding/Section 9 are **not** WP4 checksum or result-manifest children; attestation is the terminal binder | **RESOLVED** | Closes cycle vs §7.7.4 |
| 7 | Parent-digest ban (no `evidence_bundle_sha256` / attestation inside gates) | **REQUIRED BEFORE DOCUMENTATION MERGE** | Must remain explicit |
| 11 | Single production attestation per `(study_id, result_manifest_sha256)` + inventory↔header equality + synthetic_fixture cross-check | **REQUIRED BEFORE DOCUMENTATION MERGE** | §3.3.2 |
| 12 | Binding may be published before or after `result_manifest`, but before gates that cite it | **REQUIRED BEFORE DOCUMENTATION MERGE** | §3.3.3 |
| 13 | Inventory / header / bundle identities are payload digests `SHA256(J(payload))` after envelope+LF parse; optional `file_sha256` is separate | **REQUIRED BEFORE DOCUMENTATION MERGE** | §3.3.2 / §4 |
| 14 | Production `validator.source_commit == experiment_commit` (or frozen allowlist + tree proof) | **REQUIRED BEFORE NORMATIVE 0.1.4 FREEZE** | Reconstructible verifier pin |
| 15 | Attestation uniqueness via authoritative first-accept registry; JSON alone is not uniqueness proof; missing registry ⇒ no PASS; attestation must not embed registry digests | **REQUIRED BEFORE DOCUMENTATION MERGE** | §3.3.2 rule 8 / §3.3.4 |

#### B. Unresolved decisions (do not silently invent)

| # | Decision | Classification | Notes |
|---|---|---|---|
| 1 | Single JSONL per split vs sharded episode layout | **REQUIRED BEFORE NORMATIVE 0.1.4 FREEZE** | Default in proposal = one JSONL/split |
| 2 | `repository_test_suite` full junit vs canonical summary digest | **REQUIRED BEFORE PRODUCTION VALIDATOR IMPLEMENTATION** | Recommend summary+command digest |
| 3 | Minimum causal/prefix audit sample coverage | **REQUIRED BEFORE NORMATIVE 0.1.4 FREEZE** | Scientifically consequential |
| 4 | Study-wide env embed vs bundle-only inherit | **REQUIRED BEFORE NORMATIVE 0.1.4 FREEZE** | Choose exactly one rule; do not leave as "recommended" |
| 5 | Complete 12-gate verifier cards | **REQUIRED BEFORE PRODUCTION VALIDATOR IMPLEMENTATION** | Priority cards before freeze if freeze claims implementability |
| 8 | Memorization source `split=train` vs prediction `split=memorization` | **REQUIRED BEFORE NORMATIVE 0.1.4 FREEZE** | Proposed identity-on-`(episode_id, episode_sha256, target)` |
| 9 | Atomic WP5 digest-slot cutover tests | **REQUIRED BEFORE PRODUCTION VALIDATOR IMPLEMENTATION** | Design rule stated |
| 10 | Source-line → evaluation `episode_id` mapping vs generator IDs | **REQUIRED BEFORE NORMATIVE 0.1.4 FREEZE** | Confirm against WP1 generator |

**Internal contradiction closed:** former checksum-membership requirement vs
acyclic §7.7.4 / gates citing `result_manifest_sha256`.

---

## 14. Security and provenance assessment

| Property | Assessment |
|---|---|
| Episode substitution resistance | Strong if loaders require reseal from file bytes |
| Detached-digest forgery | Blocked by production schema rules |
| Cross-study evidence reuse | Blocked by study_id/auth/commit headers |
| Synthetic escalation | Blocked by `synthetic_fixture` separation |
| Digest cycles | Blocked by envelope-outside-payload + post-result attestation DAG |
| Post-outcome evidence swap | Blocked by immutable result + registry first-accept-wins |
| Checksum/result back-reference to evidence | Explicitly forbidden (§3.3 / §5.3) |
| Payload vs file hash confusion | Separated: identity `sha256` vs optional `file_sha256` |
| Unverifiable uniqueness claims | Rejected; registry required (§3.3.4) |

Residual risk: a malicious actor with write access to the evidence store **or**
the publication registry, and the ability to regenerate consistent bytes for a
*different* unauthorized dataset, could still create a parallel study identity
or corrupt uniqueness enforcement. That is outside cryptographic binding and is
an access-control / authorization concern already covered by
`ExecutionAuthorization` and registry ACL assumptions — not solvable by schema
alone.

---

## 15. Scientific consistency assessment

Preserved without change by this proposal:

- All G0 mathematical equations and operator contracts.
- WP3 A/B/C definitions and fairness accounting.
- Frozen 600-step budget and evaluation schedule.
- Dataset distribution / split / shortcut rules.
- Ten paired seeds and four primary contrasts.
- Section 8 bootstrap, sign-flip, Holm, and classification thresholds.
- Existing stop conditions (§10).

No new statistical acceptance threshold is introduced.

---

## 16. Review checklist for AI-assisted methodology review

Reviewers should answer:

1. Does the binding schema force reconstruction from episode source bytes?
2. Is the hash graph acyclic and aligned with §6.4?
3. Can any path forge production PASS with only digest strings?
4. Is FAIL-before-MISSING preserved?
5. Does `0.1.4-draft` recommendation correctly avoid silent `0.1.3` reinterpretation?
6. Are gate mappings complete for all 12 `CORRECTNESS_GATES`?
7. Which outstanding decisions in §13.2 must be frozen before implementation GO?

### 16.1 Recorded Cursor Task review (ACCEPT WITH FIXES)

Reviewer identity: Cursor Task agent (fresh context), methodology review only.
Not human peer review. Not Codex. Not an implementation approval.

| Severity | Finding | Resolution in this revision |
|---|---|---|
| HIGH | `target` documented as `0..47` entity index | Corrected to answer token ID `18..65` |
| HIGH | WP5 gate digest == binding/result equality conflicted with composite gate artifacts | Added explicit supersession: gate digest = gate artifact bytes; binding/result are child inputs |
| MEDIUM | Gate verifier/`result` schemas not frozen | Added implementation-GO freeze requirement and priority order |
| MEDIUM | Freeze checklist incomplete | Expanded §13.2 |
| LOW | “mechanical erratum” wording | Renamed to provenance/evidence erratum |
| LOW | `two_hop` vs `composition` naming | Documented equivalence |
| LOW | Hash-graph clarity for `file_sha256` | Clarified binding-layer-only provenance |

### 16.2 Second Cursor Task methodology review (ACCEPT WITH FIXES)

Reviewer identity: Cursor Task agent (`14bebac6-cb7d-4db8-830e-5688f948a662`),
fresh context, read-only. Not human peer review. Not an implementation approval.

| Severity | Finding | Resolution in this revision |
|---|---|---|
| HIGH | Gate `artifact_sha256` preimage / trailing-LF ambiguity | Frozen envelope: `SHA256(J(payload))`; on-disk `J(envelope)\|\|LF` |
| HIGH | Memorization flat hash list ≠ WP1 dual-family lists | Aligned to `direct_episode_hashes` + `composition_episode_hashes` |
| HIGH | Bundle verification omitted environment equality | Mandatory `bundle.environment_sha256 == result_manifest.environment_sha256` |
| HIGH | WP5 digest-slot dual-path cutover underspecified | Atomic cutover + production forbids old equality + required negative tests |
| MEDIUM | Scoped multi-arm/run aggregation unspecified | FAIL > MISSING > PASS over `scoped_children` |
| MEDIUM | Binding on-disk LF underspecified vs §7.7 | Stated `J(envelope)\|\|LF` with LF outside hash |
| MEDIUM | Missing `records[i]` ↔ `ordered_episode_sha256[line]` equality | Added to §3.1.4 verification |
| MEDIUM | Production `target∈[18,65]` vs WP5 vocab range | Documented intentional `0.1.4` tightening |
| LOW | Metadata has no literal `target` field | Clarified derived `EpisodeSpec.target` |
| LOW | Prior AI review is not peer review / GO | Reaffirmed |

### 16.3 Third Cursor Task review — provenance DAG / cycle correction

Reviewer identity: Cursor Task agent (`a69bd369-1e82-44f0-8a92-d89dd303c343`),
fresh context, read-only. Not human peer review. Not merge authorization.

**Verdict: ACCEPT WITH FIXES.** Explicit: confirmed cycle is fixed; proposed
digest DAG is **acyclic**.

| Severity | Finding | Resolution in this revision |
|---|---|---|
| HIGH | Attestation inventory vs header/gate digest equality underspecified | §3.3.2 rule 7 + §13.2 A#13 |
| HIGH | Unfrozen operational evidence density / verifier cards (freeze scope) | Kept in §13.2 B; not silently closed |
| MEDIUM | §2.2 still implied binding might become a checksum child | Rewritten to forbid child membership |
| MEDIUM | `synthetic_fixture` cross-artifact not in attestation rule 6 | Added to rule 6 |
| MEDIUM | Study-wide env embed still “recommended” | Left as freeze decision §13.2 B#4 (must pick one) |
| MEDIUM | `validator.source_commit` not pinned to experiment commit | Added production pin rule |
| MEDIUM | §13.2 mixed open decisions with preserve-items | Split into A/B tables |
| LOW | `binding_sha256` vs `dataset_episode_binding_sha256` naming | Canonical name documented in §4/§5 |
| LOW | Refusal-record schema missing | Minimal refusal envelope added |

Documentation-merge readiness (reviewer’s assessment, **not** authorization):
conditionally ready after these fixes; normative freeze and validators remain
blocked by §13.2 B.

### 16.4 Fourth Cursor Task review — payload identity vs uniqueness

Reviewer identity: Cursor Task agent (`9cf89bc2-5c4b-4a1b-8f3d-3fdcb349634c`),
fresh context, read-only. Not human peer review. Not merge authorization.

**Verdict: ACCEPT WITH FIXES.**

| Severity | Finding | Resolution in this revision |
|---|---|---|
| HIGH | Attestation payload embedded `registry_record_sha256` → attestation↔registry cycle | Removed from hashed attestation; registry lookup by `publication_key` only; rule 8 + fixture 23 |
| MEDIUM | “Holder of digest” as authorized publisher | Reworded to write-capable ACL principal under `ExecutionAuthorization` record |
| MEDIUM | Refuse-record key sets underspecified | Exact keys per `accepted` / `refused_duplicate` / `refused_identity_mismatch` |
| MEDIUM | Rules omitted attestation↛registry forbid | Added rule 8 |
| LOW | `binding_sha256` vs `dataset_episode_binding_sha256` alias | Documented in inventory step 5 |
| LOW | Missing registry-in-attestation fixture | Added fixture 23 |

Explicit reviewer answers after fixes intended by this revision:

- Payload-identity semantics: consistent (`sha256` = `SHA256(J(payload))`; optional `file_sha256` separate).
- Uniqueness: cryptographic integrity ≠ operational registry authority.
- DAG: acyclic when attestation does not cite registry digests.
- §13.2 B: remains explicitly open.

Documentation-merge readiness (reviewer): conditional after HIGH fix —
**not** merge authorization.

---

## 17. Recommendation for future GO / NO-GO

| Item | Recommendation |
|---|---|
| Continue design review of PR #14 | GO |
| Documentation-only merge of corrected proposal | **Conditional GO recommendation** after payload/file digest split, registry uniqueness boundary, and attestation↛registry acyclicity; **merge itself is NOT authorized by this task** |
| Implement `0.1.4-draft` normative text | Separate normative-contract GO after §13.2 B freeze decisions |
| Implement production validators | Separate implementation GO after `0.1.4-draft` freeze |
| Scientific preflight / data / train / eval / analysis | NO-GO |

**Stop condition for this task:** corrected proposal + independent review only.
**Do not merge PR #14 under this authorization.**
