# T-H1 Assumption Enforcement and Card 4 Production Evidence Handoff

**Status:** DRAFT GAP MAP — **NOT DECISION-READY / NOT ADOPTED / NOT ACTIVATED**  
(Authorizes neither Card 4 writer GO nor predicate freeze until §5 review
corrections are accepted in a subsequent GO.)  

**Document ID:** `npsa-g0-mreh-t-h1-assumption-enforcement-card4-handoff-2026-11-04`  
**PR #19 squash:** `f1d83887021383cf269d5ddc610048132ca8ea76`  
**Verified `main` tip at assessment start:** `f1d83887021383cf269d5ddc610048132ca8ea76`  
**Active contract:** `0.1.3-draft`  
**Authorization:** CONDITIONAL GO — documentation-only gap assessment after PR #19
merge. No code implementation, freeze, activation, or experiments.

**Related:**  
`reports/G0_MREH_H1_STRUCTURAL_CAUSALITY_PROOF_OBLIGATIONS_2026-11-04.md` (T-H1)  
`reports/G0_MREH_STRUCTURAL_CAUSALITY_AND_REFERENCE_CORRECTNESS_AUDIT_2026-11-04.md`  
Prospective erratum Card 4 (INCOMPLETE).

H1 remains **CONDITIONAL**. Decision Card A **OPEN-SCIENTIFIC**. Interim **C4
RETAIN**. Card 4 production PASS **NO-GO**. Software tests ≠ MREH mechanism
benefit.

---

## 1. Purpose

Provide a gap map (not yet decision-ready for implementation/freeze GOs) of:

1. How a **future** production verifier could reconstruct and validate T-H1
   assumptions A0, A1, A2, A3, A5.  
2. Which assumptions are already mechanically enforced vs external trust.  
3. A compact **proposed** (unadopted) Card 4 evidence contract independent of
   Card A sample density.

Distinguish **mathematical causal independence** (T-H1) from **finite numerical
execution** / exception behavior (runtime success does not prove T-H1, and
raising on bad stores does not by itself close A1 for illicit prepopulation
before staging).

T-H1 **does not** cover arbitrary custom MREH graphs.

---

## 2. Enforced versus unenforced T-H1 assumptions

| ID | Content | Mechanical today | External trust | Future verifier reconstruction |
|---|---|---|---|---|
| **A0** | Registered A/B/C `IntegratedNPSA`, D=2, sequential stage ops, registered Linear graph | **Partial.** `arms.build_registered_reference` / `construct_registered_arms`; `intervention_audit.audit_arm_bundle` locks type, config, D=2, no `forward` override, registered nodes/edges; `NPSAStage` hard-codes `delta_memory_sequential` + `sequential_affine_scan` (`stage.py`) | Caller must use registered construction + audit; alternate `IntegratedNPSA(custom_graph)` possible | Require arm-bundle audit digests; config/fingerprint SHA; assert stage module call sites remain sequential; reject non-registered constructors |
| **A1** | Prefix-consistent store: at block `c` snapshot = chunks `{0…c−1}` (empty if `c=0`); public APIs only; no future-chunk prepopulation | **Partial (API-local).** Empty `SessionStore.__init__`; append-only `stage_chunk`/`publish` with `chunk_id == chunk_count`; integrated publish **after** logits; registered runner starts empty. `store_audit` checks coherence/spans/encoder — **not** per-block prefix (`chunk_count==c` at prepare) | No private `_snapshot` mutation; no illicit prepopulation; **`snapshot()` returns a live object whose tensor fields remain in-place mutable** — digests must seal **copied** bytes, not assume immutability by frozen dataclass alone; `prepare_block` shortlists whatever IDs the snapshot exposes | **Per-block** attestation: `store_version`/`chunk_count`/`chunk_ids` vs `c`; spans end before block start; seal copied snapshot payload digests; reject non-empty store at episode start; process/sealed-API trust against private mutation; do **not** equate `audit_store_snapshot` alone with A1 |
| **A2** | Encoder-version consistency | **Partial (caller-supplied expected version).** `snapshot`/`prepare_block`/`store_audit` reject mismatches when expected version is passed; `get_record` encoder check is optional | Correct version **string**/clock policy; consistent-but-wrong label not semantic | Replay with recorded `encoder_version` + `encoder_policy` digest; FAIL on mismatch |
| **A3** | Pointwise registered maps (Linear last-dim); vocab head may have bias | **Partial on registered arm path.** Ctor uses bias-free Linear for obs/edges/`relational_*`; audit checks obs, edge_predictors, output projection. **`DenseMREHGraph` does not enforce Linear.** `relational_initial`/`cue` weakly audited; **`vocabulary_head` not Linear-audited** (default bias=True) | Custom modules; trust that `nn.Linear` is pointwise in leading axes | Full module census including initial/cue/`vocabulary_head`; reject non-Linear predictors; optional permute-time probe |
| **A5** | Exclude unsupported custom predictors/maps, future-chunk stores, forward overrides, and other T-H1 residual breakers | **Only if registered audit is mandatory.** Audit blocks forward override + some registered shapes; graph API still accepts custom `nn.Module` | Theorem scope ≠ universal ban. Residual breakers also include: custom **observation maps**, switching stage to **chunkwise/parallel**, encode/publish from **`fused`**, post-construction module swaps | Gate on `audit_arm_bundle` + empty-store-at-start + config SHA + attest sequential stage call sites + encode-from-`pre_fusion` + deny private store injection / non-Linear maps |

### Mathematical causality vs finite execution

| Concept | Meaning |
|---|---|
| T-H1 causal independence | Output tensors at `t` mathematically independent of tokens `>t` and unpublished current chunk under A0–A3, A5, L0 |
| Successful finite run | A particular forward completed without exception — **does not** establish T-H1 |
| Exception / fail-closed | Store/API rejects some illegal states — **does not** alone prove all A1 violations are unreachable before shortlist use |

---

## 3. Card 4 production evidence contract proposal (**NOT ADOPTED**)

**Gate:** `kia_current_block_exact_record_encoder_version`  
**Posture:** independent of Card A empirical sample density (Option 2).  
**Activation:** **NO-GO** until a separate freeze GO.

### 3.1 Authoritative inputs / source bytes

| Input | Role |
|---|---|
| Sealed store snapshot bytes / `StoreSnapshot.validate` digests | Exact-record integrity |
| Session id, encoder_version, store_version | Identity / clock |
| Published `ChunkRecord` fields (token spans, content hash, key/summary) | Exact record |
| Arm id, paired seed, model_state / encoder_version at audited step | Run identity |
| Validator provenance (module path + version / commit) | Reconstructibility |

### 3.2 Validation surface (existing utilities — not production PASS)

**Mandatory structural checks for any future Card 4 PASS** (must not pull in
Card A prefix-equality / mutation densification):

- `store_audit.audit_store_snapshot` / `audit_session_store`  
- `StoreSnapshot.validate` / coherence / exact-record hashes  
- Absolute chunk spans; staging invisible until `publish`  
- Integrated encode from **`pre_fusion`** (no fused feedback)  
- **Publication-boundary** predicates (authoritative structural fields, e.g.
  prepare-time `chunk_count == chunk_id`, shortlist/selected IDs `< c`) —
  extractable from `causal_audit` **without** requiring its prefix-equality /
  `+1` mutation operator

`store_audit` alone does **not** implement prepare-time invisibility.

### 3.3 Required identities (proposed default — unfrozen)

- Arms **A, B, C**; all ten `REGISTERED_PAIRED_RUN_SEEDS`  
- Reconstructible step-0 (`u=000` identity-bound) and sealed step-600  
- Session traces under registered encoder clock  
- **Freeze must still name** which sessions/episodes/blocks are sealed for
  Card 4 (structural identity cells) — independence from Card A means
  **density does not inherit**, not that the identity set may remain blank  
- **Not** required to equal Card A episode census

### 3.4 Proposed result schema fields (unadopted)

| Field | Meaning |
|---|---|
| `gate` | `kia_current_block_exact_record_encoder_version` |
| `state` | `pass` \| `fail` \| `missing` |
| `store_snapshot_digest` | SHA-256 of sealed validated snapshot payload |
| `publication_boundary_ok` | bool — current chunk invisible at prepare; publish after block |
| `encoder_policy` | expected encoder_version / policy id |
| `session_id` | session identity |
| `store_version` | root store version at attestation |
| `arm` / `paired_run_seed` / `model_state_sha256` | run binding |
| `validator_provenance` | code identity |
| `attestation_edge` | link into publication / attestation DAG (parent artifact digests) |

### 3.5 PASS / FAIL / MISSING (proposed — unadopted)

| Outcome | Condition |
|---|---|
| **PASS** | Frozen Card 4 predicate satisfied on required identity set; exact records validate; encoder matches; **mandatory** `publication_boundary_ok`; digests reconstruct from sealed copied source bytes; **does not** require Card A sample completeness or prefix-equality audits |
| **FAIL** | Invisible current-block read detected; encoder/store version mismatch; corrupt exact record; publication-order violation; digest mismatch |
| **MISSING** | Required Card 4 artifact / writer output absent for an included identity |
| Precedence | **FAIL ≻ MISSING** |

### 3.6 Attestation / publication DAG

Card 4 results should be first-class attestation nodes referencing:

- arm-manifest / intervention fingerprints (A0/P7 adjacency),  
- encoder_version / model_state digests (A2),  
- store snapshot digests (A1/exact record),  

without depending on Card A episode-sample digests for PASS density.

### 3.7 Missing production components (blockers)

1. Frozen independent PASS predicate text (today: INCOMPLETE / inherits Card A).  
2. Production **evidence writer**.  
3. Registered result schema binding in analysis evidence envelopes.  
4. Mandatory identity set freeze.  
5. FAIL/MISSING writer precedence tests.  
6. Separate authorizing freeze GO.

**Card 4 production PASS: NO-GO.**

---

## 4. Smallest next authorizations

This gap map is **not** itself an implementation or freeze authorization.

| Priority | Authorization | Purpose |
|---|---|---|
| 0 | **Accept corrected gap map** (docs) | Close M1–M5 review items before engineering GO |
| 1 | **Card 4 evidence-writer + schema implementation GO** (engineering) | Close missing writer/schema without activating PASS |
| 2 | **Card 4 independent predicate freeze GO** (scientific/normative) | Adopt Option 2 PASS/FAIL/MISSING; break Card A inherit; freeze structural identity cells |
| 3 | **Optional T-H1 assumption-attestation GO** | Mechanically emit A0–A3/A5 checks (incl. sealed snapshot copies, sequential stage, `pre_fusion` encode) |
| — | Decision Card A freeze | Still needs C2+B/`k` vs C3 vs continue C4 — **separate** |

Do **not** combine Card 4 activation with Card A freeze in one GO.  
Card 4 PASS ≠ closing T-H1 assumptions.

---

## 5. Independent methodology review

**Agent:** [Review T-H1 Card4 handoff](c375ab38-6475-4fb9-80f6-6f94d387f865)  
**Initial verdict:** REQUEST-CHANGES → corrections applied below.  
**Posture retained:** Card 4 PASS NO-GO; H1 CONDITIONAL; Card A OPEN; C4 RETAIN.

| ID | Severity | Finding | Correction |
|---|---|---|---|
| M1 | MAJOR | A1 omitted live snapshot / mutable tensor trust boundary | Sealed **copied** digests; per-block prefix attestation; `store_audit` ≠ A1 |
| M2 | MAJOR | `publication_boundary_ok` optional vs required contradiction | Mandatory structural publication-boundary checks; no Card A prefix-equality coupling |
| M3 | MAJOR | A5 residual breakers incomplete | Widened denylist: obs maps, sequential stage, `pre_fusion` encode, module swaps |
| M4 | MAJOR | Card 4 identity cells underspecified | Freeze must name sessions/episodes/blocks; density ≠ blank set |
| M5 | MAJOR | “DECISION-READY” overclaim | Downgraded to **DRAFT GAP MAP / NOT DECISION-READY** |
| m1–m5 | MINOR | Vocab-head audit gap; A2 partial; etc. | Reflected in table columns |

**No production PASS granted.**

---

## 6. Explicit non-claims

- No Card 4 PASS.  
- No Card A freeze / no `k=32` adoption.  
- No `0.1.4-draft` activation.  
- No claim that T-H1 covers arbitrary graphs.  
- No MREH mechanism benefit.
