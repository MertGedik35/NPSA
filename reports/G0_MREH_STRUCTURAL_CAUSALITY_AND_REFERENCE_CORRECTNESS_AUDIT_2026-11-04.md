# G0-MREH Structural Causality and Reference Correctness Audit

**Status:** READ-ONLY SCIENTIFIC / ENGINEERING EVIDENCE ASSESSMENT  
**Document ID:** `npsa-g0-mreh-structural-causality-audit-2026-11-04`  
**Baseline `main`:** `09fa0972886f26137b411826472c551c58cc6997`  
**Active contract:** `0.1.3-draft`  
**Prospective `0.1.4-draft`:** NOT ACTIVE  
**Authorization:** SCOPED GO — structural causality and reference correctness
audit only. No implementation, freeze, activation, validators, preflight,
dataset generation, training, evaluation, or model execution.

Software tests, structural arguments, and documentation acceptance are **not**
MREH mechanism benefit.

---

## 1. Executive assessment

The implemented G0 integrated reference enforces causality primarily through
**(a)** sequential delta-memory and affine scan, **(b)** an absolute KIA
routing-block clock with immutable pre-block snapshots and post-block atomic
publication, and **(c)** late fusion that does not write back into routing,
memory, or earlier stages.

**No confirmed future-information leakage path** was identified by **static
call-graph inspection** of the reviewed integrated path under the explicit
assumption that callers use the registered APIs as written
(`IntegratedNPSA._forward_session`, `SessionStore.snapshot` / `stage_chunk` /
`publish`, sequential stage operators). Registered test suites are **cited by
name only and were not re-executed under this GO**; absence of a static leak is
therefore not an empirical re-verification claim.

However, **universal causality is not S1-proven for the full integrated
system**. Most end-to-end guarantees remain **S3** (deterministic tests on
fixtures) or **S4** (mutation audits on finite episodes/weights). Core
operators have stronger **local lemma candidates** (sequential read-before-write;
lower-triangular composition; store invisibility until publish) that can support
**local S1** only under explicit assumptions listed in §4, but the composition
into a complete integrated proof is incomplete (**S2**).

Decision Card A remains **OPEN-SCIENTIFIC** with interim **C4**. Card 4 can
be designed as an independent structural predicate, but **must not be PASS**
today. Candidate `k=32` is an **unadopted engineering sensitivity choice**,
not a scientifically preferred freeze value.

**Freeze GO recommendation:** **NO-GO** for Decision Card A until structural
gaps below are either closed by reviewable lemmas or explicitly accepted as
bounded empirical residual risk under a frozen sample policy.

---

## 2. Repository baseline and scope

| Check | Result |
|---|---|
| `main` SHA | `09fa0972886f26137b411826472c551c58cc6997` — **matches** |
| Worktree at audit start | Clean on `main` |
| Active contract header | `0.1.3-draft` |
| `CONTRACT_VERSION` | `"0.1.3-draft"` in `runner_config.py` |
| PR #14–#17 docs on `main` | Present under `docs/proposals/` / reports |

**In scope:** static inspection of contracts, integrated/KIA/MREH/core code,
existing tests and auditors.  
**Out of scope:** code changes, pytest execution under this GO (historical
test names are cited as **registered suites**, not re-run here), WP6,
preflight, datasets, training, forwards for new weights.

**Primary sources:** `AGENTS.md`; `docs/spec/NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md`;
`docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md`; `docs/spec/NPSA_v1.4.1_ADDENDUM.md`;
PR #14–#17 proposals; `src/npsa/{core,kia,mreh,model,experiments/mreh_isolation}/`.

---

## 3. Actual causal dependency graph

Causality is **not** implemented as an attention tril mask. The integrated
path is:

```text
token_ids
  → token_embedding + position_embedding            [integrated.py ~171–174]
  → for absolute block c = [s_c, e_c]:
       snapshot S_c = store.snapshot()              [published only]
       prepare_block(S_c, previous_final H^D)       [block query + TopW]
       for stage ℓ ∈ {0,1}:
         read_prepared(H^(ℓ-1)_block)               [token TopK]
         NPSAStage: Δ-mem → dendrite → 2×2 scan
       pre_fusion = H^D
       MREH(initial(H^D), cues(H^D))                [per-token, same t]
       fused = H^D + W_rel · graph
       logits = vocab_head(fused)
       encode+stage+publish ChunkRecord from H^D    [visible at c+1]
       previous_final = H^D[last]
```

### 3.1 Per-quantity influence at absolute position `t` in block `c`

| Quantity | Past `u<t` | Current `t` | Future same block | Prev published blocks | Current block pre-publish | Future blocks |
|---|---|---|---|---|---|---|
| Embedding at `t` | no | yes | no | n/a | n/a | no |
| KIA block query / shortlist | last `H^D` of `c−1` (+ root) | **no** | **no** | yes (keys) | **invisible** | no |
| KIA token context at `t` | via stage hidden / payloads | yes (query) | no for earlier reads† | selected past | **invisible** | no |
| Δ-memory / scan / dendrite | yes (state) | yes | no | via carried `StageState` | local hidden only | no |
| `H_t^D` / unfused logits | yes | yes | no | yes (indirect) | not via store | no |
| MREH / fused / logits | via `H_t^D` | yes | **conditional‡** | via `H_t^D` | no | no |
| Published chunk `c` | pooled after **all** block outputs | — | — | — | staged then published | visible `c+1` |

† Shared block shortlist from one `prepare_block`; each stage runs its own
`read_prepared` / token TopK on that shortlist (`integrated.py` L254–273).  
‡ **Conditional on pointwise (row-independent) MREH maps.** Registered
integrated wiring uses per-row `nn.Linear` initial/cue maps over the block
time axis. `DenseMREHReference` can accept arbitrary `edge_predictors`; a
non-pointwise predictor could mix future rows. Treat “no future same block”
for MREH as **S2 unless pointwise maps are assumed**.

**Implementation anchors:**

- Block loop / late fusion / publish-after-logits:
  `IntegratedNPSA._forward_session` —
  `src/npsa/model/integrated.py` L250–336.
- Stage sequential ops only:
  `NPSAStage.forward` — `src/npsa/model/stage.py` L125–145
  (`delta_memory_sequential`, `sequential_affine_scan`).
- Δ-memory read-before-write:
  `delta_memory_sequential` — `src/npsa/core/memory.py` L113–122.
- Exclusive prefix for chunkwise reference:
  `_delta_memory_parallel_block` — `memory.py` L147–151.
- Affine composition (full lower-triangular 2×2, not forced `b·λ`):
  `compose_affine` — `src/npsa/core/scan.py` L18–46.
- Block query without current-block tokens:
  `make_block_query` — `src/npsa/kia/routing.py` L191–201.
- Staging invisible; atomic publish:
  `stage_chunk` / `publish` — `src/npsa/kia/store.py` L238–359.
- Encode after completion:
  `encode_completed_block` — `routing.py` L179–189.

**Architectural intent vs data dependency:** comments and “causal” naming are
not evidence. The dependencies above follow **actual tensor producers/consumers**
in the cited call sites.

**Block-vectorized vs token-serial contract prose:** the isolation/integration
contracts describe per-token stage→MREH→logit ordering. The implementation
completes **all stage tokens in the block**, then runs MREH/logits for the
whole block (`integrated.py` L268–300). Equivalence to a token-serial schedule
requires **row-independent** MREH/fusion maps (same assumption as ‡). This
schedule gap is part of **H1**, not a confirmed leak under registered Linear
maps.

---

## 4. Invariant-by-invariant evidence classification

Evidence classes:

- **S1** structural proof (assumptions + dependency argument + code path).
- **S2** incomplete structural argument.
- **S3** deterministic registered tests / fixtures.
- **S4** empirical audits (episodes × weights × mutations).
- **S5** unsupported.

**S1 labeling rule used here:** an invariant is marked S1 only as a **local
lemma candidate** with the assumptions in the Gap/Assumptions column. S1 does
**not** mean a completed integrated universal proof.

| Invariant | Contract | Implementation | Existing tests (registered suite names; **not re-run in this GO**) | Class | Assumptions / future-info risk | Gap |
|---|---|---|---|---|---|---|
| Δ-memory read-before-write (sequential) | v1.4 / AGENTS | `memory.py` L113–122; `stage.py` L125–127 | `test_stage_delta_memory_reads_before_first_write`; `test_future_changes_do_not_affect_earlier_delta_reads` | **S1** (local) + S3 | Inputs `key/value/query` at step `t` contain no future tokens | Illegal future inputs are caller-dependent |
| Chunkwise Δ-memory ≡ sequential | v1.4 algebra | `delta_memory_chunkwise` / exclusive prefix L147–151 | `test_chunkwise_delta_matches_sequential_float64`; float32 tolerance tests | **S2** algebra + **S3** numeric | Exclusive `cat(I, prefix[:-1])` correct | Integrated path does **not** call chunkwise |
| Affine 2×2 full composition (algebra) | v1.4 Eq.28 | `compose_affine` L37–45 | scan composition tests in `test_scan.py` | **S1** (algebra only) + S3 | Exact float ring; maps shaped as contracted | Algebra ≠ temporal causality by itself |
| Sequential scan causal in time | v1.4 | `sequential_affine_scan` L129–146 | `test_future_changes_do_not_affect_earlier_structured_readouts` | **S1** (local) + S3 | Coeffs/biases at `t` independent of tokens `>t` | Stage builds coeffs from same-`t` features |
| Parallel ≡ sequential scan | v1.4 | `parallel_affine_scan` L149–159 | `test_parallel_scan_matches_sequential_float64`; grad FD tests | **S2**+**S3** | Associative prefix correct | Not on integrated hot path |
| Absolute routing-block spans | addendum / §5.3 | `absolute_block_spans`; store span checks | `test_i1_...`; causal_audit spans | **S1** (span arithmetic) + S3 | `routing_block_size` matches contract; 1-based spans | Auditor requires size 8 for G0-MREH episodes |
| Current chunk invisible until publish | addendum #4 | `stage_chunk` then `publish` after logits L307–319 | `test_kia_store` staging; `test_i1_...`; causal_audit `chunk_count == chunk_id` | **S1** (store API) + **S2** (all consumers) + S3 | Consumers only use `snapshot()`; no private `_snapshot` writes | Snapshot object is a live reference; publish replaces store pointer (does not mutate prior validated object in place) |
| Shortlist / TopK exclude current/future | addendum | `prepare_block` / `read_prepared` on snapshot records | causal_audit shortlist/read checks; `test_kia_causality` | **S2**+**S3**/**S4** | Snapshot contains only published IDs `< c` | Policy surface `flat`/`full` less audited for Card A |
| Exact-record + encoder_version validate | addendum / Card 4 | `StoreSnapshot.validate*`; `records.py`; `store_audit.py` | `test_kia_store`; `test_mreh_isolation_store_audit` | **S1** (on a given snapshot if validate runs) + S3 | Caller invokes validate / audit | Production writer / Card 4 PASS schema missing |
| No late-fusion feedback into routing/memory | G0 integration contract | encode/publish from `pre_fusion`; `previous_final = pre_fusion[-1]` L307–336 | `test_i3_zero_relational_projection_...` | **S1** (this integrated path) + S3 | This `_forward_session` path only | Alternate API encoding `fused` would break the lemma |
| MREH no cross-time edges in integrated use | MREH ref | `mreh(initial,cues)` on block `[T_b, D]` | `test_integrated_graph_states_match_direct...`; standalone causal tests | **S2**+**S3** | Pointwise/`Linear` maps; no time-mixing predictors | Arbitrary `edge_predictors` not covered |
| End-to-end prefix invariance under all future tokens | Card A / §11 | full stack | `audit_integrated_causality`; `test_i2_future_mutation_...` | **S4** (+ local lemmas) | Reviewed path + registered operator | Finite mutations ≠ universal |
| A/B/C preserve causal boundaries | WP3 | arm construction / intervention audits | WP3 intervention tests (registered) | **S3** | Registered interventions only | Not re-derived structurally in this audit |

---

## 5. Structural proof gaps

1. **Integrated composition lemma missing (H1):** Local lemma candidates
   (sequential Δ-memory, sequential scan, post-logit publish, no fused feedback)
   plus the **block-vectorized vs token-serial schedule equivalence** (pointwise
   MREH maps) are not assembled into a single reviewable proof that *every*
   tensor feeding position `t` excludes tokens `> t` and unpublished chunk `c`.
2. **Parallel/chunkwise not on integrated path:** Equivalence is S3-supported for
   core ops; deploying them in stage without repeating integrated causal audits
   would reopen risk.
3. **Store invisibility is API-local S1:** Relies on consumers only reading
   `snapshot()`. Reviewed integrated/KIA paths comply; a global “no private
   field access” invariant is not mechanically enforced.
4. **KIA TopK eligibility** depends on snapshot contents and scoring code;
   shortlist exclusion of `≥ chunk_id` is strongly tested (S3/S4) but not a
   closed-form S1 over all policies (`kia`/`flat`/`full`).
5. **Gradients:** FD / matching tests exist for scan/delta references
   (`test_gradients.py`); discrete Top-K routes are not globally differentiable
   (AGENTS.md) — not a future-token leak by itself, but limits “gradient
   causality” claims.
6. **No confirmed Critical leakage** in the statically reviewed path; remaining
   issues are **High** (incomplete composition proof) or **Medium** (empirical
   coverage). Test suites were not re-run in this GO.

---

## 6. Existing test and reference-equivalence coverage

### 6.1 Core references

| Pair | Equivalence basis | Tolerance |
|---|---|---|
| `sequential_affine_scan` vs `parallel_affine_scan` | Associative `compose_affine` + tests | float64 match tests; registered float32 tolerance tests |
| `delta_memory_sequential` vs `delta_memory_chunkwise` | Exclusive associative prefix + tests | float64 / float32 as registered |
| Gradients of parallel/chunkwise | Finite-difference tests | Registered FD settings |

**Not claimed exact** where only tolerance-bounded equality is demonstrated.

### 6.2 Integrated / KIA

- Execution partition invariance (chunk size) — registered integrated/KIA tests.
- Future mutation preserving earlier outputs/routes — `test_integrated_causality`,
  `test_kia_causality`.
- Width/K policy equivalences — `test_kia_equivalence`, integrated controls.

### 6.3 Untested / weaker paths for prefix invariance

- Integrated stage using chunkwise/parallel operators (not current code).
- Arbitrary mutation operators beyond `+1 mod vocab` at cuts 21/8/16.
- All model states/arms/seeds/episodes (Card A open).
- Production evidence writers (missing).

---

## 7. Existing causality verifier (`causal_audit.py`)

Exact behavior of `audit_integrated_causality`
(`src/npsa/experiments/mreh_isolation/causal_audit.py` L67–196):

| Item | Value |
|---|---|
| Forwards | 4 (baseline + 3 mutations) |
| Cuts (call order) | 21 (`TARGET_POSITION`), 8 (`ROUTING_BLOCK_SIZE`), 16 (`2×ROUTING_BLOCK_SIZE`) |
| Mutation | `(token + 1) % vocab_size` on suffix |
| Compared tensors | fused/unfused logits; pre/fused/stage hiddens; MREH `graph_states` — exact `atol=0` prefix equality |
| Prefix stops | `ANSWER_POSITION+1` (21); `8`; `16` |
| Snapshot / publication | spans `((1,8),(9,16),(17,24))`; `snapshot_version==chunk_id`; `published_version==chunk_id+1`; `chunk_count==chunk_id` at prepare |
| Shortlist / KIA IDs | no candidate `≥ chunk_id` |
| Routing stability | block_query / shortlist equal under target & query-block mutations |
| Answer-prefix KIA context | stages in block 2 compared through answer offset |
| Default encoder_version | `"mreh-isolation-wp2-causal-v1"` (caller-overridable) |

**Uncovered mutation classes:** other offsets; non-`+1` edits; multi-token
structured edits; trained-weight-specific pathologies beyond fixtures.

**Uncovered model-state conditions:** step-0 vs step-600 census; all arms/seeds;
production encoder versions — Card A/C4 open.

**Promotion potential:** publication/`chunk_count` and shortlist ID checks are
closer to **structural assertions on traces** (can support Card 4-like
predicates). Prefix tensor equality remains **S4** under the registered
operator.

---

## 8. Card 4 independent structural assessment

Gate: `kia_current_block_exact_record_encoder_version`.

| Question | Finding |
|---|---|
| Independent structural PASS feasible in principle? | **Yes (design Option 2)** using `store_audit` + `StoreSnapshot.validate` + publication clock checks |
| Frozen / authorized today? | **No** — prospective erratum marks INCOMPLETE / inherits Card A until separate GO |
| Grant PASS now? | **NO** |

**Unresolved requirements for a future independent PASS:**

1. Frozen PASS predicate text not inheriting Card A census completeness.  
2. Result schema: e.g. `store_snapshot_digest`, `publication_boundary_ok`,
   `encoder_policy` / expected `encoder_version`, session_id, store_version.  
3. Mandatory audited sessions / arms / seeds / states (may differ from Card A).  
4. Binding of `audit_store_snapshot` / `audit_session_store` + `validate()`.  
5. Production evidence writer + FAIL ≻ MISSING rules.  
6. Separate authorizing freeze GO.

---

## 9. C2+B / `k=32` / C3 implications

Prospective research strategy assessment:

| Element | Existing evidence | Needed |
|---|---|---|
| Structural dependency verification | This audit (partial) | Composition lemmas; call-site completeness |
| Reference-equivalence tests | Registered core/KIA/integrated suites | Keep; do not weaken |
| Independent Card 4 | Software audits exist | Freeze schema + writer + GO |
| C2+B hash ranking | Design doc PR #17 | Freeze algorithm + required cells |
| `k=32` | Unadopted sensitivity candidate | **Not scientifically preferred**; under SRS toy model still large miss risk for rare violators (`N≈128`, `v=1` → `P(miss)=0.75`) |
| Arms×seeds×{step-0,600} | Recommended in Card A design | Freeze GO |
| Fixed +1 operator | Implemented auditor | Do not expand silently |

**Combined strategy sufficiency for a narrow production PASS:**  
Even if all proposed checks pass, residual risks remain: (i) mutation-operator
non-exhaustiveness; (ii) sampling miss under C2; (iii) incomplete structural
composition proof; (iv) Card 4 not auto-closed by Card A.  
**C3** remains the stronger empirical densification under the **same** operator
when rare within-cell miss risk is unacceptable without sampling assumptions.
Computational savings ≠ assurance.

**`k=32`:** provisional engineering candidate only — **do not freeze** under this
GO.

---

## 10. Comparison with established architecture-testing practice

Methodological transfer (not proof of NPSA correctness):

| Practice | Transfer to NPSA | Adaptation needed |
|---|---|---|
| Transformer causal masking / prefix isolation | Mutation of future tokens + compare prefixes | NPSA uses block clock + recurrence, not attention masks |
| Mamba selective-scan reference equivalence | Sequential vs parallel/chunkwise operator tests | Already mirrored in `test_scan` / `test_memory`; keep off integrated path until re-proven |
| FlashAttention fwd/bwd reference correctness | Tolerance-bounded numeric equivalence + grads | Same pattern for associative refs; do not claim bit-exact |
| Property / metamorphic testing | Future-mutation metamorphic relation | Extend mutation classes only under scientific GO |
| Structural invariants + deterministic suites | Store validate, spans, publication order | Promote Card 4-like structural PASS separately from Card A census |

These practices justify **evidence layering** (S1 local → S3 refs → S4 audits).
They do **not** convert S4 audits into universal causality proofs.

---

## 11. Findings by severity

### Critical

None confirmed in the reviewed integrated call graph.

### High

1. **H1 — Missing integrated composition proof (S2).** Local causal operators and
   the block-vectorized vs token-serial schedule equivalence are not yet glued
   into a complete end-to-end structural argument.  

2. **H2 — End-to-end prefix invariance remains S4.** Registered auditor cannot
   justify universal future-token claims.  
3. **H3 — Card 4 production PASS unavailable.** Independence designed but not
   frozen; no writer/schema/GO.

### Medium

4. **M1 — Parallel/chunkwise unused by integrated stage** but are alternate
   implementations; equivalence is test-backed, not integrated-proven.  
5. **M2 — Policy surface (`flat`/`full`)** less tightly tied to Card A auditor
   assumptions than default integrated KIA path.  
6. **M3 — `k=32` / C2 densification** does not close structural gaps; rare-event
   miss risk remains under toy SRS models.

### Low

7. **L1 — Documentation vs code naming** (“causal”) can be misread as proof.  
8. **L2 — Historical test citations** in this report were not re-executed under
   this GO.

---

## 12. Recommended smallest corrective actions

(Documentation / review actions only under future GOs — **not implemented here**.)

1. Author a short **composition lemma note** citing `integrated.py` L250–336,
   `stage.py` L125–145, `memory.py` L113–122, `store.py` publish-after-compute
   order — for independent scientific review (still not automatic S1).  
2. Freeze **Card 4 Option 2** schema/writer requirements in a dedicated GO.  
3. Keep Decision Card A freeze **NO-GO** until choosing C2+B+`k` vs C3 with
   explicit residual-risk acceptance.  
4. Do **not** adopt `k=32` by default.  
5. Retain interim **C4**.

---

## 13. Scientific claim boundary

Allowed claim after this audit (documentation only):

> Under static inspection of the reviewed G0 integrated implementation at
> `09fa097…` (test suites not re-executed in this GO), no confirmed
> future-token leakage path was found in the registered sequential
> late-fusion call graph, assuming registered pointwise MREH maps and
> snapshot-only store consumers; local operators provide strong
> read-before-write and publication-clock structure; end-to-end prefix
> invariance remains supported by finite registered tests and a fixed
> mutation auditor, not by a complete universal proof.

Forbidden claims:

- MREH mechanism benefit.  
- Exhaustive future-token verification.  
- Card A / Card 4 production PASS.  
- Adoption of `k=32` or C2/C3 freeze.

---

## 14. GO/NO-GO for future Decision Card A freeze review

| Item | Call |
|---|---|
| Decision Card A freeze now | **NO-GO** |
| Interim C4 | **RETAIN** |
| Card 4 PASS | **NO-GO** (independence unfinished) |
| Adopt `k=32` | **NO-GO** (unadopted candidate only) |
| Activate `0.1.4-draft` / validators / WP6 / science | **NO-GO** |
| Next narrow scientific decision | Freeze review choosing **(C2+B + justified `k` + required cells)** vs **C3** vs **continue C4**, with explicit acceptance of residual S2/S4 risks — after optional composition-lemma review |

---

## 15. Independent review record

### 15.1 Cursor Task review

**Agent:** [Challenge causality audit](a158a9c1-64d6-4a1d-8ecf-7a563d3469a0)  
**Verdict:** APPROVE-WITH-CORRECTIONS  
**Challenges covered:** universal causality overclaim; hidden future paths;
dependency errors; S1 vs S3/S4 confusion; reference equivalence; Card 4;
`k=32`; scientific PASS.

| ID | Severity | Finding | Correction |
|---|---|---|---|
| M1 | MAJOR | §3.1 MREH “no future” overstated vs general edge API | Marked conditional ‡; pointwise/`Linear` assumption |
| M2 | MAJOR | S1 labels lacked explicit assumptions | Assumptions column + local-lemma rule |
| M3 | MAJOR | “No confirmed leakage” readable as empirical re-run | Executive/§13: static inspection; suites not re-executed |
| M4 | MAJOR | Block-vectorized vs token-serial schedule unstated | Added schedule gap under H1 / §3 |
| nits | MINOR | Shared shortlist clarity; snapshot live ref; worktree timing | Footnote †; snapshot note; baseline table scoped to audit start |

**Post-correction:** methodology findings addressed. Report remains
**not** a freeze, Card 4 PASS, or `k=32` adoption. Review is not human peer
approval.
