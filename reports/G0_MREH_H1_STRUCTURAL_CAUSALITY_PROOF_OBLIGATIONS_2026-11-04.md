# G0-MREH H1 Structural Causality — Proof Obligations P1–P7

**Status:** DOCUMENTATION-ONLY PROOF INVESTIGATION — **NOT A FREEZE / NOT ACTIVATION**  
**Document ID:** `npsa-g0-mreh-h1-proof-obligations-2026-11-04`  
**PR #18 squash:** `a753953361048adc4d2b4e8dd686776266d956f5`  
**Verified `main` tip (post-merge report):** `4b739478788edec656fb95f89791aed6f8b01ec6`  
**Prior baseline:** `09fa0972886f26137b411826472c551c58cc6997`  
**Active contract:** `0.1.3-draft`  
**Authorization:** CONDITIONAL GO — Phase 2 H1 proof after PR #18 merge.  
No source changes, model execution, experiments, Card A freeze, or Card 4 PASS.

Parent audit: `reports/G0_MREH_STRUCTURAL_CAUSALITY_AND_REFERENCE_CORRECTNESS_AUDIT_2026-11-04.md`.

A successful causality proof is **not** MREH mechanism benefit.

---

## 0. Scoped claim

### Research question

Can the **registered G0-MREH A/B/C** integrated forward computation be shown
**structurally causal** for arbitrary valid token inputs under fixed model
parameters, explicitly valid initialization, and the registered
store-publication protocol?

### Exact theorem candidate (T-H1)

**Assumptions.**

| ID | Assumption |
|---|---|
| A0 | Model is `IntegratedNPSA` from `build_registered_reference` / registered A/B/C construction (`arms.py`), D=2, sequential stage ops, registered graph Linear maps. |
| A1 | **Prefix-consistent store discipline:** at the start of block `c`, the live snapshot contains exactly published chunks with `chunk_id ∈ {0,…,c−1}` whose token spans end before the current block start (empty store for `c=0`). Consumers use only `SessionStore.snapshot` / validated public APIs — **no** private `_snapshot` mutation. Same-session stores prepopulated with future/`≥ c` chunks are **out of scope** and can break shortlist eligibility before `stage_chunk` fails. |
| A2 | Encoder version is consistent with store (`snapshot(expected_encoder_version=…)`). |
| A3 | Registered observation maps, edge predictors, `relational_initial`, `relational_cue`, and `relational_output_projection` are bias-free `nn.Linear` (last-dim affine). `vocabulary_head` is also last-dim `nn.Linear` (implementation uses default **bias=True**); bias does not create cross-time mixing. All listed maps are **pointwise in the time/leading axis**. |
| A5 | Scope excludes arbitrary custom `edge_predictors`, same-session future-chunk prepopulated stores, and non-registered forward overrides. |

**Lemma L0 (joint causal induction; not an assumption).** For each block `c`, stage
`ℓ ∈ {0,1}`, and absolute index `t` in the block, stage inputs/outputs and
KIA context at `t` depend only on tokens `≤ t` and published chunks
`chunk_id < c`. Proved by joint induction using P1–P3+P6 (see §4).

**Claim.** Under A0–A3, A5 and lemma L0, for every absolute position `t` in a
finite session, the tensors
`stage_hidden[ℓ][t]`, `pre_fusion[t]`, `graph_states[·][t]`, `fused[t]`,
`logits[t]` are mathematically independent of:

1. token identities at positions `u > t`, and  
2. the unpublished exact record of the current routing block `c(t)`.

**Guarantee type:** **causal dependency / functional independence** of outputs
at `t` from future tokens and unpublished current-block records.  
**Not claimed:** bitwise numerical identity across schedules; training
correctness; discrete Top-K gradient semantics; mechanism superiority;
behavior of arbitrary MREH graphs.

---

## 1. Verdict summary

| Obligation | Verdict |
|---|---|
| P1 Block preparation | **PROVED UNDER STATED ASSUMPTIONS** |
| P2 KIA read | **PROVED UNDER STATED ASSUMPTIONS** |
| P3 D=2 stage composition | **PROVED UNDER STATED ASSUMPTIONS** |
| P4 MREH row separability | **PROVED UNDER STATED ASSUMPTIONS** (registered Linear maps) |
| P5 Block-vectorized equivalence | **PROVED UNDER STATED ASSUMPTIONS** (functional ≡ under P4; not bitwise) |
| P6 Publication / cross-block induction | **PROVED UNDER STATED ASSUMPTIONS** |
| P7 A/B/C scope | **PROVED UNDER STATED ASSUMPTIONS** |

**H1 status:** **CONDITIONAL** — T-H1 is established for the registered
inference path under A0–A3, A5 and L0. Not unconditionally CLOSED (assumptions
remain load-bearing). Not OPEN (no mandatory obligation left UNPROVED / no
counterexample in the registered path).

**Integrated-system S1 label:** permitted only as
**“S1 under A0–A3,A5,L0 for T-H1”**, not as universal S1 for all MREH API
configurations.

---

## 2. P1 — Block preparation

**Code:** `KIAReference.prepare_block` / `make_block_query` —
`src/npsa/kia/routing.py` L191–201, L260–328; call site
`integrated.py` L254–262.

**Inputs used:**

- `snapshot = store.snapshot(expected_encoder_version=…)` — published records
  only (`store.py` L232–236).
- `previous_hidden = previous_final` — last **pre-fusion** token of prior block,
  or BOS (`integrated.py` L260, L336; `make_block_query` L194–196).
- Registered module parameters (`block_norm`, `block_projection`).

**Argument.** `block_query` concatenates `previous_hidden` and
`root.root_summary` only — **no current-block token tensor**. Scores are
`store_key @ block_query` over snapshot keys. `stable_topk` (`routing.py`
L20–33) selects from that finite ID set.

**Store-prefix lemma (with P6).** Starting from an empty store (`c=0`) and
append-only `publish` after each completed block, induction yields
`chunk_ids == {0,…,c−1}` at the start of block `c`. Under A1 this equals the
live snapshot; therefore shortlist ⊆ published past. A1 alone does not license
arbitrary same-session prepopulation.

**Verdict:** PROVED UNDER STATED ASSUMPTIONS.

---

## 3. P2 — KIA `read_prepared`

**Code:** `read_prepared` L330–467; `make_route_query` L203–205;
`chunk_context` L210–217; `get_record` on snapshot.

**Per-token loop:** for each row query from `token_hidden[t]`:

1. Score shortlist keys (+ block scores) against **that** query.  
2. `stable_topk` → selected published IDs.  
3. Softmax over selected scores only.  
4. Retrieve exact `token_ids`/`summary` from snapshot; `chunk_context` mean-pools
   **published** embeddings.

**Cross-time check.** Normalization / Linear projections act on the last dim.
Candidate scoring for query `t` does not read `token_hidden[u]` for `u≠t`.
Record retrieval cannot return unpublished current chunk under A1.
Execution chunking only batches the Python loop (`execution_chunk_size`) and is
covered by partition-invariance tests historically; structurally it does not
add cross-time edges.

**Verdict:** PROVED UNDER STATED ASSUMPTIONS (requires causal `token_hidden[t]`
from P3).

---

## 4. P3 — D=2 stage composition

**Code:** `NPSAStage.forward` — `stage.py` L116–158;
`delta_memory_sequential` — `memory.py` L113–122;
`sequential_affine_scan` — `scan.py` L129–146;
`DendriticOperator` — `dendrite.py` (pointwise in time);
integrated stage loop — `integrated.py` L268–284.

**Joint induction L0 (block `c`, stages 0 then 1, indices in order).**

Order inside block `c`: embeddings (token-local) → **P1** shortlist → for
`ℓ=0,1`: **P2** `read_prepared` then **P3** stage update → `pre_fusion`.

*Hypothesis at `(ℓ,t)`.* All prior stage outputs and KIA contexts for indices
`≤ t` (and earlier stages) are independent of tokens `>t` and unpublished
chunk `c`.

*Step at `(ℓ,t)`.*

1. Stage input `hidden[t]`: embedding if `ℓ=0`, else stage `ℓ−1` output at `t`
   (induction).  
2. **P2:** `context_read[t]` from `hidden[t]` + P1 shortlist + snapshot records
   only.  
3. `q,k,v,β` at `t` from `hidden[t]` only (LayerNorm + Linear).  
4. Δ-memory: read uses `M[t−1]`, then write `M[t]` (`memory.py` L117–122).  
5. Dendrite mixes `(hidden[t], memory_read[t], context_read[t])` pointwise.  
6. Affine coeffs/biases at `t` from same-`t` dendritic features.  
7. Scan: `s_t = A_t s_{t−1} + b_t`.  
8. Residual/output LayerNorm at `t` uses `hidden[t]` and scan output at `t`.

Carried `StageState` across blocks depends only on completed past positions.
This joint induction is **lemma L0**, not a circular assumption.

**Hot path only:** integrated stage calls **sequential** Δ-memory and scan —
not chunkwise/parallel (`stage.py` L125–145).

**Verdict:** PROVED UNDER STATED ASSUMPTIONS.

---

## 5. P4 — MREH row separability

**Registered graph:** `_registered_graph` — `arms.py` L100–119 — all
`nn.Linear(..., bias=False)` observation maps and edge predictors.
Integrated initial/cue maps: `integrated.py` L94–119 (Linear, bias=False).
Isolation arms use `DenseMREHReference(rounds=2, sparsity=0.0)` (`arms.py`
L130–136).

**Energy.** `energy_terms` (`graph.py` L161–192) reduces **only** `dim=-1`
(feature). Leading axes (including block time) remain. Thus

\[
E_{\mathrm{smooth}}=\sum_i E_i(z_{\cdot,i};q_{\cdot,i})
\]

when each \(C_v,F_{uv}\) is pointwise (A3):
\((Mz)_i=M^{\mathrm{pt}}(z_i)\).

**Gradients.** `smooth_energy = terms.smooth.sum()` (`graph.py` L194–199).
Then \(\partial E/\partial z_{v,i}=\partial E_i/\partial z_{v,i}\). Hence
`autograd.grad` of the global scalar sum **preserves** per-row separation under
A3 — the sum itself does not create temporal coupling.

**Prox.** `group_soft_threshold` norms `dim=-1` only (`reference.py` L13–36).

**Rounds.** Jacobi updates read one common state snapshot then write all nodes
(`reference.py` L98–134). Induction on rounds: if \(\delta^{(r)}_{\cdot,i}\)
depends only on row \(i\), so does \(\delta^{(r+1)}_{\cdot,i}\).

**Final maps.** `concatenate`, `relational_output_projection`, `vocabulary_head`
are last-dim Linear — row-local.

**Excluded:** arbitrary custom `nn.Module` edge predictors that mix time
(API allows them; registered A/B/C do not use them). If such a predictor were
installed, P4 fails immediately.

**Verdict:** PROVED UNDER STATED ASSUMPTIONS (A3 essential).

---

## 6. P5 — Block-vectorized vs token-serial schedule

**Implemented schedule** (`integrated.py` L268–300): complete both stages for
the whole block, then one MREH call on the block `pre_fusion` tensor, then
logits.

**Intended serial schedule:** for each `t`, stages→MREH→logits.

**Argument.** Under P3, `pre_fusion[t]` is already independent of future tokens.
Under P4, `MREH_block(pre_fusion)_{t} = MREH_serial(pre_fusion[t])`. Fusion and
vocab head are row-local. Therefore logits at `t` match the serial schedule’s
**functional** values and inherit causal independence from future positions.

**Not claimed:** bitwise identical floating-point traces between schedules
(parallelism/summation order can differ in non-registered settings; under
pointwise Linear the mathematical map is identical per row).

**Verdict:** PROVED UNDER STATED ASSUMPTIONS — **causal dependency and
functional equivalence** under P4; **not** bitwise equality.

---

## 7. P6 — Publication and cross-block induction

**Order** (`integrated.py` L254–336):

1. Snapshot → prepare → D=2 → MREH → logits.  
2. `encode_completed_block(pre_fusion)` → `stage_chunk` → `publish`.  
3. `previous_final = pre_fusion[-1]` (**not** fused).

**Store lemmas** (`store.py` L232–359): staging does not mutate visibility;
`publish` atomically appends and validates; next snapshot sees the new chunk.

**Cross-block induction.** Assume all outputs before block `c` satisfy T-H1 and
the store contains exactly chunks `0..c−1`. P1–P5 imply block-`c` outputs at
`t` ignore tokens `>t` and unpublished chunk `c`. Publish occurs only after
block outputs, so earlier logits cannot depend on the new record. Future blocks
cannot rewrite past outputs (append-only). Fused MREH state does not enter
encode/publish/routing feedback under this path.

**Verdict:** PROVED UNDER STATED ASSUMPTIONS (A1 load-bearing).

---

## 8. P7 — A/B/C scope

**Construction** (`arms.py`):

| Arm | Intervention | Effect on P1–P6 |
|---|---|---|
| A | Full reference | Baseline path |
| B | Zero `relational_output_projection` | Same KIA/stage/store/publish; logits ≡ unfused; causality preserved (stricter for logits) |
| C | All `EdgeSpec.weight → 0` | Predictors remain Linear; stage/KIA/publish unchanged |

`intervention_audit` allowlists these diffs. No registered arm changes forward
order, stage sequential ops, or encode-from-`pre_fusion`.

**Unsupported:** custom graphs, forward monkeypatches, non-Linear predictors,
shared parameter storage across arms — out of T-H1.

**Verdict:** PROVED UNDER STATED ASSUMPTIONS.

---

## 9. Residual risks and unsupported configurations

1. **Custom time-mixing `edge_predictors` / observation maps** — breaks P4/P5.  
2. **Private store mutation / same-session future-chunk prepopulation** — breaks
   A1/P1 (shortlist can include illicit IDs before staging fails).  

3. **Switching integrated stage to chunkwise/parallel ops** without re-proof.  
4. **Encoding `fused` instead of `pre_fusion`** — would create late-fusion
   feedback into future routing.  
5. **Bitwise schedule identity** — not part of T-H1.  
6. **Training / Top-K differentiability** — out of scope.  
7. **Empirical mutation audits** remain useful S4 regression guards; they are
   not required to *state* T-H1 but remain required for Card A empirical PASS
   policy design.

---

## 10. Effect on Card A and Card 4

| Gate | Effect of CONDITIONAL H1 |
|---|---|
| Decision Card A | Structural T-H1 **reduces** but does **not** eliminate need for an empirical coverage policy under the registered +1 auditor if production PASS still demands sampled/census checks. Interim **C4 RETAIN**. Freeze still needs `k`/C2/C3 choice. |
| Card 4 | Still needs independent structural PASS schema/writer/GO. T-H1 supports publication-clock reasoning but **does not grant Card 4 PASS**. |
| `k=32` | Remains **UNADOPTED**. |
| `0.1.4-draft` / validators | **NO-GO**. |

---

## 11. Independent challenge review

**Agent:** [Challenge H1 proof obligations](808b0aad-e56e-4555-b386-6ae9bbd43c21)  
**Verdict:** APPROVE-WITH-CORRECTIONS  
**H1 call affirmed:** CONDITIONAL (not CLOSED, not OPEN).

| ID | Severity | Finding | Correction |
|---|---|---|---|
| M1 | MAJOR | A3 falsely claimed bias-free `vocabulary_head` | Noted default bias=True; pointwise last-dim property retained |
| M2 | MAJOR | A4 circular (assumption + lemma) | Replaced by lemma L0 + joint induction in §4 |
| M3 | MAJOR | A1 underspecified for same-session prepopulation | Prefix-consistent store discipline; future-chunk stores out of scope |
| M4 | MAJOR | P1 `{0..c−1}` needs publish induction | Added store-prefix lemma tied to P6 |
| nits | MINOR | §11 empty; residual wording | Review table filled |

Challenges 1–8: shared shortlist OK; two-stage induction OK after L0 rewrite;
scalar energy sum does not couple rows under A3; custom predictors excluded;
P5 functional≠bitwise preserved; store/encoder assumptions sharpened; no fused
feedback on path; no universal claim.

---

## 12. Final H1 call

| Item | Call |
|---|---|
| H1 | **CONDITIONAL** (T-H1 under A0–A3, A5, L0) |
| Counterexample in registered A/B/C path | **None found** (static proof investigation; no model execution) |
| Universal / arbitrary-graph causality | **Not claimed** |
| Card A freeze / Card 4 PASS | **NO-GO** |
| Interim C4 | **RETAIN** |
