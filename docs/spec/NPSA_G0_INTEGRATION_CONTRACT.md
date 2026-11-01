# NPSA G0 Integration Contract — v1.4.1 / MREH v0.3.1

**Document ID:** `NPSA-G0-INT-001`<br>
**Version:** `0.2 — scoped frozen reference contract`<br>
**Date:** 2026-11-01<br>
**Target milestone:** G0-KIA → G0-MREH → G0-Integrated → first small trainability experiment<br>
**Status:** Scoped frozen contract for the first G0-Integrated reference; **not** a claim that this is the final NPSA architecture and **not** a record of implemented code or passing tests.

## 0. Purpose and precedence

This document closes the **minimum mathematical interfaces** needed to build and test one causal, differentiable NPSA reference model. It is **not** a new optimization method, an attempt to demonstrate performance superiority, or the final NPSA architecture. It deliberately uses the existing MREH v0.3.1 equations in a full-evaluation, finite-round regime.

**Authority (highest to lowest within each scope):**

1. `NPSA_Nested_Predictive_State_Architecture_v1_4_EN.tex` (and the identical PDF rendering): frozen v1.4 core equations, D-stage stream, state transition, causal delta memory, original G0 obligations.
2. `NPSA_v1.4.1_ADDENDUM.md`: frozen, more specific **G0-KIA** access, timing, record, routing and version contracts. Its scope is not silently broadened by this file.
3. **This contract**: frozen, explicitly scoped **integration decisions** that are not already frozen in 1–2. It governs only the first G0-MREH/Integrated reference.
4. `../research/NPSA_MREH_v0_3_1.pdf` (and `.tex`): foundational NPSA research mathematics, especially Sections 4, 8–10, 12, 17; the deferred efficiency sections are not first-model requirements.

On conflict with a frozen v1.4/v1.4.1 requirement, **stop** and document the conflict. Do not silently change the frozen scientific specifications or reinterpret previously passing G0-Core tests. The original 75-test result is historical evidence, not evidence that the composite model has passed.

**MUST** indicates a requirement for this reference after the contract is approved; **MUST NOT** prohibits an implementation choice; **SHOULD** indicates a preferred documented behavior. No G1 or hardware-performance claims are authorized.

## 1. Explicit reference scope

The first integrated model MUST retain:

- **D=2** sequential learned NPSA processing stages. This is *processing depth*, not number of stored memory levels.
- **L_store=2** persistent logical access levels for KIA: root + exact task-local chunk records. The ephemeral block shortlist is not a third stored level.
- Each stage's existing nonlinear dendritic operator, per-coordinate lower-triangular 2×2 scan, causal delta fast-memory and KIA context read; their verified algebra is not replaced.
- The fixed routing block `B_route`, absolute storage boundaries, bounded block shortlist `W`, tokenwise selected chunks `K`, the selected-score weighted read, and atomic next-block publication from v1.4.1.
- The **autoregressive next-token objective**. Teacher forcing in training MUST NOT allow future tokens, future block summaries or targets into the features for position `t`.
- One **separate, finite, ephemeral MREH graph** applied **after the D=2 NPSA stream at each token**, with fixed `R>=1` synchronous full-gradient proximal rounds. The graph is a *computation state*, not the KIA record database or an extra KIA stored memory level.

For initial code, use `alpha_v=0` (no prototype evaluation), no acquired external evidence, no hard learned acquisition policy, no screening and no adaptive iteration count. The zero-sparsity control `lambda=0` and a separate positive-`lambda` proximal case MUST both be testable. Those are existing MREH v0.3.1 configurations, not a new algorithm.

**Not in scope:** Gap-Safe, region certificates, learned value-of-computation, asynchronous Jacobi/proximal scheduling, GPU/Triton, pruning, new persistent memory, NAR generation, end-to-end quality superiority, or an optimization of sequential R rounds.

## 2. Names, domains and shape contract

This file uses the following separate objects. They MUST remain distinct in code and documentation:

| Concept | Symbol / suggested code name | Shape / definition |
|---|---|---|
| Input token | `x_t` / `token_ids` | integer, `1 <= t <= T` |
| NPSA residual stream | `H_t^(ell)` / `hidden` | `[batch, d_model]` at each `ell=0,1,2` |
| NPSA scan state | `s_t^(ell)` / `scan_state` | `[batch, d_state, 2]` per stage; **not** MREH `z_v` |
| Stage fast delta memory | `M_fast^(ell)` / `fast_memory` | `[batch, d_value, d_fast]` per stage |
| KIA snapshot | `S_c = M_store^ctx(nu_c)` / `store_snapshot` | immutable root + exact chunks visible at block start |
| KIA shortlist | `C_c` / `shortlist_ids` | at most `W` existing chunk IDs, nonpersistent |
| KIA context read | `c_t^(ell)` / `context_read` | `[batch, d_context]` |
| MREH graph node | `v in V_graph` / `graph_node_id` | finite fixed graph, disjoint ID namespace from `chunk_id` |
| MREH graph state | `z_(v,t)^(r)` / `relational_state` | `[batch, d_v]`; `d_v` may vary by node |
| MREH initial state | `z_(v,t)^0=A_v h_t` / `relational_initial` | `[batch, d_v]` |
| MREH cue | `q_(v,t)=Q_v h_t` for `v in O` | `[batch, m_v]` |
| MREH update difference | `delta_(v,t)^(r)=z_(v,t)^(r)-z_(v,t)^0` | `[batch, d_v]` |
| Concatenated graph output | `u_t=concat_v z_(v,t)^(R)` | `[batch, d_graph]`, `d_graph=sum_v d_v` |
| Integration projection | `P_rel` / `relational_output_proj` | `[d_model, d_graph]` |
| Fused final hidden | `H_t^fused` | `[batch, d_model]` |
| Vocabulary head | `W_vocab,b` | logits `[batch, vocab_size]` |

`d_route`, `d_fast`, `d_value`, `d_model`, `d_context`, `d_state`, node dimensions `d_v`, and cue dimensions `m_v` MAY differ provided every explicit map is shape-correct. In a single dot product, key and query last dimensions MUST match. The fixed node order for `concat` MUST be declared in configuration and in tests.

`L_graph=2` (one coarse and at least one fine node with explicit cross-scale edges) is the **initial integration test configuration**, not an additional stored KIA level. `D`, `L_store`, and `L_graph` are independent dimensions of the model description.

### 2.1 Executable D=2 stage binding

For this reference, token positions are one-based within each session and the input stream is

```text
H_t^(0) = token_embedding[x_t] + absolute_position_embedding[t].
```

The absolute position embedding is learned, has a configured finite maximum session length `T_max`, and a request with `t<1` or `t>T_max` MUST fail before computation. Position indices do not restart at routing-block boundaries.

For each stage `ell in {0,1}`, use independent learned parameters unless a map is explicitly identified as shared below. Let `u_t^(ell)=LN_in^(ell)(H_t^(ell))`. The stage MUST execute in this order:

```text
q_fast_t = normalize(W_q_fast^(ell) u_t, eps_norm)
k_fast_t = normalize(W_k_fast^(ell) u_t, eps_norm)
value_t  = W_value^(ell) u_t
beta_t   = sigmoid(W_beta^(ell) u_t + b_beta^(ell))

p_t = M_fast,t-1^(ell) q_fast_t                         # read before write
M_fast,t^(ell) = M_fast,t-1^(ell)
    + beta_t (value_t - M_fast,t-1^(ell) q_fast_t) k_fast_t^T

c_t^(ell) = KIAStageRead(H_t^(ell), shared_block_access)
p_t^(dend,ell) = Dendrite^(ell)(H_t^(ell), p_t, c_t^(ell))

a_t^(ell) = (1-epsilon_a) * sigmoid(W_a^(ell)
    LN_transition^(ell)(concat(H_t^(ell), p_t^(dend,ell), root_summary_c))
    + b_a^(ell))
lambda^(ell) = exp(-Delta^(ell) / (softplus(tau_raw^(ell)) + tau_min^(ell)))
b^(ell) = tanh(b_raw^(ell))
s_t^(ell) = StructuredAffineStep^(ell)(
    s_t-1^(ell), lambda^(ell), b^(ell), a_t^(ell), p_t^(dend,ell))

H_t^(ell+1) = LN_out^(ell)(H_t^(ell)
    + W_out^(ell) flatten(s_t^(ell)) + b_out^(ell)).
```

Here `normalize(v,eps_norm)=v/max(||v||_2,eps_norm)` with `eps_norm=1e-12`; this fixes both fast-memory keys and queries to the same `d_fast` comparison space. The dendritic activation is the frozen v1.4.1 `tanh` choice. The transition margin is `epsilon_a=1e-4`, exactly as in A12. A13 is bound without alteration: positive decay time constants are `tau=softplus(tau_raw)+tau_min`, with configured `tau_min>0` and `Delta>0`; `lambda=exp(-Delta/tau)`; and the interaction coefficient is bounded by `tanh`. `structured_affine_maps(lambda,b,a,p_dend)` supplies the affine bias fixed by v1.4 Eqs. 24–27; no separate learned affine offset is introduced. The full lower-triangular 2x2 composition is retained: a composed bottom-left coefficient MUST NOT be forced back into a one-step `b*lambda` form.

The mandatory map shapes, using row-vector batch notation in code, are:

| Map | Shape |
|---|---|
| `W_q_fast^(ell), W_k_fast^(ell)` | `[d_fast, d_model]` |
| `W_value^(ell)` | `[d_value, d_model]` |
| `W_beta^(ell)` | `[1, d_model]` |
| `M_fast^(ell)` | `[d_value, d_fast]` per batch item |
| `W_a^(ell)` | `[d_state, d_model+d_state+d_summary]` |
| `W_out^(ell)` | `[d_model, 2*d_state]` |

The KIA query/key space remains the addendum's `d_route`, separate from `d_fast`; its shared projections and normalization are those already frozen in v1.4.1. The stage KIA output is `[d_context]`. Dendritic branch input/output maps MUST therefore be declared with inputs `[d_model]`, `[d_value]`, `[d_context]` and output `[d_state]`; these widths MUST NOT be inferred by accidental equality.

Each stage owns a zero-initialized `M_fast^(ell)` and zero-initialized `s_0^(ell)` at session start. Both states persist across absolute routing-block boundaries and are independent for every batch item. `affine_bias` in the structured scan and `value` in the delta-memory update remain distinct objects. The implementation MAY evaluate a whole block with the already verified sequential/associative operators, but it MUST preserve the displayed causal order and the full 2x2 map.

## 3. Causal source of the graph and bridge into output

The integration MUST be *late fusion* for the first reference; this is an **explicit, minimal, falsifiable implementation decision**, not a claim that late fusion is NPSA's final architecture.

At token `t`, first complete the frozen two-stage NPSA computation using only `x_(<=t)`, causal fast-memory reads and the block-start KIA snapshot:

```text
h_t := H_t^(D=2)                             # [batch, d_model]
for graph node v in declared fixed order:
    z0[v,t] = A[v] @ h_t                     # [batch, d_v]
    if v is observed: q[v,t] = Q[v] @ h_t   # [batch, m_v]
(z[v,t] for v in V_graph) = FullMREH(z0, q, R, eta, lambda)
u_t = concat_v(z[v,t])                      # [batch, d_graph]
H_fused[t] = h_t + P_rel @ u_t              # [batch, d_model]
logits[t] = W_vocab @ H_fused[t] + b
```

Equivalently, for `t<T`:

```text
p_theta(x_(t+1) | x_(<=t)) = softmax(logits[t]).
```

`A_v` and `Q_v` are the ordinary learned projections already permitted in MREH v0.3.1 Section 4. The additional `P_rel` is a learned linear *interface* of the same kind, not a new state transformation. The vocabulary head is the NPSA v1.4 head and MUST use the fused representation in the integrated experiment.

**Critical non-feedback boundary:** `H_t^fused` MUST NOT feed back into the current-token KIA routing, fast delta-memory write, affine-scan coefficients, next-block summaries/keys or future block query in this first reference. Those operations use the original pre-fusion `H_t^D`, exactly as their frozen contracts require. The existing scan and delta memory operate unchanged. Any feedback from the graph to the recurrent state or index is a **different** hypothesis, not an implicit consequence of this contract.

If `P_rel=0` (controlled graph-off ablation), logits MUST reduce numerically to the original NPSA v1.4 head on the same `H_t^D`. `P_rel` MUST be nonzero for the gradient-flow test into graph parameters, or a graph-parameter gradient of zero may be expected rather than a bug. This head is not proof that MREH improves task quality; that requires a later controlled learning experiment.

## 4. MREH numerical step: reuse existing mathematics exactly

For a fixed token `t`, take the exact MREH v0.3.1 Sections 8–10 graph energy with observed set `O`, relation predictors `F_uv,theta`, cue maps `C_v`, nonnegative edge weights and optional node potentials. In the first integrated reference set node-potential coefficients `alpha_v=0`.

Let `F(z;q)` be the **smooth** part of the MREH energy, and let

```text
G(delta) = lambda * sum_v c_v * ||delta_v||_2,
     delta_v := z_v - z0_v,   c_v > 0,  lambda >= 0.
```

For `r=0,...,R-1`, with `delta^(0)=0`, compute **all graph-node and edge terms** under a common snapshot:

```text
g_v^(r) = d F(z0 + delta^(r); q) / d z_v
u_v^(r) = delta_v^(r) - eta * g_v^(r)
delta_v^(r+1) = max(0, 1 - eta*lambda*c_v / ||u_v^(r)||_2) * u_v^(r)
z_v^(r+1) = z0_v + delta_v^(r+1)
```

For `u=0`, define the output of the proximal map to be exactly zero, without division by zero. No node may be skipped for a certified or learned sparsity reason in this first reference. `R` and `eta` are declared and fixed for a run; there is no dynamic stopping. The `lambda=0` case MUST equal a full-gradient step, while `lambda>0` MUST match direct group soft-thresholding.

Every node's gradient MUST include **both incoming and outgoing** relation-error contributions as in the MREH note, not merely incoming messages. The implementation MUST explicitly state whether it uses automatic differentiation to compute `g` and whether `create_graph=True` (or a mathematically equivalent differentiable construction) is required to propagate training gradients through the **unrolled gradient steps**. Using detached gradients without documenting the resulting training-path change is prohibited.

Numerical energy descent is **not** assumed without the conditional step-size/regularity assumptions from the note; semantic recall and convergence are **not** inferred from a finite `R`.

## 5. Clock and exact store contract (unchanged v1.4.1)

The same causal processing order applies to train and inference:

1. **At absolute routing block start** `s_c`, capture exactly one immutable `S_c=M_store^ctx(nu_c)`, previous final-stage `H_(s_c-1)^D`, and previous published root summary; compute `q_c^block` and `StableTopW` **without reading any token or hidden state in the current routing block**.
2. **Within the block**, for each token `t` in increasing order, compute stage causal queries, selected-score `StableTopK` and KIA weighted reads using `S_c`; read each stage's delta memory **before** its write. Compute dendritic features, 2×2 state output, next stage, then late-fusion MREH output/logits for token `t`.
3. The current block's exact token payload and derived hidden states MAY be staged but are **not routable** by tokens in that same block. MREH graph states are recomputed from each token's causal hidden and are **not** committed as new exact KIA records.
4. **After the final token output** for the block, generate its exact `ChunkRecord`, key/summary from the original `H^D` (not fused hidden), content hash and version; atomically publish new root/index/record version. It first becomes routable at the **next** routing block.
5. `B_exec` changes MUST NOT redefine absolute storage/routing boundaries; full-model causality and route invariance MUST be tested under such changes.

### 5.1 One shared block access, two stage reads

For an absolute routing block `c`, both NPSA stages MUST share exactly one block-start snapshot `S_c`, one past-only block query `q_c^block`, and one deterministic `StableTopW` shortlist `C_c`. The KIA block-query/key/context modules are shared model parameters across the two stages; the implementation MUST NOT recompute a different block query or run a second block-key scan for stage 1.

After that common preparation, each stage performs exactly one token-level `StableTopK` selection and selected-score-weighted context read from the same `C_c`, using its own causal `H_t^(ell)` as query input. Thus `c_t^(0)` and `c_t^(1)` may select different chunks and have different continuous selected-score weights without changing the shared shortlist. The hard selection limits remain those of v1.4.1: excluded Top-W/Top-K candidates receive no primary selection gradient.

Logical access accounting MUST count the shared root/block-key scan once per routing block. Token index, chunk summary, record index and exact payload accesses MUST be charged for each stage read that actually performs them. If both stages read the same exact payload, its logical payload bytes are counted twice because two logical reads occurred. `K=0` remains the addendum's validated root-only behavior; it does not perform detail selection or payload reads and it does not waive snapshot integrity checks. `W=N`, full-scan equivalence, empty-store behavior and short final blocks remain unchanged.

For detailed record fields, raw-token/source fidelity, encoder versions, `G_root`/`G_chunk`, `W=N` and `K=0` semantics, score weighting and exact byte accounting, the v1.4.1 addendum remains binding **without duplication or simplification**. A graph prediction MUST NOT masquerade as an exact retrieved token or source record.

### Training-time encoder versions

A single training forward MUST use one fixed parameter snapshot to build and query all exact-record keys/summaries within each session. An optimizer step MUST NOT occur in the middle of that forward/session. For the simple reference, the per-session store MUST be discarded/rebuilt (or explicitly re-encoded with verified new encoder version) after an optimizer step before reuse. Any stale encoder version MUST raise an error. Training may maintain an autograd path through derived past-block keys and summaries for selected continuous scores; their *content* is still causally constructed, and discrete unselected routes retain their documented gradient limits.

## 6. Finite loss and trainable parameter path

For teacher-forced sequence `x_1,...,x_T`, the first integrated objective is **ordinary next-token cross-entropy**, with no additional loss introduced by this contract:

```text
L = -(1 / (T-1)) * sum_(t=1)^(T-1) log p_theta(x_(t+1) | x_(<=t)).
```

Trainable parameter set includes NPSA's existing embedding/stream, KIA selected continuous maps, dendritic/state/fast-memory projections (where actually trainable), MREH `A_v`, `Q_v`, `F_uv,theta`, integration map `P_rel`, and vocabulary head. This is ordinary gradient-based training through finite unrolled computations; **no claim of biological local-learning/global-credit-assignment proof** is made.

The forward MUST explicitly prevent any target `x_(t+1)` from entering `H_t^D`, cues, graph state, store or logits before the loss is evaluated. Selected combined-score softmax weights yield the conditional KIA gradient paths fixed in v1.4.1; ordinary hard Top-W/Top-K does not give a primary selection gradient to excluded candidates.

**Initial trainability check:** prove code-level differentiability and then fit a tiny synthetic causal next-token task (including a relationship-recall example). Loss improvement alone is not a semantic recall guarantee. A separate masked cue→target diagnostic MUST prevent direct target-feature leakage, compare against graph-off and relation-disabled baselines, and disclose whether the mechanism used the graph, fast delta memory or exact KIA records.

## 7. Exact G0 verification gates and stop rules

All checks are CPU-first, float64 reference, deterministic seeds, then the frozen v1.4 FP32 comparison tolerance `abs(delta)<=1e-5+1e-4*abs(reference)` **where a sequential/parallel equivalence comparison applies**. Do not apply this numerical equivalence tolerance to unrelated task accuracy. Full test cases, seeds and configured sizes must be recorded before execution in `../../reports/G0_INTEGRATION_EXPERIMENT_CARD.md`.

### G0-Core: historical regression (must pass unchanged)

- Re-run `python -m pytest` against the unmodified original core tests.
- Do not report 75 passing tests as newly verified unless a current execution confirms them; the existing report is a historical record.

### G0-KIA: all 12 compulsory clauses from v1.4.1 Section 10

- Block shortlist and past-only query unaffected by present/future block tokens.
- Absolute routing partition invariant to execution chunking.
- Exact token ranges, record hash and fail-closed missing/corrupt/stale reads.
- Atomic publication, block invisibility/next-block visibility, coherent root/index/payload versions.
- Deterministic Top-W/Top-K tie handling and weighted selected combined scores.
- `K=0` root-only, `W=N` flat Top-K, `W=N, K=N` full-scan equivalence.
- Correct selected-path finite-difference gradients and disclosed excluded-path zero primary-selection derivatives.
- Independent access-byte counters and empty/short/invalid boundary cases.

### G0-MREH: dense standalone graph correctness

- `M0`: graph shapes, heterogeneous node widths and cross-scale edge dimensions.
- `M1`: smooth finite-difference gradients; positive-`lambda` gradients away from proximal threshold; document threshold subgradient convention.
- `M2`: full-gradient `lambda=0` and direct block-shrinkage `lambda>0` reference match.
- `M3`: future-token mutation leaves earlier cues/states/logits unchanged.
- `M4`: finite `R` unrolled training gradient reaches graph relation and cue/initialization parameters on an appropriate nondegenerate example.

### G0-Integrated: the additional full-path obligations

- `I0`: `D=2`, `L_store=2`, graph node/edge shapes, output projection and logits shape exact.
- `I1`: stage delta read-before-write, routing snapshot timing and published exact source integrity unchanged.
- `I2`: changing future tokens or re-partitioning execution leaves earlier outputs/routes invariant within the applicable tolerance.
- `I3`: `P_rel=0` reproduces the unfused NPSA logits on the same underlying `H^D`.
- `I4`: with a nonzero integration projection, explicit tests verify gradients into token and absolute-position embeddings; selected KIA continuous score and context maps; fast query/key/value/gate projections; dendritic input/read/context parameters; transition and state-output projections; MREH initialization maps `A_v`, observed-node cue maps `Q_v`, relation-predictor parameters, `P_rel`; and the vocabulary head. In the same nondegenerate test use `K>=2`, nonidentical selected exact-record values and scores away from all Top-W/Top-K ties and proximal thresholds; verify gradients into the shared KIA block-query projection, token-query projection and selected key/summary encoder paths. Excluded hard-selected candidates MUST have zero primary selection derivative, as required by v1.4.1; this is a disclosed route-gradient boundary, not evidence of global differentiability.
- `I5`: training-batch encoder changes cannot silently reuse stale task-local store metadata.
- `I6`: end-to-end toy next-token training improves against a fixed untrained initialization; masked key-value recall is reported with graph-on/graph-off and relation-disabled controls.

**Stop:** no G1, broad model-quality claims, optimizations or performance comparisons while any **mandatory correctness/causality/integrity** condition fails. Tests may be implemented incrementally, but an integrated G0 **PASS** may be announced only when all prerequisite checks and integration tests actually pass. Passing numerical G0 does not itself demonstrate generalizable language learning.

## 8. Exact milestone order and deliverables

1. **Use this v0.2 document as the scoped frozen experimental integration contract.** Existing v1.4/v1.4.1 files are not edited.
2. Implement **G0-KIA** exactly per already frozen v1.4.1 contract, with tests and a separate results report. Original G0-Core tests stay green.
3. Implement **G0-MREH dense standalone** using MREH Sections 4, 8–10, 12 and this file's graph shape and gradient clauses. Keep a non-optimized mathematical reference.
4. Implement **late-fusion integration** and all G0-Integrated tests, documenting any interface choice not fixed here rather than adding hidden behavior.
5. Run the **first small model training smoke test**, including causal next-token learning and controlled relation recall, only after the relevant correctness/causality checks succeed.
6. Decide separately whether to enter G1. GPU/efficiency work remains deferred.

Each step MUST produce a timestamped report with exact command, HEAD commit SHA, test counts, dtype/device, numerical errors, failed conditions, and explicit scoped GO/NO-GO. **This file records no test execution.**

## 9. Scientific interpretation

This reference tests whether the existing NPSA core plus the MREH relational-state computation can form a finite causal trainable model. It does **not** prove that late fusion is the final NPSA core law, that MREH is unique, or that memory, learned parameters and graph states are one physical storage system. A later design change that feeds MREH back into the recurrent processing path must be presented as a **new, explicit revision**, with fresh G0 causality/gradient tests. Scientific comparisons should be reserved for later registered experiments.
