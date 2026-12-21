---
title: "NPSA — NESTED PREDICTIVE STATE ARCHITECTURE"
subtitle: "Mathematical and Technical Architecture Document — Incomplete English Translation Draft"
date: "11 November 2026"
lang: en-US
geometry: "a4paper,margin=2.5cm"
fontsize: 11pt
linestretch: 1.15
mainfont: "Liberation Serif"
monofont: "DejaVu Sans Mono"
monofontoptions: "Scale=0.78"
colorlinks: false
---

**TRANSLATION IN PROGRESS — NOT FOR FINAL PUBLICATION.** This English draft presently covers the front matter and Sections 1–3.10 of the source revision 2.3.1. Subsequent sections, appendices, illustrations not used here, and references remain to be translated and reviewed. Cross-references to those sections are retained. Original NPSA documentation is licensed under CC BY 4.0; third-party rights are reserved. The frozen source date and evidence status are not changed by translation.

**Document identifier:** `NPSA-MTA-001`  
**Document revision:** `2.3.1 — Final technical and editorial corrections for the G0 mathematical reference`  
**Definition date:** 11 November 2026. **Code state examined:** private NPSA source repository, `main`, `6ac1a6379f05065715f625f96a20b5f63f8434d8` (5 November 2026).  
**Mathematical source versions:** NPSA v1.4 (Core); v1.4.1 (KIA/PRE); `NPSA-G0-INT-001` v0.2 (first integrated G0 reference); MREH v0.3.1 (relational energy).  
**Document type:** A self-contained technical reference explaining the basic concepts, worked computations, binding G0 rules, implemented reference equations, derivations and conditional proofs, pseudocode, interfaces and limitations. It is neither a model-weight package nor a report of a newly executed experiment. **Frozen evidence baseline:** `main@6ac1a6379f05065715f625f96a20b5f63f8434d8` (5 November 2026). Preparation of this document does not constitute a new test run.

**Evidence and scope markers:** **[S]** mathematical/interface contract; **[G]** limited G0 reference implemented in source code; **[R]** validation reported in a dated, commit-specific report and not rerun for this document; **[M]** mathematical property derived with explicit justification; **[H]** hypothesis to be tested in later research; **[K]** work not performed, not authorized, or still awaiting acceptance. An [R] record does not constitute independent performance validation; an [M] property does not constitute experimental superiority.

## Reading order and introductory glossary

This document is structured to be read **as a first technical introduction, rather than as a continuation of another NPSA document**. In each section, the precise mathematical rules of the G0 reference, the implemented PyTorch choices and future hypotheses are kept distinct. The mathematics requires basic knowledge of linear algebra, differentiation and probability; no prior knowledge of NPSA-specific terminology or a private GitHub file is assumed. Section 1 explains the problem and scope; Section 2 the operation of a session; Section 3 mathematical rules and worked examples; Section 4 data structures and interfaces; Section 5 algorithms; Section 6 gradients, costs and conditional proofs; Section 7 tests; and Section 8 unfinished research. The appendices collect terminology, small independent checking experiments and the portion of the original v1.4 multiscale mathematics outside G0.

**One-sentence definition:** NPSA is a **causal computational architecture** that, for every new input, (i) performs a local learnable operation, (ii) carries two distinct kinds of state from previous inputs, (iii) selectively accesses exact historical records when needed, and (iv) in the initial integrated reference also performs relational graph computation.

| Term on first use | Meaning the reader needs to know |
|:--|:--|
| **Token** | A numerically encoded segment of input text. A token need not be a word. |
| **Causal** | The result at position `t` is computed only from `x[1],...,x[t]`; future `x[t+1]` is not used. |
| **Stage** | A learnable module that processes the preceding latent representation to produce another; G0-Integrated has **two** consecutive stages. |
| **Fast delta memory** | A floating-point matrix maintaining a small learnable vector-key to vector-value mapping during a session. It is not an exact copy of source text. |
| **Exact-record store** | Stores complete token sequences, their positions, hashes and version information; it does not reconstruct selected data by guessing from summaries. |
| **KIA (PRE)** | Mechanism that *selects and opens* exact past records in two stages: a shortlist at block start, followed by selected records at token time. PRE means Progressive Relational Expansion; KIA is retained as the established code identifier. |
| **MREH** | Separate computation updating temporary graph node states according to an energy error involving observations and edge relations. |
| **Late fusion** | Addition of the graph result only to the prediction output after the two NPSA stages finish, without writing it back into prior states. |
| **G0, G1** | Evaluation stages for reference correctness and selective-access benefit, respectively; not layers within the code. |

**Technical writing principle:** The bracketed markers `[S]`, `[G]`, `[R]`, `[M]`, `[H]`, `[K]` identify the evidence categories defined above. A [G] marker next to a symbol does not mean that it has been established in the biological brain or that it outperforms other models. Numerical *illustrative examples* are not trained NPSA results; they are intended only to check the mathematical steps.

# 1. Purpose, Scope and Technical Foundations

## 1.1. Identity of the architecture and computational problem

**Nested Predictive State Architecture (NPSA)** is an independent AI architecture investigating local transformations that process information, states carried across tokens, bounded fast associative memory, addressable access to exact past records, and relational computation within a single causal model. It is not defined as an add-on external to a Transformer, a literal simulation of the biological brain, or a physical chip design. The **central problem** is to determine which past record and which computational region are actually needed for a correct operation as the space of information and relations grows.

The first narrow and reimplementable application **predicts the next token** for a text sequence. For instance, if an earlier record in a session contains "Box B has code 4172," the information needed for the query "What is Box B's code?" can be verified by returning to the exact source record rather than estimating it from a summary. **Progressive Relational Expansion (PRE; KIA in the reference code)** is the interface designed to nominate and open only the necessary records. Errors in record selection and reductions in cost are separate experimental subjects; success cannot be assumed.

NPSA involves three simultaneous but distinct notions of scale: (i) learnable **processing depth** `D` (`D=2` in the first reference); (ii) the KIA **persistent logical record hierarchy** `L_store=2` (root + exact block records); (iii) **organization across larger functional computational regions** (a long-term research hypothesis). The MREH graph's own coarse-to-fine levels `L_graph` are a separate object. `G0–G3` designate **research gates** for evaluating correctness and benefit, not processing or memory layers. These counts need not be equal, nor does the two-stage G0 code need to realize the final multiscale vision.

## 1.1.1. Understanding NPSA through a single question

Earlier portions of a session might contain, for example, **"File A's registration number is 4172"** and **"File B's registration number is 5924."** The question **"What is File A's registration number?"** might then be asked. In NPSA's intended information-processing scheme this situation illustrates four distinct computational requirements:

1. **Represent the current input:** Tokens in the question are converted into learnable vectors; each stage performs a local transformation on these vectors.
2. **Maintain short-term state:** The preceding token's result and a small matrix-shaped fast memory influence the processing of the new token.
3. **Access exact history:** If the required information occurs in **original token records** stored in another block, KIA selects among those blocks; the summary merely assists *finding* them.
4. **Process relations:** If the question requires combining multiple cues, as in "How is A related to B?", MREH offers a separate relational computational path attached to the final latent representation. Whether this produces better answers has not yet been scientifically demonstrated.

**Important limitation:** This example does not claim that "4172" was successfully generated as an actual model output. It illustrates *what different system components do*. Retrieving an exact record does not automatically guarantee generation of the correct word or relational generalization.

**Why two memories?** The dense numerical mapping of fast delta memory, shaped `[1, d_value, d_fast]`, does not contain the exact original token sequence. By contrast, KIA's exact record contains token IDs and source positions; record verification and source fidelity come from this second object. The two memories must not be assumed to be interchangeable.

## 1.2. Reference scope and completion boundary

**[S/G] Executable reference scope in this document:** two independent sequential NPSA stages, causal delta memory and a two-component state scan in each stage, a shared block-start KIA shortlist and per-stage reads of selected exact records, followed by temporary dense MREH computation and **late fusion at the output only**. The first model is defined by normative integration contract `NPSA-G0-INT-001` **v0.2**. It does not attribute new mathematics to the v1.4 main Core or the v1.4.1 exact-access contract. The MREH v0.3.1 family of equations is distinct; v0.2 defines only the interfaces connecting these mechanisms in the first integrated experiment (NPSA, 2026a–d).

In the first reference, `D=2`, `L_store=2`, fixed `B_route`, fixed `W` and `K`, a finite fixed graph, a fixed number `R>=1` of rounds and prototype potential coefficients `alpha_v=0` are used. KIA **does not complete a source record by guessing**; it raises an error if the record is missing, corrupt or stale. MREH's temporary node state **is not a third persistent KIA level**. Selected graph results do not feed back into the main flow's causal state or subsequent record keys.

**[H/K] Not present in the first G0 reference:** a multilevel recursive hierarchy of computational regions, selective execution across all regions, distinct specialization at each tree level, online acquisition of new general knowledge, safe node skipping in advance for MREH, asynchronous rounds, variable `R`, NAR multi-token generation, GPU kernels and proven speed, energy or quality superiority. NPSA's long-term vision may extend to these areas, but this text does not present them as implemented.

## 1.3. Source hierarchy and independent readability

**Technical source precedence:** (1) frozen v1.4 Core state and delta-memory equations; (2) v1.4.1 KIA record, clock and selection requirements; (3) v0.2 contract specific to G0 integration; (4) existing MREH v0.3.1 energy/proximal mathematics; (5) implementation maps and test reports describing versioned code behavior. If conflicts arise, the higher-level contract is preserved; the method is not silently changed. Alongside formulas, this document aims to provide conceptual definitions, numerical examples, processing order, interfaces and independent checking questions. Reading a mathematical work and replicating one code revision bit-for-bit are different requirements. However, independently **rerunning** the exact behavior of a particular commit or its [R] tests requires code, data, environment, configuration and initial weights.

| Layer / document | Technical authority | Valid status reflected here |
|:--|:--|:--|
| NPSA v1.4 and v1.4.1 | Frozen operator and KIA equations | [S] Preserved unchanged |
| `NPSA-G0-INT-001` v0.2 | First D=2 and MREH late-fusion reference | [S/G] Limited implemented contract |
| MREH v0.3.1 | Research source for energy and proximal mathematics | [S/G] Dense finite reference; **no** sparse optimization |
| G0-Core, KIA, MREH, Integrated reports | Evidence for specific commits and test environments | [R] Reported in source, not rerun |
| MREH mechanism isolation `0.1.3-draft` | Experiment preparation / preregistration | [K] Scientific mechanism benefit not yet validated |
| Possible `0.1.4-draft` and Card A/Card 4 | Candidate scientific acceptance and trace records | [K] Proposal/infrastructure; not production PASS |

## 1.4. Boundary between biological inspiration and the mathematical model

Local nonlinear computation in dendrites (Poirazi et al., 2003), hippocampal associative recall (Nakazawa et al., 2002) and distinct cortical timescales (Murray et al., 2014) contribute to NPSA's research motivation. The sequence of observed biological mechanism → mathematical abstraction → testable digital computational form is maintained. This literature does not establish that the brain directly uses Equations (5)–(23), that KIA is identical to a particular anatomical circuit, or that the proposed computational costs are achieved.

## 1.5. Technical status of the long-term multiscale organization

The proposed common organizational principle is the sequence **"process local information → produce a higher-level summary and access address → select relevant lower-level detail → update local state and relations → resummarize the result."** Here a **local unit** is a mathematical operation on a bounded input and state; a **region** is a task-defined organization of related units; a **higher-level summary** is a representation that facilitates selection but need not carry the entire source content; an **exact record** is historical data returned unchanged when needed. This distinction does not equate a memory hierarchy with a computational hierarchy.

![Overall NPSA research vision: regional computation connected to a larger organization via summaries, addresses and selective detail. The dashed repetition arrow denotes a future research hypothesis only.](figures/fig_vision.png){width=96%}

**[H] Extension not yet mathematically binding:** Once a set of higher-level regions `R_level` and a subordinate-region mapping `children(r)` are defined, the cost of selective execution may be expected to decrease relative to a reference that always executes every `children(r)` node. However, candidate search, summary updating, state transfer and the consequences of missing the correct region must be evaluated together. The two persistent KIA levels in G0 neither prove nor instantiate this general recursive tree of regions.

## 1.6. Distinguishing scientific acceptance from implementation correctness

**Local correctness** means agreement between an algorithm and the defined mathematics for specified bounded inputs. **Mechanism contribution** means that a specific feature demonstrates generalization or cost superiority over a control model. **System performance** consists of measured results in actual device latency, memory traffic, energy and data transfer. A passing G0 test can provide evidence for the first; it does not prove the other two. Sections 6–8 make this distinction concrete.

# 2. Overall Architecture and Computational Flow

## 2.1. Input, state and output of the reference model

A session's inputs are integer token identifiers `x_1,...,x_T`. For each token, the two processing stages `ell=0,1` produce the causal final representation `H_t^(2)`, using their separate delta memories and two-component scan states and the **same block-start snapshot** of the shared KIA store. MREH computes a temporary per-token graph state from this final representation alone and connects the result `H_t^fused` to the next-token distribution. Both persistent records and key/summary publication use `H^(2)` **before MREH** (NPSA, 2026c).

![Limited implemented G0-Integrated reference: two stages and a single KIA block-start shortlist; MREH is attached at the end without feedback into the main state.](figures/fig_arch.png){width=98%}

## 2.2. State ownership and two different memories

**Model parameters** `theta` carry general information updated during training; **fast delta memory** `M_fast^(ell)` carries key–value associations learned in token time within the same session; **scan state** `s_t^(ell)` carries two-component local dynamics persisting over time; the **KIA store** `M_store^ctx` carries only completed exact token blocks and addresses from the current session; and the **MREH graph** `z_(a,t)^(r)` carries only the current token's finite relational computation. The content of one is not assumed to equal that of another automatically or losslessly.

## 2.3. Absolute block clock and visibility

For zero-based block `c`, `s_c=c B_route+1`, `e_c=min((c+1)B_route,T)`, and `S_c` is the immutable view of the root, index and exact records published when the block begins. **One block query and StableTopW scan** are prepared from the previous `H_(s_c-1)^(2)` and `S_c`. Each of the two stages performs its own `StableTopK` and weighted KIA read for each token from its latent state; the shared candidate set `C_c` remains unchanged. Once the final token output has also been generated, the current block's source record and final-stage state are published atomically. That record can only become visible in block `c+1`. `B_exec` is the physical execution chunk size; it cannot change absolute routing/record boundaries.

![Visibility of earlier blocks, invisibility of KIA publication within the same block, and atomic commit at block end. Fast delta memory can access the preceding token in the same block.](figures/fig_clock.png){width=96%}

### 2.3.1. Why does each block see different history? A complete clock example

For illustration only, choose `B_route=4`, `T=12` and zero-based block identifiers `c=0,1,2`. The input **token identifiers** occupy 12 positions in total; these positions should not be interpreted as word or sentence boundaries. A preceding block is published only after computation of its final token is complete.

| Positions being processed and block | Exact records visible in KIA at block start |
|:--|:--|
| `c=0`: tokens `1..4` | No completed blocks; the empty root context is used. Positions `1..4` are published as **record 0** only upon block completion. |
| `c=1`: tokens `5..8` | Only **record 0** is visible. Positions `5..8` currently being processed may form part of record 1, but **cannot be read** by the query in the same block. |
| `c=2`: tokens `9..12` | **Record 0 and record 1** are visible. Record 2 is published only after all `9..12` outputs have been produced. |

For example, at token 6 it is possible to return to information from the first four tokens; presenting content belonging to token 6 as a "past KIA record" would create a future-leaking cycle. Token 10 can open both blocks 1–4 and 5–8 as history. Thus *writing new data within a session* is not conflated with *reading published history*.

![Block visibility clock in the twelve-token example. Bold arrows show that completed records can only be opened in the following block.](figures/fig_timeline.png){width=97%}

**Absolute clock versus execution chunk:** Using `B_exec=1`, `B_exec=2` or `B_exec=4` changes how computation is partitioned; the **source record boundaries** `1..4`, `5..8`, `9..12` must not change. This equivalence is a causality and record-integrity requirement, not a performance promise.

## 2.4. Main dependency and output equation

The read and computation order in each stage is `H_t^(ell)` → KIA token query/read + delta read from `M_(t-1)` → dendritic transformation → lower-triangular transition → `H_t^(ell+1)`. The delta update occurs **after the read**, and the new `M_t` is carried to the next token. Each stage uses its own parameters; KIA's block-start search parameters are shared.

Comparison head of the two-stage base-only model:

$$
p_{\theta}^{\mathrm{base}}(x_{t+1}\mid x_{\le t})=\operatorname{softmax}(W_{\mathrm{vocab}}H_t^{(2)}+b_{\mathrm{vocab}}). \tag{1}
$$

The **actual** output of the initial integrated reference instead uses the post-graph `H_t^fused` in Equation (23). Equation (1) is retained for the graph-output-off (`P_rel=0`) control and the Core-model comparison. **Sequential generation of output tokens** does not preclude parallel computation of an algebraically composable internal state scan under appropriate conditions; however, parallel scan does not demonstrate parallel execution of the entire model.

## 2.5. Portion of the computational hierarchy not implemented here

The regional hierarchy in Figure 1 is a **broader research hypothesis** than the implemented KIA root+block organization in Figure 2. The G0 prototype does not selectively switch all computational regions on and off. Every node and edge of the MREH graph is evaluated in each round; some updates being zero does not imply safe pruning before computation. Long-term savings through selective computation are retained as a separate cost hypothesis in Section 6.

# 3. Mathematical Definitions and Model

## 3.0. Brief guide to the mathematical language

The equations below are defined for **one token of a single example**; implementations add batch and time axes. Superscript `(ell)` denotes the stage identifier, subscript `t` the token position, `c` the absolute storage block, and `r` the MREH update round. **Stage** (`ell`), **block** (`c`) and **graph node** (`a`) belong to three separate index spaces.

| Symbol / function | Meaning in this document |
|:--|:--|
| `R^d`, `[m,n]`, `T` | `d`-dimensional real vector space; `m×n` matrix shape; matrix transpose. |
| $\|v\|_2$, $\langle q,k\rangle$ | Euclidean norm and inner product. `normalize(v)` scales a vector with epsilon protection. |
| `σ(u)` and `tanh(u)` | Logistic sigmoid: `1/(1+exp(-u))`; hyperbolic tangent. Both operate elementwise. |
| `softplus(u)` | `log(1+exp(u))`; used to parameterize a positive time constant. |
| `LN(u)` | Layer normalization: subtracting the mean and scaling by standard deviation on the feature axis; learnable scale/shift parameters and epsilon must be specified. |
| `softmax(s_i)` | Converts selected scores to nonnegative weights summing to one. |
| `StableTopK` | Selects the highest `K` scores; ties are resolved in favor of the smaller record identifier. The operation is *discrete*. |
| `⊙`, `⊤`, `concat`, `vec` | Elementwise multiplication; transpose; concatenation in a fixed order; matrix vectorization. |
| `θ`, `M_fast`, `S_c`, `z_a` | Learnable global parameters; session-local fast memory; block-start exact-store snapshot; temporary graph state. |

All equations **define a relation**; they do not in themselves provide a hardware algorithm or speed advantage. In particular, `StableTopK` may require examining every record, and the proximal round is executed only a finite `R` times. To distinguish the roles of the memory coefficient `lambda` and the graph change-penalty term `lambda`, their mathematical contexts are made distinct; independent implementations must use different names (`lambda_scan`, `lambda_graph`).

## 3.1. Indices, data types and state ownership

Unless specified otherwise, all equalities are written for one session and one example, with a batch axis prepended. We use sequence length \(T\ge 1\), token \(t=1,\ldots,T\), processing stage \(\ell\in\{0,1\}\), routing block \(c=0,1,\ldots\), block record \(v\in\{1,\ldots,N_c\}\), scan coordinate \(j=1,\ldots,d_s\); for [G] MREH alone, graph node \(a\in\mathcal V_g\), edge \((a,b)\in\mathcal E_g\), and iteration \(r\in\{0,\ldots,R\}\). **Block record index \(v\) and graph node \(a\) are not interchangeable.**

| Object / code name | Mathematical dimension | Type and lifetime | Owner |
|:--|:--|:--|:--|
| `token_ids` \(x_t\) | scalar | `int64`, session input | tokenizer/input |
| `hidden` \(H_t^{(\ell)}\) | \(d_{\mathrm{model}}\) | real floating point, per token | residual stream |
| `fast_query`, `fast_key` | \(d_{\mathrm{fast}}\) | float, causal | stage \(\ell\) |
| `value`, `memory_read` | \(d_{\mathrm{value}}\) | float, causal | stage \(\ell\) |
| `fast_memory` \(M_t^{(\ell)}\) | \(d_{\mathrm{value}}\times d_{\mathrm{fast}}\) | float, across tokens | stage \(\ell\) |
| `scan_state` \(s_t^{(\ell)}\) | \(d_s\times2\) | float, across tokens | stage \(\ell\) |
| `store_snapshot` \(S_c\) | root + \(N_c\) exact blocks | immutable throughout block | KIA data store |
| `route_query`, `store_key` | \(d_{\mathrm{route}}\) | float, versioned | KIA |
| `chunk_summary`, `root_summary` | \(d_{\mathrm{summary}}\) | float, versioned | KIA |
| `context_read` \(c_t^{(\ell)}\) | \(d_{\mathrm{context}}\) | float, per token | KIA/stage \(\ell\) |
| `[G] relational_state` \(z_{a,t}^{(r)}\) | \(d_a\) | float, temporary token graph | MREH |
| `[G] fusion_projection` \(P_{\mathrm{rel}}\) | \(d_{\mathrm{model}}\times\sum_a d_a\) | learnable parameter | fusion |

KIA and fast memory may use different subspaces: \(d_{\mathrm{route}}\), \(d_{\mathrm{fast}}\), \(d_{\mathrm{value}}\), \(d_s\) and \(d_{\mathrm{model}}\) need not be equal. A query and key **in the same inner product** must have the same final dimension. In batched stores, invalid/padding records are excluded by a boolean mask. KIA does not losslessly hide exact token payloads in a fixed-size score matrix; these are separately addressable variable-length records (NPSA, 2026b, 2026c).

## 3.2. Input, stage transition and causality

Initial representation and the general contract for each processing stage:

$$
H_t^{(0)}=\operatorname{Embed}_{\theta}(x_t)+e_t^{\mathrm{pos}}, \qquad
H_t^{(\ell+1)}=\operatorname{Norm}_{\ell}\!\left(H_t^{(\ell)}+O_{\ell}s_{t,\mathrm{out}}^{(\ell)}\right). \tag{2}
$$

\(O_\ell\) is a learnable linear map relating the output state to dimension \(d_{\mathrm{model}}\). \(e_t^{\mathrm{pos}}\) is the positional representation, distinguished from the dendritic signal by the name `position_encoding`. The normalization family for `Norm` was not frozen as one closed form in v1.4: **the implementer must select it in the configuration and explicitly state the equation and epsilon value**. This abstraction does not change scan/access causality, but reproducing the entire network as a single numerically identical model requires an additional implementation choice.

Causality invariant: with the same parameter version and initial states, if \(x_{1:t}=x'_{1:t}\), then \(H_t^{(\ell)}(x)=H_t^{(\ell)}(x')\), \(\ell=0,1,2\), must hold; future tokens must not break this equality. This equality relies on the assumptions of causal `G_chunk`, previously stored records and invisibility of the current block; it is additionally tested in the integrated code.

### 3.2.1. Closed stage order and projections in the v0.2 reference

The G0-Integrated v0.2 choice concretizing the general interface of Equation (2) uses one-based learnable absolute positional embeddings `pos[t]`; first `u_t^(ell)=LN_in^(ell)(H_t^(ell))`; then **bias-free** `W_qfast`, `W_kfast`, `W_value` projections and a sigmoid gate **with bias**. We take `normalize(v,eps)=v/max(||v||_2,eps)` and `eps_norm=10^(-12)`:

$$
\begin{aligned}
u_t^{(\ell)}&=\mathrm{LN}_{\mathrm{in}}^{(\ell)}(H_t^{(\ell)}),\\
q_t^{\mathrm{fast}}&=\operatorname{normalize}(W_q^{(\ell)}u_t^{(\ell)},10^{-12}),\\
k_t^{\mathrm{fast}}&=\operatorname{normalize}(W_k^{(\ell)}u_t^{(\ell)},10^{-12}),\\
v_t^{\mathrm{fast}}&=W_v^{(\ell)}u_t^{(\ell)},\\
\beta_t&=\sigma(W_\beta^{(\ell)}u_t^{(\ell)}+b_\beta^{(\ell)}).
\end{aligned}\tag{3}
$$

`LN_in`, `LN_transition`, `LN_out` are distinct learnable normalization layers. Under the parameter constraints of Equations (6)–(9), the `W_a` transition feature is computed using `LN_transition([H_t^(ell); p_t^dend; root_summary_c])`; `LN_out` is applied to `H_t^(ell)+W_out flatten(s_t^(ell))+b_out`. The abstract `Norm` in Equation (2) is thus specified **for the first implemented G0 reference**. The following subsection describes the mathematical details of normalization and the epsilon used in that code.

$$
\begin{aligned}
\widetilde a_t^{(\ell)}&=W_a^{(\ell)}\mathrm{LN}_{\mathrm{transition}}^{(\ell)}
([H_t^{(\ell)};p_t^{\mathrm{dend}};c_{\mathrm{root},c}])+b_a^{(\ell)},\\
H_t^{(\ell+1)}&=\mathrm{LN}_{\mathrm{out}}^{(\ell)}
\big(H_t^{(\ell)}+W_{\mathrm{out}}^{(\ell)}\operatorname{vec}(s_t^{(\ell)})+b_{\mathrm{out}}^{(\ell)}\big).
\end{aligned}\tag{4}
$$

The dimensions are `[d_fast,d_model]` for `W_q,W_k`, `[d_value,d_model]` for `W_v`, `[1,d_model]` for `W_beta`, `[d_state,d_model+d_state+d_summary]` for `W_a`, and `[d_model,2d_state]` for `W_out`. The KIA routing space `d_route` is independent. The two stages maintain separate parameters and states; only KIA block-start preparation and relevant KIA parameters are shared. The forms `tau=softplus(tau_raw)+tau_min`, `lambda=exp(-Delta/tau)`, `b=tanh(b_raw)`, `a=(1-10^(-4))*sigmoid(.)` are preserved. Not initializing `b` entirely to zero in the first learning test is an implementation-specific choice to avoid cutting the initial gradient of the lower-state pathway.

### 3.2.2. LayerNorm, normalization epsilons and initial states for actual G0

**[G] Exact definition of normalization.**

Both `NPSAStage` and `KIAReference` use `torch.nn.LayerNorm`.

For the final feature dimension \(d\), \(\mu=d^{-1}\sum_i x_i\) and \(v=d^{-1}\sum_i(x_i-\mu)^2\). The latter is the population variance (`unbiased=False`):

$$
\operatorname{LN}_{\varepsilon}(x)_i=\gamma_i\frac{x_i-\mu}{\sqrt{v+\varepsilon}}+\delta_i,
\qquad \varepsilon_{\mathrm{LN}}=10^{-5}.\tag{4a}
$$

In the default PyTorch reference `elementwise_affine=True`, so \(\gamma\) and \(\delta\) are learnable. `LN_in`, `LN_transition`, `LN_out`, and the KIA `block_norm`, `token_norm`, `record_norm` modules are **distinct** normalization objects; their learned coefficients are not shared. The **LayerNorm epsilon** \(10^{-5}\) preventing division by zero must not be confused with the epsilon used to normalize a vector by its Euclidean norm:

$$
\operatorname{norm}_{\varepsilon}(y)=\frac{y}{\max(\|y\|_2,\varepsilon)},\qquad
\varepsilon_{\mathrm{fast}}=10^{-12}\;\text{(G0 default)},\quad
\varepsilon_{\mathrm{route}}=10^{-12}.\tag{4b}
$$

For fast queries/keys, `IntegratedConfig.norm_epsilon` is an explicit configuration field; the code defaults to \(10^{-12}\). KIA query and record keys use the default `torch.nn.functional.normalize`. If any epsilon is changed, it cannot be claimed to be **the same numerical G0 reference**; configuration changes allowed by the contract must be reported separately.

Equations (4a) and (4b) show that the two normalizations sharing a name use **different epsilons and different operations**.

**[G] State initialization and lifetime.** For **each session** processed by an `IntegratedNPSA.forward()` call, two `NPSAStage.initial_state(...)` operations are performed during the call: `StageState.fast_memory` and `StageState.scan_state` start **at exact zero**. Under the default `stores=None`, the KIA store is also created with `chunk_count=0`, `store_version=0` and learned `empty_summary`. An external `SessionStore` that passes identity/version validation may be supplied; **this does not mean the fast-memory and scan states are automatically inherited from the previous `forward()` call**. If no previous `H^(2)` is available for the initial block query, a separate learnable `beginning_of_sequence` vector is used; it differs from the zero states. In later absolute routing blocks **within the same `forward()`**, each stage's `M_fast` and `scan_state` are preserved; they are not reset at a block boundary. Uninterrupted incremental computation across separate calls and latent-state checkpoint restoration are not behaviors guaranteed by the current G0 interface. Batch elements operate with independent session clocks, stores and two stage states initialized at zero.

**[G] Bias distinction in learnable linear maps.** `fast_query`, `fast_key`, and `fast_value` use `bias=False`; `fast_gate`, `transition_projection`, `output_projection`, and `vocabulary_head` include bias. The KIA maps `block_projection`, `token_projection`, `key_projection`, `summary_projection`, `root_projection`, and `chunk_projection` include bias. MREH initialization and cue maps and `P_rel` use `bias=False`. These are **the exact numerical choices of the G0 code examined**, not universal architectural requirements.

## 3.3. Dendrite-like nonlinear operator and coefficient ranges

In one stage, \(R_i\) bounded local branches receive input \(a_{i,t}\), past delta read \(m_{i,t}^{\mathrm{read}}\), and token-specific KIA context \(c_t^{\mathrm{KIA}}\). With \(W_{ij},U_{ij},Q_{ij},V_{ij}\) appropriately dimensioned learnable matrices,

$$
p_{i,t}^{\mathrm{dend}}=\sum_{j=1}^{R_i}V_{ij}\,\tanh\!\left(W_{ij}a_{i,t}+U_{ij}m_{i,t}^{\mathrm{read}}+Q_{ij}c_t^{\mathrm{KIA}}+b_{ij}\right)\in\mathbb R^{d_s}. \tag{5}
$$

Equation (5) is the v1.4 branched transformation with the **`tanh` activation selected by v1.4.1 for the first integrated reference**. Latent branch widths and concrete projection dimensions are specified when constructing the module; all branch outputs must have dimension \(d_s\). The bounded `tanh` choice does not imply that all learnable parameters and outputs are automatically bounded (NPSA, 2026a, 2026b).

For time constant \(\tau_j>0\), \(\Delta>0\) and connection \(b_j\) in each scan coordinate:

$$
\lambda_j=e^{-\Delta/\tau_j},\quad
\tau_j=\operatorname{softplus}(\widetilde\tau_j)+\tau_{\min},\quad
b_j=\tanh(\widetilde b_j),\quad \tau_{\min}>0. \tag{6}
$$

The other coefficient is generated in advance (without inspecting the current block's as-yet-uncomputed scan state):

$$
a_{j,t}=(1-10^{-4})\,\sigma(\widetilde a_{j,t}),\quad
\widetilde a_t=W_a\operatorname{LN}\!\left([H_t^{(\ell)};p_t^{\mathrm{dend}};\bar c_c]\right)+b_a. \tag{7}
$$

Here \(\bar c_c\) is the causal snapshot fixed at block start; \(\sigma\) is the logistic function. It follows that \(0<\lambda_j<1\), \(|b_j|<1\), and \(0<a_{j,t}<1-10^{-4}\). For the G0 examined, the initial condition is fixed as \(s_0^{(\ell)}=0\), **exactly zero for every new session**. A specific system carrying state from a different session is not the same G0 reference; state is, however, carried across routing blocks within the same session. The coefficient bounds do not constitute a proof of general learning stability.

## 3.4. Two-component state and composable affine scan

Let coordinate \(j\) have leaky dendritic state \(d_{j,t}\) and fast integrated state \(h_{j,t}\):

$$
\begin{aligned}
d_{j,t}&=\lambda_jd_{j,t-1}+(1-\lambda_j)p_{j,t}^{\mathrm{dend}},\\
h_{j,t}&=a_{j,t}h_{j,t-1}+b_jd_{j,t}. 
\end{aligned}\tag{8}
$$

Taking \(s_{j,t}=(d_{j,t},h_{j,t})^\top\), Equation (8) is exactly equivalent to the following affine form:

$$
s_{j,t}=T_{j,t}s_{j,t-1}+\xi_{j,t},\quad
T_{j,t}=\begin{pmatrix}\lambda_j&0\\b_j\lambda_j&a_{j,t}\end{pmatrix},\quad
\xi_{j,t}=\begin{pmatrix}(1-\lambda_j)p_{j,t}^{\mathrm{dend}}\\b_j(1-\lambda_j)p_{j,t}^{\mathrm{dend}}\end{pmatrix}. \tag{9}
$$

When the order of operations is fixed as *first 1, then 2*, composition of two steps is:

$$
(T_2,\xi_2)\circ(T_1,\xi_1)
=\bigl(T_2T_1,\,T_2\xi_1+\xi_2\bigr). \tag{10}
$$

**[M] Justification of associativity:** Both parenthesizations of three consecutive steps yield the same pair \((T_3T_2T_1,T_3T_2\xi_1+T_3\xi_2+\xi_3)\) by associativity of matrix multiplication and distributivity. Thus parallel prefix scan is possible when the coefficients are predetermined. The lower-left coefficient of \(T_2T_1\) is a general scalar; forcing it back into the single-step form \(b_j\lambda_j\) is **incorrect**. The scan interface stores **three independent coefficients** (upper-left, lower-left, lower-right) and two biases for each coordinate (NPSA, 2026a; NPSA G0-Core, 2026).

### 3.4.1. Complete component-wise expansion of affine composition

**[M]** Equation (10) is the matrix representation of the implemented `compose_affine` function. For two consecutive operations let $T_i=\left(\begin{smallmatrix}a_i&0\\c_i&d_i\end{smallmatrix}\right)$ and $\xi_i=(u_i,v_i)^\top$. Applying the rules of distributivity and multiplication explicitly gives:

$$
\begin{aligned}
a'&=a_2a_1, &c'&=c_2a_1+d_2c_1, &d'&=d_2d_1,\\
u'&=a_2u_1+u_2, &v'&=c_2u_1+d_2v_1+v_2.
\end{aligned}\tag{10a}
$$

Here $(a',c',d')$ are the **three independent coefficients** of the composed lower-triangular matrix, and $(u',v')$ are the two affine translations. In particular, because $c'=c_2a_1+d_2c_1$, the lower-left component of multiple steps does not generally equal the single-step $b\lambda$ pattern. For three steps, composing $(T_2,\xi_2)\circ(T_1,\xi_1)$ first and then $(T_3,\xi_3)$ yields $T_3T_2T_1$ and $T_3T_2\xi_1+T_3\xi_2+\xi_3$; the other parenthesization gives the same result. This establishes **associativity of the computation**; it does not show that all NPSA layers generating the learned coefficients become unconditionally parallel in time.

### 3.4.2. Worked two-token state example

To understand Equation (8), take a single coordinate and **illustrative numerical values independent of training**: `d0=h0=0`, `lambda=0.5`, `a1=a2=0.25`, `b=0.5`, dendritic outputs `p1=2` and `p2=4`.

At the first token, `d1=0.5×0 + 0.5×2=1`, followed by `h1=0.25×0 + 0.5×1=0.5`. At the second token, `d2=0.5×1+0.5×4=2.5` and `h2=0.25×0.5+0.5×2.5=1.375`. **The same values must be obtained by the 2×2 transformation.**

This example also shows why composable scan retains a special structure: while the single-step matrix is

$$
T=\begin{pmatrix}0.5&0\\0.25&0.25\end{pmatrix}
$$

the two-step product is

$$
T^2=\begin{pmatrix}0.25&0\\0.1875&0.0625\end{pmatrix}
$$

The lower-left value `0.1875` is **not equal** to the single-step `b×lambda=0.25`. Reconstructing the lower-left coefficient as `b×lambda` at each step of a long chunk scan would therefore introduce a silent mathematical error. In this example both the direct sequential formula and composed affine transformation must produce `d2=2.5`, `h2=1.375`.


## 3.5. Causal delta-rule working memory

In a stage's working memory \(M_{t-1}\in\mathbb R^{d_{\mathrm{value}}\times d_{\mathrm{fast}}}\), the order of operations at the same time position is **read first, then write**:

$$
m_t^{\mathrm{read}}=M_{t-1}q_t^{\mathrm{fast}},\qquad
M_t=M_{t-1}+\beta_t\bigl(v_t^{\mathrm{fast}}-M_{t-1}k_t^{\mathrm{fast}}\bigr)(k_t^{\mathrm{fast}})^\top,\quad 0\le\beta_t\le1. \tag{11}
$$

\(q_t^{\mathrm{fast}},k_t^{\mathrm{fast}}\in\mathbb R^{d_{\mathrm{fast}}}\); \(v_t^{\mathrm{fast}}\in\mathbb R^{d_{\mathrm{value}}}\). The (value) and the (affine_bias) of Equation (9) are distinct objects. When \(\|k\|_2=1\) and \(\beta=1\), immediately reading the same key from the updated memory gives \(M_tk=v\); other keys may, however, be affected. This special equality is not generally valid if keys lack unit norm (Yang et al., 2024; NPSA, 2026a).

The right-affine equivalent of Equation (11):

$$
M_t=M_{t-1}A_t+B_t,\quad A_t=I-\beta_t k_tk_t^\top,\quad B_t=\beta_t v_tk_t^\top. \tag{12}
$$

The correct temporal composition of memory transformations, first 1 then 2:

$$
(A_1,B_1)\star(A_2,B_2)=(A_1A_2,\,B_1A_2+B_2). \tag{13}
$$

**[M] Verification:** \((M_0A_1+B_1)A_2+B_2=M_0(A_1A_2)+(B_1A_2+B_2)\). However, \(A_1A_2\) may become dense; directly storing matrices in this way **does not promise an efficient \(O(T)\) working-memory implementation**. The dense reference comparison and an optimized chunkwise method are separate design stages (NPSA G0-Core, 2026).

### 3.5.1. Equivalence of composed writes and read-before-write in delta memory

**[M]** Using the composition in Equation (12), the preceding $t-1$ updates can be written as $M_{t-1}=M_0A_{1:t-1}+B_{1:t-1}$. Consequently the exact causal read is calculated using an **exclusive prefix**, which does not yet include the update at position $t$:

$$
m_t^{\mathrm{read}}=\big(M_0A_{1:t-1}+B_{1:t-1}\big)q_t^{\mathrm{fast}},\qquad
(A_{1:0},B_{1:0})=(I,0).\tag{13a}
$$

The delta_memory_chunkwise implementation likewise starts the first prefix with $(I,0)$ and shifts the composition of the current token by one position to preserve precisely this order. Reading $M_tq_t$ at the same token is not the forward computation of the first G0. The general $d_{\mathrm{fast}}\times d_{\mathrm{fast}}$ matrix composition may become dense in practice; (13a) is the correct algebraic reference, not an automatic guarantee of optimized computational cost.

### 3.5.2. Why are query and key different? A numerical example

The two concepts in Equation (11) must be distinguished: q represents **what we now want to read**, whereas k represents **the address at which to apply the write correction**. For a simple check only, take d_value=1, d_fast=2 and previous memory row M_(t-1)=[1,2]. Let q=[1,0], k=[0,1], v=7, beta=1.

- **Read:** M_(t-1) q=1. This is the first component of the memory before writing.
- **Write prediction:** M_(t-1) k=2. The target minus the prediction gives error 7−2=5.
- **Write:** M_t=[1,2]+5×[0,1]=[1,7]. The first component is preserved and the second is updated.

If the write error were mistakenly chosen as v−M q=7−1=6, the result would be M_t=[1,8]. **The two results are not equal.** Therefore q and k are two projections that can differ. The right-affine matrix form in Equation (12) is also constructed using k, not q alone. If the next token reads using q_new=[0,1], it obtains **7**, the second component of the updated memory. This example is for a numerical unit test; it alone does not demonstrate correct retrieval of information in a language model.

## 3.6. KIA exact-record structure and root statistics

The session memory at version \(\nu\) consists of precisely the root record and the current \(N\) block records:

$$
S^{(\nu)}=M_{\mathrm{store}}^{\mathrm{ctx}}(\nu)
=\bigl(\operatorname{RootRecord}(\nu),\operatorname{ChunkRecord}_1,\ldots,\operatorname{ChunkRecord}_N\bigr). \tag{14}
$$

Core contract fields of RootRecord: session_id, store_version, encoder_version, chunk_count, ascending chunk_ids, root_summary, [N,d_route] store_key, [N,d_summary] chunk_summary and [N] record_nbytes. **[G] The PyTorch root record examined also** carries [N,2] int64 token_span (absolute one-based closed intervals) and [N] int64 record_store_version; these are necessary to describe the concrete implementation schema completely. Each ChunkRecord contains at least chunk_id, session_id, one-based inclusive token_start and token_end, exact int64 token_ids, tokenizer_version, source_id, an optional source-related zero-based half-open byte interval and source_bytes, **32-byte SHA-256** content_hash, store_version, encoder_version, key, summary and record_nbytes fields. In this initial version, records are not modified in place after publication (NPSA, 2026b).

For completed block \(v\), the original final-stage states are averaged; the new key and summary are obtained as follows:

$$
\begin{aligned}
\bar H_v&=\frac1{n_v}\sum_{t=s_v}^{e_v}H_t^{(D)},\\
k_v^{\mathrm{store}}&=\operatorname{norm}_{10^{-12}}\!\big(W_{\mathrm{key}}\operatorname{LN}_{\mathrm{record}}(\bar H_v)+b_{\mathrm{key}}\big),\\
c_v&=W_{\mathrm{summary}}\operatorname{LN}_{\mathrm{record}}(\bar H_v)+b_{\mathrm{summary}}.
\end{aligned}\tag{15}
$$

**[G] Equation (15) explicitly includes bias terms for exact correspondence with the code:** key_projection and summary_projection are nn.Linear maps with default bias; the output of the same LN_record object is used. The record key is normalized using F.normalize(..., eps=1e-12); the output for a zero vector may remain zero and is not assumed necessarily to have unit length.

For a nonempty store, root summary \(c_{\mathrm{root}}=N^{-1}\sum_v c_v\); for \(N=0\), learned \(c_{\mathrm{empty}}\) is used. Source tokens **are not reconstructed from summaries**. Token-exact equality is checked using the stored (tokenizer_version, token_ids, span). If raw source_bytes are not present, byte-exact validation **cannot be claimed**. A record's full content hash is verified upon reading; if a record is absent, corrupt, stale or outside the address range, an explicit error is raised instead of guessing a neighboring record.

The source contract mandates hash coverage; the exact byte order, headers and data types of the deterministic serializer used in the implementation are specified in the report. The formulas in this document do not invent an additional equivalence between the scope of the hash input and hashing all model parameters.

### 3.6.1. Difference between an exact record and a learned summary

Suppose the identifiers of a completed four-token block are [12, 33, 7, 91]. Its **exact-record** representation is kept with at least chunk_id=0, token_start=1, token_end=4, token_ids=[12,33,7,91], tokenizer/encoder versions and content-integrity fields. The record may have a learned vector such as summary=[0.2,0.8,...]. This summary is used to score which record may be useful; it is **not assumed** sufficient to reconstruct [12,33,7,91] inversely and losslessly.

If exact source verification is requested later, the read operation must return the token_ids sequence and position interval 1..4 and verify the record hash and version. If the original source bytes of the text were not retained, fidelity can only be verified at token-ID level. The SHA-256 value alone cannot recover the content of the record. This explanation avoids interpreting KIA as a text-generation model or automatic summary expander.

**Root–block distinction:** The root carries the completed blocks' keys/summaries and store version; complete token payloads reside in the individual block records. The root's role is not to rewrite all data but to offer a current, verifiable *addressing view*.

## 3.7. Fixed-budget two-stage KIA access

For block \(c\), \(s_c=cB_{\mathrm{route}}+1\), \(e_c=\min((c+1)B_{\mathrm{route}},T)\); \(S_c=S^{(\nu_c)}\) and \(H_{s_c-1}^{(D)}\) must be known at block start. The pre-block query and scores for all \(N_c\) keys from previous content are:

$$
\begin{aligned}
q_c^{\mathrm{block}}&=\operatorname{norm}_{10^{-12}}\!\left(W_{\mathrm{block}}\operatorname{LN}_{\mathrm{block}}([H_{s_c-1}^{(D)};c_{\mathrm{root}}^{(\nu_c)}])+b_{\mathrm{block}}\right),\\
g_{c,v}&=\frac{\langle q_c^{\mathrm{block}}, k_v^{\mathrm{store}}\rangle}{\sqrt{d_{\mathrm{route}}}},\qquad
\mathcal C_c=\operatorname{StableTopW}_{v\le N_c}(g_{c,v}).
\end{aligned}\tag{16}
$$

\(H_0^{(D)}\) is the learned initial vector for the first block. StableTopW uses **ascending chunk_id** to break score ties; \(|\mathcal C_c|\le \min(W,N_c)\). For an empty store, \(\mathcal C_c=\varnothing\). The initial reference scores **all visible \(N_c\) keys** in every block; its search is not logarithmic by means of a tree (NPSA, 2026b).

For token \(t\) within the block, using the causal representation at stage \(\ell\):

$$
\begin{aligned}
q_t^{\mathrm{route},(\ell)}&=\operatorname{norm}_{10^{-12}}\!\left(W_{\mathrm{query}}^{\mathrm{KIA}}\operatorname{LN}_{\mathrm{token}}(H_t^{(\ell)})+b_{\mathrm{query}}^{\mathrm{KIA}}\right),\\
s_{t,v}^{(\ell)}&=\langle q_t^{\mathrm{route},(\ell)},k_v^{\mathrm{store}}\rangle/\sqrt{d_{\mathrm{route}}},\quad
r_{t,v}^{(\ell)}=s_{t,v}^{(\ell)}+g_{c,v},\\
\mathcal A_{t,\ell}&=\operatorname{StableTopK}_{v\in\mathcal C_c}(r_{t,v}^{(\ell)}),\qquad
\alpha_{t,v}^{(\ell)}=\frac{e^{r_{t,v}^{(\ell)}}}{\sum_{u\in\mathcal A_{t,\ell}}e^{r_{t,u}^{(\ell)}}}\quad(v\in\mathcal A_{t,\ell}).
\end{aligned}\tag{17}
$$

\(|\mathcal A_{t,\ell}|\le\min(K,|\mathcal C_c|)\), and the first reference uses \(\tau=1\) for softmax. Selected combined scores are used for **both Top-K and weighting**; they cannot subsequently be replaced with arbitrary uniform weights. For \(K=0\), the sum is empty and only the root component remains. The KIA read is

$$
c_t^{\mathrm{KIA},(\ell)}=G_{\mathrm{root}}(q_t^{\mathrm{route},(\ell)},c_{\mathrm{root}})
+\sum_{v\in\mathcal A_{t,\ell}}\alpha_{t,v}^{(\ell)}\,G_{\mathrm{chunk}}(q_t^{\mathrm{route},(\ell)},\operatorname{token\_ids}_v,c_v)\in\mathbb R^{d_{\mathrm{context}}}.\tag{18}
$$

**[G] KIA parameter sharing:** W_query^KIA, b_query^KIA and LN_token belong to **the same KIAReference object** across the two learnable stages. The index ell merely distinguishes the H_t^(ell) input to that stage and the resulting token query. The block query is also constructed only once across stages. beginning_of_sequence is a distinct learnable vector; the notation H_0^(D) for it is a conceptual convenience, not an actual prior token output.

**[S] The general KIA interface must be distinguished from [G] the existing computation.** Frozen v1.4.1 fixes the **inputs, outputs and retrieval functions** of \(G_{\mathrm{root}}:\mathbb R^{d_{\mathrm{route}}}\times\mathbb R^{d_{\mathrm{summary}}}\to\mathbb R^{d_{\mathrm{context}}}\) and \(G_{\mathrm{chunk}}:\mathbb R^{d_{\mathrm{route}}}\times\mathrm{ExactTokenSpan}\times\mathbb R^{d_{\mathrm{summary}}}\to\mathbb R^{d_{\mathrm{context}}}\); it does not freeze their internal neural-network architecture in a single universal form. In contrast, **the G0 reference code examined** implements the concrete equations below, which are required to define that same G0 implementation independently.

### 3.7.1. Code-mapped G0 root read and exact-record context

Let \(q=q_t^{\mathrm{route}}\) in Equation (18), root summary \(c=c_{\mathrm{root}}\), exact-record token sequence \(x_v=(x_{v,1},\ldots,x_{v,n_v})\), and learned summary \(c_v\) of the selected record. Using the root_projection, token_embedding and chunk_projection objects in KIAReference:

$$
G_{\mathrm{root}}^{\mathrm{G0}}(q,c)=\tanh\!\left(W_{\mathrm{root}}[q;c]+b_{\mathrm{root}}\right).\tag{18a}
$$

$$
p_v^{\mathrm{token}}=\frac{1}{n_v}\sum_{i=1}^{n_v}E_{\mathrm{KIA}}(x_{v,i}),\qquad n_v\ge1.\tag{18b}
$$

$$
G_{\mathrm{chunk}}^{\mathrm{G0}}(q,x_v,c_v)=\tanh\!\left(W_{\mathrm{chunk}}[q;p_v^{\mathrm{token}};c_v]+b_{\mathrm{chunk}}\right).\tag{18c}
$$

Here \(E_{\mathrm{KIA}}\in\mathbb R^{|\mathcal V|\times d_{\mathrm{summary}}}\) is a separate learnable token embedding table. The linear maps \(W_{\mathrm{root}}:\mathbb R^{d_{\mathrm{route}}+d_{\mathrm{summary}}}\to\mathbb R^{d_{\mathrm{context}}}\) and \(W_{\mathrm{chunk}}:\mathbb R^{d_{\mathrm{route}}+2d_{\mathrm{summary}}}\to\mathbb R^{d_{\mathrm{context}}}\) include bias. In normal policy="kia" and policy="flat" modes, with K=0, an empty store or no valid selection, the output is **only** \(G_{\mathrm{root}}^{\mathrm{G0}}\). The record's contents are not reconstructed from its learned summary: the verified token_ids sequence is read from the record, *then* this dense context vector is computed. The selected vectors and score weights are combined as in Equation (18).

Equations (18a)–(18c) are the **concrete** expansions of the two context maps in Equation (18) belonging to the initial G0 code.

**Limitation:** Because \(p_v^{\mathrm{token}}\) is an arithmetic mean, it does not itself preserve token order. Therefore the **exact-token storage guarantee** in ChunkRecord does not guarantee that the G_chunk output losslessly encodes the full record or generates a definitively correct answer to an information question. The block summary \(c_v\) *may* carry order information because it comes from final-stage states, but no proof of its losslessness exists either. It is not claimed that two differently ordered records cannot share a context vector. Moreover, the average-embedding choice in the current example is not presented as a mandatory design for all future NPSA versions.

For scaled/normalized queries, zero norms, LN epsilon and exception behavior are also implementation test subjects; silent NaN generation by normalize is not allowed. The G0-KIA report states that unit-norm and shape conditions of routing keys were tested through error paths (NPSA G0-KIA Report, 2026).

### 3.7.2. How exactly do Top-W and Top-K differ?

To illustrate sorting alone, take **three visible block records** (id=0,1,2), W=2 and K=1. Let the respective block-start scores be g=[0.20,0.70,0.50]. Top-W shortlists records **id=1 and id=2**; even if id=0 later scores highly at token time, it cannot be opened in this block. The process shares the **same** shortlist across both stages throughout the block.

For one token, let the token score for id=1 be s=0.20, and that for id=2 be s=0.80. Their combined scores are r_1=0.90 and r_2=1.30. With K=1, only **id=2** is opened, receiving weight 1. With K=2, both would be opened, with softmax weights approximately exp(0.90)/(exp(0.90)+exp(1.30))≈0.4013 and ≈0.5987. These calculations are verification examples for Equations (16)–(18), not decisions made by a trained model.

Under policy="kia" / policy="flat" with K=0, record contents are never opened, but **the root context is still used**. In the policy="full" control, however, prepare_block sets the number of selected candidates equal to the visible record count rather than K. Thus setting K=0 does not make this particular comparison mode root-only. This behavior must be considered separately from the primary KIA policy. When W=N, all visible records pass Top-W and subsequent results can be compared directly with the flat Top-K control. W=N, K=N selects all visible exact records and creates the full-scan control using the same weighting rule. For N=0, the empty store has no detail selection; filling this with an imaginary "nearest record" would be erroneous.

**The read result and prediction result are distinct:** KIA's G_chunk function transforms the selected exact token sequence into a learned d_context-dimensional context vector. Whether this context subsequently leads to the correct answer token depends on later model stages and training. Opening the exact record alone does not guarantee a correct answer.

### 3.7.3. Gradient transfer from selected KIA score to context vector

**[M]** If the Top-W and Top-K membership sets are considered fixed within a region, and the values $G_i=G_{\mathrm{chunk}}(q,x_i,c_i)$ are **temporarily held fixed with respect to scores**, the softmax chain rule for the weighted sum of selected records $\bar G=\sum_{i\in\mathcal A}\alpha_iG_i$ is:

$$
\frac{\partial c_t^{\mathrm{KIA}}}{\partial r_j}
=\sum_{i\in\mathcal A}G_i\alpha_i(\mathbf1_{i=j}-\alpha_j)
=\alpha_j(G_j-\bar G),\qquad j\in\mathcal A.\tag{18d}
$$

In the actual total derivative, the dependence of $q$, $k$ and the selected context maps on parameters also enters the chain rule; (18d) isolates only **the selected score's weighting path**. If $j\notin\mathcal A$, there is no primary score-weight path through hard selection. The inclusion of selected block scores in $r=s+g$ also gives those block scores a continuous learning path **while selected membership is fixed**. However, earlier use of a record in a different operation or parameter sharing does not eliminate all other gradient paths. This derivation does not prove differentiability or superiority of general hard routing.

## 3.8. Dense G0-MREH and the implemented late-fusion bridge

**MREH is not an operator of the frozen v1.4/v1.4.1 Core; its mathematics comes from the MREH v0.3.1 source.** Nevertheless, NPSA-G0-INT-001 **v0.2** froze the scope connecting these formulas to the end of the initial G0-Integrated application. Reference code for the dense graph and integrated flow was prepared and specific tests were reported. This does not mean the independent learning benefit of MREH has been demonstrated. Graph records are not identified with KIA block records. In the initial experiment \(\mathcal G=(\mathcal V_g,\mathcal E_g)\) is finite and fixed and may have at least one coarse node and two fine nodes; \(d_a\) varies by node (NPSA, 2026c, 2026d).

![Coarse-to-fine MREH graph as a distinct computational state. Connections are directed prediction maps; they do not represent exact KIA records.](figures/fig_graph.png){width=49%}

Taking \(h_t=H_t^{(2)}\) in the final processing stage, graph initial states and observed cues are defined:

$$
z_{a,t}^{(0)}=A_a h_t\in\mathbb R^{d_a},\qquad
q_{a,t}=Q_a h_t\in\mathbb R^{m_a}\quad(a\in\mathcal O).\tag{19}
$$

\(C_a:\mathbb R^{d_a}\to\mathbb R^{m_a}\) is the observation map; \(F_{ab,\theta}:\mathbb R^{d_a}\to\mathbb R^{d_b}\) the learnable edge predictor; \(w_{ab}\ge0\) the edge weight; \(\sigma_a>0\) the observation scale. Prototype terms are disabled with \(\alpha_a=0\) in the first test. Thus:

$$
\begin{aligned}
\mathcal F(z;q)&=\sum_{a\in\mathcal O}\frac{\|C_a z_a-q_a\|_2^2}{2\sigma_a^2}
+\sum_{(a,b)\in\mathcal E_g}\frac{w_{ab}}2\|z_b-F_{ab,\theta}(z_a)\|_2^2,\\
\mathcal E(z;q)&=\mathcal F(z;q)+\lambda\sum_{a\in\mathcal V_g}c_a\|z_a-z_a^{(0)}\|_2,\quad c_a>0,\;\lambda\ge0.
\end{aligned}\tag{20}
$$

**Class of the observation map.** The expression $C_a^\top(C_az_a-q_a)$ in Equation (21) is valid when $C_a$ is **linear**. The G0 DenseMREHGraph interface can accept any shape-correct nn.Module observation map. If a nonlinear $C_a(z_a)$ is used, this contribution becomes $J_{C_a}(z_a)^\top(C_a(z_a)-q_a)$; such a change represents a different graph configuration. The final-axis linear maps in the registered A/B/C reference do not constitute a proof for all possible user modules.

**[M] The full graph derivative** includes contributions from both edges targeting the node and edges for which it is the source. Defining \(r_{ab}=z_b-F_{ab}(z_a)\), \(J_{ab}=\partial F_{ab}(z_a)/\partial z_a\):

$$
\nabla_{z_a}\mathcal F
=\mathbf1_{a\in\mathcal O}\frac{C_a^\top(C_az_a-q_a)}{\sigma_a^2}
+\sum_{(b,a)\in\mathcal E_g}w_{ba}r_{ba}
-\sum_{(a,b)\in\mathcal E_g}w_{ab}J_{ab}^\top r_{ab}.\tag{21}
$$

For \(\delta_a^{(0)}=0\), \(z^{(r)}=z^{(0)}+\delta^{(r)}\) in each round, step \(\eta>0\) and fixed \(R\ge1\), the full/dense synchronous proximal update is:

$$
\begin{aligned}
y_a^{(r)}&=\delta_a^{(r)}-\eta\nabla_{z_a}\mathcal F(z^{(r)};q),\\
\delta_a^{(r+1)}&=\begin{cases}
\displaystyle\left(1-\frac{\eta\lambda c_a}{\|y_a^{(r)}\|_2}\right)_+y_a^{(r)},&y_a^{(r)}\ne0,\\[2pt]
0,&y_a^{(r)}=0,
\end{cases}
\qquad z_a^{(r+1)}=z_a^{(0)}+\delta_a^{(r+1)}.
\end{aligned}\tag{22}
$$

This is not a new proximal operator but the application of standard **block-norm soft-thresholding** (Parikh and Boyd, 2014). All node and edge errors are evaluated in each round using the same previous state snapshot; nodes with zero updates **cannot be skipped before computation without certification**. Setting \(\lambda=0\) recovers a normal full-gradient step. The \(R\) rounds are sequential; within a round the node derivatives can be evaluated simultaneously using a shared snapshot.

The **first implemented G0 late fusion** changes only the output path:

$$
\begin{aligned}
u_t&=\operatorname{concat}_{a\in\mathcal V_g}z_{a,t}^{(R)}\in\mathbb R^{d_g},\quad d_g=\sum_a d_a,\\
H_t^{\mathrm{fused}}&=h_t+P_{\mathrm{rel}}u_t,\\
p_\theta(x_{t+1}\mid x_{\le t})&=\operatorname{softmax}(W_{\mathrm{vocab}}H_t^{\mathrm{fused}}+b_{\mathrm{vocab}}).
\end{aligned}\tag{23}
$$

Under the \(P_{\mathrm{rel}}=0\) control, the logits of Equation (23) must reduce to Equation (1) for the same \(h_t\). **Binding no-feedback boundary for v0.2:** \(H_t^{\mathrm{fused}}\) does not influence the KIA search key or new block summary, the same-token working memory or scan coefficients. Doing otherwise constitutes a different experimental architecture revision. Implementing graph computation does not mean that G0-Core or G0-KIA tests validate the independent benefit of the graph.

### 3.8.1. Calculating MREH energy by hand: a two-node example

MREH's abstract formulas can be illustrated using two scalar nodes. Suppose the first node should approach observation cue 1 and the second should remain consistent with the first. Let the illustrative energy be

$$
\mathcal F(z_1,z_2)=\tfrac12(z_1-1)^2+\tfrac12(z_2-z_1)^2
$$

Take initial state z^(0)=(0,0), node-change penalty lambda=0.1, c1=c2=1 and step eta=0.25. The first smooth gradient is grad F(0,0)=(-1,0). The gradient-step proposal is y=(0.25,0), and since the group threshold is eta×lambda=0.025, the proximal result is z^(1)=(0.225,0).

In the second round, the smooth gradient is (-0.55,-0.225), yielding first y=(0.3625,0.05625), then by thresholding separate scalar groups **z^(2)=(0.3375,0.03125)**. Terminating after two rounds follows from **the fixed round budget R=2**, not from proof of convergence to an optimum. The two scalar nodes used here do not represent performance of the learned multidimensional graph in the actual integration experiment.

In this example, the first node's response is influenced by both its own observation error and the edge outgoing to the second node; the **incoming and outgoing edge** terms in the full gradient are therefore needed. Demonstrating that the graph can learn more relations requires independent comparative data and control models.

### 3.8.2. Proximal derivative, threshold boundary and multi-round backpropagation

**[M]** For a single node, let $P_{\tau_a}(y)=\operatorname{prox}_{\tau_a\|\cdot\|_2}(y)$ with $\tau_a=\eta\lambda c_a\ge0$. **In this derivation the step size $\eta$, change-penalty coefficient $\lambda$, node cost $c_a$ and round count $R$ are held fixed; hence $\tau_a$ is not differentiated as a learnable function.** In the open region $\|y\|_2>\tau_a>0$, $P_\tau(y)=(1-\tau/\|y\|_2)y$, with Jacobian:

$$
J_{P_\tau}(y)=\left(1-\frac{\tau}{\|y\|_2}\right)I
+\frac{\tau}{\|y\|_2^3}yy^\top,\quad \|y\|_2>\tau>0.\tag{23a}
$$

In the interior region $\|y\|_2<\tau$ the transformation is identically zero, so the derivative is zero; at $\|y\|_2=\tau$, the classical Jacobian is not defined in every direction. If $\tau=0$, the **identity** is applied and the Jacobian is $I$. The code's zero-vector-safe thresholding rule returns exact zero rather than generating $0/0$; the automatic derivative's choice at the boundary is not a claim of everywhere-smooth behavior.

In multi-round training, let $\theta$ denote all learnable maps and define $\widetilde{\mathcal F}(\delta;\theta)=\mathcal F(z^{(0)}(\theta)+\delta;q(\theta);\theta)$. Away from the boundary, the chain rule gives:

$$
\frac{d\delta^{(r+1)}}{d\theta}
=J_P(y^{(r)})\!\left[
\left(I-\eta\nabla^2_{\delta\delta}\widetilde{\mathcal F}\right)
\frac{d\delta^{(r)}}{d\theta}
-\eta\nabla^2_{\delta\theta}\widetilde{\mathcal F}
\right],\quad
\frac{dz^{(R)}}{d\theta}=\frac{dz^{(0)}}{d\theta}+\frac{d\delta^{(R)}}{d\theta}.\tag{23b}
$$

The Hessian and cross derivatives in (23b) are evaluated **at the current round**; $J_P$ is block diagonal across node groups. This transformation explains why differentiable inner updates may require second-order computational paths in training and why rounds need to be tracked without detachment using create_graph=True. create_graph=False can perform the same numerical forward update but does not preserve all training derivatives in (23b). Since node initialization and cues depend on $\theta$, a partial derivative treating them as fixed is not the full training gradient of integrated G0. **Note:** If $\eta$, $\lambda$ or $c_a$ are made learnable in the future, derivatives of $\tau_a$ with respect to parameters and additional chain-rule terms involving $\partial P/\partial\tau_a$ are required; (23b) does not cover this new system.

## 3.9. Mathematical consequences of boundary cases in the integrated model

**[M] Graph-disabled identity:** if P_rel=0, then H_t^fused=H_t^(2) and all logits of Equation (23) equal those of Equation (1) with the same inputs/parameters. **[M] Zero-threshold proximal identity:** if lambda=0, Equation (22) gives delta^(r+1)=delta^(r)-eta grad F, i.e. a full-gradient update is performed for every graph node. **[M] KIA root-only:** only under policy="kia" or policy="flat" with K=0 is the selected-record sum in Equation (18) empty; policy="full" is not subject to this behavior. These algebraic consequences correspond to numerical regression tests; they do not imply relational-generalization superiority.

**[S/G] In the MREH forward computation**, create_graph=True is necessary for gradients to propagate to training parameters through the nested R rounds. In a torch.no_grad() outer context, local enable_grad() can still produce an energy derivative; torch.inference_mode() is not supported for this reference. In one round, all node derivatives are computed from the same z^(r) snapshot. Fixed R is not a convergence criterion.

## 3.10. Which mathematics is fixed, and which choices must be disclosed?

For the reader, it is incorrect to collapse every detail into a single NPSA "formula." The distinction below is essential particularly for an engineer seeking to **develop the same behavior** without accessing another document:

| Mathematically fixed behavior | Implementation choice requiring explicit versioning |
|:--|:--|
| In delta memory read M_old @ q first and use write error v−M_old @ k | Embedding dimensions, initial weights, forward numeric type, optimizer and data preprocessing versions |
| Lower-triangular 2×2 state transition and preservation of all three independent coefficients upon composition | LayerNorm(eps=1e-5) is fixed for G0; other implementations and weight initialization are versioned separately |
| KIA freezes history at block start, selects Top-W then Top-K and opens exact token records | G0's exact G_root/G_chunk maps are provided in Section 3.7.1; another architecture outside G0 may use different maps |
| MREH's full observation + relational energy, identical round snapshot for all nodes and proximal rule | Node counts/widths, edge maps, round count, step size and random weight initialization |
| G0-Integrated D=2 and MREH late fusion at the output only | Multiscale regional topologies not yet studied outside limited G0, and new training contracts |

The first column is the **common architectural definition testable through equations and pre/postconditions**. The second distinguishes explicit choices of today's G0 code and remaining free parameters that must be registered for a new experiment. **G0's concrete KIA projections, LayerNorm epsilons and initial states are now specified in closed form in this document.** Nevertheless, obtaining *bitwise* identical numbers from the same mathematics additionally requires identical model weights, initialization seeds, tokenizer, data sequence, numerical environment and configuration. The difference in scope between the general NPSA contract and particular G0 code is not turned into an implicit equality assumption.

<!-- Translation checkpoint: Section 4 onward and the complete bibliography remain pending. -->
