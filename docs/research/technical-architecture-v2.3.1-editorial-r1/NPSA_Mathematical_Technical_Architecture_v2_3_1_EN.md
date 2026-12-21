---
title: "NPSA — NESTED PREDICTIVE STATE ARCHITECTURE"
subtitle: "Mathematical and Technical Architecture Document — English Translation — Editorial Revision 1 (Review Draft)"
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

**COMPLETE ENGLISH TRANSLATION — REVIEW DRAFT, NOT FOR FINAL PUBLICATION.** This document covers the front matter, Sections 1–8, references, and Technical Appendices A–F of source revision 2.3.1. The translation preserves the source evidence status and is pending final technical and editorial review. Original NPSA documentation is licensed under CC BY 4.0; third-party rights are reserved. The frozen source date and evidence status are not changed by translation.

**Editorial revision 1 (22 December 2026):** three confirmed bibliography corrections and consistent diagram styling. Mathematical revision, evidence baseline, and review-draft status are unchanged.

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

# 4. Components, State Structures and Interfaces

## 4.1. Tensor, data type and lifetime contract

Table 2 presents the frozen mathematics alongside the implemented **initial G0-Integrated** interface. The batch size is `B` and token sequence length is `T`; sessions carry entirely independent clocks, stores and fast memories. In the implementation, batch and time axes are added to the scalar/dimensional final axes of the mathematics.

| Object | Shape / data type | Ownership and lifetime | Code interface |
|:--|:--|:--|:--|
| Token and absolute position | `[B,T] int64`; `1<=t<=T_max` | Input; position is not reset at block boundaries | `IntegratedNPSA` |
| Embedding / `H^(ell)` | `[B,T,d_model] float` | Token and two-stage flow | `IntegratedNPSA` / `NPSAStage` |
| Fast memory `M_fast^(ell)` | `[B,d_value,d_fast] float` | Per stage; throughout session | `fast_memory` |
| Scan `s^(ell)` | `[B,d_state,2] float` | Per stage; across tokens | `scan_state` |
| KIA block snapshot | Root + visible `N_c` exact records | Immutable throughout block; session-local | `SessionStore.snapshot` |
| Shared shortlist `C_c` | `[min(W,N_c)] int64` | Shared by both stages; temporary within block | `prepare_block` |
| KIA stage read | `[B,T,d_context] float` | Separate for each stage and token | `read_prepared` |
| Dendrite / scan | `d_state`; `[...,d_state,3]` coefficients | Separate learnable module in each stage | `DendriticOperator` / `scan` |
| MREH `z_a`, `q_a` | `[...,d_a]`, `[...,m_a]` float | Temporary per token; node-specific | `DenseMREHReference` |
| Fused `H^fused` | `[B,T,d_model] float` | Output path only | `fused_hidden` |
| Logits | `[B,T,vocab_size] float` | Autoregressive prediction | `vocabulary_head` |

Initially, `M_0=0`, `s_0=0` for each stage and the session has an empty root summary. Execution does not begin until `B_route`, `B_exec`, `W`, `K`, all positive dimensions, `tau_min`, `Delta`, `eta` and `R` are validated. `d_route`, `d_fast`, `d_value`, `d_model`, `d_context`, and `d_state` **need not be equal**. KIA store keys and fast-memory keys inhabit different vector spaces.

## 4.2. Exact-record format and integrity checks

In the frozen contract, `RootRecord` contains at least `session_id`, `store_version`, `encoder_version`, `chunk_count`, increasing `chunk_ids`, `root_summary`, and arrays of `store_key`, `chunk_summary` and `record_nbytes` for visible blocks. [G] **The code additionally requires** `token_span` (`int64[N,2]`) and `record_store_version` (`int64[N]`). `ChunkRecord` contains `chunk_id`, `session_id`, **one-based and inclusive** `token_start,token_end`, complete `int64 token_ids`, `tokenizer_version`, `source_id`, optional source byte range/byte contents, a `SHA-256` hash, `store_version`, `encoder_version`, `key`, `summary`, and `record_nbytes`. It must satisfy `len(token_ids)=token_end-token_start+1`. Even if the source byte range is present, **byte-exact** fidelity cannot be claimed without actual `source_bytes`; only token-exact fidelity can be checked.

Complete source records are not reconstructed from summaries. Source content and metadata are deterministically serialized, and the hash is verified on read. Inconsistency in identity, version, position, offset or the full record produces a hard error (**fail-closed**); a predicted token cannot be presented as the actual record. Content not retained in the store is not considered accessible merely because its hash exists. For bit/byte-identical hashes, the concrete serializer, data type, byte order, tensor shape and tokenizer version must be fixed. The deterministic serialization rule of the code examined is explicitly provided in Technical Appendix E; no other private document is required.

### 4.2.1. Exact shapes of root record fields for implemented G0

| G0 `RootRecord` field | Type/shape | Meaning and invariant |
|:--|:--|:--|
| `session_id`, `encoder_version` | Nonempty strings | Session/encoder identity of root; different versions cannot be mixed |
| `store_version`, `chunk_count` | Integers | Atomic publication version and visible record count `N` |
| `chunk_ids` | `int64[N]` | Increasing, zero-based immutable block identifiers |
| `token_span` | `int64[N,2]` | **One-based, inclusive** start/end positions of complete token records |
| `record_store_version` | `int64[N]` | Store version at which each exact record was published |
| `root_summary` | `float[d_summary]` | Mean of all record summaries for `N>0`; learned `empty_summary` for `N=0` |
| `store_key` | `float[N,d_route]` | Normalized routing keys of records |
| `chunk_summary` | `float[N,d_summary]` | Learned summary of each published block |
| `record_nbytes` | `int64[N]` | Deterministically serialized sizes of records |

These shapes and fields are the **exact schema of the current G0 implementation** for `SessionStore`. `RootRecord` also establishes that the root level is a *flat index*, not a recursively descending multilevel tree. Each publication changes `RootRecord` and the exact record set **together**. The root's `token_span` and the records' `token_start/token_end` fields, and `record_store_version` and exact record versions, must be mutually verified.

## 4.3. KIA, block clock and API pre/postconditions

- `KIAReference.prepare_block(snapshot, expected_encoder_version, width=W, k=K, previous_hidden, policy)`: Uses only previously published records and the past final-stage state; computes one `StableTopW`. The applicable `K` limit is stored in that prepared object; the current block's tokens are not used in the query.
- `KIAReference.read_prepared(prepared, token_hidden, execution_chunk_size=B_exec)`: Computes `StableTopK` and the softmax over selected final scores from the prepared shared `C_c` and stored `K`; opens the necessary exact records with integrity checks; returns a `d_context` vector and access counters. `K=0` yields a root-only result. `K` is not a fresh argument on every read.
- `delta_memory_sequential`: `read=M_(t-1) q`, then **write residual `v-M_(t-1)k`**. `q` and `k` may differ; using the query in the write is a mathematical error.
- `structured_affine_maps`, `sequential_affine_scan`: Use three independent lower-triangular coefficients and two affine biases per coordinate; composition preserves the zero upper-right entry.
- `DenseMREHReference`: Full graph, fixed `R`, `eta`, `lambda`; `lambda=0` full gradient; `lambda>0` group shrinkage. Invalid shapes, negative weights, nonfinite inputs and inappropriate differentiation contexts are rejected.
- `SessionStore.stage_chunk(...fields...)` returns `StagedChunk`. It constructs a staged record with the completed block's identity, span, original tokens, key and summary. The second call, `SessionStore.publish(staged)`, returns `StoreSnapshot` and publishes the root, index and payload **atomically**. Old records are not silently used with a new encoder version.

### 4.3.1. What does an interface call receive and return?

The following notations are **conceptual contracts**, not the literal signatures of Python functions. **Calls corresponding exactly to the code are separately provided in Section 4.3.2.** The distinction allows readers without access to the private repository to follow both the data dependencies and the actual implementation interface.

```text
snapshot(session_id, expected_encoder_version)
  -> {root, published_records, store_version}   # excludes current block

prepare_block(snapshot, previous_H2, W)
  -> {frozen_snapshot, root_context, block_scores, shortlist_ids}

read_prepared(prepared, current_stage_H, K)
  -> {context_vector[d_context], selected_ids, selected_weights,
      logical_access_bytes}

stage_step(stage_parameters, H, context, old_M, old_s)
  -> {H_next, new_M, new_s, memory_read, dendritic_result}

mreh_step(final_H2, fixed_graph, R, eta, lambda_graph)
  -> {node_states_after_R_rounds, concatenated_relational_vector}

publish_exact_chunk(original_token_ids, H2_span, encoder_version)
  -> {new_store_version, immutable_record, new_root_summary}
```

**Examples of fundamental implementation errors:** `prepare_block` cannot receive the current block's hidden outputs; `read_prepared` cannot mix an old encoder version's key with a new payload; `stage_step` cannot read the new memory and present it as an old read result; `publish_exact_chunk` cannot use MREH's `fused` vectors as the complete source record. Such errors violate causality or source integrity even if the mathematics is written correctly.

### 4.3.2. Call signatures and output objects matching G0 code

The following calls are the concrete PyTorch counterparts to the **conceptual contract** of Section 4.3.1. Argument lists show the mathematically necessary fields; implicit parameters such as `self` that are relevant only to programming syntax are omitted.

```text
store.snapshot(expected_encoder_version=ev) -> StoreSnapshot
kia.prepare_block(snapshot, expected_encoder_version=ev,
                  width=W, k=K, previous_hidden=prev_h, policy=policy)
  -> PreparedKIAAccess(snapshot, shortlist_ids, block_query, ...)
kia.read_prepared(prepared, token_hidden,
                  execution_chunk_size=B_exec) -> KIAReadResult
kia.encode_completed_block(completed_H2) -> (key, summary)
store.stage_chunk(base_version=nu, chunk_id=c, token_start=sc,
                  token_end=ec, token_ids=original_ids,
                  tokenizer_version=tv, source_id=source_id,
                  key=key, summary=summary,
                  source_byte_start=optional_start,
                  source_byte_end=optional_end,
                  source_bytes=optional_bytes) -> StagedChunk
store.publish(staged_chunk) -> StoreSnapshot  # new version
```

Passing a single object as `stage_chunk(record)` or calling a separate actual method named `publish_atomically()` does **not** match this code's API. The record is prepared during `stage_chunk` but is not visible; once `publish(staged_chunk)` succeeds, it becomes accessible in the **following absolute routing block**. Errors in `base_version`, `chunk_id`, `token_start/end`, encoder version or record integrity are not silently repaired; they produce explicit errors. Graph output is not used as `source_bytes`, nor is the completed block encoded with `fused_hidden`.

## 4.4. Batching, masking and edge cases

The batched model carries a **separate SessionStore, delta memory and scan state** for each example. **[G] The current `IntegratedNPSA.forward()` executes every batch element in an independent session loop; it does not combine record sequences of different lengths into a single padded score tensor.** If `N_c<W`, the actual candidate count is used; an empty store has no detail read. The `K=0` root-only behavior applies only to the `kia` and `flat` control modes. **[H] In a possible future vectorized KIA interface**, `mask[B,N_max]` could exclude invalid/absent record slots from scoring; this mask **is not an implemented API in the current G0 reference**. The `W=N` flat Top-K comparison and `W=N,K=N` full-scan comparison use the **same scorer and decoder**; the record interface does not change in control mode. `K>W` **is not an error in the current code**: the actual selected count is bounded by `min(K, |C_c|)`; for `W=0` or an empty candidate set, detail selection is empty. **Negative** `shortlist_width` or `top_k`, negative block size, invalid token ID, position limit violation, invalid node order, `NaN/Inf`, or stale encoder version are explicit errors. `policy="full"` is an exception to the root-only identity for `K=0`.

## 4.5. Inter-component ownership, parameter sharing and views

Each `NPSAStage` has independent `W_qfast`, `W_kfast`, `W_value`, `W_beta`, dendritic, A12–A13, and `LN_*` layers. **KIA's block-start preparation module and its parameters are shared by both stages**; the same `C_c` is used. Each stage's token query and selected exact-record read are kept separate. For logical byte counters, this means that block-start scanning is counted **once**, while detail payloads opened again are counted **separately** for each read.

## 4.6. Concrete software map and version boundary

The code classes are defined in the following directories:

- `src/npsa/core/`: `dendrite.py`, `scan.py`, `memory.py`;
- `src/npsa/kia/`: `records.py`, `store.py`, `routing.py`, `reference.py`;
- `src/npsa/mreh/`: `graph.py`, `reference.py`, `standalone.py`;
- `src/npsa/model/`: `config.py`, `stage.py`, `integrated.py`, `observation.py`.

These names are for **implementation traceability**; they do not replace mathematical explanations. Within the initial scope, reference execution prioritizes Python/PyTorch CPU operation and `float64` accuracy. GPU operation, language-training superiority and efficient sparse graph execution have not been defined as equivalent product behavior.

# 5. Algorithms and Order of Operations

## 5.1. Preconditions, initialization and randomness

The `config` fixes processing dimensions, maximum position `T_max`, `B_route`, `B_exec`, `W>=0, K>=0` (K>W is valid in code, with the effective selection count bounded by the shortlist), `R>=1`, `eta>0`, `lambda>=0`, `tau_min>0`, `Delta>0`, `encoder_version`, `tokenizer_version`, node order and all dtype/device settings. At every `forward()` call, the two stages' `M_fast^(ell)=0`, `s_0^(ell)=0` states are reinitialized. In a new default session, the root starts empty with `c_empty`; if an external store is supplied, only validated store content can be read and **stage states are still reset**. The first block has no actual previous `H_0^(2)`; the learned `kia.beginning_of_sequence` vector is used instead. Learnable projections and `P_rel` are initialized with an explicit seed. The exact code-mapped parameter dimensions appear in Table 2 and Equations (3)–(4). Each batch element uses a separate session clock. For a deterministic measurement report, the seed, PyTorch version, CPU, threading, dtype, total number of updates and data identity are recorded.

## 5.1.1. One token and one block from start to finish: interpreting execution order

On an initial reading, it is easier to think of Algorithm 1 as the following sequence of operations. A *token*'s graph output and logits cannot be obtained before all of its stages finish; however, the **exact historical store** changes only when a **block** finishes.

1. **Start the block:** Previously published records are frozen as `S_c`. The shortlist `C_c` is computed from the previous block's final `H2` and root summary; no tokens of the current block have yet been read for that purpose.
2. **Construct the token's initial vector:** Convert `x_t` to its token embedding and absolute position embedding. This is vector `H0_t`.
3. **First stage:** Using `H0_t`, form KIA's token query and read selected records. Perform the `q_fast` read with the *old* fast memory. Update dendritic output and the 2×2 scan; write the current token's fast-memory correction for subsequent tokens. Obtain new hidden vector `H1_t`.
4. **Second stage:** Use the same shortlist `C_c`, but the selected records may differ because `H1_t` is different. This stage has its **own** fast memory and scan state. The result is `H2_t`.
5. **MREH:** Transform `H2_t` to initialization states and cues for the temporary graph. Produce the graph vector after `R` full rounds.
6. **Output:** Fuse `H2_t` and the graph vector late, then compute next-token probabilities/logits. `H2_t` is also the *pre-graph* latent representation that is a candidate for recording.
7. **Finish the block:** Once all tokens have been processed, the original `x[sc:ec]` tokens and key/summary derived from their `H2` vectors are published **atomically** under the same new version. The following block can see that record.

The temporal constraint of these seven steps also explains **why the graph is not a third memory**: graph nodes are temporary intermediate states recomputed per token; they are not recorded in `SessionStore` and accessed as historical source content.

## 5.2. Causal algorithm for initial integrated G0

**Algorithm 1 — G0-Integrated v0.2 mathematical execution order (one session).** KIA block-start preparation is performed once across the two stages. `make_record` stores the source's **original tokens**; key/summary are produced from **`H^(2)`, not the post-graph representation**.

```text
INPUT  : token_ids x[1..T], fixed theta, session_id, encoder_version
CONFIG : D=2, B_route, B_exec, W, K, T_max, graph, R, eta, lam_graph
STATE  : for each stage M_fast[ell]=0, s[ell]=0; store = empty

for c in absolute_routing_blocks(1..T, B_route):
    (sc, ec) = absolute_start_end(c)
    Sc = store.snapshot(expected_encoder_version=encoder_version)
    prev_h = H2[sc-1] if sc>1 else kia.beginning_of_sequence
    prepared = kia.prepare_block(Sc, expected_encoder_version=encoder_version,
                                 width=W, k=K, previous_hidden=prev_h,
                                 policy=exact_policy)  # only once
    staged_tokens, staged_H2 = [], []

    for t in sc..ec:                             # logical causal order
        H = token_embed[x[t]] + absolute_position_embed[t]
        for ell in {0,1}:
            read = kia.read_prepared(prepared, H[None,:],
                                     execution_chunk_size=B_exec)
            context = read.context_read[0]       # may differ by stage
            u = LN_in[ell](H)
            q = normalize(W_qfast[ell] @ u, eps_fast)
            k = normalize(W_kfast[ell] @ u, eps_fast)
            v = W_value[ell] @ u
            beta = sigmoid(W_beta[ell] @ u + b_beta[ell])
            mem_read = M_fast[ell] @ q            # read with M_(t-1)
            dend = Dendrite[ell](H, mem_read, context)
            amap, affine_bias = StructuredMap[ell](H, dend, Sc.root)
            s[ell] = StructuredAffineStep(amap, affine_bias, s[ell])
            write_error = v - M_fast[ell] @ k      # write error with M_(t-1)
            M_fast[ell] = M_fast[ell] + beta * outer(write_error, k)
            H = LN_out[ell](H + W_out[ell] @ vec(s[ell]) + b_out[ell])
        H2[t] = H
        zR = DenseMREH(H2[t], graph, R, eta, lam_graph)
        fused = H2[t] + P_rel @ concatenate_in_fixed_order(zR)
        logits[t] = W_vocab @ fused + b_vocab
        staged_tokens.append(x[t]); staged_H2.append(H2[t])

    key, summary = kia.encode_completed_block(staged_H2)
    staged = store.stage_chunk(base_version=Sc.root.store_version,
                  chunk_id=c, token_start=sc, token_end=ec,
                  token_ids=staged_tokens, tokenizer_version=tv,
                  source_id=src, key=key, summary=summary,
                  source_byte_start=opt_start, source_byte_end=opt_end,
                  source_bytes=opt_bytes)
    store.publish(staged)                         # visible in following block

OUTPUT: logits, final stage states (illustrative trace), store and monitoring records
```

**Semantic contract:** The token loop above is **logically equivalent illustrative pseudocode**; actual `NPSAStage.forward` can process the complete time axis of a routing block in one call. The final stage states on the `OUTPUT` line describe the internal computational trace; **`IntegratedOutput` does not expose them as persistent checkpoints to carry over to separate future `forward()` calls**. The concrete signatures of actual calls are in Section 4.3.2. `Sc` remains immutable within the current block. The previous delta read precedes the current token's write; the value written to associative memory is carried to that stage's own next token. During a block, `B_exec` may partition computation into different chunks, but the visible store, query and final `H2` must not change. Because `KIA.read_prepared` runs in both stages, `context` may differ; `prepared` is the same object. In teacher-forced training, target `x[t+1]` appears only in the loss calculation, not in features for `logits[t]`.

## 5.3. Full and simultaneous MREH computation algorithm

**Algorithm 2 — Dense G0-MREH proximal round (token-specific, temporary).** **[S/G]** The energy Equations (19)–(22) of MREH v0.3.1 are used directly; no node is excluded before computation.

```text
INPUT: h=H2[t], fixed graph (V,E), node_order, R>=1, eta>0, lam>=0
SETTING: mreh.create_graph (fixed when constructing DenseMREHReference)
for node a in node_order:
    z0[a] = A[a] @ h
    delta[a] = zeros_like(z0[a])
    if a in observed_nodes: cue[a] = Q[a] @ h
for r=0..R-1:
    snapshot = {a: z0[a]+delta[a] for a in node_order}
    F = cue_energy(snapshot, cue) + relation_energy(snapshot, E)
    gradients = grad(F, ALL node states, create_graph=mreh.create_graph)
    for a in node_order:              # all from the same snapshot
        y[a] = delta[a] - eta * gradients[a]
        next_delta[a] = group_soft_threshold(y[a], eta*lam*cost[a])
    delta = next_delta
return {a: z0[a]+delta[a] for a in node_order}
```

`group_soft_threshold(0, threshold)=0`; it is the identity operation at zero threshold. An `autograd.grad` call evaluates *all* nodes from the same `snapshot`. **[G] `create_graph` is not automatically determined by the model's `train()`/`eval()` status or by `torch.no_grad()`; it is explicitly set when constructing `DenseMREHReference(..., create_graph=True)` and defaults to `True`.** `True` is required for the full training gradient; `False` is a separate inference-only memory trade-off. The implementation computes the energy gradient internally with `torch.enable_grad()`; an outer `torch.no_grad()` context does not eliminate this inner derivative. `torch.inference_mode()` is not supported. Graph output is not written to the `store`. An open, feedback-enabled version of the graph is **outside this contract**.

## 5.4. Learning, differentiability and training–inference distinction

The frozen initial language-modeling objective is teacher-forced autoregressive next-token cross-entropy:

$$
\mathcal L_{\mathrm{train}}(\theta)
=-\frac1{T-1}\sum_{t=1}^{T-1}
\log p_\theta(x_{t+1}\mid x_{\le t}),\qquad T\ge2.\tag{24}
$$

For \(T=1\), this average is undefined: the implementation explicitly handles an empty/single-token example, does not divide by zero, and does not silently treat it as a training objective and report a result. The scope of \(\theta\) comprises embeddings, processing-stage transformations, selected KIA query/key/read projections, the head and, in the [G] integrated model, graph maps and \(P_{\mathrm{rel}}\). An optimizer step can generally be implemented as an update such as \(\theta\leftarrow\theta-\gamma\widehat\nabla_\theta\mathcal L\); optimizer type, learning rate and scheduler are not mathematical invariants of the initial architecture and must be registered before an experiment.

**Gradient path:** Dendritic \(\tanh\), normalization/projection, affine scanning and appropriate full-graph derivatives have differentiable subpaths in continuous parameters. KIA `StableTopW/TopK` is hard selection; conditioned on a fixed selected set, selected scores have gradients through \(\alpha_{t,v}\), but the gradients of unselected scores from the primary loss alone are **zero**. Fully continuous gradients over the ranking of all candidates are not guaranteed in general (NPSA, 2026b). [G] Classical derivatives may not exist at MREH proximal thresholds; the autodifferentiation rule must be documented and the finite-difference test conducted away from threshold points. Incorrectly detaching the gradient of a full graph round with `detach` defines a different learning model (NPSA, 2026c, 2026d).

**Parameter version during training:** Within a single forward/session, record keys and summaries are generated under one fixed encoder version; no optimizer step occurs in the middle of that session computation. Following a new step, older session records are not used without re-encoding, or an explicit stale-version error is produced. The availability of source tokens as training loss targets does not permit their inclusion as future information in the cue/context of token \(t\).

**In inference:** the target token is unknown; a token distribution is produced from available history and the clock advances after a token is selected. Multi-position computational optimizations during training do not justify the use of future tokens in that distribution. The initial reference has no NAR, dynamic round count, subsequent information acquisition from an image/external channel, or general online global-parameter learning.

## 5.5. Algorithm termination and failure conditions

The routing algorithm terminates with fixed \(W,K\), and the graph algorithm with fixed \(R\). [G] Monotonic decrease of graph energy is not a stopping condition; there is no dynamic `while quality low`. Explicit errors include incorrect shapes, `NaN/Inf`, a block query that uses the future, inadequate hash/version, invalid `token_span`, stale-encoder metadata, an unresolved or inappropriate pure gradient path, and a task requiring bit fidelity but missing the necessary source bytes. The first of the last two conditions stops the comparison; the second invalidates the relevant *byte-exact* metric. No invented value is produced in the name of another task's correctness.

# 6. Mathematical Properties, Constraints and Complexity Analysis

## 6.1. Proven algebraic invariants

**Proposition 1 (2×2 closure and prefix composition).** If every \(T_j\) is a lower-triangular \(2\times2\) matrix, the finite product of these matrices is also lower-triangular. Composition of affine pairs according to Equation (10) is associative. **Proof:** The upper-right entry of the matrix product remains zero; associativity follows from \(T_3T_2T_1\) and the translation sums explicitly shown in Section 3.4. This provides the algebraic precondition for a simultaneous constant-unit prefix operation across all coordinates. **It does not provide:** universally low latency on real hardware, a generalized dense \(d\times d\) state, or coefficients that depend on a previous hidden state that has not yet been computed.

**Proposition 2 (delta-memory right-affine composition).** Equations (11) and (12) are equivalent; Equation (13) is the exact result of two chronological updates. **Proof:** The distributive identity in Section 3.5 suffices. This derivation underpins correct within-block memory updates, but gives no speed result for the cost of retaining all \(A_t\) as dense prefixes.

**Proposition 3 (history-dependent KIA block query).** Given the same \(S_c\) and \(H_{s_c-1}^{(D)}\), the \(q_c^{block}\) and \(\mathcal C_c\) in Equation (16) do not depend on tokens in the current or future blocks. **Justification:** Neither input contains \(x_{s_c:e_c}\). Ensuring this remains true throughout the code path is also an empirical causality test; data leakage outside the algorithm breaks the premise of this derivation.

**Proposition 4 ([M] MREH proximal step and conditional energy descent).** For a finite graph, if \(\mathcal F\) has an \(L\)-Lipschitz gradient in the relevant region; if \(G(\delta)=\lambda\sum_ac_a\|\delta_a\|_2\) is proper, convex and bounded below; and if \(0<\eta\le1/L\), the full proximal step ensures \(\mathcal E(z^{(r+1)};q)\le\mathcal E(z^{(r)};q)\). **Justification:** The descent lemma constructs a local quadratic upper model for the smooth term; the proximal step minimizes this model plus \(G\) (Parikh and Boyd, 2014; NPSA, 2026d). Energy decrease does **not** imply correct memory retrieval, convergence of all iterations to a global optimum, or any GPU gain.

### 6.1.1. Conditional causality proposition for integrated G0

**[M/R] Conditional proposition (T-H1).** Suppose that the following premises hold on registered A/B/C G0 execution paths with the same fixed parameters: (A0) use `IntegratedNPSA` D=2 and registered last-axis graph modules; (A1) only earlier completed blocks have been published in the store at each block, with no current/future block records; (A2) encoder/store versions match; (A3) MREH observation, edge and binding maps are pointwise linear modules that do not mix token-time axes; (A5) arbitrary time-mixing custom `edge_predictors`, future-filled stores, and unverified execution overrides are excluded. If the previous records of two inputs having the same first $t$ tokens also obey the same causal publication clock:

$$
\begin{aligned}
Y_t(x)&:=\big(H_t^{(0)},H_t^{(1)},H_t^{(2)},
 z_t^{(R)},H_t^{\mathrm{fused}},\operatorname{logits}_t\big),\\
x_{1:t}=x'_{1:t}&\quad\Longrightarrow\quad Y_t(x)=Y_t(x').
\end{aligned}\tag{24a}
$$

**Proof outline (joint induction over blocks and time).** (i) At the first block, the snapshot is empty and the block query depends only on the initial vector and empty root. (ii) Assume all full records at the start of block `c` satisfy `chunk_id<c`. (iii) The shared `prepare_block` query does not inspect the current block; `read_prepared` selects only records in the snapshot. (iv) In Stage 0 and subsequently Stage 1, fast-memory reads come only from previous tokens, while dendritic and scan coefficients come only from current/previous representations. (v) Registered pointwise MREH graph maps do not mix other token times during the fixed finite number of rounds. (vi) Current-block tokens are moved to the next version with `stage_chunk` and `publish` only after all logits; induction thus extends to the following block. This underlies obligations P1–P7 of the H1 work in the repository.

**Scope boundary:** This is a *conditional functional causality* result. It does not cover bitwise equality under different execution partitions, correctness of every gradient retained during training, or every possible custom user module of the MREH API. The source repository reports T-H1 as **CONDITIONAL**, proven under the specified assumptions, rather than a universal causality proof. [R] Tests were not rerun during document preparation.

## 6.2. Derivative of selection and gradient boundary

Conditional on a fixed selected \(\mathcal A_t\), the standard softmax derivative applies to selected scores through \(\alpha_{t,v}\):

$$
\frac{\partial\alpha_{t,i}}{\partial r_{t,j}}=\alpha_{t,i}(\mathbf1_{i=j}-\alpha_{t,j}),\quad i,j\in\mathcal A_t;
\qquad \frac{\partial\mathcal L_{\mathrm{primary}}}{\partial r_{t,v}}=0\;(v\notin\mathcal A_t).\tag{25}
$$

The final equality concerns *the direct path of the primary loss through ordinary hard selection*; it must not be interpreted as zeroing parameter gradients from other active computation paths. Score ties and Top-K boundaries are regions where the selected set can change discontinuously. Therefore, proving training quality solely by testing derivatives of selected scores would be incorrect.

### 6.2.1. Sufficient condition for energy descent in the MREH proximal step

**[M]** Let $f(\delta)=\widetilde{\mathcal F}(\delta)$ be smooth with an $L$-Lipschitz gradient over relevant line segments, and let $g(\delta)=\lambda\sum_ac_a\|\delta_a\|_2$ be convex. For step $\delta^+=\operatorname{prox}_{\eta g}(\delta-\eta\nabla f(\delta))$, the definition of proximal minimization gives:

$$
\langle\nabla f(\delta),d\rangle+\frac{1}{2\eta}\|d\|_2^2+g(\delta^+)\le g(\delta),\qquad d=\delta^+-\delta.\tag{25a}
$$

The descent lemma gives $f(\delta^+)\le f(\delta)+\langle\nabla f(\delta),d\rangle+\tfrac L2\|d\|_2^2$. Adding the two inequalities yields the **conservative but sufficient** bound:

$$
\mathcal E(\delta^+)\le\mathcal E(\delta)-\left(\frac1{2\eta}-\frac L2\right)\|d\|_2^2,\qquad 0<\eta\le L^{-1}.\tag{25b}
$$

This proof requires finding a genuinely sufficient upper bound $L$ and correctly implementing the proximal step; it does not automatically prove energy monotonicity of the code for arbitrary user-selected $\eta$. Moreover, decreasing energy does not imply a correct relational answer or a global optimum.

## 6.3. Exactness and access cost of memory

`ExactRecordRead` returns the hash-verified token sequence; the summary-based `G_root` makes no promise to return the same complete span directly. The `token_exact` and `byte_exact` metrics are distinct. Regardless of summary/key dimensionality, storing complete records incurs a data-size cost. This cost is not assumed to be zero based on a purported lossless compression ratio (Cover and Thomas, 2006; NPSA, 2026b).

The NPSA v1.4.1 exact-access cost for one block is

$$
\begin{aligned}
C_{\mathrm{block\ score}}&=O(N_c d_{\mathrm{route}}),\\
C_{\mathrm{token\ score}}&=O(Wd_{\mathrm{route}}),\\
C_{\mathrm{token\ avg}}&=O\!\left(\frac{N_cd_{\mathrm{route}}}{B_{\mathrm{route}}}+Wd_{\mathrm{route}}\right).
\end{aligned}\tag{26}
$$

The effective cost of reading and transforming complete records, \(\sum_{v\in\mathcal A_t}C(G_{\mathrm{chunk}}(v))\), is added **separately**. Even with limited \(K\), a block scan of \(N_c\) exists; this initial reference has **no claim of \(O(\log N)\) index search**. Four distinct budgets remain independent: computation, total bytes read, latency, and quality/error.

**[G] Work order for actual KIA selection.** In code, `stable_topk` first performs **stable ascending sorting** by `chunk_id`, then **stable descending sorting** by score. Under a general comparison-sorting model, an $n$-element selection call has an upper work bound of $O(n\log n)$. Thus reporting only the dot-product work of Equation (26) does not describe total routing cost. For a block and a single token-stage read:

$$
\begin{aligned}
C_{\mathrm{block}}&=O(N_cd_{\mathrm{route}}+N_c\log N_c),\\
C_{\mathrm{token,stage}}&=O(W_cd_{\mathrm{route}}+W_c\log W_c)+\sum_{v\in\mathcal A_{t,\ell}}C(G_{\mathrm{chunk}}(v)),\\
W_c&=\min(W,N_c).
\end{aligned}\tag{26a}
$$

In two-stage G0, block scores are computed **once**, whereas token-stage operations are performed **twice**. The current `G_chunk` implementation reads and averages $n_v$ token embeddings for each opened record; it contributes at least approximately $O(n_vd_{\mathrm{summary}})$ to the computation cost. `policy="full"` can use all visible records, and these costs differ. Actual latency/cache behavior of PyTorch sorting cannot be inferred solely from these asymptotic expressions.

The logical access bytes to measure (for tensors, `numel × element_size`; for source records, actual serialized length):

$$
B_{\mathrm{access}}=B_{\mathrm{index}}+B_{\mathrm{summary}}+B_{\mathrm{payload}}.\tag{27}
$$

**[G] Expansion of two-stage logical byte accounting.** The shared snapshot/root lookup for a block is $B_c^{\mathrm{shared}}$; index, summary and payload data reread for each stage and token are counted separately:

$$
B_c^{\mathrm{KIA}}=B_c^{\mathrm{shared}}+
\sum_{\ell=0}^{1}\sum_{t=s_c}^{e_c}\left[
B_{t,\ell}^{\mathrm{index}}+B_{t,\ell}^{\mathrm{root}}+
\sum_{v\in\mathcal A_{t,\ell}}\left(B_v^{\mathrm{record-index}}+B_v^{\mathrm{summary}}+B_v^{\mathrm{payload}}\right)
\right].\tag{27a}
$$

In the implementation, $B_c^{\mathrm{shared}}$ includes root metadata/identity fields, root `store_key` and `chunk_ids` in the appropriate mode, and one root-summary read. For root-only `K=0` (`kia/flat`), `prepare_block` does not score the complete key matrix; however, version/integrity checks and root reads are not counted as zero cost. If both stages open the same record, physical caching may make the second opening free, but **two logical payload reads** are recorded. Equation (27a) expresses contractual **logical access counters**, not actual hardware DRAM/HBM bytes.

Block-start scanning of the root and index is counted once per block; rereading shortlist keys per token is counted repeatedly. Residence in the operating-system or GPU cache **does not zero logical byte counts**. Physical HBM/DRAM traffic is a separate G3 measurement. FLOPs, memory access, normalization, output-vocabulary transformation and optimizer costs of other processing stages outside KIA are also added to total computational cost.

## 6.4. Scan, graph and end-to-end complexity boundary

Lower-triangular affine composition per coordinate requires a constant number of scalar operations. For a **sequential** scan of \(T\) steps and \(d_s\) coordinates, work is \(O(Td_s)\) and dependency depth is \(O(T)\). A general **work-efficient** parallel prefix algorithm can mathematically provide \(O(Td_s)\) work and \(O(\log T)\) depth. However, the examined `associative_prefix` code uses the **Hillis–Steele** distance-doubling method; its work cost is \(O(Td_s\log T)\) and ideal parallel-round depth is \(O(\log T)\). Intermediate tensors retained by code and autodifferentiation activations incur separate costs. This describes **only the scan component**. General dense coefficient composition of delta memory and KIA record opening are not included in this bound. Learned initialization, output vocabulary computation and sequential inter-layer transitions are also included in total execution time.

For the implemented dense reference graph, \(N_g=|\mathcal V_g|\), \(E_g=|\mathcal E_g|\), and \(R\) full rounds; the general cost is

$$
C_{\mathrm{MREH}}=O\!\left(R\left[\sum_{(a,b)\in\mathcal E_g}C(F_{ab},J_{ab})+\sum_{a\in\mathcal V_g}C(C_a,\operatorname{prox}_a)\right]\right).\tag{28}
$$

The edge cost in Equation (28) is determined by actual \(d_a,d_b\), the specified network width of \(F_{ab}\), and the autodifferentiation path; **every edge is not assumed to have constant cost**. Dense edge counts can reach \(O(N_g^2)\). The \(R\) rounds depend on each other; intra-round node parallelism must not be confused with a time-parallel scan of the entire graph evolution. The matrix-vector cost of \(P_{\mathrm{rel}}\) and vocabulary projection cost are also added to the final head (NPSA, 2026d).

**Table 3 — Measures to report separately and their mathematical meaning.**

| Measure | Full explanation | Incorrect interpretation |
|:--|:--|:--|
| Logical search work | \(N_c\) keys per block; \(W\) keys per token | Indexing is not always \(\log N\) |
| Complete-record bytes | Every actual token/source payload opened | Not free merely because memory caches it |
| Delta memory | \(O(d_{value}d_{fast})\) persistent matrix/stage; update work | Dense prefix does not establish all practical work |
| Scan | Sequential \(O(Td_s)\) work; Hillis–Steele in code \(O(Td_s\log T)\) work and ideal \(O(\log T)\) depth | Not latency of the whole model |
| [G] MREH | \(R\) times all graph factors + derivative | Nodes with zero changes are not automatically skipped |
| Actual GPU | p50/p95, HBM bytes, launches and synchronization | Theoretical FLOP reduction is not evidence of speed |

### 6.4.1. Memory bounds for states, records and training activations

**[M/G]** For a single session, excluding model weights and optimizer state, carried fast memory and scan state of the two stages hold $D(d_{\mathrm{value}}d_{\mathrm{fast}}+2d_s)$ scalars ($D=2$ in G0). Root key/summary matrices for $N_c$ full records hold $N_c(d_{\mathrm{route}}+d_{\mathrm{summary}})$ scalars; exact token IDs for each record additionally hold $\sum_v n_v$ `int64` values. Actual field headers, identity strings, hashes, `source_bytes`, Python objects and copying costs are additional:

$$
\begin{aligned}
M_{\mathrm{forward-state}}&=O\big(D(d_{\mathrm{value}}d_{\mathrm{fast}}+2d_s)\big),\\
M_{\mathrm{exact-store}}&=O\!\left(N_c(d_{\mathrm{route}}+d_{\mathrm{summary}})+\sum_vn_v\right),\\
M_{\mathrm{graph-current}}&=O\!\left(\sum_{a\in\mathcal V_g}d_a\right).
\end{aligned}\tag{28a}
$$

Equation (28a) counts only the main tensors; record serialization headers, hash fields and optional raw `source_bytes` are outside this asymptotic simplification. In training, the internal gradient and autograd paths for an $R$-step graph are required, so intermediate activations, parameters and the time dimension may also be retained; $O(RT\sum_a d_a)$ is only a simplified **state-tensor count**, not an exact upper memory bound for the entire autograd graph. Activations of arbitrary edge modules in MREH cannot be inferred from this count. Byte-level measurement requires specifying dtype, `record_nbytes`, token lengths and the executed plan.

## 6.5. Unverified superiority claims

Sparse proximal change in MREH may **numerically produce some \(\delta_a=0\) states**; safely excluding such a node before computing its gradient, however, is a distinct and unresolved certification problem. Certification must be measured with the cost of index construction, failed-certificate fallback, freshness checks and hash access (NPSA, 2026d). Neither this nor the algebraic closure of G0-Core establishes general neural efficiency, low system-level energy, X% better language-model quality, or reduced VRAM.

## 6.6. Binding acceptance thresholds and correct comparisons for G1

KIA/flat/full-scan are tested on the same model and task, using the same test set and quality metric. `A_kia`, `A_flat`, `A_full` denote defined task accuracy; `B_kia` and `B_flat` denote total logical bytes accessed. **All three conditions must hold simultaneously:**

$$
A_{\mathrm{kia}}\ge A_{\mathrm{full}}-0.02,\qquad
A_{\mathrm{kia}}\ge A_{\mathrm{flat}}-0.02,\qquad
B_{\mathrm{kia}}\le0.90 B_{\mathrm{flat}}.\tag{29}
$$

Interpret the first two thresholds as **at most two percentage points of absolute accuracy loss** and the final condition as **at least 10% reduction in logical access bytes**. Actual latency is measured separately; the final condition cannot be replaced by “bytes *or* latency.” Because the KIA access path includes an `O(N_c d_route)` block key scan, theoretical savings do **not automatically imply a fast index**. G0 tests reported to date **do not establish** that Equation (29) has passed under all task conditions.

## 6.7. Cost hypothesis of the multiscale and selective computation vision

In a larger computational organization, a region set `R`, active subset for a task `A(x) subseteq R`, computation cost per region `C_r`, additional selection cost `C_select`, and hierarchy maintenance cost `C_maint` can be defined. The comparison equation for the general objective is

$$
C_{\mathrm{selective}}(x)=C_{\mathrm{select}}(x)+C_{\mathrm{maint}}(x)
+\sum_{r\in\mathcal A(x)}C_r(x),\qquad
C_{\mathrm{dense}}(x)=\sum_{r\in\mathcal R}C_r(x).\tag{30}
$$

**[H]** To claim valid savings from selective computation, simply demonstrating `|A(x)|<|R|` is insufficient; in addition to `C_selective<C_dense`, the accuracy cost of erroneous region omission and equivalent task performance must be tested. Equation (30) is **not** an algorithm executed in the first reference, but a measurement definition for future hierarchical architecture research. Physical memory, communication and energy costs also cannot be inferred from this simple `C` model.

# 7. Reference Implementation and Verification Conditions

## 7.1. Code scope, validation history and boundaries

**[R]** The G0-Core report of 1 November 2026 reported **75 CPU tests**; the dated G0-KIA report reported **103 tests** at the initial implementation commit; a separate G0-MREH mathematical reference report reported **148 tests** in the subsequent source sequence; and the G0-Integrated post-merge report of 2 November 2026 reported **171 tests** at the associated commit `cf13c5c...`. Because these are totals of the same test universe at different revisions, the counts **must not be added**. The PR #28 merge report of 5 November 2026 shows **447 successful software tests** for that day's commit `9f7e528...`. The entirety of the later `main=6ac1a637...` commit was **not rerun** during preparation of this technical document. None establishes general NPSA quality, the G1 byte threshold or MREH's distinct relational benefit (NPSA G0-Core, 2026; NPSA G0-KIA, 2026; NPSA G0-MREH, 2026; NPSA G0-Integrated, 2026).

**[R] Critical integrated finding:** In the initial very small learnability/recall check, the graph-enabled, graph-output-disabled (`P_rel=0`), and relational-edge-disabled control arms all succeeded on the recall diagnostic. The result **did not distinguish graph contribution**. Moreover, the first dated full training run occurred **before** the final contract correction requiring `W_qfast/W_kfast/W_value` to be bias-free; values from that run cannot be presented as an exact replication of the final bias-free model. A small I6 learnability regression was reported for the final bias-free model; broad mechanism isolation was not presented as an authorized scientific result.

## 7.2. Constants and order required for reimplementation

An independent reference implementer requires: `D=2`, `L_store=2`, `T_max`, all `d_*` widths, position/token embeddings, exact G0 normalization/bias rules in Section 3.2.2, deterministic tie-breaking for `StableTopW/TopK`, `B_route`, `B_exec`, `W/K`, full G0 record schema in Section 4.2, `encoder_version`, tokenizer/version, hash serialization rule in Technical Appendix E, `R/eta/lambda`, graph node order, `A/Q/C/F` maps, `P_rel` and vocabulary head. **Functions defining G0 reference mathematical behavior are explained in this document**; the same configuration, model weights/checkpoint, tokenizer and numerical environment are required to reproduce a particular training run's numerical weights, results and identical hash bytes.

### 7.2.1. Independent contract-level checks

The following sequence can be independently performed by someone without access to the private repository: (1) compare Equations (8)–(13) using hand-worked numerical examples; (2) establish the exact root/data schema with `chunk_id`, `token_span` and `record_store_version`; (3) construct the basic stage while testing normalization and zero-initialization conditions in Section 3.2.2; (4) verify the `G_root/G_chunk` formulae of Section 3.7.1; (5) test the Top-W/Top-K clock using history-dependent `S_c` to check invisibility of the current block; (6) compute the temporary graph's energy/full gradient; (7) fuse graph output only at the output; (8) change a future token and check that past logits/routing values do not change; (9) run graph-disabled, `lambda=0`, `K=0`, and `W=N` controls; (10) evaluate scientific mechanism isolation only with data and statistics preregistration.

## 7.3. G0-Core, KIA, MREH and integrated verification gates

**Table 4 — Twelve mandatory conditions of G0-KIA v1.4.1.**

| ID | Testable property | Expected result |
|:--|:--|:--|
| KIA-01 | Future token mutation cannot change past query/TopW/read | Full causal invariance |
| KIA-02 | Changing `B_exec` cannot change `B_route` boundaries | Partition invariance |
| KIA-03 | Selected ID, complete span and hash; invalid/missing/stale record | Exact source fidelity / explicit rejection |
| KIA-04 | Current block invisible until publication | Following-block visibility |
| KIA-05 | Root, index and payload cannot mix versions | Atomic record family |
| KIA-06 | StableTopW/StableTopK score ties | Ascending `chunk_id` order |
| KIA-07 | Softmax over final combined scores; `K=0` | Valid weights / root-only |
| KIA-08 | Selected continuous gradient; hard-selection gradient of excluded candidates | Finite-difference agreement / 0 |
| KIA-09 | `W=N` flat; `W=N,K=N` full-scan | Comparison identity |
| KIA-10 | Logical byte counter | Independent size/byte accounting |
| KIA-11 | Empty/single/short/repeated/corrupt edge cases | Predetermined rejection/output |
| KIA-12 | Initial 75 G0-Core tests | Backward regression |

**G0-MREH:** different `d_a` dimensions, directed incoming+outgoing gradient, `lambda=0` full step, proximal transformation at positive threshold, zero-group stability, finite `R` rounds, finite-difference gradient, trainability of parameters, causality and invalid-shape error tests. **G0-Integrated I0–I6:** I0 shapes; I1 memory clock/atomic record; I2 future-token and `B_exec` invariance; I3 `P_rel=0` output identity; I4 two-stage/selected KIA/graph gradient; I5 stale version rejection; I6 small learnability and control arms. Reports state that these passed for specific revisions; the MREH benefit hypothesis remains **open**.

## 7.4. Numerical reference, tolerance and manual examples

The G0 float32 numerical equivalence condition suitable for comparison is:

$$
|y_{\mathrm{impl}}-y_{\mathrm{ref}}|\le10^{-5}+10^{-4}|y_{\mathrm{ref}}|.\tag{31}
$$

This is not a classification/accuracy percentage threshold. CPU/float64 near-equivalence, separate `atol/rtol` and finite-difference gradient tests are recorded for the intended operation; scientific thresholds are not silently changed when devices change.

**Example A — correct key/query separation in delta memory.** Let initial `M=[3,2]`, `q=(1,0)^T`, `k=(0,1)^T`, `v=7`, `beta=1`. Previous read `Mq=3`, write prediction `Mk=2`, and new memory `M'=[3,7]` follow. If the incorrect residual `v-Mq` were used, the result would be `M'=[3,6]`. This comparison shows that Equation (11) uses two different vectors and why the final code correction matters.

**Example B — affine scan and composition.** For `lambda=.8`, `a=.5`, `b=.25`, `p_1=2`, `p_2=1`, `s_0=(0,0)^T`, the results are `s_1=(.4,.1)^T`, `s_2=(.52,.18)^T`; two-step composition of Equation (10) must yield the same result. The composed lower-left coefficient must not incorrectly be forced to remain `b lambda`.

**Example C — KIA root-only and tie.** With visible IDs `(4,7)`, equal block scores `0.2`, and `W=1`, ID `4` must be selected. With `K=0`, only `G_root` is read. The `W=N`, `K=N` control must agree with the full-scan oracle under the same scores.

**Example D — two-node MREH.** For `z0=(0,0)`, cue `1` at the first node, relation `z2≈z1`, group cost `lambda c=.1` and step `.25`:

$$
\mathcal E(z_1,z_2)=\tfrac12(z_1-1)^2+\tfrac12(z_2-z_1)^2+0.1(|z_1|+|z_2|).\tag{32}
$$

This yields `z^(1)=(.225,0)` and `z^(2)=(.3375,.03125)`. The proximal-round algorithm must produce both within the defined numerical tolerance. This example is not evidence of relational learning or low latency.

### 7.4.1. Four smallest checks verifiable manually without the repository

A reader can use the illustrative values above to test at least the **mathematical interpretation of the algorithms** without external sources. These computations are internal consistency checks of this document, not independent reruns of existing GitHub tests.

| Check question | Expected result and error to reject |
|:--|:--|
| **2×2 scan:** What is the state after two tokens in Example 3.4.2? | `d2=2.5`, `h2=1.375`; lower-left entry of the two-step transformation `0.1875`. Using `0.25` as the lower-left coefficient of the composition is incorrect. |
| **Delta memory:** `M_old=[1,2]`, `q=[1,0]`, `k=[0,1]`, `v=7`, `beta=1`. | Read `1` first, then `M_new=[1,7]`. Output `M_new=[1,8]` suggests incorrect use of `q` in the write error. |
| **KIA:** Three records, block scores `[.20,.70,.50]`, `W=2`, token scores `[.20,.80]` for IDs 1 and 2, `K=1`. | Shortlist `{1,2}` and only opened record **ID 2**. Subsequent selection of ID 0 violates the block shortlist. |
| **MREH:** Two scalar nodes from 3.8.1, `eta=.25`, `lambda=.1`, `R=2`. | `z^(1)=(.225,0)`, `z^(2)=(.3375,.03125)`. The second node of each round differentiates from the **old snapshot of the same round**, not the updated first node. |

**Additional mandatory checks for the integrated model** nevertheless remain: same history and different future → past outputs unchanged; changing `B_exec` → identical record boundaries; corrupt complete record → explicit error; encoder version change → no silent reuse of old key; `P_rel=0` → equality of integrated/graph-disabled logits. These require actual source code or an execution environment implementing it independently in equivalent form.

## 7.5. Traceability: from equation to component, from test to claim

| Equation / condition | Implemented step | Associated test family / evidence boundary |
|:--|:--|:--|
| (2)–(7), (4a)–(4b) | `NPSAStage`, `DendriticOperator`, bias-free fast maps | Core + I0/I4, limited G0 only |
| (8)–(10), (10a) | `structured_affine_maps`, `sequential_affine_scan` | Lower-triangular composition, finite-difference |
| (11)–(13), (13a) | `delta_memory_sequential` and chunkwise oracle | Read-before-write; `Mq != Mk` regression |
| (14)–(18d) | `SessionStore`, `KIAReference`, `prepare_block`, `read_prepared` | KIA-01…12; complete record, shared shortlist, two reads |
| (19)–(22), (23a)–(23b), (32) | `DenseMREHGraph`, `DenseMREHReference` | 12 MREH conditions; dense finite graph |
| (23)–(24), (1) | `IntegratedNPSA`, `vocabulary_head` | I0–I6; small training run; no demonstrated MREH benefit |
| (26)–(28a), (29) | `AccessByteCount`, performance measurement design | Byte-counter accuracy only; G1 benefit test open |
| (30), Technical Appendix F (F1–F8) | Future regional execution and multiscale mathematics | [H] not implemented |

## 7.6. MREH mechanism isolation and scientific acceptance status

The `0.1.3-draft` MREH mechanism-isolation preregistration keeps separate arms **A** full graph+late-fusion, **B** graph output disabled and **C** relational edges disabled. Memorization is not a new fourth model arm, but a diagnostic stratum on training examples. Dataset correctness, seen/unseen relational composition separation, random seeds, model identity, checkpoint and output manifests, shortcut/leakage tests and paired statistical procedures must be frozen **before** any possible scientific result. Software support for these conditions does not mean the experiment has been conducted.

Through 5 November, Card A scientific-scope acceptance retained **OPEN-SCIENTIFIC** status, and the candidate normative production gate for Card 4 remained **NOT ACTIVATED**; `0.1.4-draft` is not an active contract. Step-600 reconstruction evidence of the final `6ac1a637...` commit serves only the **structural VERIFIED** status, not **production PASS**. The absence of an independent safety review was also reported as a precondition to activation of this evidence. Separate decisions are needed for registered generation of scientific data, formal preflight, commencement of training and acceptance of evaluation.

## 7.7. Minimum content of an independent reproduction package

For a laboratory to verify the same measurement claim, it requires not only this PDF but versioned source code, frozen configuration/tensor shapes, hashes of all checkpoints, tokenizer and serializer code, data-generator/split manifests, seed and RNG states, execution environment, raw output records, statistical scripts and reject/GO decisions. Lack of access to private code **does not prevent understanding the equations in this document**, but limits independent rerunning of the reported tests. This document does not claim that a new experiment was conducted.

# 8. Limitations, Open Problems and Design Alternatives

## 8.1. Completed reference versus unfinished scientific claims

**[S/G/R]** Mathematical contracts, limited PyTorch reference implementations and dated test reports specific to revision and environment exist for G0-Core, KIA, dense G0-MREH and G0-Integrated. The initial model contains `D=2`, KIA root+chunk (`L_store=2`), and only a fixed finite graph for MREH. **[K]** Independent relational-learning benefit from MREH, joint G1 byte/quality conditions across all tasks, general language-model superiority, GPU efficiency, larger-scale regional scalability and biological identity have not been established.

## 8.2. Current mechanism limits

**KIA:** A correct record omitted from the block-start `W` candidate list cannot be opened by token Top-K in that block; this is a potential cost of limited selection quality. Candidates excluded by hard Top-W/Top-K have no primary selection gradient. All visible `N_c` keys must be scanned in every block. Storage of complete token records and separate accounting for source payloads opened in two stages impose costs. Source verification does not guarantee semantic inference quality.

**Fast memory and state:** Delta memory can suffer interference between similar keys. Algebraic associativity of the two-component 2×2 recurrence is not proof of learning stability in long sessions or superior hardware latency. Full token generation remains causally ordered.

**MREH:** The finite dense graph evaluates all nodes and edges; finding `delta=0` does not yield safe skipping before computation. Energy descent depends on Lipschitz and step-size assumptions and is not synonymous with a **correct relational answer**. The MREH late-fusion effect has not yet been isolated with control arms. The temporary graph is not shared regional long-term memory or a progressive specialization mechanism.

## 8.3. Open technical problems of the vision

1. **Functional hierarchy:** From what data are regions constructed, when do they split/merge, and how is summary–address–subrecord consistency tested? The G0 root+block store does not solve this problem.
2. **Selective computation:** Which computational unit should execute and why; against which comparator are candidate discovery and erroneous exclusion costs measured? Selection cost cannot be assumed zero in Equation (30).
3. **Multiscale learning:** Under what contract are parameters/shared state and gradients transferred across levels? Extending beyond the current feedback-free late-fusion boundary is a new architecture revision.
4. **Learning and example generalization:** Equal performance of graph-enabled/disabled arms in the initial small recall check did not isolate MREH contribution. Preregistered ablations and unseen-relation tests are required.
5. **Real hardware:** Logical access bytes, HBM/DRAM traffic, p50/p95 latency and energy have no direct identity. A CPU correctness reference is not performance optimization.

## 8.4. Compared but unimplemented alternatives

| Alternative | Why absent from initial G0? | Separate evidence required to introduce it |
|:--|:--|:--|
| Full Transformer self-attention | To isolate the core design's independent property | Fair G2 quality and cost baseline |
| General dense state matrix | Complicates 2×2 scan closure | New algebra / numerical comparison |
| Multilevel region tree | `L_store=2` fixed at this scale | Separate version, inter-region clock and complexity proof |
| Learned routing / level activation | Hard selection and cost control explicit | Fair acceptance criteria, gradient and leakage review |
| MREH screening, Gap-Safe, asynchronous rounds | To preserve full dense reference mathematics | Proof of safe exclusion and net computation cost |
| Graph-state feedback into scan/KIA | Deliberately prohibited in v0.2 | New explicit causal write contract |
| GPU/Triton, specialized hardware | Initial correctness CPU/float64 | Multi-device actual latency, power and traffic measurement |
| Simultaneous multi-token generation | Autoregressive probability factorization differs | New output and training objective |

## 8.4.1. Do not silently carry future mathematics into G0

Some multiscale proposals defined in original NPSA v1.4 were **not included** in the binding forward-computation list of the frozen KIA v1.4.1 G0 contract. The following objectives must therefore not be retroactively attributed to today's `SessionStore` or dense MREH code as implemented capabilities: multilayer summary–residual transformation, lossless residual encoder, learnable region-wise activation, multi-round relational expansion, local eligibility traces, automatic consolidation, prefetch/cache benefits and additional complexity gains. The original equations are presented again in Technical Appendix F with assumptions, mathematical derivations and the [H] label. G0 complete-token record preservation and its budget are independent of these.

## 8.5. Revision control and technical completion statement

This document explains the **limited G0-Integrated v0.2 reference** self-containedly, starting with the problem and concepts, then hand-worked examples, mathematical execution order, detailed composition and gradient derivations, conditional proofs, interfaces, test conditions and limits. Original multiscale research mathematics is separated in Technical Appendix F as **unimplemented [H]**. **Bit-level reproduction** requires a fixed code revision and weights/configuration/serializer bytes, so this PDF is not in itself a “complete code and checkpoint package.” However, another expert can critically evaluate the same mathematical method without the private repository using the input/output types, equations, operational clock, pseudocode and numerical check examples given here. Although implemented G0 submaps are explained, original weights/checkpoints, configuration and data are required for the identical numerical outputs of any training run. Subsequent hypothetical multiscale designs are not the frozen mathematical definition of current G0. New code/tests after 5 November do not automatically change the evidence status of this revision.

**Version integrity:** Modifying v1.4 or v1.4.1 equations, the v0.2 integration clock, KIA's exact-store structure or MREH's full energy gradient requires a new contract decision. Scientific acceptance (especially Card A/Card 4), structural software verification and model-learning benefit cannot be combined under a single `PASS` label.

# References

**Note:** The original NPSA technical sources and dated implementation reports below are held in a **private research repository**. These citations identify document identity, version and mathematical provenance; they are not presented as publications accessible to everyone on the internet. Basic equations, operational interfaces and verification conditions are additionally provided within this document. Public scientific literature supports the biological inspiration or general computational tools used; it does not substitute for an original NPSA performance claim.

Attwell, D. and Laughlin, S. B. (2001). An energy budget for signaling in the grey matter of the brain. *Journal of Cerebral Blood Flow & Metabolism, 21*, 1133–1145. https://doi.org/10.1097/00004647-200110000-00001

Cover, T. M. and Thomas, J. A. (2006). *Elements of Information Theory* (2nd ed.). Wiley.

Gerstner, W., Lehmann, M., Liakoni, V., Corneil, D. and Brea, J. (2018). Eligibility traces and plasticity on behavioral time scales: Experimental Support of NeoHebbian Three-Factor Learning Rules. *Frontiers in Neural Circuits, 12*, 53. https://doi.org/10.3389/fncir.2018.00053

Murray, J. D. et al. (2014). A hierarchy of intrinsic timescales across primate cortex. *Nature Neuroscience, 17*, 1661–1663. https://doi.org/10.1038/nn.3862

Nakazawa, K. et al. (2002). Requirement for hippocampal CA3 NMDA receptors in associative memory recall. *Science, 297*, 211–218. https://doi.org/10.1126/science.1071795

NPSA (2026a). *Nested Predictive State Architecture: A Brain-Grounded Independent Architecture Hypothesis—Progressive Relational Expansion*. Frozen technical revision v1.4, original `.tex`/PDF, 1 November 2026 (private NPSA archive).

NPSA (2026b). *NPSA v1.4.1 Addendum: G-1 and KIA Access Contract*. Frozen technical addendum for KIA; `docs/spec/NPSA_v1.4.1_ADDENDUM.md`, 1 November 2026 (private NPSA archive).

NPSA (2026c). *NPSA G0 Integration Contract — v1.4.1 / MREH v0.3.1*. `NPSA-G0-INT-001`, scope-frozen v0.2, 1 November 2026; `docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md` (private NPSA archive).

NPSA (2026d). *Multiscale Relational Energy Hypothesis: Implementation-Focused Research Revision*. `NPSA-MREH-RN-001`, v0.3.1, 1 November 2026; `.tex`/PDF (private NPSA archive).

NPSA G0-Core (2026). *NPSA G0-Core Technical Report*, 1 November 2026; `reports/G0_CORE_REPORT.md` (private NPSA archive).

NPSA G0-KIA (2026). *NPSA G0-KIA Implementation Report*, 1 November 2026; implementation commit `7e3b338767ca496323885ece9636db948fe97808` (private NPSA archive).

NPSA G0-MREH (2026). *NPSA G0-MREH Implementation Report*, 1 November 2026; `reports/G0_MREH_IMPLEMENTATION_REPORT_2026-11-01.md` (private NPSA archive).

NPSA G0-Integrated (2026). *G0-Integrated implementation and first training report*, 1–2 November 2026; and *G0-Integrated post-merge verification*, 2 November 2026; `reports/G0_INTEGRATED_IMPLEMENTATION_REPORT_2026-11-01.md` and `reports/G0_INTEGRATED_POST_MERGE_VERIFICATION_2026-11-02.md` (private NPSA archive).

NPSA MREH Isolation (2026). *G0-MREH Mechanism-Isolation Research Contract*, `0.1.3-draft`, 4 November 2026; `docs/spec/NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md` (private NPSA archive).

NPSA PR28 (2026). *Registered Dataset Identity Post-Merge Verification*, 5 November 2026; `reports/G0_MREH_PR28_REGISTERED_DATASET_IDENTITY_POST_MERGE_VERIFICATION_2026-11-05.md` (private NPSA archive).

Parikh, N. and Boyd, S. (2014). Proximal algorithms. *Foundations and Trends in Optimization, 1*(3), 127–239. https://doi.org/10.1561/2400000003

Poirazi, P., Brannon, T. and Mel, B. W. (2003). Pyramidal neuron as two-layer neural network. *Neuron, 37*, 989–999. https://doi.org/10.1016/S0896-6273(03)00149-1

Yang, S., Kautz, J. and Hatamizadeh, A. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. Preprint / technical work.

# Technical Appendix A — Terms, symbols and explicit scope limits

| Term | Full meaning | What it is not here |
|:--|:--|:--|
| NPSA | Nested Predictive State Architecture | Not an external Transformer add-on |
| KIA / PRE | Progressive Relational Expansion (KIA is the established identifier) | Not lossless generation of data from a summary |
| MREH | Multiscale Relational Energy Hypothesis | Not the KIA exact-record store |
| `D=2` | Number of successive learnable stages | Not graph/memory levels |
| `L_store=2` | Root + completed exact chunk | Not number of functional regions |
| `L_graph=2` | Example coarse and fine graph node levels | Not a third KIA storage layer |
| G0 / G1 / G2 / G3 | Initial correctness / access benefit / model comparison / hardware measurement | Not physical/logical model levels |
| `B_route`, `B_exec` | Absolute record and routing block; execution partition size | Not interchangeable |
| `W`, `K` | Block shortlist; limit on records opened per token | Not search that opens every record |
| `theta`, `M_fast`, `S_c`, `z_a` | Parameters; fast memory; exact-store snapshot; temporary graph | Not identical data carriers |
| [R] / [H] | Dated test report / unverified hypothesis | Not direct evidence of scientific superiority |

# Technical Appendix B — Minimum independent verification recipe

**B.1. Initialization:** Reference commands alone do not yield scientific acceptance. Explicit configuration fixes `seed`, `dtype`, `T_max`, `d_*`, `B_route/B_exec/W/K`, `R/eta/lambda`, graph order, tokenizer and serializer version. The session's `M_fast`/`s_0` states must be zero and `S_0` an empty root.

**B.2. Numerical oracle:** (i) Two-step scan in Equations (8)–(10); (ii) distinct `q != k` residual in Equation (11); (iii) KIA stable tie order and `K=0`; (iv) two-round graph vector in Equation (32); (v) `P_rel=0` logit equality. These small tests check mathematical correctness before scientific assessment of the main training.

**B.3. Cross-conditions:** Change future tokens → past outputs fixed; partition execution with different `B_exec` → same absolute records; `W=N,K=N` → full scan; old record after optimizer changes the encoder → explicit stale version; if bits are missing, do not invent a `byte_exact` result. Gradients flow only from selected scores.

**B.4. Scientific report:** Date, commit SHA, complete command, seed and hardware, versions, loss and control arms, data identity, train/test split, statistics, accuracy, logical bytes, measured physical costs, failed conditions and scope-limited GO/NO-GO must be retained together.

# Technical Appendix C — Experimental design distinction for the scaling vision

**C.1.** A new multilevel version does not count as **implemented NPSA** until the `R_level` region tree, each level's `children(r)` mapping, address/summary generation, selection and deactivation clock, ownership of persistent and temporary states, fallback for incorrect selection, and iterative gradient transfer are defined. Increasing `L_store` and processing regions learning their own tasks are distinct research questions.

**C.2.** An experiment must report full regional evaluation versus selective regional evaluation using the `C_select+C_maint+sum active C` comparison **at the same quality threshold**. Separately, p50/p95, memory traffic and energy must be measured on real hardware. Existing G0-Core/KIA/MREH tests have not tested this hypothesis.

# Technical Appendix D — Quick checklist for readers without private repository access

This section aims to prevent independent readers from misunderstanding the architecture. Use the following explanations when assessing the technical text.

**D.1. What are NPSA's input and output?** In the initial limited reference, the input is a sequence of token IDs and the output is a next-token probability distribution at each position. MREH graph states and KIA exact record objects are not language responses shown directly to users; they are internal intermediate computations.

**D.2. Is KIA a database or a neural network?** KIA combines an *access protocol* with the protocol's learnable scoring/context maps. The full record database holds exact token data and versions; query and summary projections are neural-network parameters. Without either element, it is not the same operation.

**D.3. Is NPSA multiscale?** In the long-term vision, yes: it seeks addressability of differently sized functional regions. However, initial G0-Integrated's `D=2` and `L_store=2` choices do not mean a general multiscale computational tree has been built.

**D.4. Is an “exact record” proof of correctness?** Record integrity and preservation of the given token sequence can be checked. This does not automatically mean it will produce the correct answer or that the relevant document contains true real-world information.

**D.5. Does “parallel scan” mean speed gain?** Associativity of the lower-triangular affine transformation permits parallel prefix computation in principle. The whole NPSA causal workflow and graph rounds do not necessarily have the same parallelism and latency.

**D.6. Is MREH energy decrease learning success?** No. Decrease of energy under particular mathematical assumptions does not equate to extracting the correct relation in human language. Measurement with independent tasks and control models is required.

**D.7. Where can I see experiment reports?** Code, reports and frozen original contracts are in the private NPSA repository; citations in this text indicate **source provenance**. This PDF supports understanding of the mathematics through self-contained examples; it does not claim that everyone can rerun private reports.

**D.8. What limits remain unspecified?** For the examined **G0**, `G_root/G_chunk` inner maps are given in Section 3.7.1, normalization in Section 3.2.2, storage schema in Section 4.2.1, and serialization principles in Technical Appendix E. Conversely, the **model dimensions, actual learned weights, randomness states, tokenizer/data files and numerical execution environment** of a particular training run cannot be known from this PDF alone. These are not omissions in G0 mathematics but separate asset requirements for exact experimental reproduction.

# Technical Appendix E — G0 exact-record serialization and hash verification

**E.1. Scope and security boundary.** This appendix defines the **concrete** deterministic serialization used by G0 for exact-record integrity. The bit layout below is not a performance or cryptographic confidentiality standard, nor binding for all future NPSA architecture versions. The contract requires that the same fields and byte sequence yield the same SHA-256 result. Content verification provides neither a secret key nor a guarantee of correctness from a human source.

**E.2. Minimal data-encoding rules.** Signed integers are written as **little-endian signed 64-bit** using `struct.pack('<q', n)`; byte lengths as little-endian **unsigned 64-bit** using `struct.pack('<Q', len(x))`. Strings are first converted to UTF-8 bytes and packed with a length prefix. For optional integer and byte fields, `0x00` denotes absence, `0x01` presence followed by the field encoding. For tensors, first write the `dtype` string, then the number of axes and integer length of each axis, then the **C-order raw bytes** of a contiguous array moved to CPU. Thus equal real numbers stored with different dtype/shape have different hash preimages.

**E.3. SHA-256 preimage field order.** The following fields of the `ChunkRecord` record are encoded and concatenated in exactly this order: `chunk_id`; `session_id`; `token_start`; `token_end`; `token_ids`; `tokenizer_version`; `source_id`; optional `source_byte_start`; optional `source_byte_end`; optional `source_bytes`; `store_version`; `encoder_version`; `key`; `summary`. Content identity is produced by `SHA256(preimage)` as a **32-byte digest**. `record_nbytes = len(preimage) + 32` and the size field itself is not in the preimage. Code validates every record field; it raises an error if `content_hash` does not match the recomputed digest.

**E.4. Separate measurement of source and token fidelity.** `token_ids`, along with `(tokenizer_version, token_start, token_end)`, reproduces the full model input span. However, raw document bytes can only be recovered if `source_bytes` and a consistent `[source_byte_start, source_byte_end)` range are retained. Otherwise only `token_exact=true`, `byte_exact=false` can be reported; the current system cannot derive source text from a learned summary and declare `byte_exact=true`.

**E.5. Independent implementation check.** Two implementations using the same G0 serialization rule are expected to produce **the same preimage bytes and SHA-256 digest** for equal token IDs, strings, tensor dtypes and shapes, and fields. The `[N] record_nbytes` and `[N] record_store_version` values in `RootRecord` are verified against corresponding immutable `ChunkRecord` information. Model weights and a versioned experimental environment are additionally required to reproduce the same training run.

# Technical Appendix F — Multiscale research mathematics from original NPSA v1.4 [H]

**Status of this appendix: [H].** The equations below reconstruct the family of multiscale mathematics proposed in the original v1.4 research text. **Today's G0-Integrated v0.2 does not execute these equations**: `L_store=2` is root + exact record, not a multilayer residual tree; dense MREH executes all nodes; the two components of `StageState` are not summaries of different scales. This appendix preserves unimplemented features and keeps scientific research questions defined.

## F.1. Consistency of fine- and coarse-scale dynamics

Let a scale have local state $S$, inputs $X$, $B$-step state evolution $\mathcal F_\ell^B$, and reduction to the higher level $\Pi_\ell$. Agreement between two different computational paths is the **proposed dynamic commutation objective** of original v1.4:

$$
\Pi_{\ell}\mathcal F_{\ell}^{B}(S,X)\ \approx\
\mathcal F_{\ell-1}^{B}(\Pi_{\ell}S,\Pi_{\ell}X).\tag{F1}
$$

Its testable form, using a chosen $S,X$ distribution and appropriate norm, is:

$$
\epsilon_{\ell}=\mathbb E_{S,X}\!\left[\left\|
\Pi_\ell\mathcal F_\ell^B(S,X)-
\mathcal F_{\ell-1}^{B}(\Pi_\ell S,\Pi_\ell X)
\right\|_2^2\right].\tag{F2}
$$

The objective $\epsilon_\ell\approx0$ is a **learning/measurement criterion** for a new architecture, not a result measured in G0 tests. Functional region operators need not share identical weights; the proposed commonality is the organizational principle of *local computation, summarization, addressing, opening detail, and updating*.

## F.2. Parent–child representation and reconstruction by residuals

For parent region $p$ and child region $v$, define summary $c_p$, suitably dimensioned transport $U_{p\to v}$, and child state $z_v$. The proposal not incorporated in G0 is:

$$
r_v=z_v-U_{p\to v}c_p,\qquad
\widehat z_v=U_{p\to v}c_p+\widehat r_v.\tag{F3}
$$

If $\widehat r_v=r_v$ **and the parent representation and metadata are fully preserved**, then algebraically $\widehat z_v=z_v$. However, the term `residual` does not imply successful compression: $r_v$ may require more bits than the original data. Reconstructing a record from $c_p$ alone is generally not lossless. Therefore **a separate exact record** and version information must be retained if full text, symbolic equality or source bytes need verification.

## F.3. Residual code error and root-to-leaf upper bound

For the conditional proof, assume the parent summary lies in the same space as the parent state vector, i.e. $c_p=z_p$. Let the actual child state be $z_j=U_jz_p+r_j$ and the reconstructed child state be $\widehat z_j=U_j\widehat z_p+\widehat r_j$. Subtraction gives:

$$
e_j=z_j-\widehat z_j
=U_je_p+(r_j-\widehat r_j),\qquad
\|e_j\|_2\le\|U_j\|_{2\to2}\,\|e_p\|_2+\delta_j,\quad
\delta_j=\|r_j-\widehat r_j\|_2.\tag{F4}
$$

Over a root–leaf path of length $L$, let $\|U_j\|_{2\to2}\le K_j$. The first two steps give $\|e_1\|\le K_1\|e_0\|+\delta_1$ and $\|e_2\|\le K_2K_1\|e_0\|+K_2\delta_1+\delta_2$. Continuing the same substitutions by induction:

$$
\boxed{\|e_L\|_2\le
\left(\prod_{j=1}^{L}K_j\right)\|e_0\|_2+
\sum_{j=1}^{L}\left(\prod_{a=j+1}^{L}K_a\right)\delta_j}.\tag{F5}
$$

In particular, if $K_j\le1$ and $\delta_j\le\delta$, then $\|e_L\|_2\le\|e_0\|_2+L\delta$. This is a **representational reconstruction error**; it does not bound the probability of selective routing finding the correct child region, the correctness of a language answer, or computation cost. Because $U_j$ and $r_j$ maps are not constructed for G0 in code, this bound is not a measured guarantee for implemented G0.

## F.4. Summary, exact record and query-dependent bit budget

The candidate objective of the original research is to consider query-dependent distortion, storage space and query computation cost jointly:

$$
\min_{\Pi,U,\mathrm{Codec}}\quad
\mathbb E_{(q,z)}D_q(z,\widehat z_{\mathcal A(q)})+
\lambda_R\operatorname{Bits}(c,r,E)+
\lambda_C\mathbb E_q C(q).\tag{F6}
$$

Here $D_q$ is task-dependent distortion **that must be defined**; $\operatorname{Bits}(c,r,E)$ is the budget for the parent summary, residuals and exact records; and $C(q)$ is search/expansion/computation cost. (F6) is a **design objective function**, not a general theorem of losslessness or advantage. KIA G0 implements $\lambda_{\mathrm{byte}}=0$ and full `token_ids` stores; optimization of objective (F6) is not implemented.

## F.5. Local learning traces and consolidation at multiple time scales

Original biological inspiration is treated according to the principle *first measured biological observation, then mathematical abstraction*. The proposed local **eligibility trace** is:

$$
e_{ij,t+1}=\lambda_e e_{ij,t}+f_{\theta}(\mathrm{pre}_{j,t},\mathrm{post}_{i,t}),\qquad
\Delta W_{ij}=\eta\,\mu_{i,c}e_{ij,c}.\tag{F7}
$$

$\mu_{i,c}$ specifies the source of the learning signal that governs the change; its practical computational mechanism is not frozen in today's NPSA next-token training. This proposal **has not replaced the ordinary autodifferentiation/optimizer path actually used in G0.** The original consolidation objective for slower summary updates is:

$$
c_p^{\mathrm{new}}=\Pi_\theta\big(\{z_v,M_v,E_v:v\in\operatorname{child}(p)\}\big).\tag{F8}
$$

(The G0 root update `root_summary=mean(chunk_summaries)` is **not the learned multilevel counterpart** of this general consolidation.) The scientific meaning of learning traces or consolidation can only be defended through explicit assumptions supported by biological evidence, definition of the learning signal, and controlled benchmarks.

## F.6. Research gate and explicit conditions for design changes

Turning (F1)–(F8) into forward-computation conditions requires a new model revision and explicit decision. Minimum requirements: region identifiers and parent–child addresses; dimensions of $\Pi_\ell$ and $U_{p\to v}$; correctness of the relation between exact records and residuals; version and causality clock; accuracy/cost metrics for unselected regions; derivative, optimization and error bounds. Multiscale specialization is not established merely by increasing `D`, `L_store` or graph node count.
