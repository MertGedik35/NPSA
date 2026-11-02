# NPSA G0-MREH Mechanism-Isolation Research Contract

> **DRAFT — Pending independent scientific review. No experiment execution authorized.**

Contract version: `0.1-draft`<br>
Contract date: 2026-11-02<br>
Repository baseline: `b0aa7bfa19a58f283391edb23fb50f550d524b6f` (`main`)<br>
Scope: preregistration of a future G0 experiment; no implementation or execution is authorized by this document.

## 1. Purpose and claim boundary

This contract specifies a controlled experiment for one question:

> Under the implemented D=2 late-fusion G0-Integrated reference, does the dense finite-round MREH relation mechanism improve causal episodic relational generalization relative to prespecified graph ablations?

The experiment is not a test of G1, language modelling quality, computational efficiency, biological equivalence, arbitrary graph-topology generalization, or the final NPSA architecture. It must not be used to claim any of those outcomes.

The following claim classes must remain separate in every report:

1. **Frozen mathematical property:** a statement following from the cited equations or contract.
2. **Verified software property:** a statement supported by an executed deterministic test on an identified commit.
3. **Biological motivation:** an analogy or motivation from neuroscience, not evidence that the implemented computation occurs in a brain.
4. **Experimental hypothesis:** a falsifiable prediction made before the new run.
5. **Untested claim:** anything not established by items 1–4; it must be labelled as such.

The merged tiny recall run is historical trainability evidence only. All three historical conditions learned the registered mapping, and that run preceded the final fast-projection bias correction. It is not evidence for MREH-specific benefit and is not a pilot result for estimating the effect in this contract.

## 2. Normative references and authority

The experiment shall use the following sources without changing them:

- `docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.tex` and its rendered PDF: frozen NPSA v1.4 mathematics, including read-before-write delta memory and the full structured scan.
- `docs/spec/NPSA_v1.4.1_ADDENDUM.md`: frozen G0-KIA root/chunk store, causal clock, exact records, version checks and selected-score reads.
- `docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md`, scoped-frozen v0.2: implemented D=2 calculation order, late fusion and ordinary next-token objective.
- `docs/research/NPSA_MREH_v0_3_1.tex` and its rendered PDF: dense finite-round MREH energy and synchronous proximal-gradient reference.
- `docs/G0_CORE_MATH.md`, `docs/G0_MREH_MATH.md` and `docs/G0_INTEGRATED_MATH.md`: equation-to-code mappings.
- `src/npsa/core/`, `src/npsa/kia/`, `src/npsa/mreh/` and `src/npsa/model/`: verified reference implementations at the implementation commit.
- `reports/G0_INTEGRATION_EXPERIMENT_CARD.md`: historical experiment definition and evidence; it shall remain unchanged.
- `reports/G0_INTEGRATED_POST_MERGE_VERIFICATION_2026-11-02.md`: post-merge verification and the limitation that MREH-specific relational benefit is not yet demonstrated.

If this draft conflicts with a frozen mathematical source, the frozen source wins and execution must stop. If this draft is ambiguous in a way that changes data, loss, a model arm, or an acceptance decision, it must be amended and independently reviewed before implementation.

## 3. Scientific hypotheses

### 3.1 Primary hypotheses

Let `Acc(a, s, d)` be exact next-token answer accuracy for arm `a`, paired seed `s`, and evaluation domain `d`. Define paired effects

```text
Delta_B(s, d) = Acc(A, s, d) - Acc(B, s, d)
Delta_C(s, d) = Acc(A, s, d) - Acc(C, s, d).
```

The two primary domains are:

- `unseen_binding`: unseen episode-local key/value bindings under composition templates observed in training;
- `heldout_composition`: unseen episode-local bindings and an ordered pair of relation labels never used together in a training composition query, although every individual relation label is trained.

Primary hypotheses are conjunctive:

- **H1:** Arm A has a practically and statistically supported advantage over Arm B in both primary domains.
- **H2:** Arm A has a practically and statistically supported advantage over Arm C in both primary domains.

The minimum practically relevant mean paired difference is provisionally fixed at `0.10` absolute accuracy (10 percentage points). This threshold is not derived from NPSA mathematics. It is chosen before data generation because the task is a small, balanced, exact-answer synthetic benchmark, the null chance level is low, and a smaller difference would not justify the added graph computation at G0. Its sensitivity shall be reported at 5 and 15 percentage points without changing the registered decision threshold.

### 3.2 Secondary questions

- Does A reduce answer-position cross-entropy relative to B and C in the primary domains?
- Do the arms differ on exact training episodes (`memorization`) or new episodes using trained relation pairs (`seen_composition`)?
- Is any apparent primary advantage accompanied by comparable convergence and training-set fit, rather than a failed control optimization?
- Are route selections, logical KIA access bytes, or non-finite events materially different across arms?

Secondary outcomes are descriptive. They cannot rescue a failed primary hypothesis.

### 3.3 Explicit non-hypotheses

This contract does not hypothesize or test:

- unseen graph topology;
- biological implementation of the common energy or proximal steps;
- semantic language understanding;
- efficiency, scaling, energy use or GPU performance;
- superiority to Transformers, Gated DeltaNet or another architecture;
- a unique mathematical law.

## 4. Experimental conditions

All arms use the final bias-free D=2 G0-Integrated implementation, identical token data, initialization bundle, batches, optimizer schedule, causal KIA store construction and evaluation code except for the registered ablation.

### 4.1 Arm A — full relations and late fusion

- Dense MREH graph and all registered relation edges enabled.
- Finite synchronous MREH inference rounds enabled.
- Learned `P_rel` projection enabled in `H_fused = H^(2) + P_rel(u)`.
- This is the implemented late-fusion reference, not a claim about final NPSA integration.

### 4.2 Arm B — graph output disabled

- The same graph construction and MREH call remain present for diagnostic parity.
- `P_rel` is set exactly to zero and fixed for the entire run.
- Therefore `H_fused = H^(2)` and no MREH state influences logits.
- No graph state may feed routing, KIA metadata, fast-memory reads/writes, dendritic computation or structured scans.

This arm isolates the consequence of allowing graph output into the late-fusion residual. It does not capacity-match the active gradient paths of A.

### 4.3 Arm C — relation edges disabled

- The same fixed graph nodes, cue terms, proximal updates, rounds and late-fusion projection remain.
- Every relation-edge weight is set exactly to zero before the run and remains zero.
- Relation predictor modules remain instantiated so total parameter storage and initialization records are auditable, but zero-weight relation paths legitimately receive no relation-energy gradient.
- Cue-driven graph state may still pass through `P_rel`; thus C is not equivalent to B.

This arm isolates the registered relation-energy contribution within the existing graph. It does not prove that any difference is uniquely caused by a biological relational mechanism.

### 4.4 Diagnostic D — memorization, not a fourth model arm

`memorization` is an evaluation category applied to A, B and C on exact training episode signatures. There is no separate D model, optimizer or architecture. Reporting it as a fourth model is prohibited.

### 4.5 Capacity and fairness accounting

The following shall be reported for each arm:

- total parameters;
- parameters with `requires_grad=True`;
- parameters included in optimizer groups;
- parameters with a non-zero gradient at least once;
- MREH relation-predictor parameters with structurally zero gradients in C;
- learned `P_rel` parameters disabled in B;
- forward calls, optimizer steps, tokens, wall-clock time and logical KIA access bytes.

Identical parameter count is not identical active capacity. A capacity-matched replacement for disabled graph computation would introduce a new mechanism and is outside this contract. The A/B/C conclusions must therefore be phrased as ablations of the implemented reference, not a universal capacity-controlled proof.

## 5. Synthetic causal relational task

### 5.1 Task principle

Every episode creates fresh symbolic bindings. The answer is recoverable from facts placed in completed earlier routing blocks. A query appears in a later block. The target is the token immediately after `ANSWER`; it must not be available to the model as a current or future read when its logit is produced.

Two query families are used:

- **Direct binding:** from a prior fact `s --r1--> m`, predict `m`.
- **Two-hop composition:** from prior facts `s --r1--> m` and `m --r2--> t`, predict `t`.

The relation labels describe episode-local edges. Entity assignments are resampled and overlap checks prevent an exact episode mapping from crossing forbidden splits. This prevents a fixed global key/value table from solving the primary domains, while leaving parametric sequence heuristics possible and measurable through the controls.

### 5.2 Vocabulary and tokenization

The planned generator uses integer tokens only and no external tokenizer:

| IDs | Class | Members |
|---:|---|---|
| `0..9` | structural | `BOS`, `FACT`, `QUERY1`, `QUERY2`, `ANSWER`, `SEP`, `EOS`, `FILL0`, `FILL1`, `FILL2` |
| `10..17` | relation labels | `R0..R7` |
| `18..65` | entity labels | `E0..E47` |

`vocab_size = 66`. Token meanings and IDs are immutable after dataset manifests are hashed. No natural-language preprocessing, subword model or hidden prompt text is permitted.

### 5.3 Absolute sequence layout and causal clock

`B_route = 8` and every episode is exactly 24 tokens, forming three absolute routing blocks:

```text
positions  0.. 7, source block 0:
  [BOS, FACT, s, r1, m, FACT, d2, rd2]

positions  8..15, source block 1:
  [FACT, m, r2, t, FACT, d0, rd0, d1]

positions 16..23, two-hop query block:
  [QUERY2, s, r1, r2, ANSWER, t, EOS, FILL(template_id)]
```

For a direct query, positions `16..23` are:

```text
[QUERY1, s, r1, ANSWER, m, EOS, FILL1, FILL(template_id)]
```

The scored answer logit is the output at the `ANSWER` position and predicts the following entity token. The teacher-forced target token itself may enter computation only at its own position and later. It must not influence its preceding answer logit, route query, KIA snapshot, graph cue, delta read/write, scan state or loss input.

At the start of each routing block, the KIA snapshot contains only atomically published exact records from completed earlier blocks. Source block 0 is published after position 7; source block 1 after position 15. The current query block is not published until after position 23 and is invisible to every read inside that block. Publication uses the final causal D=2 representation, as frozen by the integration contract.

The ordinary next-token cross-entropy remains the training objective over all 23 next-token transitions. The preregistered primary metric uses only the answer transition. No auxiliary relation loss, graph supervision, contrastive objective or answer-only training loss may be added.

### 5.4 Templates and shortcut controls

The generator shall provide balanced, manifest-listed templates that vary:

- which completed source block contains the first versus second chain fact;
- distractor entity/relation identities;
- distractor fact position;
- direct versus composition query family where allowed by the split;
- the final filler token used to encode a template ID that is statistically independent of the answer.

Controls are mandatory:

- target entity frequency is uniform within each evaluation domain up to one count;
- relation labels and allowed ordered relation pairs are frequency-balanced;
- answer position, sequence length and block boundaries are identical across arms;
- source fact order is balanced and shared across paired arms;
- distractor count and marginal token counts are matched across splits where feasible and deviations are reported;
- a template-only and position/frequency baseline must be evaluated from dataset fields without training a new neural architecture;
- mutual-information audits must check target association with template ID, source order, absolute position, distractor relation and episode index;
- exact target/entity mappings and canonical episode signatures must be disjoint where the split requires it.

If a non-relational metadata field predicts primary answers above chance beyond the registered sampling tolerance, the dataset is invalid and execution stops.

## 6. Split and provenance contract

### 6.1 Split semantics

- `train`: direct queries and two-hop queries using only registered training ordered relation pairs.
- `memorization`: exact canonical training episodes; diagnostic only.
- `seen_composition`: new entity bindings and new canonical episodes using ordered relation pairs allowed in training.
- `unseen_binding`: exactly 256 new canonical direct episodes and 256 new canonical two-hop episodes, with no source triple or answer binding duplicated from training; composition pairs are training-allowed. Its primary accuracy is the number correct across all 512 episodes divided by 512, so the two query families have equal aggregate weight. Family-specific accuracies are secondary diagnostics.
- `heldout_composition`: new bindings using ordered relation pairs excluded from all training composition queries. Each constituent relation label must occur in training, including in other compositions and direct facts.

The ordered-pair partition shall be generated once from the manifest seed, checked for balanced appearances of each individual relation, and then frozen. Reversing a pair produces a different pair.

### 6.2 Fixed topology limitation

The implemented MREH graph has constructor-fixed nodes and edges. Changing node/edge topology at evaluation would be an architecture/configuration change and would confound this experiment. Therefore `heldout_composition` tests a held-out symbolic relation composition on the same fixed computational graph; it does **not** test unseen graph topology. Any report using “held-out structure” must expand it to “held-out relational composition under fixed graph topology.”

Whether a later architecture can represent and test truly unseen graph topology is an open research question outside G0 and requires a separate contract.

### 6.3 Semantic overlap keys

Semantic overlap checks shall use the following normalized integer tuples, independently of provenance hashes:

- `fact_triple_key = (subject_entity_id, relation_id, object_entity_id)`; direction is significant;
- `direct_answer_binding_key = ("direct", s, r1, m)`;
- `composition_answer_binding_key = ("composition", s, r1, r2, t)`;
- `canonical_episode_signature = (query_family, s, ordered_query_relations, answer_entity, sorted(source_fact_triple_keys))`, where the fact-triple keys include chain and distractor facts and are lexicographically sorted so source-block or within-block ordering cannot disguise a semantic duplicate.

The keys exclude split name, dataset/run seed, episode ID, block ID, template ID, source position and every hash/provenance field. They are serialized as compact UTF-8 JSON arrays of decimal integers plus the literal query-family string.

The required overlap matrix is:

- `memorization` is an intentional exact subset of `train` and must match its selected training signatures and labels;
- `seen_composition`, `unseen_binding` and `heldout_composition` are each disjoint from `train` and from one another on canonical episode signatures, answer-binding keys and fact-triple keys;
- provenance hashes are used to verify immutable bytes and origin, never as a substitute for semantic disjointness.

### 6.4 Identifiers and hashes

Every generated item shall include:

- `generator_version` and source commit;
- `split`, `dataset_seed`, paired run seed and `episode_id`;
- `template_id`, query family and ordered relation pair;
- canonical source triples and canonical episode signature;
- absolute token IDs and answer position;
- source block IDs compatible with KIA session/chunk records;
- SHA-256 of the canonical token serialization and metadata;
- split-manifest SHA-256 and full-dataset manifest SHA-256.

Canonical hashing shall specify UTF-8, sorted JSON keys, no insignificant whitespace and decimal integer arrays. The implementation must test that regenerating with the same version and seed reproduces every hash, and that no prohibited signature or binding crosses splits.

Planned sizes are fixed in the experiment card. No item may be regenerated selectively after outcomes are observed.

## 7. Model and optimization invariants

- D=2 stage order, dendritic operator, read-before-write delta memory, full 2x2 scan and KIA causal clock remain frozen.
- Each optimizer step starts from a fresh session-local KIA store, zero fast memories and zero scan states; no state crosses episodes or optimizer steps.
- One optimizer step processes a complete 24-token episode batch. Parameters and encoder version are fixed during every episode.
- Publication occurs only after a complete absolute routing block; exact records and encoder versions must validate.
- MREH initializes from the final causal D=2 hidden state and uses the existing fixed finite-round synchronous reference.
- MREH has no hidden feedback into routing, keys, delta writes, scans or KIA metadata.
- Top-K selection remains discrete. Gradients through selected scores are allowed only as already defined by v1.4.1; no global differentiability claim is permitted.
- Initialization, batch order, data, optimizer budget and evaluation calls are paired by seed across arms.
- Arm construction must start from one stored initialization state per seed. Only the registered `P_rel=0` or edge-weight-zero transformation may differ.
- No hyperparameter may be tuned from primary evaluation results. Any change requires a new versioned preregistration and new untouched evaluation manifests.

## 8. Statistical analysis contract

### 8.1 Experimental unit and seed staging

The paired model/data seed bundle is the inferential unit. Episode-level predictions within a seed are not independent replicates for the mechanism claim.

Ten seed bundles are preregistered:

```text
101, 211, 307, 401, 503, 601, 701, 809, 907, 1009
```

The first five form an implementation and variance stage. Five seeds alone are not considered adequate for a positive mechanism claim: small-sample confidence bounds are unstable and one run can dominate the mean. If no correctness stop condition is triggered, the remaining five must be run without changing the contract, giving ten paired seeds for confirmatory classification. The first-stage outcomes must remain visible and cannot be discarded.

### 8.2 Primary estimands and inference

For each of the four registered contrasts (A–B and A–C in each primary domain), report:

- every paired seed accuracy and paired difference;
- mean, median and standard deviation of paired differences;
- a two-sided 95% paired percentile-bootstrap confidence interval with 10,000 resamples using the registered analysis seed;
- an exact two-sided paired sign-flip randomization p-value over seed differences;
- Holm correction across the four primary p-values at family-wise `alpha = 0.05`.

The procedures are fixed as follows:

1. Convert each seed/domain/arm accuracy to its integer number correct out of 512. A paired difference is the A count minus the control count.
2. For the bootstrap, initialize NumPy `Generator(PCG64(314159))` once and generate a `(10000, 10)` matrix of seed indices uniformly with replacement from `0..9`, in the fixed contrast order A–B/unseen, A–C/unseen, A–B/held-out, A–C/held-out. Compute the mean proportional paired difference for each row. The interval is the 2.5th and 97.5th percentiles using NumPy's `method="linear"`. This is a percentile interval; no basic, studentized or BCa transformation is used.
3. For the exact sign-flip test, use the integer paired count differences and the absolute sum as the statistic (equivalent to the absolute mean because all domains contain 512 episodes). Enumerate all `2^10` sign assignments. The two-sided p-value is the number of assignments whose absolute signed sum is greater than or equal to the observed absolute sum, divided by `2^10`. Equality is included; zero differences retain both sign assignments. No randomization or floating tolerance is used.
4. For Holm adjustment, sort the four raw p-values ascending, breaking exact ties by the fixed contrast order above. Set each ordered adjusted p-value to the running maximum of `(4-rank+1) * p`, capped at one, and map it back to its contrast. The registered test uses strict `adjusted p < 0.05`.

The bootstrap interval describes uncertainty but the exact sign-flip test supplies the registered small-sample p-value. Episode-level bootstrap intervals may be reported only as secondary measurement precision and must not replace seed-level inference.

### 8.3 Positive evidence rule

Evidence supporting the registered MREH benefit requires **all four** contrasts to satisfy:

1. mean paired accuracy difference `>= 0.10`;
2. two-sided 95% paired seed-bootstrap interval lower bound `> 0`;
3. Holm-adjusted exact sign-flip `p < 0.05`;
4. the correctness and interpretability gates in Section 9 pass.

This is deliberately stringent and conjunctive. A benefit on memorization or only one control does not satisfy it.

### 8.4 Outcome classifications

- **Correctness pass:** all implementation, causality, provenance and budget checks pass. This says the experiment is validly executed, not that the mechanism helps.
- **Evidence supporting the preregistered benefit:** the positive evidence rule passes.
- **Inconclusive:** correctness passes but at least one positive-evidence condition fails, while its 95% interval still includes effects both below and at/above 10 percentage points, or control convergence makes the comparison uninterpretable.
- **Evidence against a 10-point benefit for a contrast:** that contrast's two-sided 95% interval upper bound is below `0.10`.
- **Evidence of harm for a contrast:** its mean paired accuracy difference is below zero, its two-sided 95% paired percentile-bootstrap interval upper bound is below zero, and its Holm-adjusted exact two-sided sign-flip p-value is strictly below `0.05`.

Failure to support H1/H2 is not automatically evidence that MREH can never help. Conclusions are limited to this implementation, task family, budget and registered graph.

## 9. Correctness and interpretability gates

Before scientific classification, all of the following must pass:

- the complete repository test suite on the experiment commit;
- new dataset determinism, split-disjointness, hash and template-balance tests;
- new end-to-end prefix-invariance tests at the answer logit;
- KIA current-block invisibility and exact-record validation for generated episodes;
- arm tests proving A, B and C differ only by the registered transformations;
- B tests proving graph output cannot influence logits;
- C tests proving relation energy and relation gradients are zero while legitimate cue paths remain;
- ordinary and chunkwise integrated references agree within registered tolerances;
- no non-finite model state, loss, gradient or parameter;
- all arms complete the same fixed steps, batches and evaluations;
- every manifest and result artifact hash matches its preregistered identity;
- no item or label from `seen_composition`, `unseen_binding` or `heldout_composition` is used for training, early stopping, model selection or tuning. The explicitly registered `memorization` diagnostic is exempt because it is an exact training subset; it may be evaluated only for the prespecified fit diagnostic and may not select a checkpoint or alter the run.

Interpretation additionally requires, separately for every one of the ten paired seeds, every arm to reach at least `0.90` memorization accuracy and the within-seed maximum pairwise arm difference to be no greater than `0.05`. These thresholds are not correctness conditions and do not stop Stage 2. If this interpretability gate fails while correctness passes, the mechanism outcome is `inconclusive due to unequal/insufficient fit`; training may not be extended post hoc.

## 10. Stop conditions

Execution must stop, preserve artifacts and report a failed correctness gate if any of the following occurs:

- future-token leakage or prefix-invariance failure;
- query-block publication before the block is complete;
- corrupt/missing exact records, mixed store versions or stale encoder metadata;
- split overlap, duplicate forbidden signatures or a manifest/hash mismatch;
- a structural shortcut exceeds the registered dataset audit tolerance;
- any frozen equation or model order differs from the reviewed implementation;
- an arm mutation changes anything beyond its registered ablation;
- a parameter update occurs inside an episode/session;
- a non-finite value occurs;
- a required test fails;
- a seed/arm is omitted, rerun selectively or replaced after outcomes are visible;
- the fixed compute budget is exceeded or early stopping is used.

A stopped run is not silently repaired. The cause and partial results must be reported, and any correction requires a new contract version, new untouched manifests and renewed authorization.

## 11. Required future implementation artifacts

Future implementation is not authorized by this draft. If separately authorized after independent review, it must add only experiment-support code and shall provide:

1. a versioned deterministic generator with canonical serialization;
2. committed manifest summaries and externally reproducible hash files, without committing large transient tensors;
3. A/B/C arm constructors and invariant tests;
4. a runner that records commit, dirty state, Python/PyTorch versions, device, dtype, seeds, parameter accounting, budgets and failures;
5. a causal trace audit for at least one episode per template and split;
6. a paired analysis script implementing exactly Section 8;
7. machine-readable per-episode predictions and per-seed summaries;
8. a timestamped result report that keeps planned fields separate from actual values;
9. an explicit statement that G1 and performance optimization remain unauthorized.

No new energy, loss, selector, graph topology, persistent store tier, training algorithm, GPU optimization or architectural feedback path may be added under this contract.

## 12. Open questions requiring independent review

The following are intentionally unresolved and block experiment implementation until a reviewer accepts the proposed treatment or this draft is amended:

1. **Representational alignment:** the implemented fixed root/part graph is not a dynamic symbolic knowledge graph. Review must confirm that the proposed two-hop task is a fair test of its late-fusion relation mechanism rather than an unsupported semantic interpretation of nodes.
2. **Compute feasibility:** the float64 CPU budget in the experiment card needs a dry-run time estimate using generated dummy data only; no outcome-bearing evaluation data may be inspected.
3. **Shortcut audit tolerance:** an exact finite-sample threshold for metadata-only accuracy and mutual information must be fixed in the experiment card before manifests are generated.
4. **Effective-capacity asymmetry:** B and C have fewer active gradient paths. This is transparent but not eliminated. A future capacity-matched control would require a new reviewed mechanism and is not authorized here.
5. **Ten-seed precision:** ten paired seeds improve on five but may still yield broad intervals. The contract reports interval width and permits an `inconclusive` result; it does not add seeds after inspecting effect direction.

## 13. Authorization state

This is a documentation-only draft. It does not authorize dataset generation, experiment code, model training, evaluation, G1 work or performance optimization.

**Current decision: NO-GO for experiment implementation or execution pending independent scientific review and resolution of Section 12.**
