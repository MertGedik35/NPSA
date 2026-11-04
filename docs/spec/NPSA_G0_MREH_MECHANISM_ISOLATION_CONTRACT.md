# NPSA G0-MREH Mechanism-Isolation Research Contract

> **DRAFT — Pending independent scientific review. No experiment execution authorized.**

Contract version: `0.1.3-draft`<br>
Contract date: 2026-11-04<br>
Repository baseline: `ff84fad16678786ba4348aa0dff40c2a33e1babe` (`main`)<br>
Scope: preregistration and runner-execution contract for a future G0 experiment; this amendment authorizes no implementation or execution.

Version `0.1.1-draft` is a provenance-identity erratum to `0.1-draft`.
It separates immutable dataset identity from paired-run/result provenance so the
same dataset manifest is used by every registered seed and arm, and defines an
acyclic child-to-parent hash hierarchy. It changes no hypothesis, data
distribution, episode layout, model arm, training budget, statistical
procedure, acceptance threshold or architecture.

Version `0.1.2-draft` adds the binding WP4 runner-execution contract in
Sections 7.3-7.9. It freezes batch sampling, encoder-version timing,
interruption semantics, evaluation reduction, result schemas and the CPU
determinism profile before runner implementation. The batch-sampling choice
can materially change optimization and outcomes; it is a prospective design
decision requiring independent scientific review, not a scientifically neutral
serialization erratum. The other rules close reproducibility and integrity
ambiguities without changing the registered hypotheses, dataset distribution,
model arms, equations, update budget, optimizer, endpoints or statistical
decision rules.

Version `0.1.3-draft` is a prospective statistical-reproducibility erratum. It
freezes the paired-seed descriptive standard deviation as the float64 sample
standard deviation (`ddof=1`) and freezes the exact NumPy bootstrap-index draw,
contrast order and byte-level reference fixtures before any scientific outcome
exists. It changes no hypothesis, inferential unit, contrast, confidence level,
sign-flip test, multiplicity correction, practical-effect threshold,
classification gate, dataset, model arm, training budget or architecture.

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

This asymmetry is accepted for the scoped question because A, B and C are intervention arms on one implemented reference, not capacity-matched competing architectures. A positive result may support only the statement that enabling the complete registered MREH path improved the registered outcomes relative to its two ablations under paired initialization, data and update budgets. It may not be described as a per-parameter advantage, an efficiency advantage, or proof that relation computation rather than additional active capacity is uniquely causal.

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

`BOS` and `SEP` are reserved structural IDs but are not emitted by contract version `0.1`; retaining their IDs avoids an unnecessary vocabulary renumbering before implementation. `FILL0` and `FILL1` identify the two balanced source-layout templates only after the scored target, and `FILL2` is reserved.

### 5.3 Absolute sequence layout and causal clock

`B_route = 8` and every episode is exactly 24 tokens, forming three absolute routing blocks:

A fact record has exactly four tokens:

```text
[FACT, subject_entity, relation, object_entity]
```

There is no partial-fact form. The earlier draft sequence ending in `[FACT, d2, rd2]` was malformed because it omitted the object; it is superseded by the complete layouts below.

Two and only two source-layout templates are allowed. Let

```text
C1 = [FACT, s,  r1,  m]
C2 = [FACT, m,  r2,  t]
D0 = [FACT, d0, rd0, d1]
D1 = [FACT, d2, rd2, d3].
```

Template `T0` uses `[C1, D0]` in source block 0 and `[C2, D1]` in source block 1. Template `T1` reverses both block and within-block roles: `[D1, C2]` in source block 0 and `[D0, C1]` in source block 1. Thus every emitted fact is complete, each episode has exactly two chain facts and two distractor facts, and each chain fact appears equally often in each source block and fact slot.

```text
T0, positions  0.. 7, source block 0:
  [FACT, s,  r1,  m,  FACT, d0, rd0, d1]

T0, positions  8..15, source block 1:
  [FACT, m,  r2,  t,  FACT, d2, rd2, d3]

positions 16..23, two-hop query block:
  [QUERY2, s, r1, r2, ANSWER, t, EOS, FILL(template_id)]
```

`T1` changes only the two source blocks as defined above; its query block is identical for the same query family.

For a direct query, positions `16..23` are:

```text
[QUERY1, s, r1, FILL0, ANSWER, m, EOS, FILL(template_id)]
```

For both query families and every split, `ANSWER` is at absolute position 20 and the scored target is at absolute position 21. The scored answer logit is therefore always the output at position 20 and predicts position 21. The direct-query `FILL0` at position 19 is a fixed structural placeholder and carries no episode information. The teacher-forced target token itself may enter computation only at its own position and later. It must not influence its preceding answer logit, route query, KIA snapshot, graph cue, delta read/write, scan state or loss input.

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
- answer position 20, target position 21, sequence length and block boundaries are identical across query families, domains and arms;
- source fact order is balanced and shared across paired arms;
- every episode has exactly two complete distractor facts and the same structural-token counts for its query family; marginal token counts are matched across splits where feasible and deviations are reported;
- a template-only and position/frequency baseline must be evaluated from dataset fields without training a new neural architecture;
- mutual-information audits must check target association with template ID, source order, absolute position, distractor relation and episode index;
- exact target/entity mappings and canonical episode signatures must be disjoint where the split requires it.

The balance requirements above apply to `train`, `seen_composition`, `unseen_binding` and `heldout_composition`. The `memorization` diagnostic is an intentional exact subset of `train` and is exempt from target-, relation-pair- and template-balance gates. It is selected deterministically by partitioning `train` into direct and two-hop families, sorting each family by its canonical episode SHA-256 bytes ascending, and taking the first 256 from each. Its realized target, relation and template counts must be reported, but they are not scientific endpoints and cannot invalidate an otherwise valid balanced training manifest.

For each primary domain, a deterministic five-fold out-of-fold categorical conditional-mode audit shall be run on the following seven registered feature sets: `template_id`; `query_family`; chain-fact block order; within-block chain-fact slot pattern; ordered distractor-relation pair `(rd0, rd2)`; `floor(episode_id / 64)`; and the joint tuple of the preceding six. Integer episode IDs are assigned before any entities, relations or targets are sampled. Fold assignment is `uint64_be(first_8_bytes(SHA256(UTF8("audit-fold/" + split + "/" + decimal_episode_id)))) mod 5`; it therefore excludes the answer and every semantic field. For each held-out fold, every seen feature value predicts its most frequent training-fold target, ties use the lowest entity ID, and unseen values use the training-fold global mode with the same tie rule.

Each primary domain has 512 answers over 48 nearly balanced entity classes. The binding threshold is chance `1/48` plus two percentage points: at most 20 correct predictions out of 512 (`3.90625%`); 21 correct (`4.1015625%`) fails. The maximum observed out-of-fold correct count across the seven feature sets must be at most 20.

Using NumPy `Generator(PCG64(20261102 + domain_index))`, where `unseen_binding=0` and `heldout_composition=1`, the audit shall also apply 10,000 target-label permutations to each fixed feature set and repeat the complete five-fold predictor. The 95th percentile of permuted correct counts uses `method="higher"` and must be at most 20. For each feature set, plug-in empirical mutual information with natural logarithms is tested with the same permutations using the plus-one p-value `(1 + count(MI_perm >= MI_observed)) / 10001`. Holm adjustment covers all 14 tests (seven feature sets times two domains), with deterministic order by domain then the order above; every adjusted p-value must be at least `0.05`.

Absolute answer/target positions and structural-token counts are asserted separately because they are constant rather than predictive features. Any failure invalidates the manifest and stops outcome-bearing execution. The two-percentage-point margin is an operational anti-shortcut tolerance, not an NPSA mathematical constant or evidence of model quality.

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

### 6.4 Dataset and run identifiers and hashes

Every generated dataset item and its canonical metadata shall include:

- `generator_version` and source commit;
- `split`, `dataset_seed` and `episode_id`;
- `template_id`, query family and ordered relation pair;
- canonical source triples and canonical episode signature;
- absolute token IDs and answer position;
- source block IDs compatible with KIA session/chunk records;
- SHA-256 of the canonical token serialization, metadata and episode payload.

Dataset items, canonical dataset metadata and dataset manifests shall not contain
`paired_run_seed`, model-initialization seed, arm identifier, execution
environment, training configuration, run identifier or result identifier. The
full dataset manifest and every episode and split-manifest byte sequence and
SHA-256 value must be identical for all ten paired seeds and all A/B/C arms.

Run/result provenance shall be stored separately from dataset artifacts and
hashed independently. Each run/result provenance record shall include the
referenced full-dataset manifest SHA-256, `paired_run_seed`, model-initialization
seed, arm identifier, execution environment, training configuration, run
identifier and result identifier. Changing a run seed may change run/result
metadata and its hashes; it must never change an episode, split-manifest or
full-dataset byte sequence or SHA-256 value.

The hash dependency graph is strictly acyclic:

```text
token and metadata payloads -> episode digest
ordered episode digests     -> split-manifest digest
ordered split digests       -> full-dataset-manifest digest
full-dataset digest         -> run-manifest digest
run digest + artifact bytes -> result/checksum-manifest digest
```

An arrow means that the parent payload may contain the already computed child
digest. A child payload shall never contain a parent digest. In particular,
episode records contain neither split-manifest nor full-dataset digests, split
manifests contain no full-dataset digest, and dataset artifacts contain no run
or result digest.

Let `J(x)` be the UTF-8 encoding of JSON value `x` with sorted object keys,
compact separators, no insignificant whitespace, decimal integers and no
trailing LF. JSONL files append exactly one LF to each stored record, but the
dataset identity digests below cover `J(x)` without that record terminator:

- `token_sha256 = SHA256(J(token_ids))`;
- `metadata_sha256 = SHA256(J(dataset_metadata))`, where `dataset_metadata`
  contains no digest field and no run provenance;
- `episode_sha256 = SHA256(J({"metadata": dataset_metadata,
  "token_ids": token_ids}))`; the serialized episode may expose the three
  digests in a sibling `hashes` envelope, but that envelope is outside the
  episode digest payload;
- `split_manifest_sha256 = SHA256(J({"episode_hashes":
  sorted_episode_sha256, "split": split_name}))`; its self-digest is stored
  beside, not inside, that payload;
- `dataset_manifest_sha256 = SHA256(J(dataset_manifest_payload))`, where the
  payload contains the generator version, source commit, dataset seed,
  relation-pair allocation and split descriptors ordered by split name. Each
  split descriptor contains only `split`, `episode_count` and the already
  computed `split_manifest_sha256`. The dataset self-digest is stored outside
  this payload.

Likewise, `run_manifest_sha256 = SHA256(J(run_manifest_payload))`. The run
payload contains the referenced `dataset_manifest_sha256`, `paired_run_seed`,
model-initialization seed, arm identifier, execution environment, training
configuration, run identifier and result identifier, but not its own digest.
Its self-digest is stored in an outer envelope or detached sidecar. A result
checksum-manifest payload may contain the run-manifest digest and SHA-256 values
of the exact stored bytes of other result artifacts (including their line
terminators); it shall not contain its own digest. Its self-digest is likewise
stored outside its hashed payload, and the checksum manifest shall not list its
own envelope or sidecar as a child artifact.

The implementation must test that regenerating a dataset with the same
generator version and dataset seed reproduces every dataset byte and hash, that
all registered run seeds and arms reference the same dataset-manifest identity,
that changing run provenance changes no dataset digest, and that no prohibited
signature or binding crosses splits.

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

### 7.1 Fixed-graph representational decision

The fixed `root, part_a, part_b` MREH graph is accepted for this scoped ablation because the experiment does not assign symbolic entities to graph nodes or relation-token identities to particular MREH edges. The token facts define a causal behavioral task; the fixed graph remains the implemented latent relation-computation module. A/B/C therefore test whether enabling its complete relation-energy and late-fusion path improves that task relative to registered interventions.

This alignment supports only a mechanism-contribution claim within the existing fixed graph. It does not test whether the graph explicitly represents the symbolic triples, whether its nodes recover human-interpretable entities, or whether NPSA generalizes to unseen graph topology. Those claims remain outside scope and require architecture changes and a separate contract.

### 7.2 CPU float64 execution preflight

CPU float64 feasibility is an operational execution gate, not a scientific hypothesis and not a reason to change an observed result. After separately authorized experiment-support implementation, but before any outcome-bearing manifest is generated, the exact final runner shall be timed with non-outcome-bearing shape-only dummy token tensors at batch 8 and length 24, one CPU thread, float64 and the registered A/B/C configurations.

For each arm, run five untimed warm-up update steps and 20 timed forward/backward/update steps. Also time two complete dummy evaluation passes for each of the four 512-episode evaluation shapes and use their median. Let `u_a` be the median timed update seconds and `e_a,d` the median full-domain evaluation seconds. The conservative serial projection is

```text
projected_seconds = 1.25 * 10 * sum_over_arms(
    600 * u_a + 7 * sum_over_four_domains(e_a,d)
).
```

The factor `10` is the registered seed count, `7` is initialization plus six evaluation checkpoints, and `1.25` is fixed overhead. Preflight passes only if projected time is at most 259,200 seconds (72 hours), peak process RSS is at most 16 GiB, and projected result artifacts are at most 20 GiB. The thresholds are project-operational ceilings, not scientific acceptance criteria. Failure keeps outcome-bearing execution at NO-GO; it requires a revised, independently reviewed card and cannot be repaired by inspecting labels, shortening a live run, GPU optimization or changing mathematics.

The same registered one-thread CPU float64 determinism profile in Section 7.8
applies to both preflight and any later scientific execution. WP4 support code
may be reviewed and merged after its synthetic software-correctness tests pass;
the preflight is a later, separately authorized execution gate. A successful
preflight is mandatory before outcome-bearing manifest generation or execution,
but it is not an acceptance condition for merging support code and has not yet
been performed.

### 7.3 Paired batch-index stream

This section prospectively freezes a scientifically consequential sampling
choice. With-replacement sampling would give non-uniform realized exposure
counts, while shuffled without-replacement epochs constrain exposure imbalance
to at most one. Either can change gradients and outcomes even with the same
4,800-example budget. Version `0.1.2-draft` chooses shuffled
without-replacement epochs because it gives every fixed training episode two
exposures before any episode receives a third and avoids an uncontrolled
per-seed exposure-count confound. Independent review must explicitly accept
this choice before the amendment can be merged.

For paired run seed `s`, define

```text
batch_seed(s) = uint64_be(first_8_bytes(
  SHA256(UTF8("npsa/g0-mreh/wp4/batch-stream/v1/" + decimal(s)))
)).
```

The batch generator is a dedicated NumPy `PCG64(batch_seed(s))` bit generator.
It is never used for model initialization, evaluation, dataset generation,
analysis or any other operation. Model initialization remains the reviewed WP3
Torch CPU initialization using the paired seed itself. Evaluation consumes no
RNG state.

The canonical training population is the 2,048 `train` episodes sorted by
ascending integer `episode_id`; IDs must be unique and exactly `0..2047`.
Schedule indices are zero-based ordinals into this ordering, represented as
JSON decimal integers in `[0, 2047]`.

Each epoch starts with `[0, 1, ..., 2047]` and is shuffled by the following
fully specified Fisher-Yates algorithm. For `i = 2047, 2046, ..., 1`, let
`m = i + 1` and `limit = 2^64 - (2^64 mod m)`. Draw unsigned 64-bit values
from `PCG64.random_raw()` until `x < limit`; set `j = x mod m` and swap
positions `i` and `j`. Rejection draws consume the same dedicated stream. A
fresh permutation is produced for every epoch without re-seeding.

Concatenate epoch permutations and take the first 4,800 indices. Reshape in
row-major order to exactly `(600, 8)`. Selection is without replacement inside
an epoch and may repeat only in a later epoch. Because 2,048 is divisible by
eight, epoch boundaries occur after batches 256 and 512; no registered batch
crosses an epoch boundary. The third epoch is intentionally truncated after
704 indices (88 complete batches). There is no incomplete batch.

The canonical schedule payload is

```text
{
  "algorithm": "pcg64-fisher-yates-without-replacement-v1",
  "batch_size": 8,
  "batches": [[eight decimal indices], ... exactly 600 rows],
  "paired_run_seed": s,
  "schema": "npsa-g0-mreh-batch-schedule-v1",
  "train_episode_count": 2048
}
```

and `batch_schedule_sha256 = SHA256(J(payload))`, where `J` is Section 6.4
canonical JSON without a trailing LF. The serialized schedule envelope adds
the digest as a sibling field outside the hashed payload. A/B/C for seed `s`
must reference the same payload bytes and digest and consume every row in the
same order. Different registered seeds must have different derived seeds and
schedules; equality is a stop failure. The implementation must test the raw
PCG64 rejection sampler against fixed hand-computed fixtures and must not call
`Generator.permutation`, whose implementation is not the normative algorithm.

### 7.4 Encoder-version identity and clock

The encoder version identifies one arm's exact parameter state after a
completed number of optimizer updates. For seed `s`, arm `a` and completed
update count `u` in `0..600`, define

```text
encoder_version =
  "g0-mreh-iso/encoder-v1/seed-" + decimal(s) +
  "/arm-" + a +
  "/step-" + zero_padded_decimal(u, 3) +
  "/state-" + model_state_sha256
```

where `model_state_sha256` is the WP3 canonical state fingerprint computed
after exactly `u` completed updates. Initialization evaluation and the first
training batch use `u=000`. Training batch `u+1` uses the version for state
`u` for all eight complete episodes and all three causal routing blocks.
Backward and Adam update occur only after all episodes in that batch complete
and every session/store is closed. Only after the successful atomic update and
finite-parameter check is state `u+1` fingerprinted and its version created.
Evaluation at steps 100, 200, 300, 400, 500 and 600 uses the corresponding
post-update version.

The version is arm- and seed-specific even when parameter bytes happen to
match another arm. Each episode receives a fresh KIA store bound to exactly its
expected version. Snapshot creation, exact-record reads and publication must
reject a different version. Before an update, all batch stores must be closed
and rendered unreachable; after an update, a test attempt to validate a saved
old-version snapshot against the new expected version must fail. Parameter
fingerprints taken immediately before and after each episode forward must
match; only the single post-batch Adam update may change them. No update may
occur inside an episode or between routing blocks.

### 7.5 Interruption, checkpoint and restart policy

There is no same-run resume. Checkpoints are immutable diagnostic artifacts,
not restart-capable snapshots. No model, optimizer, RNG or log state may be
restored to continue a stopped run. Only the complete step-600 checkpoint is a
valid scientific endpoint; partial or scheduled-evaluation states cannot be
selected or substituted.

Every execution uses an externally reviewed
`execution_authorization_sha256`. Together with the immutable run-key fields in
Section 7.7 it yields one run ID. A path or ID that already exists is never
overwritten. A scientific correctness failure produces terminal status
`failed_correctness`; an external process, host, power or storage interruption
with no detected invariant violation produces terminal status
`interrupted_infrastructure`. Both preserve the original evidence, prohibit
same-ID continuation and prevent partial results from entering comparisons.

A correctness failure requires a new versioned card/contract as applicable,
independent review, untouched manifests and a new execution authorization. An
infrastructure interruption does not by itself change the scientific design,
but any restart requires a new explicit restart authorization and a new
authorization digest, and must restart the entire 30-run A/B/C × ten-seed run
set from initialization. Selectively restarting one seed or arm is prohibited.
The interrupted attempt remains visible and must be referenced by the new
authorization. Outcomes from the interrupted attempt may not be used to decide
whether to restart or alter configuration.

Canonical run artifacts are published only at these boundaries:

1. validated immutable environment, arm, schedule and run manifests;
2. terminal successful run bundle after step 600 and all evaluations;
3. terminal failure/interruption bundle.

Files are written under a unique staging directory on the same filesystem,
closed and flushed, validated and hashed, then published by atomic rename.
Incomplete `.partial` files and staging directories are never canonical
children of a checksum manifest. After a crash they are moved without editing
to a quarantine path keyed by run ID and an exact-byte inventory; they are not
parsed as successful artifacts. The result/checksum manifest is always
published last. An absent final manifest means the result is incomplete.

### 7.6 Evaluation order and numerical reduction

Evaluation checkpoints are exactly completed-update counts
`0, 100, 200, 300, 400, 500, 600`. At every checkpoint, domains are evaluated
in this fixed order:

```text
memorization, seen_composition, unseen_binding, heldout_composition
```

Each domain contains 512 episodes sorted by ascending integer `episode_id`;
`memorization` uses the original train `episode_id`. Evaluation batch size is
exactly eight, producing 64 batches per domain without padding or a partial
batch. Within a batch, episode order is the domain order. A/B/C use identical
calls and ordering. Every episode has an independent session ID, KIA store,
zero fast memories and zero scan states. Evaluation executes with no parameter
or optimizer update and must leave model parameters, optimizer state, batch
stream position and Python/NumPy/Torch RNG states byte-identical.

Training loss is exactly

```text
cross_entropy(
  logits[:, 0:23, :].reshape(8*23, 66),
  token_ids[:, 1:24].reshape(8*23),
  reduction="mean"
)
```

in CPU float64. There is no ignore index, padding, class weight, label
smoothing or auxiliary loss. The mean covers all 184 transitions equally.
Answer-only loss is never used for training.

For evaluation, compute unreduced negative log likelihood for all 23
transitions and the answer transition `(logit position 20, target position
21)`. Within each episode, add token losses in position order `0..22` using
CPU float64 additions. Aggregate episode totals by ascending `episode_id` using
Python `math.fsum` over finite Python floats. Divide once by `512*23` for
full-transition mean and once by `512` for answer-loss mean. Perplexity is not
registered and shall not be inferred into the primary result schema.

Accuracy is accumulated only as an integer count. Prediction is
`argmax(logits[20])`; an exact tie resolves to the lowest token ID. The label
must be an integer in `0..65`. Any non-finite logit/loss, invalid label or
count outside `0..512` is terminal. Metrics are converted to the canonical
finite float64 hexadecimal representation in Section 7.7 only after the fixed
aggregation completes. Evaluation never advances the encoder version.

### 7.7 Result identities, schemas and hashing

All new runner schemas use the suffix `v1` and the Section 6.4 `J` encoding:
UTF-8, sorted object keys, compact separators, no insignificant whitespace and
no trailing LF. Stored JSON files and every JSONL record append exactly one LF.
Objects reject unknown, missing or duplicate keys. Integers are JSON decimal
integers, booleans are JSON booleans and no JSON numeric float is allowed.
A finite float64 is encoded as the lowercase string returned by Python
`float.hex()` after round-tripping the exact CPU float64 value; non-finite
values are prohibited. Parsers must decode the string, require finiteness and
require re-encoding to reproduce the same string.

Timestamps are forbidden in scientific identity payloads, metrics,
predictions, checkpoints and failure records. Optional operational UTC
timestamps may appear only in `operational_timestamps.json` using canonical
`YYYY-MM-DDTHH:MM:SS.ffffffZ`; they do not enter run/result ID derivation but,
if present, their exact file bytes are included in the result checksum.

#### 7.7.1 Identities

Let `environment_sha256`, `arm_manifest_sha256` and
`batch_schedule_sha256` be digests of their hash-free canonical payloads.
Before model or arm construction, define the arm-independent study key

```text
{
  "contract_version": "0.1.3-draft",
  "dataset_manifest_sha256": lowercase_sha256,
  "execution_authorization_sha256": lowercase_sha256,
  "experiment_commit": lowercase_40_hex_git_sha,
  "schema": "npsa-g0-mreh-study-key-v1"
}
```

and `study_id = "g0-mreh-iso/study-v1/" + SHA256(J(study_key_payload))`.
This identity exists before environment validation or arm selection and binds
all success, failure and interruption evidence for one authorized study
attempt.

Define the exact run-key payload:

```text
{
  "arm": "A" | "B" | "C",
  "arm_manifest_sha256": lowercase_sha256,
  "batch_schedule_sha256": lowercase_sha256,
  "contract_version": "0.1.3-draft",
  "dataset_manifest_sha256": lowercase_sha256,
  "environment_sha256": lowercase_sha256,
  "execution_authorization_sha256": lowercase_sha256,
  "experiment_commit": lowercase_40_hex_git_sha,
  "model_initialization_seed": registered_integer_seed,
  "paired_run_seed": same_registered_integer_seed,
  "schema": "npsa-g0-mreh-run-key-v1",
  "study_id": study_id
}
```

`run_id = "g0-mreh-iso/run-v1/" + SHA256(J(run_key_payload))`.
`result_id = "g0-mreh-iso/result-v1/" +
SHA256(J({"run_id": run_id, "schema":
"npsa-g0-mreh-result-id-v1"}))`. These are identifiers, not artifact
digests. A new execution authorization necessarily creates new IDs. The
existing WP1 `run_manifest_sha256` continues to cover its hash-free payload,
which contains these IDs and references the immutable dataset digest.

#### 7.7.2 Required artifacts and fields

| Artifact / schema | Required payload fields and ordering | Forbidden content |
|---|---|---|
| `environment.json`, `npsa-g0-mreh-environment-v1` | schema; clean experiment commit; OS name/version; Python, PyTorch and NumPy exact versions/builds; CPU vendor/model/architecture/feature string; BLAS/OpenMP/backend versions; device=`cpu`; dtype=`torch.float64`; thread environment; deterministic flags; locale and timezone; `environment_sha256` sibling | seed, arm, dataset items, results, timestamps |
| `arm_manifest.json`, `npsa-g0-mreh-arm-manifest-v1` | schema; WP3 implementation commit; ordered arms `A,B,C`; registered graph/config; optimizer config; per-seed pre/post state and configuration SHA-256; capacity categories; `arm_manifest_sha256` sibling | outcomes, dataset records, timestamps |
| `batch_schedule.json`, `npsa-g0-mreh-batch-schedule-v1` | Section 7.3 hash-free payload plus sibling `batch_schedule_sha256`; one shared file per seed | arm ID, labels, losses, outcomes, timestamps |
| `run_manifest.json`, existing `npsa-g0-mreh-isolation-run-manifest-v1` | exactly the existing WP1 fields; `execution_environment` contains study/environment/authorization/source identities; `training_configuration` contains contract version, schedule/arm digests, optimizer constants, batch 8, steps 600, evaluation steps and domain order; existing sibling self-digest | dataset records, outcome metrics, timestamps, its digest inside its hashed payload |
| `metrics.jsonl`, `npsa-g0-mreh-metrics-v1` records | first `evaluation` records for step 0 in domain order; then for each step one `train_step` record followed at registered checkpoints by four `evaluation` records; final one `terminal` record. Every record has schema, run/result IDs, seed, arm, record type and monotone ordinal. `train_step`: step `1..600`, batch-row SHA-256, encoder versions before/after, full-loss hex, finite flags, logical KIA bytes. `evaluation`: step, domain, encoder version, episode count 512, integer correct count, full-loss hex, answer-loss hex, logical KIA bytes. `terminal`: step 600, status=`completed`, checkpoint digest | token arrays, per-episode predictions, timestamps, NaN/Inf, duplicate/out-of-order records |
| `predictions/<split>.jsonl`, `npsa-g0-mreh-prediction-v1` | records ordered by evaluation step then ascending episode ID; schema, run/result IDs, step, split, episode ID and episode SHA-256, encoder version, integer target/prediction in `0..65`, correct boolean, answer-loss hex and position-ordered 23-transition loss-total hex | logits, training labels from another split, timestamps, non-finite values |
| `checkpoint/metadata.json`, `npsa-g0-mreh-checkpoint-v1` | run/result IDs; seed; arm; completed step exactly 600; encoder version; model/config/optimizer fingerprints; ordered tensor descriptors `(name, role, dtype, shape, byte_count, relative_path, sha256)`; metadata self-digest as sibling | executable code, pickle, arbitrary object types, timestamps, non-step-600 endpoint |
| `failures.jsonl`, `npsa-g0-mreh-failure-v1` | zero bytes on success; otherwise exactly one canonical record with study ID, nullable run/result IDs, failure kind, stage, seed/arm or null before arm selection, last completed step `0..600`, exception type/message, last valid manifest/state/log digests, quarantine inventory digest and terminal=true | traceback source text, outcome-based restart decision, timestamps, more than one terminal record |
| per-run `checksum_manifest.json`, existing `npsa-g0-mreh-isolation-checksum-manifest-v1` | run-manifest digest and child artifact paths/digests sorted by normalized POSIX path; sibling self-digest | itself, its sidecar/envelope, run-manifest envelope, absolute or parent paths |
| top-level `result_manifest.json`, `npsa-g0-mreh-result-manifest-v1` | schema and study ID; dataset digest; nullable environment/arm digests for early terminal failure; available ordered seed/schedule-digest descriptors; study status (`completed`, `failed_correctness` or `interrupted_infrastructure`); run entries ordered by registered seed then arm `A,B,C`, each containing run ID, result ID, status and per-run checksum digest; ordered missing planned `(seed, arm)` entries; top-level failure digest; sibling self-digest. Success requires non-null environment/arm digests, all ten schedules, exactly 30 run entries and an empty missing list; terminal failure lists every available artifact, every started run and every unstarted planned run without inventing digests | its own digest in hashed payload, raw predictions, timestamps |

The table uses the following exact nested payload definitions. No listed
object permits additional keys.

- The hash-free environment payload has exactly `schema`,
  `experiment_commit`, `git_dirty`, `os`, `python`, `torch`, `numpy`, `cpu`,
  `backends` and `runtime`. `git_dirty` must be false. `os` has `name`,
  `version`, `machine`; `python` has `implementation`, `version`,
  `executable_sha256`; `torch` and `numpy` each have `version`, `build` and
  `config_sha256`; `cpu` has `vendor`, `model`, `architecture` and a sorted
  unique string list `features`; `backends` has string values `blas`, `mkl`,
  `openmp`, `onednn`, using the literal `not-present` when absent. `runtime`
  has exactly `device`, `dtype`, `intraop_threads`, `interop_threads`,
  `deterministic_algorithms`, `deterministic_debug_mode`, `environment`,
  `locale` and `timezone`. Its `environment` has exactly the five Section 7.8
  thread/hash variables and their string values. Empty provenance strings are
  prohibited.
- The hash-free arm payload has exactly `schema`, `wp3_commit`,
  `registered_model_configuration`, `registered_optimizer_configuration`,
  `arms` and `paired_seeds`. `arms` is a three-element list in A/B/C order;
  each object has exactly `arm`, `intervention`, `graph_nodes`, `graph_edges`,
  `stored_parameters`, `trainable_parameters`, `optimizer_parameters` and
  `forward_exercised_parameters`. `paired_seeds` follows the ten registered
  seed order; each object has exactly `seed` and `fingerprints`, whose A/B/C
  entries contain only `pre_state_sha256`, `pre_configuration_sha256`,
  `post_state_sha256`, `post_configuration_sha256`. Counts are non-negative
  decimal integers and every digest/commit is validated.
- Existing WP1 `run_manifest.json` retains exactly `arm_id`,
  `dataset_manifest_sha256`, `execution_environment`,
  `model_initialization_seed`, `paired_run_seed`, `result_id`, `run_id`,
  `run_manifest_schema`, `run_manifest_sha256`, `training_configuration`.
  `execution_environment` has exactly `study_id`, `environment_sha256`,
  `execution_authorization_sha256`, `experiment_commit`.
  `training_configuration` has exactly `contract_version`,
  `arm_manifest_sha256`, `batch_schedule_sha256`, `optimizer`, `batch_size`,
  `update_steps`, `evaluation_steps`, `evaluation_domains`, `loss`, `device`,
  `dtype`. `optimizer` has the exact reviewed WP3 Adam options; float values
  are float64-hex strings, not JSON floats.
- Every metrics record has the common keys `schema`, `run_id`, `result_id`,
  `paired_run_seed`, `arm`, `ordinal`, `record_type`. Ordinals are contiguous
  `0..628`. A `train_step` record adds exactly `step`, `batch_row_sha256`,
  `encoder_version_before`, `encoder_version_after`, `full_loss_hex`,
  `states_finite`, `loss_finite`, `gradients_finite`, `parameters_finite`,
  `logical_kia_access_bytes`; step is `1..600`, bytes are non-negative and all
  finite flags must be true. An `evaluation` record adds exactly `step`,
  `domain`, `encoder_version`, `episode_count`, `correct_count`,
  `full_loss_hex`, `answer_loss_hex`, `logical_kia_access_bytes`; step is one
  of the seven registered checkpoints, episode count is 512 and correct count
  is `0..512`. A `terminal` record adds exactly `step`, `status`,
  `checkpoint_sha256`, with step 600 and status `completed`. The success file
  therefore has exactly 629 lines: four step-0 evaluations, 600 train records,
  24 later evaluations and one terminal record.
- Every prediction record has exactly `schema`, `run_id`, `result_id`, `step`,
  `split`, `episode_id`, `episode_sha256`, `encoder_version`, `target`,
  `prediction`, `correct`, `answer_loss_hex`,
  `full_transition_loss_total_hex`. The latter is the finite CPU float64 sum of
  that episode's 23 position-ordered negative log likelihoods before domain
  division. Each split file has exactly `7*512=3584` records, ordered by
  checkpoint then episode ID. Target and prediction are integers in `0..65`;
  `correct` must equal their equality. Decoding and `math.fsum` over these 512
  totals, followed by division by `512*23`, must reproduce the matching
  metrics `full_loss_hex`; decoded answer losses analogously reproduce
  `answer_loss_hex`.
- The hash-free checkpoint metadata payload has exactly `schema`, `run_id`, `result_id`,
  `paired_run_seed`, `arm`, `completed_step`, `encoder_version`,
  `model_state_sha256`, `model_configuration_sha256`,
  `optimizer_configuration_sha256`, `tensors`. Its stored envelope adds only
  sibling `checkpoint_metadata_sha256`.
  Each tensor descriptor has exactly `name`, `role`, `dtype`, `shape`,
  `byte_count`, `relative_path`, `sha256`; descriptors are sorted by `name`.
- A failure record has exactly `schema`, `study_id`, `run_id`, `result_id`,
  `failure_kind`, `stage`, `paired_run_seed`, `arm`, `last_completed_step`,
  `exception_type`, `exception_message`, `last_valid_digests`,
  `quarantine_inventory_sha256`, `terminal`. `failure_kind` is
  `failed_correctness` or `interrupted_infrastructure`; `terminal` is true.
  `last_valid_digests` has exactly `run_manifest_sha256`,
  `model_state_sha256`, `metrics_prefix_sha256`, each lowercase SHA-256 or null
  only when it never existed. Exception strings are UTF-8 data capped at 4,096
  Unicode scalar values and contain no traceback or source content. Before a
  concrete arm is selected, `run_id`, `result_id`, `paired_run_seed` and `arm`
  are all null and `study_id` supplies the mandatory identity. After arm
  selection, all four fields are non-null and must match the frozen run key.
- The top-level result payload has exactly `schema`, `study_id`,
  `dataset_manifest_sha256`, `environment_sha256`, `arm_manifest_sha256`,
  `schedules`, `study_status`, `runs`, `missing_planned_runs`,
  `failures_sha256`. A schedule descriptor has exactly `paired_run_seed`,
  `batch_schedule_sha256`; a run descriptor has exactly `paired_run_seed`,
  `arm`, `run_id`, `result_id`, `status`, `checksum_manifest_sha256`; a missing
  descriptor has exactly `paired_run_seed`, `arm`. Arrays obey the registered
  seed order and A/B/C order. For `completed`, environment/arm digests are
  lowercase SHA-256 and all ten schedule descriptors exist. For either
  terminal failure status, either digest may be null only if its artifact was
  never successfully produced, schedules list only successfully produced
  schedule artifacts, and the missing run list accounts for every absent one
  of the 30 planned runs.

Self-digest-bearing JSON files use the exact stored envelope
`{"payload": payload, "<artifact>_sha256": SHA256(J(payload))}` plus one LF,
except the already implemented WP1 run/checksum manifests, whose existing
top-level sibling-hash serialization remains normative. The sibling hash is
never part of `payload`.

`metrics.jsonl` and predictions are complete immutable files, not append-resume
logs. Their parser verifies exact record counts, ordinals, step/domain ordering,
unique `(step, episode_id)` keys and recomputed aggregate counts/losses.
Truncation, duplication, reordering, extra LF, CRLF, invalid UTF-8, unknown
fields or digest mismatch fails closed.

#### 7.7.3 Safe checkpoint tensor payload

No checkpoint is deserialized with pickle, `torch.load` or executable object
hooks. Each tensor is detached, moved to CPU, made C-contiguous and stored in a
separate raw `.bin` child using explicit little-endian bytes. Allowed dtypes
are `float64`, `float32`, `int64` and `bool`; metadata gives the exact dtype,
shape, byte count, normalized relative path and SHA-256. Names are unique,
sorted Unicode strings and cannot contain path separators or `..`. Optimizer
scalar state is represented as whitelisted JSON integers/booleans or tensors,
never arbitrary Python objects.

The safe parser first enforces path containment and exact metadata keys, then
checks file count, byte count, digest, dtype allowlist and that the product of
shape dimensions times item size equals the byte count before allocating.
Global limits are the registered model/optimizer tensor names and shapes plus
16 GiB total bytes; unknown tensors or shape changes fail. Loaded diagnostic
tensors may be compared with fingerprints, but Section 7.5 prohibits using
them to resume training. The checkpoint metadata digest covers its hash-free
payload; the per-run checksum covers metadata and every exact `.bin` child.

#### 7.7.4 Acyclic publication

The complete dependency order is

```text
dataset digest
  -> environment / arm / schedule payload digests
  -> run-manifest digest
  -> exact metrics / predictions / checkpoint / failure bytes
  -> per-run checksum-manifest digest
  -> top-level result-manifest digest.
```

An arrow permits only the parent to reference an already computed child
digest. No child contains a parent digest. Every self-digest is stored in a
sibling envelope or detached `.sha256` sidecar excluded from its own payload.
The result manifest does not list its own envelope. Atomic publication follows
Section 7.5 and validates every child before the parent is published.

### 7.8 Registered CPU and RNG determinism profile

Preflight and any later scientific execution use CPU only and
`torch.float64`, with exactly one intra-op and one inter-op Torch thread.
Before importing numerical libraries, the launcher sets
`PYTHONHASHSEED=0`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1` and `NUMEXPR_NUM_THREADS=1`. The runner calls
`torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)`,
`torch.use_deterministic_algorithms(True)` and
`torch.set_deterministic_debug_mode("error")` before model construction.
GPU, autocast, TF32, mixed precision and nondeterministic-algorithm fallback
are prohibited.

WP3 initialization remains inside a Torch CPU RNG fork with
`torch.manual_seed(paired_run_seed)`. The dedicated Section 7.3 NumPy PCG64
object is the only batch RNG. Evaluation uses no RNG and must prove that Python
global `random`, NumPy global RNG, the batch PCG64 state and Torch CPU RNG state
are unchanged. Infrastructure code may use a local Python `random.Random`
only if its seed is domain-separated by SHA-256 and its purpose and state hash
are in the run manifest; no registered operation currently requires it.

Support code may be tested across the declared project dependency range, but
one exact environment is frozen only when the separately authorized preflight
passes. All 30 scientific runs must use that identical environment payload and
digest: exact OS build, Python/PyTorch/NumPy versions and builds, CPU
vendor/model/architecture/features, numerical backends, thread settings and
deterministic flags. Any difference requires a new preflight, independent
review and execution authorization before outcomes are produced. If a required
deterministic setting is unavailable, raises, falls back or an identical
synthetic fixture fails byte-for-byte reproduction, execution is NO-GO.

### 7.9 Decision table and mandatory implementation tests

| Ambiguity | Chosen rule | Rejected alternatives | Reproducibility rationale | Potential scientific effect | Required tests |
|---|---|---|---|---|---|
| Batch stream | domain-separated PCG64; exact Fisher-Yates; without-replacement epochs; 4,800 indices | with replacement; library permutation; per-arm streams | byte-identical schedule and balanced exposures | **Material:** sampling changes gradients and outcomes | fixed raw draws/swaps/digest; exposure counts; A/B/C identity; seed separation |
| Encoder clock | arm/seed/step/state-hash version; advance only after completed update | wall-clock IDs; per-block changes; shared arm version | binds every exact record to one parameter state | integrity rule; a stale-version bug could change outcomes | step-0/100-600 IDs; in-episode immutability; stale-store rejection |
| Restart | terminal no-resume; step-600 diagnostic checkpoint only; whole-study authorized restart | same-run resume; selective seed/arm rerun; intermediate model selection | prevents silent replacement and outcome-conditioned continuation | operational attrition/expense; no intended training-dynamics change | crash/failure/quarantine; overwrite rejection; restore API absent |
| Evaluation | batch 8; fixed domain/episode order; exact shift/reductions/tie rule | variable batches/order; answer-only training; backend-dependent reductions | identical calls, counts and float bytes | low-bit losses or boundary ties can change metrics | hand-computed NLL/counts; RNG/state non-interference; order rejection |
| Schemas/hashes | exact v1 fields; float64 hex; raw safe tensors; child-to-parent digests; atomic publish | JSON floats/NaN; pickle; self-digests; mutable append-resume logs | safe byte-level replay and corruption detection | representational except failures now stop rather than being repaired | canonical round trips; hash fixtures; corruption/path/size/cycle rejection |
| CPU profile | one-thread CPU float64; deterministic error mode; preflight freezes exact environment | GPU; multi-thread run; nondeterministic fallback; cross-version mixing | same numerical/runtime profile for all arms and seeds | numerical backend differences can alter low bits and optimization | environment digest; RNG isolation; deterministic replay; mismatch NO-GO |

The batch-stream and numerical-profile choices are prospective design choices
with possible outcome effects. They are frozen before data generation or
training and require independent scientific review. No decision in this table
may be tuned after observing an outcome.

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

1. Convert each seed/domain/arm accuracy to its integer number correct out of 512. A paired difference is the A count minus the control count. The reported descriptive standard deviation is exactly the sample standard deviation of the ten proportional paired-seed differences:

   ```python
   np.std(
       np.asarray(paired_differences, dtype=np.float64),
       ddof=1,
       dtype=np.float64,
   )
   ```

   There are exactly ten observations, one per paired seed, and
   `paired_differences[s] = (correct_A[s] - correct_control[s]) / 512`.
   `ddof=1` is used because these ten registered seed bundles are treated as
   the paired sample supporting inference about the scoped stochastic training
   procedure; `ddof=0` would instead report the dispersion of these ten values
   as a closed population. This statistic is descriptive only. It does not
   replace or modify the registered paired bootstrap interval or exact
   sign-flip test, and episode-level standard deviation is prohibited.
   The synthetic regression vector
   `[-5,-3,-1,0,1,2,4,6,8,10] / 512` yields
   `0x1.3360b2acd9f15p-7` with the registered `ddof=1`; the non-normative
   `ddof=0` comparison is `0x1.239aa74b276b2p-7`.
2. For the bootstrap, initialize exactly one generator:

   ```python
   rng = np.random.Generator(np.random.PCG64(314159))
   ```

   For each contrast, sequentially in the fixed order A–B/unseen,
   A–C/unseen, A–B/held-out, A–C/held-out, draw exactly:

   ```python
   indices = rng.integers(
       0,
       10,
       size=(10000, 10),
       dtype=np.int64,
       endpoint=False,
   )
   ```

   The same generator instance is reused without reseeding. `choice`, global
   NumPy RNG functions, uniform floating-point draws converted to indices,
   separate per-contrast generators and alternate integer-sampling calls are
   prohibited. Compute the mean proportional paired difference for each row.
   The interval is the 2.5th and 97.5th percentiles using NumPy's
   `method="linear"`. This is a percentile interval; no basic, studentized or
   BCa transformation is used.

   Each index-matrix digest covers exactly the following bytes, with no header,
   shape metadata or trailing newline:

   ```python
   matrix_bytes = np.asarray(indices, dtype="<i8", order="C").tobytes(order="C")
   matrix_sha256 = hashlib.sha256(matrix_bytes).hexdigest()
   ```

   The preimage is exactly 100,000 C-order little-endian signed 64-bit integers
   (800,000 bytes). NumPy 2.3.5 and the independently verified project runtime
   NumPy 2.5.4 produce the same registered fixtures:

   | Contrast | First row | Matrix SHA-256 |
   |---|---|---|
   | A–B / unseen binding | `8,9,9,3,2,6,6,8,4,1` | `dae4b3852d2ee6a7c39fe9f1b59596f9f3be84af1c6b42cbcef2fb3d175539d5` |
   | A–C / unseen binding | `4,4,9,7,4,9,0,8,1,0` | `5f763bb5acfe8655d8e1281f1ba53ef9d1c5d758f4af06f254328aa0bda2aabf` |
   | A–B / held-out composition | `5,1,6,8,8,1,7,0,0,0` | `376197661cbca4a4ecc29a58f5727f64a7893ece05b060926bafac4c2bf306a2` |
   | A–C / held-out composition | `0,1,0,7,9,1,7,2,5,7` | `86905cb76fe3dee74c42ee62a1da2fd677bef48d91e37c5fd90632c44e9e5b7a` |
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
- **Inconclusive:** correctness passes but the conjunctive positive-evidence rule does not pass, including a large positive point estimate or interval accompanied by a non-significant adjusted test, or the interpretability/convergence gate fails. Per-contrast evidence-against or harm labels below are reported in addition to this overall mechanism classification; they do not leave the overall result unclassified.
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

## 11. Required implementation artifacts

WP1-WP4 are merged and verified and provide the versioned generator/schema,
data-integrity validators, A/B/C constructors/audits and fail-closed runner
support. Remaining WP5 paired-analysis implementation is not authorized by
this erratum. If separately authorized after independent review, the complete
experiment-support stack shall provide:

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

## 12. Reviewed decisions and residual limitations

1. **Fixed-graph alignment — accepted with a narrow claim boundary:** Section 7.1 defines the experiment as an ablation of the implemented latent relation path, not a symbolic-node or topology-generalization test.
2. **Metadata shortcut threshold — resolved:** Section 5.4 freezes the predictor, folds, integer threshold, permutation procedure, mutual-information test and multiplicity correction. A failing manifest cannot be used.
3. **CPU float64 feasibility — resolved as a pre-execution operational gate:** Section 7.2 freezes a label-free preflight and resource ceilings. Feasibility is not claimed before that preflight actually passes.
4. **Active-capacity asymmetry — accepted and claim-limiting:** the experiment remains an intervention study on the implemented reference. It cannot support capacity-normalized, efficiency or unique-causation claims.
5. **Ten-seed precision — accepted:** ten paired seeds may still yield broad intervals. The contract reports interval width and permits an `inconclusive` result; it does not add seeds after inspecting effect direction.
6. **WP4 runner decisions — accepted and implemented as support code:** Sections
   7.3-7.9 freeze the material without-replacement batch schedule and the exact
   encoder, interruption, evaluation, schema and CPU determinism rules. The
   reviewed support code is merged; no preflight or scientific execution has
   occurred.
7. **WP5 statistical reproducibility — pending independent acceptance:**
   Section 8.2 now freezes sample standard deviation and exact bootstrap index
   matrices prospectively. These clarifications do not change any inferential
   or classification gate.

## 13. Authorization state

This documentation-only erratum does not authorize WP5 analysis code,
shape-only preflight execution, dataset generation, model training, scientific
evaluation, WP6, G1 work or performance optimization.

**Subject to independent acceptance of the exact statistical clarification,
the current recommendation is GO for merging only version `0.1.3-draft` and its
mechanical WP4 identity compatibility. WP5 support implementation requires a
later separate authorization. The Section 7.2 shape-only preflight remains a
separately authorized gate. Outcome-bearing manifest generation, training and
evaluation remain NO-GO until the preflight passes, every Section 5.4 manifest
audit passes and a separate execution GO is recorded.**
