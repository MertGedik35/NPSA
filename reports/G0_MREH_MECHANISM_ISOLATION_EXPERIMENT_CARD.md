# G0-MREH Mechanism-Isolation Experiment Card

> **DRAFT — Pending independent scientific review. No experiment execution authorized.**

Card version: `0.1.3-draft`<br>
Card date: 2026-11-04<br>
Design baseline: `ff84fad16678786ba4348aa0dff40c2a33e1babe` (`main`)<br>
Normative design contract: `docs/spec/NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md`

Version `0.1.1-draft` incorporates only the contract Section 6.4
dataset/run-provenance separation and acyclic hash-hierarchy erratum. It
changes no registered scientific hypothesis, data distribution, task layout,
model arm, training budget, statistical procedure, acceptance threshold or
architecture.

Version `0.1.2-draft` incorporates the contract Sections 7.3-7.9 runner
amendment. It prospectively freezes the paired batch stream, encoder-version
clock, terminal no-resume policy, evaluation reduction, result schemas and
one-thread CPU determinism profile. Shuffled without-replacement epochs are a
scientifically consequential optimization-design choice, not a neutral file
format clarification; they require explicit independent review. No outcome
was inspected and no hypothesis, dataset distribution, arm, equation, update
budget, optimizer, endpoint or statistical rule changed.

Version `0.1.3-draft` incorporates the prospective statistical-reproducibility
erratum. It freezes the seed-level descriptive standard deviation as float64
sample standard deviation (`ddof=1`) and freezes the exact sequential NumPy
bootstrap-index call and four byte-level matrix fixtures before any outcome
exists. It changes no hypothesis, contrast, inferential unit, confidence level,
sign-flip test, Holm procedure, practical threshold, classification rule,
dataset, model arm, budget or architecture.

## 1. Registration state

This card freezes a proposed experiment configuration for review. It records
**planned** scientific values only. WP1-WP4 support infrastructure has been
merged and verified, but WP5 statistical support has not been implemented. No
outcome-bearing dataset has been generated and no model has been trained or
scientifically evaluated under this card.

| Field | Planned | Actual |
|---|---|---|
| Independent scientific review of v0.1.3 | Required before erratum merge and WP5 implementation | Pending |
| WP1-WP4 support implementation | Separately authorized milestones | Merged and verified |
| WP5 statistical clarification | Separate reviewed erratum | Under review |
| WP5 implementation authorization | Separate explicit GO required | Not authorized |
| Execution authorization | Separate explicit GO required | Not authorized |
| WP4 runner merge | Reviewed support milestone | `a911eea979594c73cb8fb5a544630c7d11707c25` |
| Dataset manifests/hashes | To be created only after authorization | None |
| Runs completed | 30 confirmatory runs after gates: 3 arms × 10 paired seeds | 0 |
| G1/performance work | Prohibited | Not started |

Blank or “None” actual fields are not failed measurements; they mean the experiment has not occurred. Future reports must append an immutable actual-results section and must not overwrite the planned design.

## 2. Research question and preregistered hypotheses

Question: under the final bias-free, D=2, late-fusion G0-Integrated reference, does the dense finite-round MREH relation mechanism improve causal episodic relational generalization relative to graph-output-disabled and relation-edge-disabled ablations?

Primary hypotheses:

- `H1`: full MREH (A) exceeds graph-output-disabled (B) on both `unseen_binding` and `heldout_composition`.
- `H2`: full MREH (A) exceeds relation-edges-disabled (C) on both primary domains.

For every contrast, the preregistered minimum practically relevant mean paired effect is 10 percentage points of exact answer accuracy. Evidence requires the additional interval, multiplicity and correctness conditions in the design contract; a point difference alone is insufficient.

Historical tiny recall results are not input data, effect-size estimates or a success prior for this study. They established trainability only, all controls learned the mapping, and the full historical run preceded the final projection-bias correction.

## 3. Conditions

| ID | Model condition | Frozen intervention | Interpretation limit |
|---|---|---|---|
| A | Full MREH relations + late fusion | Existing graph, relation edges, finite rounds and learned `P_rel` active | Implemented G0 late-fusion reference only |
| B | Graph output disabled | `P_rel` exactly zero and fixed; graph call retained for diagnostics | Tests graph-output contribution, not capacity-matched replacement |
| C | Relation edges disabled | All relation-edge weights exactly zero; nodes, cue terms, rounds and `P_rel` retained | Tests registered relation-energy contribution; cue-driven graph output remains |
| D | Memorization diagnostic | No model; evaluate A/B/C on exact training episode signatures | Must never be reported as a fourth arm |

For each paired seed, construct one initialized A state, clone it for B and C, then apply only the registered intervention. Persist pre- and post-intervention state hashes and a structured parameter diff. B and C use the same batches, ordering, evaluation calls and nominal optimizer configuration as A.

## 4. Planned model configuration

The intent is to reuse the small merged reference scale, not to search model size.

| Item | Planned value |
|---|---:|
| `vocab_size` | 66 |
| `max_sequence_length` | 24 |
| stages `D` | 2 |
| `d_model` | 12 |
| `d_fast_key` | 8 |
| `d_fast_value` | 8 |
| scan state width | 8 |
| dendritic branches | 2 |
| branch width | 6 |
| KIA route-key width | 6 |
| KIA summary width | 8 |
| KIA context width | 8 |
| absolute routing block `B_route` | 8 tokens |
| root shortlist `W` | 2 |
| token-level selected chunks `K` | 2 |
| KIA store | session-local, exact immutable chunks, root + chunk only |
| graph nodes | fixed implemented root/part graph |
| root width | 4 |
| part-A width | 3 |
| part-B width | 5 |
| observed cue prefix per node | 3 coordinates |
| MREH rounds `R` | 2, fixed synchronous |
| MREH step `eta` | 0.05 |
| relation edge weight in A/B | 0.5 per registered edge |
| relation edge weight in C | 0.0 exactly |
| sparse-change coefficient | 0.0 |
| prototypes/screening | disabled |
| recurrent graph feedback | none |
| dtype/device | PyTorch CPU float64 |

The exact graph node/edge list and relation predictor shapes must be copied from the reviewed merged implementation into the implementation report. If the implementation differs from this table, review stops; values are not silently reconciled.

## 5. Planned dataset

### 5.1 Vocabulary

The generator uses direct integer tokens:

```text
0..9   structural: BOS, FACT, QUERY1, QUERY2, ANSWER, SEP, EOS,
                    FILL0, FILL1, FILL2
10..17 relation labels: R0..R7
18..65 entity labels: E0..E47
```

No tokenizer, corpus, natural-language text or external data source is used.

`BOS`, `SEP` and `FILL2` remain reserved IDs and are not emitted by card version `0.1`. No token IDs are renumbered.

### 5.2 Episode layout

Each episode is exactly 24 tokens and three absolute blocks of eight:

Every fact is exactly `[FACT, subject, relation, object]`; partial facts are invalid. Define complete records:

```text
C1 = [FACT, s,  r1,  m]
C2 = [FACT, m,  r2,  t]
D0 = [FACT, d0, rd0, d1]
D1 = [FACT, d2, rd2, d3]
```

Exactly two source-layout templates are registered:

```text
T0 block 0 = [C1, D0]    T0 block 1 = [C2, D1]
T1 block 0 = [D1, C2]    T1 block 1 = [D0, C1]
```

Expanded canonical `T0` layout:

```text
block 0, positions 0..7:
  [FACT, s, r1, m, FACT, d0, rd0, d1]

block 1, positions 8..15:
  [FACT, m, r2, t, FACT, d2, rd2, d3]

block 2, positions 16..23, composition:
  [QUERY2, s, r1, r2, ANSWER, t, EOS, FILL(template_id)]

block 2, positions 16..23, direct:
  [QUERY1, s, r1, FILL0, ANSWER, m, EOS, FILL(template_id)]
```

`s, m, t, d0, d1, d2, d3` are distinct entity tokens within an episode. `FILL(template_id)` is `FILL0` for `T0` and `FILL1` for `T1`; it occurs after the target. Distractor relations must not create an alternate path from `s` to the target. The generator rejects ambiguous episodes.

For every query family and domain, `ANSWER` is at absolute position 20 and its target is at position 21. The answer metric reads the position-20 logit and compares its argmax with position 21. Direct-query `FILL0` at position 19 is constant and carries no episode information. The target's teacher-forced embedding is not in the answer logit's prefix.

### 5.3 Planned split sizes

| Split/domain | Episodes | Purpose | Model use |
|---|---:|---|---|
| `train` | 2,048 | balanced direct and trained-pair composition episodes | gradient updates only |
| `memorization` | 512 fixed members of `train` | exact-training diagnostic | evaluation only |
| `seen_composition` | 512 | new bindings, trained ordered relation pairs | secondary evaluation |
| `unseen_binding` | 512: 256 direct + 256 two-hop | new source triples/answers; trained pair family | primary evaluation |
| `heldout_composition` | 512 | new bindings and held-out ordered relation pairs | primary evaluation |

All evaluation episodes are fixed before any model run. The `memorization` diagnostic is selected from `train` by partitioning episodes into direct and two-hop families, sorting each family by canonical episode SHA-256 bytes ascending, and taking the first 256 from each. It is therefore exactly 256 direct plus 256 two-hop episodes and is never selected by model performance.

`train` contains exactly 1,024 direct and 1,024 two-hop episodes. `seen_composition` and `heldout_composition` contain only two-hop queries. Primary `unseen_binding` accuracy is the micro-accuracy across its 512 episodes; because its family counts are fixed equal, direct and two-hop queries each receive 50% aggregate weight. Their separate accuracies are secondary diagnostics.

### 5.4 Relation-pair split

There are 56 possible ordered pairs `Ri,Rj` with `i != j`. The manifest generator shall assign 40 to training/seen domains and 16 to `heldout_composition`, subject to:

- each relation appears equally often as first and second relation within one pair where integer counts allow;
- each relation appears in at least four training pairs and at least one held-out pair in each direction role;
- a pair and its reverse are allocated independently but the final allocation is frozen;
- held-out pairs never appear in a training composition query, though each relation appears in training direct facts and other composition pairs.

The exact pair lists are manifest data. The allocation algorithm and its deterministic tie breaking must be reviewed and tested before generation.

### 5.5 Template balance and anti-shortcut requirements

Within each split/domain:

- every entity is a target equally often up to one episode;
- every permitted relation and ordered pair is used equally often up to one episode;
- source-fact block order and distractor position templates are balanced;
- `ANSWER=20`, target position `=21` and total length are fixed across query families and domains;
- each template's target distribution is uniform up to one count;
- episode index and hash order do not correlate with target ID;
- exact canonical source triples, answer bindings and episode signatures obey the contract's split-disjointness rules.

These balance gates apply to `train`, `seen_composition`, `unseen_binding` and `heldout_composition`. `memorization` is an exact training-subset diagnostic and is exempt from target-, relation-pair- and template-balance requirements beyond its fixed 256/256 query-family allocation. Its realized distributions must still be recorded and shared identically across arms; they cannot be used for model selection or a mechanism claim.

Before manifests are accepted, run the contract Section 5.4 audit separately on `unseen_binding` and `heldout_composition`. Its seven fixed feature sets are template ID, query family, chain-fact block order, within-block chain slot, ordered distractor-relation pair, `floor(episode_id/64)`, and their joint tuple. Integer episode IDs are assigned before semantic sampling. Five folds use the unsigned big-endian value of the first eight SHA-256 bytes of UTF-8 `"audit-fold/<split>/<decimal_episode_id>"`, modulo five; targets and semantic fields are excluded. The categorical conditional-mode predictor, lowest-ID tie rule and global-mode fallback are binding.

For each domain, the maximum observed out-of-fold score must be at most 20/512; 21/512 fails. Ten thousand target permutations use `PCG64(20261102 + domain_index)` and the 95th percentile with `method="higher"` must also be at most 20. Plug-in mutual information uses the same permutations and plus-one p-values; all 14 tests must have Holm-adjusted `p >= 0.05`. Answer/target positions and structural counts are separately asserted constant. This threshold is frozen as an anti-shortcut data gate, not a model-success metric.

### 5.6 Provenance

Planned dataset seed: `20261102`.<br>
Planned canonical format: UTF-8 JSON Lines, sorted keys, compact separators, decimal integers, LF line endings.<br>
Planned digest: SHA-256 per episode, per split manifest and complete manifest.

Required IDs:

```text
g0-mreh-iso/<generator_version>/<split>/<episode_id>/<block_id>
```

Each record includes generator commit, split, dataset seed, episode ID, template ID, query family, relation pair, source triples, token IDs, answer position, KIA source IDs, canonical episode signature and hashes. Regeneration tests must reproduce all bytes and hashes.

Dataset records and manifests exclude paired run seeds and all arm, execution,
training and result provenance. They are canonical dataset artifacts shared
byte-for-byte by all ten paired seeds and all A/B/C arms. Paired-run provenance
is recorded only in separately hashed run/result metadata as specified by
contract Section 6.4.

Hashing follows the contract's acyclic hierarchy: episode digests cover only
canonical token/metadata payloads; split manifests reference ordered episode
digests; the full-dataset manifest references ordered split-manifest digests;
and run manifests reference the immutable full-dataset digest. Children never
contain parent digests. Every self-digest is stored outside the canonical
payload it hashes.

Semantic overlap identities are separate from record hashes:

```text
fact_triple_key = (subject_entity_id, relation_id, object_entity_id)
direct_answer_binding_key = ("direct", s, r1, m)
composition_answer_binding_key = ("composition", s, r1, r2, t)
canonical_episode_signature =
  (query_family, s, ordered_query_relations, answer_entity,
   lexicographically_sorted_source_fact_triple_keys)
```

These identities exclude split, seeds, episode/block IDs, templates, positions and provenance hashes. `memorization` intentionally duplicates its selected `train` identities. Every other evaluation domain is disjoint from `train` and from every other non-memorization evaluation domain on signatures, answer bindings and fact triples.

## 6. Planned causal execution

1. Reset model session state, both stage fast memories, both scan states and KIA store before an episode batch.
2. Hold parameters and encoder version fixed for the complete 24-token episode.
3. At block 0 start, query the empty causal snapshot; publish block 0 only after position 7.
4. At block 1 start, snapshot may contain block 0 only; publish block 1 only after position 15.
5. At query-block start, snapshot contains completed blocks 0 and 1 only. It cannot contain any token from positions 16–23.
6. Execute D=2 with read-before-write fast memory and frozen structured scans.
7. Initialize ephemeral MREH from the final causal D=2 representation, run exactly two synchronous rounds, and apply the arm's late-fusion rule.
8. Compute ordinary next-token cross-entropy for the 23 transitions. Record answer-position metrics separately.
9. Complete backward/update only after every episode in the batch has completed; no parameter or encoder-version change occurs inside a session.

For batched training, each batch member must have logically independent session state and KIA store. Reusing a store or fast state across episodes is a stop failure.

## 7. Planned optimization and compute budget

| Item | Planned value |
|---|---:|
| optimizer | Adam, existing PyTorch implementation |
| learning rate | 0.005, constant |
| betas | `(0.9, 0.999)` |
| epsilon | `1e-8` |
| weight decay | 0 |
| batch size | 8 complete episodes |
| update steps | 600 exactly |
| episode exposures | 4,800 per arm/seed |
| tokens processed for training | 115,200 per arm/seed |
| gradient clipping | none |
| scheduler/warmup | none |
| early stopping | prohibited |
| checkpoint selection | final step 600 only |
| evaluation checkpoints | initialization, steps 100, 200, 300, 400, 500, 600 |
| primary endpoint | step 600 |

The same deterministic batch-index stream is used for A/B/C within a paired seed. Evaluation does not alter parameters or persistent training state. No primary result may determine learning rate, steps, batch size, graph settings or seed count.

After separately authorized support-code implementation and before any outcome-bearing manifest generation, run the contract Section 7.2 shape-only CPU float64 preflight. Use one CPU thread, five warm-up plus 20 timed update steps per arm, and two timed dummy passes for each 512-episode evaluation shape. The frozen projection includes all 30 runs, 600 updates, seven evaluation checkpoints and 25% overhead. It must be `<=72` hours with peak RSS `<=16 GiB` and projected artifacts `<=20 GiB`. Failure blocks execution and requires a revised reviewed card; no live-run shortening or optimization is permitted.

### 7.1 Frozen WP4 runner execution rules

The complete binding definitions are contract Sections 7.3-7.9. This card
records their scientific and operational consequences:

1. **Paired schedule.** For each paired seed, derive a dedicated batch seed
   from SHA-256 domain separation, use the specified raw-PCG64 rejection
   sampler and Fisher-Yates shuffle, concatenate without-replacement epochs,
   take exactly 4,800 indices and reshape to `(600, 8)`. Training episodes are
   the ascending-`episode_id` order `0..2047`. Epochs end after batches 256 and
   512; the third stops after 88 batches. A/B/C share identical schedule bytes
   and digest. This choice constrains realized exposure imbalance and can
   materially change optimization relative to with-replacement sampling.
2. **Encoder clock.** Initialization and the first training batch use
   arm/seed-specific step-000 state-hash versions. Batch `u+1` uses version
   `u`; the version advances only after the complete batch, successful Adam
   update and finite-state fingerprint. Evaluations use their corresponding
   post-update step version. Old stores/chunks fail validation.
3. **Interruption.** Same-run resume and selective reruns are prohibited.
   Checkpoints are diagnostic only and step 600 is the sole scientific
   endpoint. Correctness failures require a revised reviewed contract/card and
   new authorization. An infrastructure restart requires a new authorization
   and a complete 30-run restart from initialization; the interrupted attempt
   remains immutable and visible.
4. **Evaluation.** Use batch eight, domain order `memorization`,
   `seen_composition`, `unseen_binding`, `heldout_composition`, and ascending
   episode IDs at steps `0,100,200,300,400,500,600`. Sessions are independent;
   model/optimizer/RNG state cannot change. Training remains mean
   cross-entropy over all `8*23` transitions. Answer diagnostics use logit 20
   and target 21. Counts are integer; losses use the contract's fixed float64
   accumulation and hexadecimal representation.
5. **Artifacts.** Exact `v1` schemas, canonical UTF-8 JSON/JSONL, one LF,
   finite float64 hex strings, raw little-endian non-pickle tensor children,
   child-to-parent SHA-256 references and last-parent atomic publication are
   binding. Unknown fields, truncation, duplication, reordering, unsafe paths
   and digest mismatch fail closed.
6. **Runtime.** Preflight and scientific execution use the same one-thread
   CPU float64 deterministic-error profile. The separately authorized
   preflight freezes one exact OS/Python/PyTorch/NumPy/CPU/backend environment
   digest for all 30 runs. Any environment difference requires a new preflight,
   review and execution authorization.

WP4 support code has been reviewed and merged after synthetic correctness and
fault-injection tests without running the preflight. Preflight execution remains
a later separately authorized gate. A passing preflight is mandatory before
outcome-bearing manifest generation or experiment execution and is not claimed
by this amendment.

## 8. Seeds and pairing

Dataset manifest seed: `20261102`.<br>
Analysis bootstrap/permutation implementation seed: `314159` where an enumeration is not exact.<br>
Paired run seeds, in order:

```text
Stage 1: 101, 211, 307, 401, 503
Stage 2: 601, 701, 809, 907, 1009
```

Each run seed controls model initialization and the contract Section 7.3
domain-separated batch-index stream. It does not change evaluation manifests,
episode hashes or split-manifest hashes. A/B/C within a seed consume identical
schedule bytes and batches in identical order; different paired seeds must
have different schedule digests. Evaluation consumes no RNG state. Every
run/result record independently hashes its run provenance and references the
single immutable full-dataset manifest SHA-256; the run seed is never inserted
into canonical dataset metadata.

Stage 1 is an implementation and variance audit, not a confirmatory stopping opportunity. If correctness passes, Stage 2 runs automatically under the same contract. No positive mechanism claim may be made from five seeds. If Stage 1 hits a stop condition, no Stage 2 run occurs until a revised contract and new authorization exist.

## 9. Mandatory tests before execution

The future implementation must add deterministic tests for all items below and run the complete repository suite:

1. exact token IDs, 24-token length and absolute `B_route=8` boundaries;
2. deterministic byte-for-byte regeneration and SHA-256 equality;
3. forbidden split overlap and canonical-signature disjointness;
4. relation-pair partition balance and held-out exclusion;
5. target, template, relation, source-order and distractor balance;
6. ambiguous-path rejection;
7. block-start snapshot contents and current-block invisibility;
8. answer-logit prefix invariance under arbitrary changes to the target and later tokens;
9. exact KIA record/session/version/hash validation;
10. fresh per-episode fast memory, scan state, graph state and KIA store;
11. no optimizer or encoder-version change inside an episode;
12. identical cloned initialization and batches across arms;
13. B: `P_rel` is exactly zero/fixed and graph changes cannot change logits;
14. C: every edge weight is zero, relation energy/gradients are zero, and valid cue gradients are not suppressed;
15. A: relation paths and selected graph-output paths receive genuine gradients;
16. ordinary versus registered chunkwise reference equality within repository tolerances;
17. finite values for states, losses, gradients and parameters;
18. output schema, parameter accounting, logical KIA bytes and failure logging;
19. paired statistical analysis against hand-computed fixtures;
20. full historical G0-Core, G0-KIA, G0-MREH and G0-Integrated regression suite.

Passing tests permits only the separately authorized experiment run. It is not evidence for a relational benefit.

## 10. Metrics

### 10.1 Primary

- exact answer-token accuracy on `unseen_binding` per seed and arm;
- exact answer-token accuracy on `heldout_composition` per seed and arm;
- paired A–B and A–C differences for both domains.

### 10.2 Secondary

- answer-position cross-entropy;
- exact accuracy and cross-entropy on `memorization` and `seen_composition`;
- ordinary full-sequence next-token cross-entropy;
- train-to-primary generalization gaps;
- per-relation-pair and per-template accuracy;
- selected route/chunk frequencies and logical KIA access bytes;
- total, trainable, optimizer-included and non-zero-gradient parameter counts;
- non-finite count, wall-clock time and completed budget.

No semantic score, energy efficiency claim or performance benchmark is registered.

## 11. Statistical plan and acceptance criteria

The paired run seed is the unit of inference. Accuracy is stored first as integer correct counts out of 512. For every primary contrast, report all ten values, mean, median, standard deviation, the registered two-sided 95% paired percentile-bootstrap interval (10,000 resamples), and the registered exact two-sided paired sign-flip p-value. Apply Holm correction to the four primary p-values at family-wise `alpha=0.05`.

The complete algorithm is binding:

1. Compute the reported descriptive standard deviation from exactly the ten
   proportional paired-seed differences using
   `np.std(np.asarray(differences, dtype=np.float64), ddof=1,
   dtype=np.float64)`. One observation is one paired seed; episode-level
   standard deviation is prohibited. `ddof=1` treats the ten registered seed
   bundles as the paired sample for the scoped stochastic training procedure,
   rather than as a closed population. This descriptive value does not replace
   or alter bootstrap or sign-flip inference. The synthetic fixture
   `[-5,-3,-1,0,1,2,4,6,8,10] / 512` yields
   `0x1.3360b2acd9f15p-7`; the `ddof=0` comparison is
   `0x1.239aa74b276b2p-7`.
2. Create exactly one
   `rng = np.random.Generator(np.random.PCG64(314159))`. For each contrast in
   this fixed order—A–B/unseen, A–C/unseen, A–B/held-out,
   A–C/held-out—call exactly
   `rng.integers(0, 10, size=(10000, 10), dtype=np.int64,
   endpoint=False)`. Reuse the same generator sequentially without reseeding.
   NumPy `choice`, global RNG functions, uniform floats converted to indices,
   separate generators and alternate integer-sampling calls are prohibited.
3. Compute bootstrap means in proportional accuracy units and take percentiles 2.5 and 97.5 with `method="linear"`; do not use basic, studentized or BCa intervals.
4. For the sign-flip test, enumerate all `2^10` signs on integer paired correct-count differences. The statistic is the absolute signed sum. Count ties in the tail (`>=` observed absolute sum), retain both signs for zero differences, and divide by `2^10`.
5. Holm-adjust the four two-sided p-values in the fixed contrast order for tie breaking. Use the monotone running maximum of `(4-rank+1) * p`, cap at one, and require strict adjusted `p < 0.05`.

Each bootstrap matrix is `(10000, 10)` with dtype `int64`. Its digest preimage
is exactly
`np.asarray(indices, dtype="<i8", order="C").tobytes(order="C")`: 100,000
C-order little-endian signed 64-bit integers (800,000 bytes), with no header,
shape metadata or trailing newline.

| Contrast | First row | Matrix SHA-256 |
|---|---|---|
| A–B / unseen binding | `8,9,9,3,2,6,6,8,4,1` | `dae4b3852d2ee6a7c39fe9f1b59596f9f3be84af1c6b42cbcef2fb3d175539d5` |
| A–C / unseen binding | `4,4,9,7,4,9,0,8,1,0` | `5f763bb5acfe8655d8e1281f1ba53ef9d1c5d758f4af06f254328aa0bda2aabf` |
| A–B / held-out composition | `5,1,6,8,8,1,7,0,0,0` | `376197661cbca4a4ecc29a58f5727f64a7893ece05b060926bafac4c2bf306a2` |
| A–C / held-out composition | `0,1,0,7,9,1,7,2,5,7` | `86905cb76fe3dee74c42ee62a1da2fd677bef48d91e37c5fd90632c44e9e5b7a` |

These fixtures were independently reproduced with NumPy 2.3.5 and the project
runtime NumPy 2.5.4 before becoming normative.

### 11.1 Correct execution

Classify **CORRECTNESS PASS** only if:

- every mandatory test and causal/provenance gate passes;
- all 30 planned runs complete exactly 600 updates without non-finite values;
- all manifests and result hashes validate;
- all arms see identical paired data and budgets;

This correctness classification is independent of model accuracy. If Stage 1 satisfies these correctness conditions and no stop event occurs, Stage 2 proceeds even if the fit diagnostic below is poor.

### 11.2 Interpretability gate

For each of the ten paired seeds separately:

- every arm must reach memorization accuracy `>= 0.90` at step 600;
- that seed's maximum pairwise arm difference in memorization accuracy must be `<= 0.05`.

Failure of either condition for any seed does not revoke `CORRECTNESS PASS`, but the mechanism result is **INCONCLUSIVE DUE TO UNEQUAL/INSUFFICIENT FIT**. Stage 2 still runs after a correct Stage 1; the budget may not be extended.

### 11.3 Evidence supporting benefit

Classify **EVIDENCE SUPPORTING THE PREREGISTERED MREH BENEFIT** only if correctness and the interpretability gate pass and, for all four primary contrasts:

- mean paired exact-accuracy effect is at least `+0.10`;
- paired bootstrap 95% lower bound is above zero;
- Holm-adjusted exact sign-flip `p < 0.05`.

### 11.4 Inconclusive

Classify the overall mechanism result **INCONCLUSIVE** whenever correctness passes but the conjunctive positive rule does not pass, including when a point estimate and interval are above `+0.10` but the Holm-adjusted test is non-significant, or when the memorization/convergence gate fails. Per-contrast evidence-against or harm labels in Section 11.5 are additional scoped findings and do not replace this overall classification. Do not add seeds, steps or tuning after an inconclusive classification.

### 11.5 Evidence against or harm

For an individual contrast, classify **EVIDENCE AGAINST A 10-POINT BENEFIT** if its 95% upper bound is below `+0.10`. Classify **EVIDENCE OF HARM** only if its mean paired accuracy difference is below zero, its two-sided 95% paired percentile-bootstrap interval upper bound is below zero, and its Holm-adjusted exact two-sided sign-flip p-value is strictly below `0.05`. State precisely which contrast/domain is covered; do not generalize beyond this task and implementation.

Sensitivity tables at 5 and 15 percentage points are descriptive and cannot change the registered 10-point decision.

## 12. Stop conditions and failure handling

Stop the run set and retain all artifacts if any of the following occurs:

- future-token leakage, prefix-invariance failure or current-block visibility;
- record corruption, mixed versions, stale encoder metadata or split/hash mismatch;
- unregistered arm differences or a frozen-equation change;
- state crosses episode boundaries or parameters change within an episode;
- any required test failure or non-finite value;
- structural shortcut audit failure;
- missing/replaced seed, selective rerun, early stop or budget mismatch.

Record the exact seed, arm, step, exception, last valid hashes and partial
metrics. Do not repair, resume or continue the same run ID. A correctness
failure requires a new card/contract version as applicable, untouched
manifests and renewed review/authorization. An infrastructure interruption is
distinguished in the immutable failure record but still cannot resume; a
separately authorized restart uses new IDs and restarts the complete 30-run set
from initialization. Selective seed/arm replacement is prohibited.

## 13. Result artifact schema

Contract Section 7.7 is binding for exact fields, types, ordering, identities,
float encoding, safe tensor payloads, parsing, hashing and publication. No
implementation may infer a looser schema from the summary below.

The future result bundle shall contain:

- `environment.json`: commit, dirty state, OS, Python, PyTorch, device, dtype and deterministic settings;
- `dataset_manifest.json` plus split manifests and hashes;
- `arm_manifest.json`: interventions, parameter hashes and accounting;
- `runs/<seed>/<arm>/run_manifest.json`: dataset-manifest SHA-256 reference,
  paired run seed, model-initialization seed, arm identifier, execution
  environment, training configuration, run identifier, result identifier and
  an outer-envelope or detached `run_manifest_sha256` that does not participate
  in its own digest payload;
- `runs/<seed>/<arm>/metrics.jsonl`: step-level losses and diagnostics;
- `runs/<seed>/<arm>/predictions/<split>.jsonl`: episode hash, target,
  prediction, answer loss and position-ordered 23-transition episode loss
  total, so both registered aggregate losses can be recomputed;
- `analysis/paired_effects.csv`: one row per seed/domain/control contrast;
- `analysis/primary_summary.json`: intervals, raw and Holm p-values and classification;
- `failures.jsonl`: empty only if no stop event occurred;
- a timestamped Markdown report separating planned configuration, actual execution, deviations, failures, results and scoped decision.

Additionally, the bundle contains the shared per-seed
`batch_schedule.json`, arm-independent `study_id`, step-600-only
`checkpoint/metadata.json` and raw
little-endian tensor children, per-run checksum manifests and the top-level
result manifest. `run_id` and `result_id` use the contract's canonical hashed
identity payloads and include an externally reviewed execution-authorization
digest. Scientific artifacts contain no timestamps or JSON floats; finite
float64 values are canonical hexadecimal strings. Operational timestamps, if
present, are isolated from identity derivation and are still exact-byte hashed.
No pickle or `torch.load` checkpoint restoration is permitted, and diagnostic
checkpoints cannot resume a run.

Every result payload artifact receives SHA-256 in a top-level checksum-manifest
payload. That payload may reference the run-manifest digest but shall not list
or contain its own digest; its self-digest is stored in an outer envelope or
detached sidecar that is not recursively listed. File digests cover the exact
stored bytes, including line terminators. The report must expose raw per-seed
results, not only aggregate plots.

## 14. Reviewed decisions, risks and execution gates

1. **Fixed graph:** accepted for the narrow A/B/C latent-mechanism ablation. The task does not map symbols to graph nodes and cannot establish symbolic graph fidelity or unseen topology generalization.
2. **Shortcut threshold:** frozen at the exact Section 5.5 procedure. A failing manifest is invalid and cannot be repaired selectively.
3. **Active capacity:** B and C retain matched stored modules but have fewer active gradient paths. This is accepted for an intervention claim only and prohibits capacity-normalized, efficiency and unique-causation language.
4. **CPU feasibility:** not yet empirically established; the frozen non-outcome preflight is mandatory before execution. It is an operational execution gate, not an open statistical choice.
5. **Precision:** ten paired seeds may still produce broad intervals. The registered response is an inconclusive classification, not post-hoc seed expansion.
6. **Topology:** held-out composition uses the same fixed graph. Truly unseen graph topology remains outside scope and would require a new architecture contract.
7. **Batch sampling:** shuffled without-replacement epochs were prospectively
   accepted following v0.1.2 independent review. This can affect optimization
   and outcomes; it was chosen before data generation to bound exposure-count
   imbalance and is not described as scientifically neutral.
8. **Runner determinism:** the exact encoder clock, no-resume semantics,
   evaluation order/reduction, artifact schemas and one-thread CPU profile are
   frozen by contract Sections 7.4-7.8. Low-bit numerical and operational
   consequences are acknowledged; no post-outcome alternative is allowed.
9. **Statistical reproducibility:** the `ddof=1` convention and exact bootstrap
   index call/fixtures are frozen prospectively in v0.1.3 and remain subject to
   independent methodology acceptance before WP5 implementation.

## 15. Planned commands — not authorized for execution

Names are placeholders for future reviewed entry points; they do not exist at this draft stage.

```powershell
# correctness gate
.\.venv\Scripts\python.exe -m pytest -ra

# future manifest generation, only after separate authorization
.\.venv\Scripts\python.exe -m npsa.experiments.mreh_isolation.generate `
  --contract-version 0.1.3-draft --dataset-seed 20261102

# future paired runs, only after separate authorization
.\.venv\Scripts\python.exe -m npsa.experiments.mreh_isolation.run `
  --manifest <reviewed-manifest-sha256> --all-registered-seeds --arms A B C

# future locked analysis, only after all registered runs
.\.venv\Scripts\python.exe -m npsa.experiments.mreh_isolation.analyze `
  --results <reviewed-results-directory> --analysis-seed 314159
```

These commands document the intended interface only. Their presence is not authorization and must not be represented as executed evidence.

## 16. Current decision

**Subject to independent acceptance of version `0.1.3-draft`, recommended GO
for merging only the statistical-reproducibility erratum and mechanical WP4
identity compatibility. WP5 implementation and preflight execution require
separate authorization. Outcome-bearing manifest generation, training and
evaluation remain NO-GO until a separately authorized passing CPU preflight,
passing shortcut/split/hash audits and a separate execution GO.** WP6, G1,
performance optimization and architecture changes remain unauthorized.

## 17. Actual results — intentionally empty

| Evidence | Actual value |
|---|---|
| Dataset manifest SHA-256 | Not generated |
| Implementation commit | None |
| Complete pytest result | Not run for an experiment implementation |
| Stage 1 runs | 0/15 |
| Stage 2 runs | 0/15 |
| Primary effects | Not measured |
| Correctness classification | Not evaluated |
| Scientific classification | Not evaluated |
| Deviations | None; no experiment occurred |

Any future result must be appended in a new timestamped report. This draft must remain an immutable record of the planned design once independently reviewed and frozen.
