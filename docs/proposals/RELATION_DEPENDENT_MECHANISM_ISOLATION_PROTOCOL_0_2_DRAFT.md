# Relation-dependent mechanism-isolation protocol — prospective v0.2 draft

Date: 2027-01-01. Issue [#35](https://github.com/MertGedik35/NPSA/issues/35).
Design baseline: `ab715bfb4cb3b84d6c463dcf4fb05c019a7670e4`.

**Proposal for independent scientific review. No registered dataset, training,
evaluation or new mechanism execution is authorized by this document.**
The existing [v0.1.3 contract](../spec/NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md)
and [experiment card](../../reports/G0_MREH_MECHANISM_ISOLATION_EXPERIMENT_CARD.md)
remain intact. This is a separate, prospective replacement task design, not an
erratum claiming to preserve the original task distribution. The old
confirmatory experiment should remain paused pending disposition of #35.

## 1. Counterexample and scientific consequence

The original two fixed source layouts place C1 and C2 in complementary slots.
All seven episode entities are distinct. For the visible prefix (zero-based
indices), locate the query subject at source index 1 or 13. The direct target
is two positions later. For composition, the target is source index 11 or 7,
respectively. The rule reads the query family and entity IDs, but ignores
every relation label. The supplied regression test checks every permutation of
seven entity IDs, both source templates and both query families with fixed
valid relation IDs (20,160 cases). It does not create a registered dataset.
Metadata-only frequency/template checks cannot exclude this prefix-dependent
shortcut. The result establishes an available solution strategy, not that a
trained model uses it.

## 2. Proposed task

Keep the reference architecture and existing token vocabulary. Replace the
unique chain plus unrelated distractors with a branching, directed labeled
graph. There are seven distinct episode-local entities: a source s, two
intermediates m0/m1, and four leaves t00/t01/t10/t11. There are six facts:

| Subject | Relation (one of two) | Object |
| --- | --- | --- |
| s | a0 | m0 |
| s | a1 | m1 |
| m0 | b0 | t00 |
| m0 | b1 | t01 |
| m1 | b0 | t10 |
| m1 | b1 | t11 |

a0/a1 and b0/b1 denote role-specific label sets, not fixed assignments.
Independently permute the two labels at each of the three branching nodes
(eight assignments in total). Independently permute the six facts into six
slots (720 orders) before constructing the prefix. In a counterfactual bundle,
hold the topology, entity identities and order fixed across all eight
assignments. Every admissible direct query (two) and composition query (four)
is included for each assignment wherever that family is evaluated. The
members of a bundle are inseparable for split and audit purposes. Competing
outgoing edges of the same subject replace the old unrelated distractors.
Entity connectivity alone cannot identify the selected branch.

### Token and causal layout

The existing FACT, QUERY1, QUERY2, ANSWER, EOS and FILL0 token IDs retain their
meanings. Every fact occupies four tokens; every routing block has eight tokens.
The proposed episode has 32 tokens, with three complete source blocks at
0..7, 8..15 and 16..23, followed by a query block:

- Direct: `[QUERY1, s, a, FILL0, ANSWER, target, EOS, FILL0]`
- Composition: `[QUERY2, s, a, b, ANSWER, target, EOS, FILL0]`

The score is the logit at 28 for target 29. The 29-token oracle prefix excludes
the target and subsequent tokens. An independent labeled-edge oracle must
resolve exactly one edge per hop. Invalid, duplicate-key or ambiguous facts
fail validation. Source blocks publish only after tokens 7, 15 and 23.
The query block cannot become visible to its own reads. The input length
changes from 24 to 32. For this mechanism-isolation proposal only, set W=K=3
to allow every completed source chunk to be selected at the answer query.
This changes the routing budget prospectively and avoids making a shortlist
bottleneck an uncontrolled variable. Selective access efficiency remains #36.
Causal, source-integrity, version, prefix-mutation and gradient checks must be
rerun with the new length and budget before execution. No architecture
equations, token IDs or frozen historical configurations are modified here.

## 3. Counterfactual and shortcut guarantees

For a fixed topology/order and label assignment, removing query relation
labels makes the visible prefixes identical within each query family, yet the
targets differ. With all queries equally weighted, any deterministic predictor
of the masked prefix has accuracy at most 1/2 on direct queries and 1/4 on
composition. Stochastic predictors independent of the hidden labels have the
same expected bounds. Removing both source and query labels also satisfies
these bounds. For a fixed topology/order and a fixed unmasked query, removing
source relation labels makes all eight label assignments identical, with
target multiplicities 4/4 (direct) or 2/2/2/2 (composition). This separately
rules out exploiting only the query labels or the entity-only graph.

These are conditional information bounds over complete balanced bundles, not
48-class marginal chance rates. No claim is made that an unmasked neural
model must use MREH or that all possible shortcuts are excluded.

The accompanying synthetic tests enumerate all 720 permutations of facts,
both query families, and all eight independent label assignments in the
source-mask check. They verify the identical masked prefix and exact target
multiplicities. They also verify relation-dependent answer changes when
source labels are swapped at fixed query and topology, the old shortcut,
and token positions. They are unit-level construction checks. There is no
production generator, registered manifest, model run or accuracy estimate.

## 4. Proposed split plan (not yet frozen)

Use first-hop label sets A0=(10,11), A1=(12,13) and second-hop sets
B0=(14,15), B1=(16,17). The seen ordered pair set is
(A0 × B0) union (A1 × B1); the held-out set is
(A0 × B1) union (A1 × B0). They are disjoint with eight pairs each, and every
individual relation label appears in both regimes in its intended role.
All four composition queries in each bundle belong to one regime. This
genuinely withholds ordered query compositions during training, while each
relation is familiar. It does introduce fixed role-specific label partitions
and two seen partners per relation; the original card had different pair
coverage. This is a narrower generalization question, to disclose and review.

Candidate group counts for feasibility/power review:

| Domain | Topology/order bundles | Episodes per bundle | Total |
| --- | ---: | ---: | ---: |
| Train (seen pairs, direct + composition) | 128 | 48 | 6,144 |
| Memorization (whole training bundles) | 16 | 48 | 768 |
| Seen composition (new bindings) | 64 | 32 | 2,048 |
| Unseen binding (direct + composition, seen pairs) | 64 | 48 | 3,072 |
| Held-out composition (new bindings, held-out pairs) | 64 | 32 | 2,048 |

The proposed memorization domain is diagnostic only. Its groups must be
selected by a deterministic hash order before training. It is the only
intentional overlap with training. In unseen binding, report family-stratified
accuracy and the equally weighted mean of the two families, regardless of
their different row counts. The held-out primary metric uses composition only.

Pre-generation design obligations:

- Assign topology groups before relation permutations and query expansion.
  Balance the two label-set combinations, query labels, target IDs, entity
  roles, source positions and orientations across groups. Never use relation
  assignment, query or target to choose fact order. The eight assignments and
  all family queries must remain complete even if group allocation is rejected.
- Define canonical topology ID over actual entity IDs and directed unlabeled
  edges, independent of fact order, relation assignment and query. Also bind
  canonical labeled source-fact sets, query/answer bindings, episode signatures
  and generator version. No topology may cross non-memorization domains.
  Review and enforce semantic binding/triple disjointness across domains,
  with no accidental overlap through relabeling/order. Fail closed on overlap.
- Group identifiers, episode index, layout, split and assignment indices are
  provenance only and cannot be presented to the model. Validate complete
  bundles and target balance, duplicate rejection, label-set coverage,
  deterministic sampling, and group-level fold assignments before deriving
  any official data hash. No official allocation or feasibility proof is
  provided by this proposal. If constraints are infeasible, revise and review
  group counts before any outcome is inspected. Do not silently drop rows.
- Publish versioned manifests and immutable provenance using the existing
  acyclic evidence principles; the new task must have a separate schema and
  generation authorization, never reuse v0.1.3 identities.

## 5. Mandatory pretraining shortcut audit

For each non-memorization evaluation domain and query family, independently
validate all of the following on complete bundles:

1. A relation-aware symbolic oracle achieves exactly 100% with a unique
   answer using only the visible prefix.
2. Group identical masked prefixes for query-label masking, source-label
   masking, and both masks. Compute the exact best deterministic accuracy
   from each group as the maximum class count divided by its size. Require
   exactly 50% for direct and 25% for composition for each mask, using the
   appropriate grouping and complete bundles. Report counts, not only ratios.
   This ceiling applies even to an oracle of the masked training/evaluation
   distribution; no predictor using only that view can exceed it on complete
   groups. An implementation exceeding it indicates leakage, incomplete
   groups, invalid masking or an audit error.
3. Implement prefix-based relation-blind baselines (position lookup,
   entity-only traversal, and query-label-only without source labels),
   plus metadata-only template/frequency and conditional-mode baselines.
   Use group-disjoint held-out folds; never split members of a bundle across
   folds. For the label-blind views require accuracy no higher than their
   exact ceilings; report family-specific results. Metadata checks may use
   a separately reviewed target-marginal tolerance and group-level
   permutation procedure; retain holistic leakage checks from the old
   contract. Do not reuse its row-level 20/512 cutoff for these new domains.
4. Require relation-query counterfactuals and fixed-query source-label
   swaps to change the oracle target as specified. Include fact-order
   permutations with unchanged semantic answer. For ambiguous, incomplete,
   corrupted or missing source facts, fail the oracle rather than silently
   assigning an arbitrary answer.

Any failure blocks official training. The generated dataset and formal
audit implementations are subsequent work after approval of this draft.
The included unit fixture tests demonstrate construction properties only.

## 6. Model comparisons and inference

The scientific question remains the incremental contribution of MREH in the
existing D=2 late-fusion model. Keep the A/B/C interventions and paired
initialization as originally defined. Report all trainable and total
parameters and active operations. In addition propose a prospective
non-relational tokenwise fusion control with no cross-node relations, matched
to A in trainable parameters and active arithmetic as closely as possible
(with residual mismatch disclosed). Specify its exact architecture, optimizer,
initialization and comparison separately before adding it to the study.
Do not identify it with diagnostic D or change historical arms.

Candidate primary analyses are A−B and A−C on the new unseen binding and
held-out composition domains (four contrasts). Retain the planned 10 paired
seeds, positive paired interval, Holm correction and 10 percentage point
minimum practical effect as starting design constraints. Reassess power,
training-token budget, update count, group-level dependence, and multiple
comparisons prospectively. Do not automatically carry the old sample size or
budget to the longer, larger task. Use seed-level paired effects for primary
inference with fixed data shared by arms; report bundle-cluster uncertainty
as a secondary diagnostic. If a matched-capacity control becomes confirmatory,
register the expanded family of tests before outcomes. No data-dependent
checkpoint selection. Record all negative and inconclusive outcomes.

Measure accuracy independently in counterfactual groups: complete-group
correctness, answer changes when relation labels change, invariance to fact
order on matched orbits, and accuracy under query/source relation masking.
A high single accuracy score is insufficient to attribute performance to
MREH. Full A/B/C controls and uncertainty are needed. Relation-sensitive
success may still arise entirely from the Core/KIA paths.

## 7. Review and execution gates

- [ ] Independent review of counterexample and proposed labeled branching
  construction, split feasibility and target balance.
- [ ] Freeze new task/specification, audit thresholds, group sizes, seeds,
  paired budget, statistics and matched-capacity control disposition.
- [ ] Implement separate versioned generator, semantic oracle, audits,
  serialization and provenance, with negative/integrity/causality tests.
- [ ] Review the actual generator and audits using synthetic fixtures and
  confirm feasibility before authorization of official dataset generation.
- [ ] Obtain recorded generation and training authorizations and pass
  preregistered audits on the immutable manifests; no outcome-bearing run
  before those gates.

This draft resolves the original fixed-layout ambiguity at the construction
level. It does not resolve #35 as a whole, prove trainability, authorize any
run or assert MREH-specific benefit.
