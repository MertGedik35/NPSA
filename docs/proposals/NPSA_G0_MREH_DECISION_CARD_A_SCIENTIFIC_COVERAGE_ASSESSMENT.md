# Decision Card A — Scientific Coverage Assessment and Decision Proposal

**Status:** SCIENTIFIC ASSESSMENT / DECISION PROPOSAL — **NOT ADOPTED**
**Document ID:** `npsa-g0-mreh-decision-card-a-scientific-coverage-2026-11-04`
**Baseline `main`:** `6f58fe855226a08a70641a96bc2e677baa734b96`
**Reference PR #15 HEAD:** `c42998ca10ca0809f0d54f9dcd501cd9002317f1`
**Active contract:** `0.1.3-draft`
**Prospective contract:** `0.1.4-draft` (**not activated**)
**Authorization:** SCOPED GO — scientific coverage assessment and decision proposal
only. No automatic coverage freeze, no validators, no experiments, no merge of
activation text.

This document does **not** freeze sample counts, digests, seeds, model states,
or thresholds. Recommended policy below remains a proposal until a separate
Decision Card A freeze GO.

Software correctness is not evidence of MREH mechanism benefit.

---

## 1. Scientific question and claim boundary

**Question.** What registered empirical episode coverage (if any) is scientifically
adequate for a production PASS of the Section 9 correctness gate
`prefix_invariance_future_token_leakage` (and related store/causal production
PASS predicates that would inherit the same sample rule) under prospective
`0.1.4-draft` evidence schemas?

**Claim boundary.**

- In scope: fail-closed evidence that the implemented D=2 late-fusion G0
  reference, under registered A/B/C interventions, does not exhibit the
  audited future-token / prefix-invariance failures on a **registered** sample
  of sealed episodes.
- Out of scope: proof over all possible token strings; proof over all possible
  suffix mutations; claims of MREH mechanism benefit; changing Section 8
  statistics; inventing new scientific PASS predicates without a separate change
  proposal.

**Guarantee classes (must stay distinct):**

| Class | Source examples | What it establishes |
|---|---|---|
| Mathematical / structural | KIA causal clock, read-before-write, publication after block end (`docs/spec/NPSA_v1.4.1_ADDENDUM.md`; contract §5.3) | Intended invisibility rules of the architecture |
| Deterministic software tests | `tests/test_mreh_isolation_causal_audit.py` on fixture models | Detector and invariant checks on specific tiny models/fixtures |
| Sampled empirical execution | `audit_integrated_causality` on concrete sealed episodes and concrete weights | Observed prefix equality under the **registered mutation family** for those episodes/states |

A production PASS that depends only on class-2 fixtures without a registered
class-3 census (or an explicit structural-only predicate) would conflate
software tests with scientific correctness evidence.

---

## 2. Existing contract and implementation evidence

### 2.1 Active contract

- **§5.3:** absolute 24-token layout; three routing blocks of size 8; current
  query block unpublished until after position 23.
- **§5.4 / §6.1:** two layout templates (`T0`/`T1`); query families
  `direct`/`composition`; splits `train` (2048), evaluation domains of 512,
  memorization = 512-train projection (256+256 by family SHA order).
- **§9:** requires “end-to-end prefix-invariance tests at the answer logit” and
  KIA current-block invisibility / exact-record validation among correctness
  gates; does **not** freeze a production sample cardinality or digest list.
- **§10:** future-token leakage / prefix-invariance failure is a stop condition.
- **§11 item 5:** requires “a causal trace audit for at least one episode per
  template and split” as a **required implementation artifact** capability /
  lower bound — **not** a production PASS acceptance threshold and **not**
  automatic adoption of Card A candidate C1.

### 2.2 Empirical auditor (`audit_integrated_causality`)

File: `src/npsa/experiments/mreh_isolation/causal_audit.py`

Per call (one episode, shape `[1,24]`, `eval`, `no_grad`):

1. **Four forward executions:** baseline;
   suffix mutation from `TARGET_POSITION` (21);
   suffix mutation from `ROUTING_BLOCK_SIZE` (8);
   suffix mutation from `2 * ROUTING_BLOCK_SIZE` (16).
2. **Mutation operator:** `_mutate_suffix` replaces
   `tokens[:, start:]` with `(tokens + 1) % vocab_size` — a **single fixed**
   residue class, not an enumeration of the mutation family.
3. **Prefix tensor equality (exact `atol=0`):** fused/unfused logits,
   pre-fusion/fused hidden, stage hiddens, MREH graph states — compared up to
   stops `ANSWER_POSITION+1` (21), `8`, or `16` depending on mutation.
4. **Block / snapshot invariants:** spans `((1,8),(9,16),(17,24))`;
   `snapshot_version == chunk_id`; `published_version == chunk_id+1`; current
   chunk invisible in snapshot/shortlist/KIA selected IDs; routing query and
   shortlist stable under target and query-block mutations; answer-prefix KIA
   context equality under target mutation.

### 2.3 Tests

`tests/test_mreh_isolation_causal_audit.py`: positive path on one
`sealed_episode` fixture with a tiny constructed `IntegratedNPSA`; rejects wrong
shapes; rejects a synthetic query-block leak. These are **deterministic software
tests**, not a registered production census.

### 2.4 Related structural validators

`store_audit.py` / KIA snapshot `validate()` check exact-record and encoder
version integrity for a snapshot — complementary to, not a substitute for,
prefix-invariance empirical audits.

### 2.5 PR #14 / PR #15 posture

Merged design and prospective erratum keep Decision Card A
**OPEN-SCIENTIFIC**; production PASS must not depend on unresolved coverage;
COMPLETE verifier cards for this gate remain incomplete until freeze.

---

## 3. Finite registered task dimensions

| Dimension | Registered extent |
|---|---|
| Training split | 2048 episodes |
| Memorization projection | 512 of train (256 direct + 256 composition) |
| Non-train eval splits | `seen_composition`, `unseen_binding`, `heldout_composition` × 512 |
| Layout templates | `T0`, `T1` (FILL0/FILL1) |
| Query families | `direct`, `composition` |
| Routing blocks | 3 absolute spans |
| Model arms | A, B, C |
| Paired seeds | 10 registered seeds |
| Eval checkpoints | 7 registered steps including step 0 |

**Important limitation:** a full census of registered evaluation episodes still
covers only those sealed sequences under the **fixed +1 suffix mutation**, not
all possible future-token mutations (`vocab_size^(24-start)` per cut). Calling
C3 “exhaustive verification” would be false.

---

## 4. C1–C4 comparison

### C1 — One sealed episode per registered template/layout class

| Aspect | Assessment |
|---|---|
| Intended scope (Card A wording) | Minimal template/layout axes |
| If aligned to §11.5 literally | ≥ 1 episode × template × **split** (e.g. 2×4 = 8 primary-split episodes if memorization omitted; more if memorization counted separately) |
| Guarantees | Existence of working audit path on those classes; weak evidence of absence of leakage elsewhere |
| Missed failures | Other query families if not crossed; other entities/relations; trained vs init weights; arms/seeds not audited; mutations beyond +1 |
| Reproducibility | High if digests registered |
| Cost drivers | Tiny episode count × 4 forwards × chosen model states |
| Validator deps | `audit_integrated_causality` (+ optional store audits) |
| Model states | **Unresolved** (init / step-0 / final checkpoint / all) |
| §9 compatibility | Satisfies artifact spirit of §11.5; **insufficient alone** as production PASS without explicit scientific justification |

**§11.5 must not be silently promoted to the scientific acceptance threshold.**

### C2 — Fixed denser registered sample set (explicit ID/digest list)

| Aspect | Assessment |
|---|---|
| Intended scope | Explicit preregistered digests spanning chosen axes (template × split × family, etc.) |
| Guarantees | Stronger than C1 **along registered axes only** |
| Missed failures | Same mutation-family and model-state gaps unless separately specified |
| Reproducibility | Highest when digests frozen in contract |
| Cost | Linear in list size × states × arms/seeds |
| §9 compatibility | Compatible if list and PASS/FAIL bytes are frozen; list content is the scientific choice |

### C3 — Full finite evaluation-domain census

| Aspect | Assessment |
|---|---|
| Intended scope | The four registered evaluation domains of 512 each —
  `memorization`, `seen_composition`, `unseen_binding`, `heldout_composition`
  (2048 sealed episodes). Full `train` (2048) is an optional add-on, not implied
  by “4×512”. |
| Guarantees | Strongest among **registered sealed episodes** under the fixed mutation operator |
| Missed failures | Still not all suffix mutations; still depends on which weights/arms/seeds are run |
| Reproducibility | High |
| Cost | See §7 static model — large if crossed with 30 runs × multiple checkpoints |
| §9 compatibility | Compatible as an empirical policy; **not necessary** solely because the set is finite; not “exhaustive” in the mutation sense |

### C4 — Keep production gate `missing` until coverage frozen

| Aspect | Assessment |
|---|---|
| Guarantees | Fail-closed: no forged production PASS via invented density |
| Cost | None scientifically |
| §9 compatibility | Correctness eligibility blocked for studies needing this gate PASS — consistent with PR #15 §2.9 |

---

## 5. Causal intervention coverage (current auditor)

| Question | Finding |
|---|---|
| Suffix mutations exercised | Exactly three cut points: 21, 8, 16; values shifted by +1 mod vocab |
| Outputs/prefixes compared | Logits (fused/unfused), hiddens (pre-fusion/fused/stage), graph states; KIA answer-prefix context under target mutation |
| Block visibility / snapshot | Chunk ID, snapshot/published versions, shortlist/KIA ID invisibility, span contract |
| Mutation family | Fixed residue, **not** a larger enumerated family |
| Init vs after training | Function is state-agnostic; **callers** decide weights. Current unit tests use freshly constructed tiny models (≈ init), not registered trained checkpoints |
| Arms / seeds | Not selected inside the auditor; production policy must state whether A/B/C and which seeds/states are mandatory |
| Structural vs statistical | Snapshot/shortlist/KIA ID checks are structural/deterministic on the trace; prefix tensor equality is empirical on weights+tokens under the mutation operator |

**Combined structural + empirical audit is preferable to increasing episode counts alone**, because larger C3 under only +1 mutations and unspecified weights still leaves major holes. Expanding mutation families or adding structural lemmas would be a **separate scientific change proposal**, not silently folded into Card A freeze.

---

## 6. Static computational assessment (no execution)

Let:

- `E` = audited sealed episodes
- `F = 4` forwards per episode (current auditor)
- `S` = model states audited (e.g. 1 = final only; 2 = step-0 + final; …)
- `R` = runs (arm×seed). Full registered study has `R = 30`
- `M = 1` mutation family as implemented (not a count of all possible suffixes)

**Known workload counts (not wall-clock):**

| Policy sketch | `E` (illustrative) | Forwards if `S=1`, one model | Forwards if `S=1`, all `R=30` | Forwards if `S=2`, all `R=30` |
|---|---|---|---|---|
| C1 minimal templates only (2) | 2 | 8 | 240 | 480 |
| C1 as §11.5 template×split (2×4) | 8 | 32 | 960 | 1920 |
| C2 example denser (e.g. 2×4×2 family = 16) | 16 | 64 | 1920 | 3840 |
| C3 eval domains (4×512) | 2048 | 8192 | 245760 | 491520 |
| C3 + full train (2048 more) | 4096 | 16384 | 491520 | 983040 |

**Not estimated here:** seconds per forward on registered float64 CPU models
(requires §7.2 preflight / actual timings — **NO-GO** in this task). Cost ranking
is therefore by forward count and artifact retention (four traces’ worth of
compared tensors per episode/state, plus sealed episode digests).

Retention: production evidence must store reconstructible episode digests,
model/checkpoint digests, auditor identity (`module`/`symbol`/`source_commit`),
and pass/fail matrix — not necessarily full activation tensors if digests of
canonical reports suffice (format still OPEN in verifier cards).

---

## 7. Recommended coverage policy (**proposal only — not frozen**)

### Recommendation: **retain interim C4** (not a Card A freeze selection)

This is the fail-closed **default while Card A remains OPEN-SCIENTIFIC**. It is
**not** a recommendation to freeze Card A as permanent never-PASS. Permanent
C4 would itself require an explicit scientific justification in a freeze GO.

**Rationale.**

1. Available evidence does **not** justify freezing C1 as production PASS:
   §11.5 is an implementation artifact minimum; template/layout coverage alone
   misses query-family, weight-state, arm/seed, and mutation-family gaps.
2. C2 could be a useful compromise **after** axes, digests, arms/seeds, and
   model states are scientifically specified — those parameters are still open.
3. C3 is computationally countable and strongest on sealed episodes, but is
   **not necessary merely because the domain is finite**, does **not** exhaust
   suffix mutations, and is unjustified without answering the same state/arm
   questions; crossing C3 with all 30 runs and multiple checkpoints is a large
   forward budget before any timing evidence.
4. A separate structural-proof requirement (beyond existing trace checks) is
   **not** proposed for silent adoption; if desired, it needs its own scientific
   change proposal.
5. Therefore production PASS for coverage-dependent gates should remain
   unavailable (**interim C4** / `missing`) until a freeze GO resolves the
   outstanding decisions in §9.

### Explicit PASS / FAIL / MISSING implications (while interim C4 holds)

- Production `prefix_invariance_future_token_leakage`: **must not be `pass`**;
  default **`missing`** (or FAIL only if a reconstructible audit artifact
  reports failure on whatever samples were run — known FAIL still precedes
  MISSING).
- Related gates that inherit the same unresolved sample rule: same posture
  unless a separate GO freezes a non-coverage predicate.
- Study correctness eligibility requiring this gate PASS: **blocked**.

### Non-binding adequacy floor for a future freeze GO (not adopted here)

Any freeze that unlocks production PASS should, at minimum, explicitly decide:

1. Digests spanning **template × split × query_family** (or a documented weaker
   set with scientific justification — template-only C1 alone is insufficient).
2. Mandatory **model-state** policy (must not silently equal fixture-init-only
   software tests).
3. Explicit **A/B/C × paired-seed** policy.
4. PASS claim bound to the **registered mutation operator** (three +1 suffix
   cuts in `audit_integrated_causality`) unless a separate predicate-change GO
   expands it — gate naming must not imply broader future-token exhaustiveness.
5. Exact digests / selection algorithm and PASS/FAIL/MISSING byte predicates.

Then choose C2, C3, or a *justified* weaker registered set.

### What would be required to leave interim C4 (future freeze GO — not done here)

1. Choose C1, C2, C3, or an explicit hybrid meeting the floor above (or justify
   exceptions).
2. Freeze exact sealed episode digests / selection algorithm.
3. Freeze mandatory arms, seeds, and model states (init / step-0 / final / …).
4. Freeze whether the mutation operator remains the three +1 cuts or expands
   (expansion = separate predicate change proposal).
5. Write PASS/FAIL/MISSING predicates referencing only those bytes; qualify the
   scientific claim to the registered operator.
6. Amend prospective `0.1.4-draft` / Decision Card A unresolved paragraph.

---

## 8. Proposed normative wording (**NOT YET ADOPTED**)

```text
[PROPOSAL ONLY — NOT ADOPTED — NOT FOR ACTIVATION]
Until a Decision Card A freeze GO registers an explicit production sample set
(and model-state / arm / seed / mutation policy), the production evidence state
for prefix_invariance_future_token_leakage shall not be pass. Section 11 item 5
remains an implementation-artifact lower bound and is not the production PASS
acceptance threshold. Any future PASS shall claim invariance only under the
registered audit mutation operator (suffix +1 mod vocab at the three registered
cut positions), unless a separate predicate-change GO expands that operator.
Full registered-episode census under those mutations is not exhaustive
future-token verification.
```

---

## 9. Outstanding scientific decisions

1. Production sample set: C1 / C2 / C3 / hybrid (content still open).
2. Whether memorization and/or full train are in-scope for this gate.
3. Mandatory crossing with template × split × query_family.
4. Mandatory arms (A/B/C) and paired seeds.
5. Mandatory model states (initialization, step-0 eval, final checkpoint, …).
6. Whether mutation family stays fixed +1 cuts or requires a separate predicate
   expansion GO.
7. Whether Card 4 (KIA store) shares this census or gets an independent
   non-coverage predicate.
8. Exact evidence artifact schema fields (verifier card still INCOMPLETE).

---

## 10. Independent review record

### 10.1 Cursor Task review (ACCEPT WITH FIXES)

Reviewer: Cursor Task agent (`8b35a5c3-72b9-474e-88bb-a39395e44f6f`), fresh
context, read-only. **Not** human peer review. **Not** freeze authorization.
**Not** activation approval.

| Severity | Finding | Resolution in this revision |
|---|---|---|
| MEDIUM | “Retain C4 / GO” readable as permanent Card A freeze | Relabeled **interim C4**; freeze remains NO-GO |
| MEDIUM | Future PASS could over-claim beyond +1 mutation operator | Freeze floor + proposed wording qualify claim to registered operator |
| MEDIUM | Next-GO adequacy floor thin | Added non-binding floor (template×split×family, states, arms/seeds, operator bound) |
| LOW | C3 “4×512” domains implicit | Named memorization + three non-train eval domains |

---

## 11. Freeze GO recommendation

| Item | Call |
|---|---|
| Decision Card A **freeze** now | **NO-GO** |
| Retain **interim** C4 / production `missing` while OPEN | **Recommended default** (not a freeze selection) |
| Next scientific-design GO | Meet §7 adequacy floor; then choose C2 or C3 (or justified weaker set) with digests |
| Activate `0.1.4-draft` / validators / experiments | **NO-GO** under this document |
