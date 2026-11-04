# Decision Card A — C2 vs C3 Scientific Coverage Design

**Status:** SCIENTIFIC COVERAGE POLICY DESIGN — **NOT ADOPTED / NOT FROZEN**  
**Document ID:** `npsa-g0-mreh-card-a-c2-vs-c3-design-2026-11-04`  
**Baseline `main`:** `77740e3cc4e641c502d9a2ff2d08277b9f07c41e`  
**Active contract:** `0.1.3-draft`  
**Prospective `0.1.4-draft`:** NOT ACTIVE  
**Authorization:** SCOPED GO — design and review only. Interim **C4 retained**.  
No automatic freeze, activation, validators, preflight, data generation, or
training/evaluation.

Prior docs (do not duplicate): PR #14 provenance design; PR #15 prospective
erratum + Decision Card A; PR #16 coverage assessment (interim C4).

**Lineage note (Card A “C2”):** Prior Card A wording treated C2 as an explicit
frozen episode ID/digest list. This design **operationalizes** that C2 as a
deterministic stratified algorithm that, after separately authorized generation,
**produces** a recorded digest list. It does not silently redefine C2 as a
weaker claim class.

Software or audit-design completion is not MREH mechanism benefit.

---

## 0. Unsupported assumptions (explicit)

The following are **not** yet established by frozen contract text or existing
source alone and must not be treated as facts:

1. That every **admissible** `domain × template × query_family` joint cell is
   nonempty after registered generation. Balance rules gate **marginal**
   template and family counts on primary domains (`balance.py`; contract §5.4);
   memorization is exempt from template-balance gates. Joint occupancy still
   needs **manifest verification after authorized generation**.
2. That a causal-audit PASS at step 0 can load a stored checkpoint file — WP4
   stores only the **step-600** diagnostic checkpoint
   (`checkpoint.py`; contract §7.5). Step-0 must be a **reconstructible encoder
   state** bound to the run’s recorded `u=000` identity (see §3.2).
3. That intermediate evaluation steps `100..500` have stored weight checkpoints
   (they do not under the active contract).
4. Any wall-clock feasibility claim for C2/C3 (no §7.2 preflight in this GO).
5. Any definitive per-stratum sample count `k` (sensitivity alternatives only).

---

## 1. Registered population and legal strata

### 1.1 Population for Card A empirical audits

**Recommended audit population:** the four registered **evaluation domains**
(512 each = 2048 episode entries):

`memorization`, `seen_composition`, `unseen_binding`, `heldout_composition`

**Not** a second pass over full `train` (2048) unless a later freeze GO
justifies it. Memorization is a **projection of train**
(`select_memorization_episodes` in `manifests.py`); including both train and
memorization would double-count underlying sealed episodes.

### 1.2 Legal stratum mask (from `REGISTERED_SPLIT_SPECS`)

Axes that exist in schema: `template ∈ {T0, T1}` (`LayoutTemplate`);
`query_family ∈ {direct, composition}` (`QueryFamily`); layout clock and
templates are contract §5.3–§5.4.

**Registered evaluation-domain family counts** (`manifests.py`):

| Domain | direct | composition | Episode count |
|---|---:|---:|---:|
| `memorization` | 256 | 256 | 512 |
| `seen_composition` | **0** | 512 | 512 |
| `unseen_binding` | 256 | 256 | 512 |
| `heldout_composition` | **0** | 512 | 512 |

**Structurally inadmissible cells** (skip; **not** dataset FAIL):

- `seen_composition × * × direct`
- `heldout_composition × * × direct`

**Maximum admissible joint cells** (domain × template × family):

```text
memorization:        2 templates × 2 families = 4
seen_composition:    2 templates × 1 family   = 2
unseen_binding:      2 templates × 2 families = 4
heldout_composition: 2 templates × 1 family   = 2
——————————————————————————————————————————————
Total legal cells:                             12
```

Do **not** treat the full 4×2×2 = 16 cross-product as required. Empty
*inadmissible* cells must not false-FAIL a valid registered dataset.

**Admissible-but-empty** joint cells after generation: sample-plan / dataset
FAIL under a freeze that requires every legal cell nonempty. Until generation,
joint nonempty status remains unverified (§0.1).

Episode identity within a cell: sealed `episode_id` (assigned before entity
sampling, contract §5.4) and `episode_sha256` (content digest after sealing).

---

## 2. Actionable candidate C2 — deterministic stratified sampling

### 2.1 Selection-key construction (outcome-independent within stratum)

For each **admissible** stratum `S = (D, template, query_family)` in the legal
mask:

1. Collect sealed episodes in domain `D` whose metadata match `S`.
2. If `|S| = 0` and the freeze requires nonempty legal cells ⇒ **FAIL**.
3. **Primary sort key:** ascending decimal `episode_id`
   (preregistered before targets/entities; independent of loss/accuracy).
4. **Tie-break:** ascending `episode_sha256` hex (must be unique within a split
   under WP1 rules).
5. Select the first `k` episodes in that order (`k` = unadopted sensitivity
   parameter; see §2.4).

**Structural bias disclosure:** ascending `episode_id` preferentially samples
low IDs. Generator defaults couple `episode_id % 2` to template assignment and
`episode_id % len(relation_pool)` to relation choice. For small `k`, within-cell
coverage is thin and **not** a uniform within-cell sample. This is acceptable
for a preregistered, outcome-independent floor; it must not be described as
representative within-cell sampling.

**Memorization membership note:** domain membership for memorization uses
lowest `episode_sha256` per family (`select_memorization_episodes`) — content
ordered by sealed bytes (includes targets). C2’s within-stratum ID sort is
outcome-independent **conditional on that already-selected set**.

**Canonical recording key** (UTF-8, no spaces):

```text
card-a/c2/v1/{domain}/{template}/{query_family}/rank-{zero_padded_rank_3}
```

Example: `card-a/c2/v1/unseen_binding/T0/direct/rank-000`.

### 2.2 Encoding / bytes and sample-plan identity

Selection uses integer `episode_id` ordering. After separately authorized
dataset generation, each selected episode is recorded as:

| Field | Source |
|---|---|
| `domain`, `template`, `query_family`, `rank` | stratum + order |
| `episode_id` | generator assignment |
| `episode_sha256`, `episode_line_sha256` | resealed store bytes |
| `source_relative_path`, `source_line_index` | binding / JSONL provenance |
| `selection_key` | string above |

**Sample-plan artifact** (required for “exact registered sampling identity”)
must also bind:

- algorithm version (`card-a/c2/v1`)
- frozen `k`
- legal stratum mask (explicit list of required cells)
- dataset / split-manifest digests (population identity)

**Do not** materialize scientific digests in this design task.

### 2.3 Memorization / train overlap

- Audit memorization-domain rows under domain label `memorization` only.
- Do **not** also audit the same `episode_sha256` again via a train census.
- If a freeze later adds train coverage, require explicit de-duplication by
  `episode_sha256`.

### 2.4 Insufficient stratum size

If `|S| < k` for any **required admissible** nonempty stratum ⇒ **production
sampling identity FAIL**. No silent reduction of `k`.  
Inadmissible cells are never required.

### 2.5 Duplicate underlying episodes

Within C2 as specified: each selected `(domain, episode_sha256)` audited at
most once per model state. Cross-domain duplicates should not occur for
non-memorization vs memorization except that memorization ⊆ train content;
train is out of population.

### 2.6 Manifest verification (after authorized generation)

Recompute domain membership, template/family labels, `episode_id` order,
resealed digests, and legal-mask occupancy against the dataset episode-binding
/ split manifests. Mismatch ⇒ FAIL.

### 2.7 Unadopted sensitivity alternatives for `k`

| `k` per legal stratum | Max episodes `E` (≤12 cells) | Why consider | Why not freeze now |
|---|---|---|---|
| 1 | ≤ 12 | Meets nonempty occupancy of every **admissible** domain×template×family cell | Single draw per cell; weak to within-cell outliers; ID-order bias |
| 2 | ≤ 24 | Cheap redundancy within cell | Still not a census; needs scientific preference |
| 4 | ≤ 48 | Stronger within-cell check | Diminishing vs C3 cost; still mutation-bound |

**No `k` is adopted here.**

C2 **audits every admissible nonempty cell under the frozen mask**; it does
**not** create occupancy. Occupancy is a dataset / mask property.

---

## 3. Model-state, arm, and seed coverage (design policy)

### 3.1 Arms and seeds

**Recommended design requirement for any future freeze of C2 or C3:** audit
**all arms A, B, C** and **all ten** `REGISTERED_PAIRED_RUN_SEEDS` (30 runs).

Reducing this set would need an explicit scientific justification in a freeze
GO (not supplied here).

### 3.2 Model states

| State | Contract reality | Design requirement |
|---|---|---|
| Step-0 / `u=000` | Encoder version
  `g0-mreh-iso/encoder-v1/seed-…/arm-…/step-000/state-{sha}` (contract §7.4);
  WP3 init + registered intervention; **no** required step-0 checkpoint file | Reconstruct weights from registered initialization + arm transform; **require** reconstructed `model_state_sha256` / encoder_version to **byte-match** the run’s recorded `u=000` identity (metrics / eval provenance). Sibling init states are FAIL |
| Final | Step-600 diagnostic checkpoint required (`checkpoint.py`; §7.5) | Load sealed checkpoint; bind to `checkpoint` / `model_state_sha256` |
| Intermediate `100..500` | Eval metrics exist; **not** stored weight checkpoints | **Out of scope** unless a separate scientific GO justifies new artifacts |

**Audited model states for workload:** `S = 2` (step-0 reconstructed + step-600).

---

## 4. Causal intervention claim boundary

Existing auditor: `audit_integrated_causality`
(`src/npsa/experiments/mreh_isolation/causal_audit.py`).

| Item | Exact behavior |
|---|---|
| Forwards / episode | 4 (baseline + 3 mutations) |
| Cut positions (call order) | 21 (`TARGET_POSITION`), then 8 (`ROUTING_BLOCK_SIZE`), then 16 (`2 * ROUTING_BLOCK_SIZE`) |
| Mutation | `(token + 1) % vocab_size` on suffix from each cut |
| Prefix compares | logits/hiddens/graph states (exact); stop depends on mutation |
| Structural checks | block spans, snapshot/publish versions, shortlist/KIA ID invisibility, routing stability |

### Claim classes

| Class | Content | C2/C3 role |
|---|---|---|
| A. Architectural invariants | KIA clock / publication rules (addendum + §5.3) | Background; not episode-census dependent |
| B. Deterministic trace validation | Snapshot/shortlist/KIA ID checks in auditor | Runs on each audited episode/state |
| C. Empirical prefix equality | Tensor equality under **registered +1 operator** | Scales with `E × S × R` |
| D. Expanded predicates | Other mutations, random suffixes, trained-only pathologies beyond +1 | **Separate scientific change GO** — not Card A silent expansion |

**Neither C2 nor C3 is exhaustive future-token verification.** Preferring C3
only increases sealed-episode coverage under the **same** operator.

Structural proofs beyond existing trace checks would need stated lemmas,
assumptions on the implementation, and separate authorization — not claimed
here.

---

## 5. Card 4 dependency

Gates:

- Card A primary: `prefix_invariance_future_token_leakage`
- Card 4: `kia_current_block_exact_record_encoder_version`

| Option | Meaning | Evidence | Limitation |
|---|---|---|---|
| 1. Shared census | Same C2/C3 episode set feeds both | One sample plan | Couples unrelated residual risks; still needs Card 4 PASS fields |
| 2. **Separate structural Card 4** (recommended) | Card 4 PASS from store/exact-record/encoder-version validators (`store_audit.py`, snapshot `validate`, encoder_version policy) on reconstructible traces at audited states — **non-coverage-density predicate** | Structural + deterministic | Must freeze Card 4 result schema; must **not** auto-PASS from Card A samples alone |
| 3. Combined hybrid | Structural Card 4 + optional shared empirical episodes | Extra assurance | Higher complexity |

**Recommendation:** Option **2**. Card A samples may be *reused opportunistically*
for Card 4 traces, but Card 4 PASS must not be granted merely because Card A
sampling succeeded.

---

## 6. Static workload comparison

Formula (existing auditor):

```text
forwards = E × 4 × S × R
```

With recommended `S = 2`, `R = 30`:

```text
forwards = E × 4 × 2 × 30 = E × 240
```

| Policy | `E` (illustrative) | Forwards | Notes |
|---|---|---|---|
| C2 `k=1` | ≤ 12 | ≤ 2 880 | Assumes all 12 legal cells nonempty |
| C2 `k=2` | ≤ 24 | ≤ 5 760 | |
| C2 `k=4` | ≤ 48 | ≤ 11 520 | |
| C3 four eval domains | 2 048 | 491 520 | Distinct entries; memorization ⊆ train content |
| C3 + full train (optional) | 4 096 | 983 040 | Double-counts memorization content if not de-duplicated |

**Distinct underlying episodes:** C3’s 2048 evaluation entries already include
512 memorization identities that are train episodes; adding full train without
de-duplication inflates work on overlapping content.

Under the same `S,R`, C3 eval census is `2048/12 ≈ 171×` the forward count of
C2 `k=1` when all legal cells are nonempty (not ~128× under a false 16-cell
mask).

CPU float64 and trace retention scale with forwards and evidence artifacts;
**no wall-clock claim** without §7.2 (NO-GO here). C3 is **not** declared
infeasible.

---

## 7. Prospective FAIL / PASS / MISSING semantics

Retain **interim C4**: production Card A gate must not be `pass` until a freeze
GO adopts a complete policy.

### If C2 were later frozen (illustrative — not adopted)

| Outcome | Condition |
|---|---|
| PASS | Sample-plan identity matches frozen algorithm + `k` + legal mask + dataset digests; every **required admissible** stratum nonempty and size ≥ `k`; every selected episode reseals to recorded digests; every arm×seed×{step-0, step-600} completes auditor success under registered +1 operator; step-0 reconstruction matches recorded `u=000` identity; structural class-B checks pass; evidence bytes reconstruct |
| FAIL | Any auditor failure, digest/manifest/mask mismatch, missing required admissible stratum, wrong encoder/checkpoint identity, corrupted evidence |
| MISSING | Required audit artifact absent for an included run/state (aggregate MISSING); known FAIL still precedes MISSING |

### If C3 were later frozen

Same semantics with `E =` full evaluation-domain census (and explicit
de-duplication rules if train is added).

PASS remains an empirical claim under the registered operator + states — **not**
a universal proof over all suffixes or unregistered weights.

---

## 8. Decision matrix and recommendation

| Dimension | C2 (stratified) | C3 (eval census) |
|---|---|---|
| Assurance on sealed axes | Covers all **admissible nonempty** domain×template×family cells under frozen mask | Covers all 2048 eval entries |
| Within-cell depth | Depends on unadopted `k`; ID-order bias | Full cell |
| Undetected classes | Same +1-operator limits; possible within-cell misses if `k` small | Same +1-operator limits |
| Forwards (`S=2,R=30`) | ~2.9k–11.5k for `k=1..4` (≤12 cells) | 491 520 |
| Reproducibility | High if algorithm + mask + digests frozen | High |
| Contract fit | Aligns with registered split family zeros; does not imply exhaustiveness | Compatible; stronger sealed coverage, same claim bound |

### Recommendation (**not adopted**)

1. **Prefer C2 over C3** for Decision Card A empirical coverage under the
   **current** mutation operator: it covers every **admissible**
   template×domain×family cell under the registered mask, stays reproducible,
   and avoids a ~171× forward multiplier that does not expand the mutation claim.
2. **Prefer designing toward `k=1` as the default freeze candidate**, with
   `k=2` as the primary sensitivity alternative for review — **neither frozen**.
3. **Keep interim C4** until a freeze GO locks algorithm, legal mask, `k`,
   states, arms/seeds, Card 4 option 2, and PASS/FAIL/MISSING text.
4. **Do not** select C3 unless a freeze review finds within-cell risk under C2
   scientifically unacceptable **and** accepts the forward budget without
   claiming mutation exhaustiveness.

**Missing evidence for a definitive `k`:** actual post-generation legal-cell
size histograms; any scientific argument that one sealed episode per admissible
cell is inadequate under the registered +1 operator; optional §7.2 timing if
latency (not science) constrains C3. Smallest next review: freeze GO choosing
`k∈{1,2}` after authorized dataset generation supplies stratum cardinalities
(still no training required for stratum counts alone).

---

## 9. Proposed normative paragraph (placeholders only where unresolved)

```text
[PROPOSAL ONLY — NOT ADOPTED — NOT FOR ACTIVATION]
Production empirical evidence for prefix_invariance_future_token_leakage shall
use Decision Card A policy C2: within each nonempty admissible evaluation-domain
stratum under the legal mask derived from REGISTERED_SPLIT_SPECS
(domain × template × query_family; excluding structurally zero direct cells in
seen_composition and heldout_composition), select the first k episodes by
ascending episode_id (tie-break episode_sha256), with k = <UNRESOLVED: 1 or 2>.
Audits run for all arms A/B/C and all ten paired seeds at (i) reconstructible
step-000 encoder state byte-matching the run’s recorded u=000 identity and
(ii) sealed step-600 checkpoint, using exactly audit_integrated_causality
(+1 mod vocab at cuts 21, 8, and 16). This is not exhaustive future-token
verification. Memorization is audited only as an evaluation domain; train is
not double-counted. Card 4 PASS uses a separate
structural/exact-record/encoder-version predicate and is not granted solely
from Card A sampling. Until this paragraph is frozen, production state remains
missing (interim C4).
```

### Explicit freeze approvals still required

1. Episode selection algorithm (this §2, pending adoption)  
2. Per-stratum `k`  
3. Population = four eval domains (train add-on yes/no) + legal stratum mask  
4. Arms × seeds = full 30 (or justified reduction)  
5. Model states = step-0 reconstructed (identity-bound) + step-600  
6. Mutation operator = current auditor only  
7. Card 4 = separate structural predicate  
8. Exact PASS/FAIL/MISSING schema fields  

---

## 10. Independent review record

### 10.1 Cursor Task methodology review

**Agent:** [Card A C2/C3 review](b96cdea1-c67b-46e8-8041-21d719f8f527)  
**Verdict (initial draft):** REQUEST-CHANGES  
**Axes:** sampling bias; model-state coverage; exhaustiveness claims; scientific
acceptability; reproducibility.

| ID | Severity | Finding | Correction in this revision |
|---|---|---|---|
| C1 | CRITICAL | Max strata claimed as 16; contradicts `REGISTERED_SPLIT_SPECS` (seen/heldout `direct=0`) | Legal mask: ≤12 admissible cells; inadmissible cells not FAIL |
| M1 | MAJOR | Required vs nonempty ambiguous | Distinguish inadmissible skip vs admissible-empty FAIL |
| M2 | MAJOR | “Forces nonempty strata” overclaim | Reworded to audit admissible nonempty cells under mask |
| M3 | MAJOR | C2 meaning shifted from digest list | Lineage note: algorithm produces recorded digests |
| M4 | MAJOR | `episode_id` order structural bias | Disclosed; not claimed representative |
| M5 | MAJOR | Memorization set content-SHA ordered | Explicit conditional independence note |
| M6 | MAJOR | Step-0 PASS binding underspecified | Require match to recorded `u=000` identity |
| M7 | MAJOR | Sample-plan must bind `k`, mask, manifests | Added §2.2 sample-plan fields |
| M8 | MAJOR | Workload / 128× used wrong `E` | Recalculated ≤12-cell budgets; ~171× vs C3 |
| nits | MINOR | Cut order, §5.3/5.4, empty §10.1 | Aligned to auditor call order; review filled |

**Post-correction posture:** claim boundaries, interim C4, freeze NO-GO, and
prefer-C2-over-C3 (same mutation claim) retained. This document remains
**NOT ADOPTED**. Review is not freeze authorization.

---

## 11. Freeze GO call

| Item | Call |
|---|---|
| Decision Card A freeze now | **NO-GO** |
| Interim C4 | **RETAIN** |
| Prefer C2 design over C3 for next freeze review | **Recommended (unadopted)** |
| Activate `0.1.4-draft` / validators / experiments | **NO-GO** |
