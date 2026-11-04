# Decision Card A — C2 vs C3 Scientific Coverage Design

**Status:** SCIENTIFIC COVERAGE POLICY DESIGN — **NOT ADOPTED / NOT FROZEN**  
**Document ID:** `npsa-g0-mreh-card-a-c2-vs-c3-design-2026-11-04`  
**Revision:** sampling-adequacy review (PR #17 follow-up)  
**Baseline `main`:** `77740e3cc4e641c502d9a2ff2d08277b9f07c41e`  
**Active contract:** `0.1.3-draft`  
**Prospective `0.1.4-draft`:** NOT ACTIVE  
**Authorization:** SCOPED GO — documentation-only sampling analysis and
corrections. Interim **C4 retained**.  
No automatic freeze, activation, validators, preflight, data generation,
training, or model execution.

Prior docs (do not duplicate): PR #14 provenance design; PR #15 prospective
erratum + Decision Card A; PR #16 coverage assessment (interim C4).

**Lineage note (Card A “C2”):** Prior Card A wording treated C2 as an explicit
frozen episode ID/digest list. This design **operationalizes** that C2 as a
deterministic stratified algorithm that, after separately authorized generation,
**produces** a recorded digest list. It does not silently redefine C2 as a
weaker claim class.

**Claim posture:** Outcome-independent selection ≠ statistically representative
sampling. Empirical episode coverage ≠ structural guarantees. Computational
savings ≠ scientific assurance. Software or audit-design completion is not MREH
mechanism benefit.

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
5. Any definitive per-stratum sample count `k`, scientifically accepted
   violation prevalence, or detection confidence threshold.
6. That SHA-256 ranking behaves as exact simple-random sampling (SRS) in finite
   strata — only an approximation under standard cryptographic mixing
   assumptions (see §2.3B).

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

**Maximum admissible joint cells** (domain × template × family): **12**.

Do **not** treat the full 4×2×2 = 16 cross-product as required.

**Illustrative within-cell sizes** (if templates split evenly — unverified until
generation):

| Domain family structure | Approx. `N` per template×family cell |
|---|---|
| memorization / unseen_binding (256 per family) | ~128 |
| seen_composition / heldout_composition (512 composition) | ~256 |

**Admissible-but-empty** joint cells after generation: sample-plan / dataset
FAIL under a freeze that requires every legal cell nonempty and of size ≥ `k`.
No silent reduction of `k` or algorithm change.

---

## 2. Selection-bias analysis and deterministic algorithms

### 2.1 Generator coupling to `episode_id` (verified)

`generate_fixture_episode` (`generator.py`):

| Mechanism | Coupling |
|---|---|
| Default template | `T0` if `episode_id % 2 == 0`, else `T1` |
| Relation pair | `relation_pool[episode_id % len(relation_pool)]` — training pool **40** pairs; heldout pool **16** pairs |
| Entity / distractor ranks | SHA-256 sort over
  `npsa-g0-mreh-iso/{dataset_seed}/{split}/{episode_id}/{namespace}/{value}` |

Integer `episode_id` is assigned before entities/relations/targets (contract
§5.4 / shortcut audit). Reproducibility of ascending-ID selection therefore
does **not** imply representativeness of relation combinations, entity rankings,
or within-cell semantic diversity.

### 2.2 Ascending-ID bias under C2 strata

C2 already conditions on `template`. Under the default generator path, a `T0`
cell contains **exactly even** IDs and a `T1` cell **exactly odd** IDs.

Two distinct coverage facts must not be conflated:

1. **Structural parity restriction (any within-template sampler):** opposite-parity
   residues of `episode_id % pool_size` are **absent from the stratum** under
   default template assignment. Hash ranking (B) does **not** restore them;
   only expanding strata (e.g. algorithm C / relation axes) could.
2. **Ascending-ID ordering bias (algorithm A only):** within the available parity
   class, selecting the lowest `k` IDs preferentially takes the **lowest
   residues** of `episode_id % pool_size` (training pool 40; heldout pool 16).
   Small `k` systematically undercovers high residues **inside** that parity
   class.

**Scientific implication:** ascending ID is outcome-independent w.r.t.
loss/accuracy, but creates **systematic within-parity relation undercoverage**
for small `k`. It must not be treated as a representative within-cell design.

### 2.3 Memorization projection bias

`select_memorization_episodes` takes the lowest `episode_sha256` per query
family. That digest seals full episode content **including targets**. Domain
membership is therefore content-ordered by design.

Any Card A sampler over the memorization domain is outcome-independent only
**conditional on that already-selected set**. This bias is inherited from WP1
and is not removed by C2 ranking. It must remain disclosed; changing
memorization membership is outside Decision Card A scope.

### 2.4 Compared algorithms (none adopted)

#### A. Ascending `episode_id` (prior PR #17 draft)

```text
sort key = (episode_id ASC, episode_sha256 ASC)
select first k
```

- Pros: simple; ID assigned pre-target.  
- Cons: systematic relation-residue bias (§2.2); no SRS-style miss-probability
  interpretation.  
- Digests may bind the resulting plan for verification but must not drive rank
  if used as primary key (content/target dependence).

#### B. Preregistered domain-separated hash ranking of episode IDs (**recommended design**)

Use **only** preregistered identity inputs independent of targets, predictions,
loss, and content digests. **Do not** rank by `episode_sha256`.

**Canonical ranking specification (proposed, unadopted):**

```text
salt = "npsa-g0-mreh-card-a-c2-rank-v1"
# Fixed ASCII salt; freeze with the algorithm. No outcome-bearing derivation.

rank_input(episode) = UTF-8 bytes of:
  salt + "/"
  + domain + "/"          # exact Split.value spellings:
                          # memorization|seen_composition|unseen_binding|heldout_composition
  + template + "/"        # exact: T0|T1
  + query_family + "/"    # exact: direct|composition
  + decimal(episode_id)   # no leading zeros; decimal ASCII digits only

rank_digest = SHA-256(rank_input).hexdigest()   # lowercase hex

sort key = (rank_digest ASC, episode_id ASC)
# Apply independently to every required admissible cell (see §7).
# Empty or |S| < k for a required cell ⇒ FAIL (not a silent skip).
select first k episodes by sort key within each required admissible cell
```

- Pros: under standard hash-mixing assumptions, breaks **order correlation**
  with ascending `episode_id` (hence the low-residue preference of A) while
  remaining fully deterministic and preregisterable before outcomes; dataset
  digests bind the plan **after** selection without determining rank.  
- Cons: not exact SRS; finite-stratum collisions/ties resolved by `episode_id`;
  does **not** restore opposite-parity residues absent from a template cell;
  does not expand registered strata to relation residues; does not fix
  memorization membership bias.  
- **Approximation claim (labeled):** under the modeling assumption that
  `rank_digest` behaves as a uniform random permutation of the stratum,
  hypergeometric miss probabilities in §2.5 apply as **illustrative
  sensitivity**, not as calibrated scientific guarantees.

#### C. Deterministic balanced / rotating selection

A round-robin over `episode_id % pool_size` (or explicit relation-pair keys)
would improve relation coverage, but:

- Relation-pair is **not** a registered Decision Card A stratum axis in the
  active contract’s Card A legal mask.
- Pool size differs by domain (40 vs 16); within template cells only one parity
  class of residues appears under default template assignment.
- Expanding Card A axes to relation residues would change the scientific
  predicate surface and needs a **separate** freeze justification.

**Not recommended as the default Card A sampler** without that separate GO.
May be listed as a future sensitivity design, not as silently adopted C2.

### 2.5 Scientific adequacy of `k` (illustrative only)

Distinguish three claim types:

| Design | What a PASS can mean |
|---|---|
| A — first-ID | Audited the lowest-ID episodes under the mask. **No** random-sampling
  miss-probability guarantee. Small `k` ≈ **smoke test** of stratum
  occupancy + operator wiring. |
| B — hash-ranked | Outcome-independent stratified sample. Under **explicit SRS
  approximation assumptions**, hypergeometric sensitivity applies. Still not
  absence-of-leakage proof. |
| C3 — full eval census | Stronger **empirical** coverage of all 2048 sealed eval
  entries under the **same** +1 operator. Still not mutation-exhaustiveness. |

**Hypothetical within-stratum miss probabilities** (SRS without replacement;
**not** a claimed violation prevalence):

Let stratum size `N`, hypothetical violators `v`, sample `k`.  
`P(miss) = C(N−v, k) / C(N, k)` when defined.

| `N` | Hypothetical rate | `v` | `k=1` P(miss) | `k=2` | `k=4` | `k=8` | `k=16` | `k=32` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | ~0.8% (v=1) | 1 | 0.992 | 0.984 | 0.969 | 0.938 | 0.875 | 0.750 |
| 128 | ~5% | 6 | 0.953 | 0.908 | 0.823 | 0.674 | 0.441 | 0.171 |
| 128 | ~10% | 13 | 0.898 | 0.806 | 0.648 | 0.414 | 0.161 | 0.019 |
| 256 | ~1% | 3 | 0.988 | 0.977 | 0.954 | 0.909 | 0.823 | 0.669 |
| 256 | ~5% | 13 | 0.949 | 0.901 | 0.811 | 0.655 | 0.423 | 0.169 |
| 256 | ~10% | 26 | 0.898 | 0.807 | 0.650 | 0.419 | 0.171 | 0.026 |

**Reading:** even under generous random-sampling assumptions, `k∈{1,2}` yields
very high miss probability for rare within-cell violations. That is a
**smoke-test / wiring floor**, not meaningful absence-of-leakage assurance.
Larger `k` improves detection odds under the same assumptions; only a census
(`k=N` / C3) drives within-stratum miss probability to zero for that operator.

**No `k` is adopted. `k=1` is not scientifically preferred.**

### 2.6 Actionable C2 candidate (updated recommendation — unadopted)

For each **admissible** stratum `S` in the legal mask:

1. Collect sealed episodes matching `(domain, template, query_family)`.
2. If `|S| = 0` or `|S| < k` for a required cell ⇒ **FAIL** (no silent `k`
   reduction; no algorithm swap).
3. Rank by algorithm **B** (§2.4).
4. Take first `k` (unresolved).
5. Record selection keys, IDs, content digests (post-generation), and
   sample-plan identity.

**Canonical recording key:**

```text
card-a/c2/v2-hash/{domain}/{template}/{query_family}/rank-{zero_padded_rank_3}
```

Algorithm version bumped to `v2-hash` to distinguish from the prior ascending-ID
`v1` draft.

### 2.7 Sample-plan identity

Must bind:

- algorithm version (`card-a/c2/v2-hash` or frozen successor)
- salt / ranking byte formula
- frozen `k`
- legal stratum mask
- dataset / split-manifest digests (population identity — verification only)

Selected rows record: domain, template, query_family, rank, `episode_id`,
`episode_sha256`, `episode_line_sha256`, source path/line, `selection_key`.

**Do not** materialize scientific digests in this documentation task.

---

## 3. Model-state, arm, and seed coverage (design policy)

### 3.1 Arms and seeds

**Recommended design requirement for any future freeze of C2 or C3:** audit
**all arms A, B, C** and **all ten** `REGISTERED_PAIRED_RUN_SEEDS` (30 runs).

### 3.2 Model states

| State | Contract reality | Design requirement |
|---|---|---|
| Step-0 / `u=000` | No required step-0 checkpoint file; encoder version / state identity in contract §7.4 | Reconstruct registered init + arm transform; **byte-match** recorded `u=000` `model_state_sha256` / encoder_version |
| Final | Step-600 diagnostic checkpoint (`checkpoint.py`; §7.5) | Load sealed checkpoint; bind identities |
| Intermediate `100..500` | Metrics only; no weight checkpoints | Out of scope without a separate GO |

**Audited model states:** `S = 2`. **Runs:** `R = 30`.

---

## 4. Causal intervention claim boundary

Existing auditor: `audit_integrated_causality` — 4 forwards; cuts at 21, then 8,
then 16; mutation `(token + 1) % vocab_size`.

| Class | Content |
|---|---|
| A. Architectural invariants | KIA clock / publication (not census-dependent) |
| B. Deterministic trace validation | Snapshot/shortlist/KIA ID checks per audited episode/state |
| C. Empirical prefix equality | Tensor equality under registered +1 operator — scales with `E×S×R` |
| D. Expanded predicates | Other mutations / pathologies — separate scientific GO |

**Neither C2 nor C3 is exhaustive future-token verification.** C3 only densifies
class-C empirical coverage under the same operator.

---

## 5. Card 4 — separate structural predicate (open requirements)

Gates remain distinct:

- Card A: `prefix_invariance_future_token_leakage`
- Card 4: `kia_current_block_exact_record_encoder_version`

**Preserve Option 2:** Card 4 PASS is a **non-coverage-density** structural /
exact-record / encoder-version predicate. Do **not** auto-PASS Card 4 from Card
A samples, and do **not** auto-PASS Card A from Card 4.

### Exact remaining requirements for independent Card 4 PASS

1. Freeze an explicit production PASS predicate that does **not** inherit Card A
   census completeness (prospective erratum currently marks Card 4 INCOMPLETE /
   inherits Card A until a separate GO).
2. Register result schema keys (at least): `store_snapshot_digest`,
   `publication_boundary_ok`, `encoder_policy` / expected `encoder_version`,
   session identity, store version where applicable.
3. Bind validators already present in software:
   `store_audit.audit_store_snapshot` / `audit_session_store`, KIA
   `snapshot.validate()`, absolute chunk-span checks, encoder_version match.
4. Specify which reconstructible traces / sessions / arms / seeds / states must
   be audited for Card 4 (may differ from Card A episode census).
5. Production evidence writer and FAIL/MISSING precedence for Card 4 artifacts
   (writer currently missing in prospective design notes).
6. Separate freeze GO text authorizing Card 4 PASS independently of Decision
   Card A sampling policy.

Until those exist, Card 4 production state remains non-`pass` (MISSING /
INCOMPLETE under interim posture).

---

## 6. Static workload comparison (updated)

```text
forwards = E × 4 × S × R = E × 4 × 2 × 30 = E × 240
```

Legal mask ≤ 12 cells. `E ≤ 12 × k` when all legal cells nonempty and sized.

| Policy | `E` (illustrative) | Forwards | Assurance note |
|---|---|---|---|
| C2 `k=1` | ≤ 12 | ≤ 2 880 | Smoke-test floor under B; weak rare-violation detection |
| C2 `k=2` | ≤ 24 | ≤ 5 760 | Still weak under §2.5 examples |
| C2 `k=4` | ≤ 48 | ≤ 11 520 | Modest sensitivity gain |
| C2 `k=8` | ≤ 96 | ≤ 23 040 | Better under ~5–10% hypothetical rates |
| C2 `k=16` | ≤ 192 | ≤ 46 080 | Stronger within-cell empirical depth; still not census |
| C2 `k=32` | ≤ 384 | ≤ 92 160 | Deeper than small `k`; for `N≈128`, `v=1` still `P(miss)=0.75` under SRS toy model — not near-census |
| C3 four eval domains | 2 048 | 491 520 | Full sealed eval empirical coverage; same operator |
| C3 + full train (optional) | 4 096 | 983 040 | De-dupe memorization if used |

C3 eval census ≈ `2048/(12k)` × C2 forwards (e.g. ~171× vs `k=1`, ~21× vs
`k=8`, ~11× vs `k=16`).

**Savings from small `k` are computational, not scientific equivalence to C3.**
No wall-clock feasibility claim. C3 is not declared infeasible.

---

## 7. Preregistration and dataset timing

### Must be frozen **before** outcome-bearing scientific use

(At minimum before observing causal-audit outcomes, losses, accuracies, or other
performance signals that could select `k`/algorithm post hoc.)

1. Selection algorithm (recommended design: **B** / `v2-hash`)  
2. Per-stratum `k`  
3. Legal stratum mask + evaluation population  
4. **Required-cell set** — explicitly whether all ≤12 legal cells are mandatory,
   including memorization `template × family` joints (memorization is exempt
   from template-balance gates, so joint occupancy is not guaranteed by balance
   alone)  
5. Arms × seeds × model states  
6. Mutation operator = current auditor only  
7. Card 4 independence decision (Option 2)  
8. PASS/FAIL/MISSING schema fields  

Dataset digests **bind** the realized sample plan after authorized generation;
they must not rewrite ranking or `k`.

### Fail-closed on occupancy

If generation reveals `|S| < k` for any **required** admissible cell, or a
required admissible cell is empty:

- **FAIL** the sample plan / dataset for Card A production purposes.
- Do **not** interpret “nonempty” wording as permission to skip empty required
  cells.
- Do **not** silently reduce `k`, drop cells, or switch to algorithm A/C.
- A new algorithm, `k`, or required-cell set needs a **new** preregistered freeze
  GO — not an in-run adaptation.

Algorithm/`k` must not be chosen after inspecting scientific audit outcomes.
Stratum **cardinality** inspection after generation (without audit outcomes) may
inform a later freeze GO only if declared as a separate pre-outcome review; it
does not authorize silent policy change inside an already-frozen plan.

---

## 8. Prospective FAIL / PASS / MISSING semantics

Retain **interim C4**: production Card A gate must not be `pass` until a freeze
GO adopts a complete policy.

### If C2 were later frozen (illustrative — not adopted)

| Outcome | Condition |
|---|---|
| PASS | Sample-plan matches frozen algorithm B + salt + `k` + mask + dataset digests; every required admissible stratum size ≥ `k`; selected episodes reseal; every arm×seed×{step-0, step-600} auditor success under registered +1 operator; step-0 matches recorded `u=000`; class-B checks pass; evidence reconstructs |
| FAIL | Auditor failure; digest/manifest/mask mismatch; occupancy &lt; `k`; wrong identities; corrupted evidence |
| MISSING | Required audit artifact absent; FAIL still precedes MISSING |

### If C3 were later frozen

Same semantics with full evaluation-domain census (`E = 2048` entries).

PASS remains an empirical claim under the registered operator + states — **not**
a universal proof, and **not** a structural proof of class A/B beyond audited
traces.

---

## 9. Decision matrix and recommendation

| Dimension | C2 hash-ranked (B) | C3 eval census |
|---|---|---|
| Axis coverage | All admissible nonempty legal cells | All 2048 eval entries |
| Within-cell depth | Unresolved `k`; illustrative sensitivity in §2.5 | Full cell |
| Relation-residue bias | Much weaker than ascending ID under hash assumptions | Full empirical mix in domain |
| Undetected classes | Same +1-operator limits; residual sampling miss risk | Same +1-operator limits |
| Forwards | `12k × 240` | 491 520 |
| Reproducibility | High if frozen | High |
| Scientific meaning of small `k` | Smoke-test / wiring — **not** absence-of-leakage | Stronger empirical coverage |

### Recommendation (**not adopted**)

1. **Selection design (if C2 is chosen):** prefer algorithm **B** (`v2-hash`)
   over ascending ID (A). Do not adopt A given within-parity low-residue
   undercoverage. Do not expand to relation-axis rotation (C) without a
   separate GO. Choosing B does **not** by itself choose C2 over C3.
2. **`k`:** **leave unresolved.** Do **not** present `k=1` (or `k=2`) as
   scientifically preferred. Treat `k∈{1,2}` as smoke-test sensitivity only.
   Any freeze that claims meaningful within-cell empirical assurance must either
   justify a larger `k` under explicit assumptions or choose C3.
3. **C2 vs C3:** Stratified C2+B is a **candidate structure** for axis
   completeness and reproducibility; **computational savings are not scientific
   equivalence to C3**. If the freeze review requires near-zero within-stratum
   miss risk for rare hypothetical violations under the registered operator
   without accepting sampling assumptions, prefer **C3** (or C2 with large `k`
   up to cell size). Structure ≠ automatic preference for C2.
4. **Interim C4 retained.** Decision Card A freeze **NO-GO** until algorithm,
   `k`, required-cell set, mask, states, Card 4 independence, and PASS text are
   explicitly approved.
5. Registered scientific predicates unchanged.

**Missing evidence for definitive `k`:** accepted scientific risk tolerance for
within-cell miss probability; post-generation legal-cell size histograms
(pre-outcome); optional §7.2 timing if logistics constrain C3. Smallest next
review: freeze GO choosing among `{C2+B with justified k, C3}` **before**
outcome-bearing audits.

---

## 10. Proposed normative paragraph (placeholders)

```text
[PROPOSAL ONLY — NOT ADOPTED — NOT FOR ACTIVATION]
Production empirical evidence for prefix_invariance_future_token_leakage shall
use Decision Card A policy C2 with preregistered hash ranking
(card-a/c2/v2-hash): within each nonempty admissible evaluation-domain stratum
under the legal mask from REGISTERED_SPLIT_SPECS (≤12 cells; excluding
structurally zero direct cells in seen_composition and heldout_composition),
rank episodes by SHA-256 of
UTF8(salt + "/" + domain + "/" + template + "/" + query_family + "/"
+ decimal(episode_id)) with salt frozen as
"npsa-g0-mreh-card-a-c2-rank-v1" and exact tokens
domain∈{memorization,seen_composition,unseen_binding,heldout_composition},
template∈{T0,T1}, query_family∈{direct,composition}, tie-break ascending
episode_id, and select the first k episodes, with
k = <UNRESOLVED — not 1 by default>.
Do not rank by episode_sha256. Required-cell set
(including memorization joints) must be frozen; empty or undersized required
cells are FAIL (no silent k reduction or cell drop). Audits cover arms A/B/C
and all ten paired seeds at (i)
reconstructible step-000 state matching recorded u=000 identity and (ii) sealed
step-600 checkpoint, using exactly audit_integrated_causality (+1 mod vocab at
cuts 21, 8, 16). This is empirical coverage under that operator, not exhaustive
future-token verification and not a structural proof. Memorization is audited
only as an evaluation domain. Card 4 PASS uses a separate
structural/exact-record/encoder-version predicate and is not granted from Card A
sampling. Until frozen, production state remains missing (interim C4).
```

### Explicit freeze approvals still required

1. Episode selection algorithm (B recommended if C2)  
2. Per-stratum `k` (unresolved; not defaulting to 1)  
3. Population + legal mask (+ train add-on yes/no)  
4. Required-cell set (including memorization joints)  
5. Arms × seeds = full 30 (or justified reduction)  
6. Model states = step-0 identity-bound + step-600  
7. Mutation operator = current auditor only  
8. Card 4 independent PASS requirements (§5)  
9. Exact PASS/FAIL/MISSING schema fields  

---

## 11. Independent review record

### 11.1 First Cursor Task review (initial PR #17 draft)

**Agent:** [Card A C2/C3 review](b96cdea1-c67b-46e8-8041-21d719f8f527)  
**Verdict:** REQUEST-CHANGES → corrections applied (legal ≤12 mask, etc.).

### 11.2 Second Cursor Task review (sampling-adequacy revision)

**Agent:** [Sampling adequacy re-review](bfc786b9-c802-479a-a640-31ecb6c0c00c)  
**Verdict:** APPROVE-WITH-CORRECTIONS  
**Focus:** ID-selection bias; hash vs ID ranking; `k` adequacy / smoke-test
overclaim; C2/C3 assurance vs cost; preregistration timing; Card 4 open list;
freeze NO-GO / interim C4 preservation.

| ID | Severity | Finding | Correction evidence |
|---|---|---|---|
| M1 | MAJOR | Opposite-parity residue gap misattributed to ascending ID | §2.2 split: structural parity restriction vs A-only low-residue bias |
| M2 | MAJOR | B Pros overclaimed breaking `% 2` | Softened: B breaks ascending-order correlation only |
| M3 | MAJOR | `k=32` “approaches dense” contradicted §2.5 | Workload note cites `P(miss)=0.75` for `N=128,v=1` |
| M4 | MAJOR | “Nonempty” readable as silent skip | Rank spec + §7: required empty/`|S|<k` ⇒ FAIL |
| M5 | MAJOR | Required memorization joints underspecified | Explicit freeze item for required-cell set |
| nits | MINOR | Exact rank spellings; soft C2 tilt | Enumerated UTF-8 tokens; “structure ≠ choose C2” |

**Post-correction status:** methodology review findings addressed in this
revision. Document remains **NOT ADOPTED**. Review is not freeze or merge
authorization.

---

## 12. Freeze GO call

| Item | Call |
|---|---|
| Decision Card A freeze now | **NO-GO** |
| Interim C4 | **RETAIN** |
| Prefer hash-ranked C2 design (B) over ascending ID | **Recommended (unadopted)** |
| Prefer specific `k` (including 1) | **NO — unresolved** |
| Prefer C3 when rare-violation miss risk is unacceptable without sampling assumptions | **Recommended alternative (unadopted)** |
| Activate `0.1.4-draft` / validators / experiments | **NO-GO** |
| Documentation-only merge of this analysis into `main` | Deferred to human review; **PR merge not authorized by this GO** |
