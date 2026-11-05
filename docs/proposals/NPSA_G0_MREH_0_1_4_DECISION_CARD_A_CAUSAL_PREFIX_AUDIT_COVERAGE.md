# Decision Card A — Causal / Prefix Audit Production Coverage

**Status:** SCIENTIFIC POLICY SELECTED (C3) — **PRODUCTION ACTIVATION NO-GO**
**Prospective parent:** `NPSA_G0_MREH_0_1_4_DRAFT_PRODUCTION_PROVENANCE_AND_EVIDENCE_NORMATIVE_ERRATUM.md`
**Policy freeze record:** `NPSA_G0_MREH_CARD_A_C3_SCIENTIFIC_COVERAGE_POLICY_FREEZE.md`
**Machine-checkable companion:** `src/npsa/experiments/mreh_isolation/card_a_coverage_policy.py`
**Baseline `main`:** `64839b5372435401b29da18d64fac3fe68a3e6f6`
**Active contract:** `0.1.3-draft` (unchanged)
**Affected gate(s):** `prefix_invariance_future_token_leakage` (primary); any
store/causal production PASS that would inherit the same unresolved sample rule.

## Rule

No production PASS may depend on an unresolved coverage criterion.
Episode hashes must not be fabricated before authorized registered dataset
generation. Production PASS remains blocked until a separate normative
activation GO.

## 1. What existing contract and tests establish

- Section 9 of `0.1.3-draft` requires the correctness gate and states causal /
  prefix scientific intent without unlocking production PASS.
- Software tests (`audit_integrated_causality` and related) demonstrate detector
  behavior on sealed fixtures; they are not a completed registered scientific
  audit.
- FAIL-before-MISSING and reconstructive evidence rules remain in force.
- Related gates inherit production non-PASS until separately activated.

## 2. Scientific coverage policy (selected)

| ID | Strategy | Status |
|---|---|---|
| C1 | One sealed episode per registered template/layout class | Rejected for Card A scientific target |
| C2 | Fixed denser registered sample set | Rejected: no accepted `k`; residual miss risk |
| **C3** | **Full finite evaluation-domain census (4 × 512 = 2048)** | **SELECTED scientific target** |
| C4 | Keep production gate non-PASS until coverage/activation | **Retained as production posture** |

## 3. Locked C3 census

- Domains: `memorization`, `seen_composition`, `unseen_binding`,
  `heldout_composition` (512 each; total 2048).
- Memorization = deterministic train projection; full train is not a fifth
  domain.
- No within-domain sampling, substitution, dropping, or duplication.
- Arms A/B/C × 10 seeds × states `{0, 600}`.
- Mutation operator unchanged: cuts 21/8/16; `(token + 1) % vocab_size`;
  4 forwards per episode/state.
- Planned workload: `2048 × 30 × 2 × 4 = 491520` forwards.
- Exact episode digests: deferred until authorized dataset generation.

## 4. Evidence semantics

Preserve **FAIL > MISSING > PASS**.

- FAIL: verified violations, identity conflicts, invalid digests, corrupted
  evidence, verified protocol breaches.
- MISSING: incomplete/absent required evidence without verified violation;
  missing cells remain in the denominator.
- PASS: unavailable while `CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE` is false.

## 5. Normative paragraph (scientific policy filled; activation closed)

```text
[SCIENTIFIC-POLICY-SELECTED — NOT FOR PRODUCTION ACTIVATION]
The registered scientific sample set for prefix_invariance_future_token_leakage
is C3: the full finite evaluation-domain census of 2048 episodes
(memorization + seen_composition + unseen_binding + heldout_composition),
audited over arms A/B/C, all 10 registered seeds, and model states {0, 600}
using audit_integrated_causality (4 forwards/episode/state; cuts 21/8/16;
mutation (token+1)%vocab_size). Planned forward count: 491520.
Exact episode digests are sealed after authorized registered dataset generation.
Until a separate normative activation GO, production state for this gate
shall not be pass. Interim C4 production posture is retained.
```

## 6. Boundaries

- H1: CONDITIONAL
- Card A production activation: NO-GO
- Card 4: independent; production PASS NO-GO
- `0.1.4-draft`: NOT ACTIVE
- WP6 / CPU preflight: separate authorization required
- Registered dataset generation / training / evaluation: NO-GO under this freeze

This card is not human peer review and not evidence of MREH mechanism benefit.
