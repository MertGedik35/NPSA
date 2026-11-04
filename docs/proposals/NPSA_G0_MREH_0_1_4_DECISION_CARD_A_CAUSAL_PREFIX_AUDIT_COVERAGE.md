# Decision Card A — Causal / Prefix Audit Production Coverage

**Status:** **OPEN-SCIENTIFIC**
**Prospective parent:** `NPSA_G0_MREH_0_1_4_DRAFT_PRODUCTION_PROVENANCE_AND_EVIDENCE_NORMATIVE_ERRATUM.md`
**Baseline `main`:** `6f58fe855226a08a70641a96bc2e677baa734b96`
**Active contract:** `0.1.3-draft` (unchanged)
**Affected gate(s):** `prefix_invariance_future_token_leakage` (primary); any
store/causal production PASS that would inherit the same unresolved sample rule.

## Rule

No production PASS may depend on an unresolved coverage criterion.
Do not invent episode counts, percentages, template densities, confidence
thresholds, or alternative scientific PASS criteria in this card.

## 1. What existing contract and tests establish

- Section 9 of `0.1.3-draft` requires the correctness gate and states causal /
  prefix scientific intent without registering a **production PASS**
  digest-frozen sample census.
- Contract §11 item 5 requires causal trace audit capability for at least one
  episode per template and split as an **implementation artifact** lower bound.
  That does **not** silently select candidate C1 as the production PASS census.
- Software tests (`audit_integrated_causality` and related) demonstrate detector
  behavior on sealed fixtures; they are not a frozen production audit census.
- FAIL-before-MISSING and reconstructive evidence rules remain in force for all
  other gates.
- Related gates (e.g. KIA store audits) inherit this OPEN status unless a
  separate GO freezes an explicit non-coverage production predicate.

## 2. Scientifically defensible candidate strategies

| ID | Strategy |
|---|---|
| C1 | One sealed episode per registered template/layout class |
| C2 | Fixed denser registered sample set (explicit ID/digest list in the contract) |
| C3 | Full finite evaluation-domain census (4 domains × 512 where applicable) |
| C4 | Keep production gate state `missing` until coverage is frozen |

## 3. Correctness, cost, reproducibility

| ID | Correctness posture | Cost | Reproducibility |
|---|---|---|---|
| C1 | Covers template axes; may miss rare interactions | Low | High if digests registered |
| C2 | Stronger targeted coverage | Medium | High if list frozen |
| C3 | Strongest finite-domain option | High | High |
| C4 | Fail-closed; blocks production acceptance on this gate | None scientifically | N/A |

## 4. Exhaustive finite-domain verification

For this scoped synthetic task, episode/template spaces are finite, so C3 is
possible. That does not license silently selecting C3. Natural-language-open
exhaustiveness is out of scope.

## 5. Evidence required to choose

1. Written scientific rationale selecting C1, C2, C3, or an explicitly justified
   variant (C4 remains the default production posture until then).
2. Exact registered episode digests or selection algorithm.
3. PASS/FAIL/MISSING predicates referencing only those bytes.
4. Separate scientific-design GO amending the prospective `0.1.4-draft` erratum
   before activation unlocks production PASS for coverage-dependent gates.

## 6. Unresolved normative paragraph

```text
[OPEN-SCIENTIFIC — NOT FOR ACTIVATION]
The registered production sample set for prefix_invariance_future_token_leakage
PASS evidence is: <UNRESOLVED>.
Until filled by a separate scientific-design GO, production state for this gate
shall not be pass.
```

This card is not human peer review and not evidence of MREH mechanism benefit.
