# Decision Card A — C3 Scientific Coverage Policy Freeze

**Status:** SCIENTIFIC POLICY SELECTED — **NOT PRODUCTION-ACTIVATED**
**Policy ID:** `npsa-g0-mreh-card-a-c3-coverage-policy-v1`
**Active contract:** `0.1.3-draft`
**Prospective `0.1.4-draft`:** NOT ACTIVE
**Baseline `main` after PR #24:** `64839b5372435401b29da18d64fac3fe68a3e6f6`
**Machine-checkable companion:** `src/npsa/experiments/mreh_isolation/card_a_coverage_policy.py`

## Decision

Adopt **C3 — Full Registered Evaluation-Domain Census** as the scientific
coverage target for Decision Card A / gate
`prefix_invariance_future_token_leakage`.

This freezes the **policy**, not production PASS. Interim production posture
for the gate remains fail-closed (`MISSING` / non-PASS) until a separate
normative activation GO.

## Why C3 (not C2)

- No scientifically accepted sparse `k` is established.
- Hash-ranked / stratified sampling does not prove near-complete coverage.
- C2+B with `k=32` retains material rare-violation miss risk.
- C3 removes within-domain episode omissions for the registered finite
  evaluation set under the existing mutation operator.
- C3 remains empirical verification, not universal causality proof.

## Locked population

Exactly the four registered evaluation domains (no full-train fifth domain):

| Domain | Episodes | Notes |
|---|---:|---|
| `memorization` | 512 | Deterministic train projection |
| `seen_composition` | 512 | Registered eval domain |
| `unseen_binding` | 512 | Registered eval domain |
| `heldout_composition` | 512 | Registered eval domain |
| **Total** | **2048** | No sampling / drop / duplicate |

Exact episode hashes are materialized only after separately authorized
registered dataset generation. Do not fabricate digests now.

## Locked model coverage

- Arms: A, B, C
- Seeds: all 10 registered paired seeds
- States: reconstructible step-0 + sealed step-600
- Intermediate steps: excluded from Card A under this policy

Runs: `3 × 10 = 30`. States: `2`.

## Locked mutation operator

Existing `audit_integrated_causality` only:

- Baseline forward
- Suffix mutations at positions 21, 8, and 16
- Operator `(token + 1) % vocab_size`
- Four forwards per audited episode/state
- Existing exact prefix-equality and causal/store checks

No new mutations. No weakened equality.

## Locked planned workload

`2048 × 30 × 2 × 4 = 491520` forwards.

This excludes training, ordinary evaluation, and the independent Card 4
diagnostic census (up to 240 sessions / 720 blocks). No wall-clock claim is
made before a separately authorized CPU preflight.

## Evidence semantics (FAIL > MISSING > PASS)

**PASS** (only after future activation) requires: complete C3 population;
reconstructible dataset/episode identities; complete arm×seed×state coverage;
correct step-0 reconstruction or sealed step-600 authority; encoder/model-state
binding; all required audits executed; no verified prefix/future-token
violation; complete reconstructible artifacts/provenance.

**FAIL:** verified causal violations, conflicting identities, invalid digests,
corrupted evidence, verified protocol breaches.

**MISSING:** required evidence absent/incomplete without a verified violation.
Missing cells remain in the denominator.

Until activation, complete clean cells still classify as **MISSING** for
production PASS purposes (`CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE = False`).

## Independence

- Card 4 remains independent of Card A episode density.
- Card 4 production PASS remains NO-GO.
- WP5 CorrectnessEvidence production PASS firewall remains closed.

## Feasibility boundary

If later CPU preflight shows C3 unaffordable, do **not** silently switch to C2.
Issue a pre-outcome amendment with cost, coverage loss, scientific limits, and
revised acceptance criteria.
