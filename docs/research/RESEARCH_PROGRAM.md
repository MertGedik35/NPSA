# Open research program

The following issues are invitations to independent review and collaboration, not achieved results or execution authorizations.

| Area | Open issues |
| --- | --- |
| Mathematical foundations | [#45](https://github.com/MertGedik35/NPSA/issues/45), [#48](https://github.com/MertGedik35/NPSA/issues/48) |
| Memory and long context | [#36](https://github.com/MertGedik35/NPSA/issues/36), [#47](https://github.com/MertGedik35/NPSA/issues/47), [#49](https://github.com/MertGedik35/NPSA/issues/49) |
| Relational and multiscale architecture | [#35](https://github.com/MertGedik35/NPSA/issues/35), [#37](https://github.com/MertGedik35/NPSA/issues/37) |
| Learning and component interactions | [#50](https://github.com/MertGedik35/NPSA/issues/50), [#51](https://github.com/MertGedik35/NPSA/issues/51) |
| Replication and portability | [#34](https://github.com/MertGedik35/NPSA/issues/34), [#43](https://github.com/MertGedik35/NPSA/issues/43) |
| Hardware and compute collaboration | [#44](https://github.com/MertGedik35/NPSA/issues/44), [#39](https://github.com/MertGedik35/NPSA/issues/39) |
| Prior art and biological inspiration | [#38](https://github.com/MertGedik35/NPSA/issues/38) |
| Contributor onboarding | [#46](https://github.com/MertGedik35/NPSA/issues/46) |
| Publication coordination | [#40](https://github.com/MertGedik35/NPSA/issues/40) |

## Deferred mathematical research from the original specifications

| Source | Research topic |
| --- | --- |
| v1.4 §13; technical architecture Appendix F.1–F.4 | [#52](https://github.com/MertGedik35/NPSA/issues/52) Cross-scale consistency and reconstruction |
| MREH §§13–16 | [#53](https://github.com/MertGedik35/NPSA/issues/53) Certified sparse updates |
| MREH §25 | [#54](https://github.com/MertGedik35/NPSA/issues/54) Predictive reconstruction and budgeted correction |
| v1.4 §15; MREH §17; Appendix F.5 | [#55](https://github.com/MertGedik35/NPSA/issues/55) Multiscale learning and consolidation |
| v1.4 §§9–10,14–15 | [#56](https://github.com/MertGedik35/NPSA/issues/56) Memory lifecycle |
| v1.4 §§12,16–17; MREH §§18,21 | [#57](https://github.com/MertGedik35/NPSA/issues/57) Parallel computation and output contracts |

MREH §21 open questions O1–O7 map respectively to #53, #36, #52/#54, #35/#57, #55, #48/#57 and #44. These mappings preserve the distinction between current reference contracts and deferred hypotheses.

Start with a related issue, identify your proposed deliverable, and coordinate overlapping work. Negative results and counterexamples are welcome. Preserve frozen contracts and registered evidence; experiment execution requires separate approval.

## Source coverage index

Coverage means a topic has an issue, not that its mathematics or implementation has been independently verified.

| Source | Sections / research obligations | Issues |
| --- | --- | --- |
| [Original specification v1.4](../spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.pdf) | §§1–7 scope, state spaces, budgets, memory and processing depth | #34, #37, #45 |
| Same | §§8–10 PRE, exact information, distortion, storage tiers | #36, #52, #56 |
| Same | §§11–12 dendritic features, time constants, affine closure, causal delta updates | #47, #48, #57 |
| Same | §§13–16 commutation, residual error, routing, learning, output | #49, #52, #55, #56, #57 |
| Same | §§17–21 cost, training, execution order, prior art, gates | #34, #38, #44, #50, #51 |
| [MREH v0.3.1](NPSA_MREH_v0_3_1.pdf) | §§4,8–11 differentiable reference, energy terms, local transform and conditional descent | #35, #45 |
| Same | §§12–16 residuals, screening propositions, regional certificates, counterexamples and cost | #52, #53, #44 |
| Same | §§17–21 learning, parallelism, falsifiers and O1–O7 | #35, #36, #44, #48, #52–55, #57 |
| Same | §25 predictive reconstruction and budgeted correction | #54 |
| [Technical architecture editorial r1](technical-architecture-v2.3.1-editorial-r1/NPSA_Mathematical_Technical_Architecture_v2_3_1_EN.pdf) | Appendix F: cross-scale dynamics, residual bounds, budget objective, local learning and consolidation | #52, #55 |
| [Research proposal](NPSA_Scientific_Research_Proposal_v1_7_EN.pdf) | H1 selective access; H2 relational benefit; H3 integrity; H4 multiscale regions | #36, #35, #34, #37 |
| [KIA addendum](../spec/NPSA_v1.4.1_ADDENDUM.md), [integration contract](../spec/NPSA_G0_INTEGRATION_CONTRACT.md) | Frozen timing, exact records, stage isolation and publication | #34, #36, #45 |
| [Core math](../G0_CORE_MATH.md), [integrated math](../G0_INTEGRATED_MATH.md) | Equation-to-code review | #34, #45, #48 |

### Research coordination

- #45 is the cross-cutting mathematical review; mechanism-specific findings belong in #47, #48, #52–55 and #57.
- #34 reviews causal integrity; #43 isolates platform-specific fingerprints.
- #35 and #36 preserve registered hypothesis controls; #51 studies broader interactions without replacing those controls.
- #37 defines prospective regions; #52 reviews their consistency; #53 studies certified screening. #44 measures cost only after a suitable protocol is reviewed.
- Independent work is welcome under applicable licenses. Official registered experiments and changes to frozen contracts require maintainer review.

This is a section-level coverage index, not an exhaustive equation-by-equation or archive verification. Historical experiment cards and reports require a separate detailed crosswalk; no scientific gate is changed here.

## Historical contract and experiment-card crosswalk

The November 11 academic archive contains 28 entries, including inventory/checksum files and PDF/TeX pairs. The following maps selected normative and evidence documents to review tasks, not new execution gates.

| Repository source | Review issue |
| --- | --- |
| [G0_MREH_H1_STRUCTURAL_CAUSALITY_PROOF_OBLIGATIONS_2026-11-04.md](../../reports/G0_MREH_H1_STRUCTURAL_CAUSALITY_PROOF_OBLIGATIONS_2026-11-04.md) | #34 |
| [G0_MREH_STRUCTURAL_CAUSALITY_AND_REFERENCE_CORRECTNESS_AUDIT_2026-11-04.md](../../reports/G0_MREH_STRUCTURAL_CAUSALITY_AND_REFERENCE_CORRECTNESS_AUDIT_2026-11-04.md) | #34 |
| [G0_EXPERIMENT_CARD.md](../../reports/G0_EXPERIMENT_CARD.md) | #34 |
| [G0_INTEGRATION_EXPERIMENT_CARD.md](../../reports/G0_INTEGRATION_EXPERIMENT_CARD.md) | #34 |
| [NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md](../../docs/spec/NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md) | #35 |
| [G0_MREH_MECHANISM_ISOLATION_EXPERIMENT_CARD.md](../../reports/G0_MREH_MECHANISM_ISOLATION_EXPERIMENT_CARD.md) | #35 |
| [G0_MREH_WP5_STATISTICAL_CONTRACT_POST_MERGE_VERIFICATION_2026-11-04.md](../../reports/G0_MREH_WP5_STATISTICAL_CONTRACT_POST_MERGE_VERIFICATION_2026-11-04.md) | #35 |
| [G0_MREH_PR28_REGISTERED_DATASET_IDENTITY_POST_MERGE_VERIFICATION_2026-11-05.md](../../reports/G0_MREH_PR28_REGISTERED_DATASET_IDENTITY_POST_MERGE_VERIFICATION_2026-11-05.md) | #35 |
| [NPSA_v1.4.1_ADDENDUM.md](../../docs/spec/NPSA_v1.4.1_ADDENDUM.md) | #36 |
| [G0_KIA_IMPLEMENTATION_REPORT_2026-11-01.md](../../reports/G0_KIA_IMPLEMENTATION_REPORT_2026-11-01.md) | #36 |
| [G0_CORE_MATH.md](../../docs/G0_CORE_MATH.md) | #45 |
| [G0_INTEGRATED_MATH.md](../../docs/G0_INTEGRATED_MATH.md) | #45 |
| [G0_MREH_MATH.md](../../docs/G0_MREH_MATH.md) | #45 |
| [NPSA_G0_INTEGRATION_CONTRACT.md](../../docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md) | #45 |

Historical mechanism-isolation H1 (structural causality) is not proposal H1 (selective access). The historical compatibility note is not a replacement for the later integration contract. Archive headings and repository paths were inspected; full equation-level and byte-identity audit remains outstanding.

## Reference equation-level crosswalk

Verified against the three repository equation maps (Core, Integrated, MREH); this is not an independent proof.

| Reference | Review focus | Issues |
| --- | --- | --- |
| v1.4 Eq. 23 | Dendritic branch projection and activation | #48 |
| Eqs. 24–27 | Leaky/soma state and lower-triangular map | #48, #45 |
| Eq. 28 | Affine composition and prefix scan | #48, #57 |
| Eqs. 29–30 | Causal read and delta write | #34, #47 |
| Eqs. 31–32 | Row-affine composition and deferred WY/triangular solver | #47, #57 |
| Appendix A | Tensor dimensions and query/key compatibility | #45 |
| Integrated map A12/A13 | Bounded coefficients and time constants | #48, #45 |
| Integrated map: shared KIA clock | Immutable snapshot, hard membership, exact pre-fusion publication | #34, #36, #45 |
| Integrated map: late fusion | Graph output without feedback | #34, #35, #51 |
| MREH map: energy equations | Cue, relation and change terms; prototype excluded in reference | #35, #54 |
| MREH map: finite rounds | Synchronous proximal gradient, kink, internal autograd | #45, #53 |
| MREH map: isolated harness | Prefix causality versus integrated behavior | #34, #35 |

The efficient delta solver, asynchronous graph updates, prototype potential and learned acquisition remain prospective; none is a demonstrated performance or correctness result.

## Original v1.4 named equation inventory

All 35 `eq:` labels extracted from the original English LaTeX source are grouped below. Coverage denotes a review destination, not proof or implementation completeness.

| Equation labels (prefix `eq:`) | Issues |
| --- | --- |
| node, budget, storescope, arhead | #37, #44, #34, #57 |
| residual, coarse, route, correction | #52, #36, #54 |
| fixedroute, fixedkia | #36, #34 |
| rd, version, prefetch, cache | #52, #56 |
| dendrite, leaky, soma, state, 2x2, scan | #48, #45, #57 |
| read, delta, deltaaff, deltaassoc | #34, #47, #57 |
| commute, scaleloss, errorrec, errorbound | #52 |
| twolevel | #36, #56 |
| elig, plastic, consol | #55 |
| lossmain, lossaux | #50, #51 |
| cost | #44 |

Original §21 and Appendix B also specify copy/MQAR, induction/parity, oracle routing, D/L/K ablations, conditional 10–100M parameter language-model comparisons and hardware measurements (#36, #44, #49–51). Later scoped contracts remain authoritative for their registered experiments.

## MREH original PDF: detailed deferred research crosswalk

| Original source | Review destination |
| --- | --- |
| §§13.5–14, Eqs. 17–23, synchronous equivalence proposition and S1–S7 | #53, #56 |
| §15, Eq. 24, wrong-basin recall and X1–X3 counterexamples | #35, #53, #44 |
| §25, Eqs. 31–34, prediction and budgeted correction | #54 |
| §25, Eqs. 35–37, certified versus learned allocation and commutation | #52, #53, #54 |
| §25, Eq. 38 and §25.7 five falsification gates | #44, #50, #54 |

Reviewed against the original 24-page PDF text. This focused crosswalk does not certify every equation or proof in the note.

## Technical architecture and proposal coverage

Reviewed section headings and selected substantive passages in the editorial technical architecture and English proposal LaTeX sources.

| Source scope | Issues |
| --- | --- |
| Technical architecture §§1–2: scope, state ownership, clock and dependency | #34, #37, #38, #45 |
| §3: mathematical definitions, boundary cases and disclosed choices | #34–36, #45, #47, #48, #53 |
| §§4–5: record integrity, APIs, algorithms and learning | #34, #36, #45, #50, #56 |
| §6: invariants, conditional causality, gradients, complexity and acceptance | #34, #36, #44, #45, #53 |
| §7 and Appendices B/E: independent reproduction, serialization and hash | #34, #35, #43, #45 |
| §8 and Appendices A/C/D/F: limitations, alternatives, regional design and multiscale mathematics | #37, #44, #46, #52–57 |
| Proposal RQ1/H1, RQ2/H3, RQ3/H2 | #36, #34, #35 |
| Proposal RQ4 failure causes, RQ5/H4 scaling | #35, #36, #37, #44, #51 |
| Proposal work plan, resources, ethics and data management | #39, #40 |

The proposed 24-week sequence is conditional on scientific and resource decisions, not a promised calendar. Independent research remains welcome. This section-level mapping does not establish exhaustive equation coverage or independent mathematical validity.
