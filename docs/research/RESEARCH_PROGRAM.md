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
