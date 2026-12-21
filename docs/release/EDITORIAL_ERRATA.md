# Editorial errata and figure interpretation

Date: 22 December 2026. These corrections apply to the dated research materials as identified; frozen source files and historical reports are unchanged. This is not a new mathematical revision.

The separately versioned [editorial r1](../research/technical-architecture-v2.3.1-editorial-r1/README.md) incorporates the three confirmed bibliography fixes and aligns the five technical diagrams; the original source-era draft remains available.

## Bibliography — confirmed corrections

| Affected document | Correction | Verification |
| --- | --- | --- |
| Technical architecture v2.3.1 English review draft, References | Poirazi, Brannon and Mel (2003): the DOI contains `(03)`, not `(5)`. | [PubMed record](https://pubmed.ncbi.nlm.nih.gov/12670427/) |
| Technical architecture v2.3.1 English review draft, References | Parikh and Boyd (2014), *Proximal Algorithms*: volume 1, issue 3 (not issue 5), pp. 127–239. | [Author bibliography](https://www.nparikh.org/publications/prox_algs/) · [DOI](https://doi.org/10.1561/2400000003) |
| Technical architecture v2.3.1 English review draft, References | Gerstner et al. (2018): the cited DOI is right, but the subtitle should identify experimental support of neo-Hebbian three-factor learning rules, not theoretical analyses. | [Publisher record](https://doi.org/10.3389/fncir.2018.00053) |

Selected other records checked include Fast Feedforward Networks ([arXiv](https://arxiv.org/abs/2308.14711)), Native Sparse Attention ([ACL](https://aclanthology.org/2025.acl-long.1126/)), Gated Delta Networks ([NVIDIA research](https://research.nvidia.com/publication/2025-04_gated-delta-networks-improving-mamba2-delta-rule)) and predictive coding tutorial/survey ([DOI](https://doi.org/10.1145/3797870)). Full bibliography and contextual claim review remain pending. Do not infer scientific equivalence or validation from a correctly identified citation.

The technical architecture translation's references to a private research archive describe its original source-era status. Current repository paths are linked in the [publication index](PUBLICATION_INDEX.md). The v1.7 proposal retains its historical filename and discloses inconsistent older embedded version labels; it does not supersede the frozen specification.

## Figure 1 — interpretation boundaries

The README figure is a conceptual illustration of the v1.4 core hypothesis, not an implementation contract. In particular:

- The stage-local associative read uses the previous memory state at time t−1; the delta update produces a new state at t, available to the next causally permitted read. The drawing's temporal arrow must not be interpreted as an update to the previous state.
- The two structured state components are coupled by a **lower-triangular** per-coordinate transition: dendritic state can contribute to integrated state, not arbitrary two-way recurrence. The bidirectional coupling glyph is schematic, not a mathematical feedback edge.
- In PRE, coarse context and selected detail depend on the stage query; selected record/residual access is downstream of the budgeted selection. Illustrative store-to-PRE lines do not authorize reading all detail or bypassing routing.
- D and L are symbolic design dimensions. The frozen first reference uses two learned stages and a root-plus-chunk store; these are not architecture-wide maxima. Its KIA block-start selection and read visibility are defined by the addendum and integration contract.
- Figure 1 intentionally excludes MREH late fusion and future specialized functional regions. The integrated reference diagram covers the scoped implementation; its dense, ephemeral relational graph does not feed back into Core or KIA.

Use [v1.4](../spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.pdf), [v1.4.1](../spec/NPSA_v1.4.1_ADDENDUM.md), and the [integration contract](../spec/NPSA_G0_INTEGRATION_CONTRACT.md) as authoritative sources. The author-selected PNG remains Figure 1. A separate [editable technical vector companion](../../assets/npsa-core-hypothesis.svg) makes the causal ordering and coupling direction explicit; it is a schematic and awaits independent review.

## Historical references

Five agent-review links in four historical proposal/report files point to private-session UUIDs rather than repository files. They are not public evidence or reproducible citations. Preserve the dated source records rather than inventing replacement evidence. The affected files are:

- [Card A coverage design](../proposals/NPSA_G0_MREH_CARD_A_C2_VS_C3_SCIENTIFIC_COVERAGE_DESIGN.md) (two links)
- [T-H1 handoff](../proposals/NPSA_G0_MREH_T_H1_ASSUMPTION_ENFORCEMENT_AND_CARD4_EVIDENCE_HANDOFF.md)
- [H1 proof obligations](../../reports/G0_MREH_H1_STRUCTURAL_CAUSALITY_PROOF_OBLIGATIONS_2026-11-04.md)
- [Structural causality and correctness audit](../../reports/G0_MREH_STRUCTURAL_CAUSALITY_AND_REFERENCE_CORRECTNESS_AUDIT_2026-11-04.md)

Their substantive content is available in the linked repository records, but the historical agent sessions themselves are not part of the public research evidence. No other unresolved relative file targets were detected by the Markdown path scan at the audited baseline; this does not verify every anchor or external link.
