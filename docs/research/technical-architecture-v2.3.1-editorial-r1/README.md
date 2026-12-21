# NPSA mathematical and technical architecture — editorial revision 1

**Status:** Complete English translation, pending final technical and editorial review; not a new normative revision or a publication-ready document.

This package translates the front matter, Sections 1–8, bibliography, and Technical Appendices A–F of NPSA-MTA-001, revision 2.3.1 (11 November 2026). It retains the source's frozen reference implementation evidence baseline and does not report newly executed validation or experiments.

## Editorial changes — 22 December 2026

Three confirmed bibliographic corrections (Poirazi, Parikh/Boyd, Gerstner), five diagrams restyled to the project palette; the integrated diagram explicitly shows the residual path and causal publication. No mathematics or historical results changed. The original [English review draft](../technical-architecture-v2.3.1-draft/README.md) is preserved. PDF: 49 A4 pages, SHA-256 `18e14e1881752ac92d769d15d9952a945764c0fc2aef1a1b95b493e8de9253ec`. Rebuilt and rendered locally; no encryption, JavaScript or embedded attachments. Independent scientific, bilingual and full citation review remains pending.

## Provenance

- Original source PDF SHA-256: `4404cf589d8d36ccd64579a164e8e4a0cb693f2425d23e5b02facb4d708ff8de`
- Original source Markdown SHA-256: `fe79a32338bde54cdd001e264fabad56b5d295c3f17b40831724c8a5391a4b4e`
- Frozen reference evidence commit: `6ac1a6379f05065715f625f96a20b5f63f8434d8`
- Original NPSA documentation: CC BY 4.0; third-party rights reserved.

The Turkish source is not included. All five accompanying figure sources have English labels. The complete translation preserves all 59 source display-math blocks (including equation numbering), adjusting one Turkish prose label in math to English. All 98 source headings and four pseudocode blocks are represented. This is a translation check, not independent mathematical or scientific peer review. Source-era evidence status is retained; three confirmed bibliographic corrections are listed in the [errata](../../release/EDITORIAL_ERRATA.md).

## Build

From this directory, with Graphviz, Pandoc, Tectonic and the Liberation Serif and DejaVu Sans Mono fonts installed:

```sh
for f in figures/*.dot; do dot -Tpng "$f" -o "${f%.dot}.png"; done
pandoc NPSA_Mathematical_Technical_Architecture_v2_3_1_EN.md \
  -f markdown+raw_tex+tex_math_single_backslash -t latex -s --toc --toc-depth=2 --include-in-header=header.tex --lua-filter=code-paths.lua \
  -o NPSA_Mathematical_Technical_Architecture_v2_3_1_EN.tex
tectonic NPSA_Mathematical_Technical_Architecture_v2_3_1_EN.tex
```

The Markdown is the editable text source, with the LaTeX output and figure files included to support document review. Toolchain versions and font availability may affect pagination.

## Internal consistency review — 21 December 2026

Compared the English research proposal (PR #41), this technical architecture draft (PR #42), the reference integration contract and the v1.4.1 KIA addendum. Reviewed statements agree on D=2, shared past-only block-start KIA selection, output-only MREH late fusion, joint selective memory evaluation accuracy/byte thresholds, and historical software tests versus unconfirmed scientific benefits. H2 remains unconfirmed and H4 prospective. This targeted internal review is not a complete bilingual audit, independent peer review, bibliography verification or experiment rerun. Public research-draft publication need not await hypothesis confirmation; review limitations must remain visible.
