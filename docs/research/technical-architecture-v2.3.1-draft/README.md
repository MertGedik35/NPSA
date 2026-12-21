# NPSA mathematical and technical architecture — English translation draft

**Status:** Incomplete translation checkpoint, not a normative revision or a publication-ready document.

This package translates the front matter and Sections 1–3.10 of NPSA-MTA-001, revision 2.3.1 (11 November 2026). It retains the source's frozen G0 evidence baseline and does not report newly executed validation or experiments. Subsequent Sections 4–8, appendices, and the bibliography are pending. References to those portions are intentionally retained.

## Provenance

- Original source PDF SHA-256: `4404cf589d8d36ccd64579a164e8e4a0cb693f2425d23e5b02facb4d708ff8de`
- Original source Markdown SHA-256: `fe79a32338bde54cdd001e264fabad56b5d295c3f17b40831724c8a5391a4b4e`
- Frozen G0 evidence commit: `6ac1a6379f05065715f625f96a20b5f63f8434d8`
- Original NPSA documentation: CC BY 4.0; third-party rights reserved.

The Turkish source is not included. All five accompanying figure sources have English labels. The translated portion preserves the 36 source display-math blocks (including equation numbering), adjusting one Turkish prose label in math to English. This is a translation check, not independent mathematical or scientific peer review.

## Build

From this directory, with Graphviz, Pandoc, Tectonic and the Liberation Serif and DejaVu Sans Mono fonts installed:

```sh
for f in figures/*.dot; do dot -Tpng "$f" -o "${f%.dot}.png"; done
pandoc NPSA_Mathematical_Technical_Architecture_v2_3_1_EN.md \
  -f markdown+raw_tex+tex_math_single_backslash -t latex -s --toc --toc-depth=2 --include-in-header=header.tex \
  -o NPSA_Mathematical_Technical_Architecture_v2_3_1_EN.tex
tectonic NPSA_Mathematical_Technical_Architecture_v2_3_1_EN.tex
```

The Markdown is the editable text source, with the LaTeX output and figure files included to support document review. Toolchain versions and font availability may affect pagination.
