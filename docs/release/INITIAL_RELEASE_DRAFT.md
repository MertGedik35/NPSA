# Initial public research release — draft

Proposed tag: v0.1.0 (matches package version; no tag or release created).

## Nested Predictive State Architecture (NPSA)

NPSA is an open research proposal and reference implementation investigating structured recurrent computation, associative memory, selective exact-record access and relational refinement. It invites independent mathematical review, replication, counterexamples and collaboration.

### Included
- Original architecture specification v1.4, technical architecture v2.3.1 editorial revision, MREH v0.3.1 and scientific proposal v1.7.
- Python/PyTorch CPU reference, three untrained examples, tests and historical evidence.
- [Research program](../research/RESEARCH_PROGRAM.md) and [source traceability](../research/RESEARCH_TRACEABILITY.md).
- Apache-2.0 code and CC BY 4.0 original scientific documents and illustrations, subject to the stated rights inventory.

### Evidence and limitations
The verified historical CI run [50915351553](https://github.com/MertGedik35/NPSA/actions/runs/50915351553) at commit bcf0280f878c01f2dddb4ab60dc9bfa4c48fac8a passed 492 Windows tests, 490 of 492 on each Linux job, and all twelve example executions. The two Linux failures concern historical exact state fingerprints (#43). This is historical evidence, not verification of the eventual release candidate. No large-scale performance, energy, superiority or independent novelty claim is made.

### Participate
See [contributing](../../CONTRIBUTING.md) and the research program. Negative results are welcome. Independent research is permitted under applicable licenses; official registered experiments require maintainer review.

## Maintainer publication checklist (not release body)
- Suggested topics: npsa, neural-architecture, deep-learning, recurrent-neural-networks, associative-memory, state-space-models, predictive-processing, pytorch, machine-learning, ai-research, open-science, reproducibility.
- Use the existing architecture-aligned banner as a candidate social preview; inspect crop before applying.
- Verify candidate CI, rights and reporting settings; obtain explicit visibility approval.
- Create tag/release only after approval; verify anonymous access afterward.
- DOI and funding enrollment are follow-ups.
