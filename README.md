# NPSA — Nested Predictive State Architecture

**An open research initiative investigating brain-inspired, multiscale local computation, selective memory access and relational state updates for artificial intelligence.**

![Research status](https://img.shields.io/badge/research-experimental-blue)
![Validation](https://img.shields.io/badge/validation-G0%20reference-orange)
![Contributions](https://img.shields.io/badge/contributions-welcome-brightgreen)

[Research documents](#research-documents) · [Experimental status](#experimental-status) · [Reproduce](#reproduce-the-reference) · [Contribute](#call-for-research-collaboration)

## An invitation to investigate

NPSA is an independent research project seeking critical review, experimental collaboration and reproducible evidence. The technical specification and MREH research note are linked below. A broader research proposal dated 11 November 2026 is planned for publication in Turkish and English. The project is deliberately presented as a testable proposal, not a finished AI system or a claim of superiority.

**Read the proposals:** [Architecture specification (PDF)](docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.pdf) · [MREH research note (PDF)](docs/research/NPSA_MREH_v0_3_1.pdf)

**Join the investigation:** [Report a finding or propose an experiment](https://github.com/MertGedik35/NPSA/issues/new) · [Review existing research questions](https://github.com/MertGedik35/NPSA/issues)

## Start here

| Reader | Recommended starting point |
| --- | --- |
| New to NPSA | [Research vision](#the-research-vision) and [testable hypotheses](#testable-research-hypotheses) |
| Researcher or academic | [Research documents](#research-documents) and [open research questions](#open-research-questions) |
| Engineer or experimental collaborator | [Experimental status](#experimental-status) and [reproduction instructions](#reproduce-the-reference) |

## Why NPSA?

Must an intelligent system actively process every available detail to produce a useful answer? Can it maintain a coarse representation of its context, recover relevant details on demand, and update relationships locally without sacrificing accuracy?

NPSA investigates these questions through an independent architecture candidate rather than a mandatory Transformer extension. Its inspiration comes from local nonlinear dendritic computation, hippocampal indexing, multiple memory timescales, and mathematical multiresolution representations. These are sources of design hypotheses, not claims of biological equivalence.

The long-term ambition is to understand whether selective access, nested representations and relational state dynamics can improve the quality–cost trade-off of learned computation. NPSA is neither a biological brain simulation nor a physical chip design.

## The research vision

The long-term hypothesis is that local computational units can form specialized functional regions, exchanging summaries and addresses and selectively opening relevant details rather than activating every region for every task. This is a proposed organizational principle, not an implemented multilevel architecture.

```mermaid
flowchart LR
 A[Local computation] --> B[Summary and address]
 B --> C[Selective detail access]
 C --> D[Relational state update]
 D --> E[Resummarize]
 E -. proposed cross-scale reuse .-> A
```

The current G0 reference has D=2 learned processing stages and L=2 memory levels. Neither denotes the number of functional-region scales. G0–G3 are evaluation gates, not architectural layers.

## Testable research hypotheses

| Hypothesis | Proposed evaluation |
| --- | --- |
| H1 — Selective memory access | Against full scan and per-token flat Top-K on identical records: at most 2 percentage points accuracy loss against each, and at least 10% fewer logical access bytes than flat Top-K, with at least three seeds. |
| H2 — Relational contribution | Test unseen relation combinations against graph-output-off and relation-disabled controls; fix practical and statistical thresholds before data generation. |
| H3 — Causality and integrity | Reject benefit claims if causality, record integrity or source fidelity fails. |
| H4 — Multiscale organization | Compare future selective functional regions with all-region activation at matched quality; define cross-scale consistency and total resource cost before implementation. |

These are proposed acceptance conditions, not achieved results. Logical bytes are not physical memory traffic. The current flat block-start index scan costs approximately O(Nr), where N is the visible record count and r the routing key dimension.

## Progressive Relational Expansion (PRE / KIA)

**Progressive Relational Expansion (PRE)** is a central mechanism investigated in the v1.4 specification: maintain an addressable coarse representation, select a bounded number of relevant details, expand them, and use them to correct the active state.

```mermaid
flowchart TD
    A[Input and causal query] --> B[Coarse context and index]
    B --> C[Budgeted detail selection]
    C --> D[Selected exact records or residuals]
    A --> E[Local nonlinear computation]
    D --> E
    F[Causal associative memory] --> E
    E --> G[Structured state evolution]
    G --> H[Output representation]
```

*Conceptual PRE flow; not a complete execution graph of the integrated implementation.*

The initial architecture separates learned processing depth from memory hierarchy depth, uses causal delta-rule associative memory and structured affine state transitions, and retains autoregressive output. The episodic store is restricted to the current task or session.

A complementary research direction, **MREH**, investigates heterogeneous relational graph states and energy-based updates. Its foundational research note and the scoped integration contract must be distinguished from the original v1.4 specification.

## Architectural positioning

The following is a comparison of design emphasis, not a benchmark or a novelty determination.

| Research family | Typical mechanism | NPSA question |
| --- | --- | --- |
| Transformers | Attention over token representations | Can bounded detail access preserve useful context? |
| Structured state-space models | Structured recurrent state evolution | Can nested access and local nonlinear computation complement recurrence? |
| Delta-rule memory (e.g. DeltaNet) | Learned associative memory updates | Can exact session-local retrieval complement fast associative memory? |
| Hierarchical retrieval | Coarse-to-fine selection | Can selected detail participate in learned state computation? |
| Relational energy models | Energy-based state refinement | Does explicit relational refinement add measurable benefit? |

These families overlap with NPSA. A systematic prior-art review and controlled comparisons are required before claiming originality or superiority.

### Scoped G0 reference architecture

```mermaid
flowchart LR
    X[Token and position] --> S1[Core stage 1]
    S1 --> S2[Core stage 2]
    K[Immutable block-start KIA snapshot] --> S1
    K --> S2
    S2 --> G[Dense MREH refinement]
    S2 --> F[Residual late fusion]
    G --> F
    F --> O[Next-token logits]
    S2 --> P[Post-output KIA publication]
    P -. next block .-> K
```

Each Core stage owns its own delta memory and structured scan state. The MREH graph is ephemeral and does not feed back into Core or KIA in this reference. The diagram omits tensor-level details; the integration contract is authoritative.

## Research documents

The broader research proposal, *Nested Predictive State Architecture (NPSA): A Scientific Research Proposal for Multiscale Local Computation, Selective Memory Access and Relational State Updates* (Mert Gedik, 11 November 2026; English title translation), sets out H1–H4, controlled experiments and a conditional research plan. Publication of the proposal files is pending; the technical documents below describe the existing reference.

| Document | Purpose |
| --- | --- |
| [NPSA v1.4 — technical specification](docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.pdf) | Original architecture hypothesis, mathematics, related work and validation gates |
| [NPSA MREH v0.3.1](docs/research/NPSA_MREH_v0_3_1.pdf) | Foundational relational-energy research note |
| [v1.4.1 addendum](docs/spec/NPSA_v1.4.1_ADDENDUM.md) | Frozen KIA timing, exact storage and routing contract |
| [G0 integration contract](docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md) | Scoped reference integration |
| [Core mathematical map](docs/G0_CORE_MATH.md) | Equation-to-code mapping |
| [Integrated mathematical map](docs/G0_INTEGRATED_MATH.md) | Integrated equations, tensors and execution clocks |

The documents distinguish established mathematics and biological findings from proposed mechanisms and unresolved questions. Related work includes DeltaNet, structured state-space models, sparse attention, hierarchical retrieval and nested learning. Scientific novelty remains to be established.

## Experimental status

**NPSA is a research hypothesis, not a validated replacement for existing architectures.**

The repository contains a scoped G0-Integrated D=2 reference connecting Core, KIA and dense MREH through late fusion.

| Component | Current reference implementation |
| --- | --- |
| [Core](src/npsa/core/) | Nonlinear dendritic features, structured 2×2 affine scans and causal delta memory |
| [KIA](src/npsa/kia/) | Two-level session-local index, bounded routing, immutable exact records and access-byte accounting |
| [MREH](src/npsa/mreh/) | Heterogeneous graph state, relational energies and dense finite-round proximal updates |
| [Integrated model](src/npsa/model/) | Two learned stages, shared causal KIA snapshot, dense MREH late fusion and auditable traces |

The historical G0-Core report records 75 passing CPU tests on 2026-11-01. The integrated implementation adds 16 deterministic tests to the existing 154-test Core/KIA/MREH baseline. A registered tiny CPU/float64 experiment reduced next-token loss and achieved 100% diagnostic recall; however, graph-off and relation-disabled controls also achieved 100%. **Graph-specific relational benefit remains unconfirmed.** The early training run predates subsequent parameter-definition corrections and cannot establish results for the corrected version. These are historical reported results, not a new independent replication. The November research proposal additionally records 171 passing tests for the 2 November integrated version and 447 for a different 5 November version including experiment infrastructure. These counts are not additive and have not been independently re-run for this README. The formal three-arm scientific training and final evaluation remain incomplete.

### Evidence and reproducibility

- [G0-Core report](reports/G0_CORE_REPORT.md)
- [G0-KIA implementation report](reports/G0_KIA_IMPLEMENTATION_REPORT_2026-11-01.md)
- [Registered integration experiment card and results](reports/G0_INTEGRATION_EXPERIMENT_CARD.md)
- [G0-Integrated implementation report](reports/G0_INTEGRATED_IMPLEMENTATION_REPORT_2026-11-01.md)

## Research roadmap

| Gate | Research objective | Status |
| --- | --- | --- |
| G-1 | Mathematical consistency and causal contracts | Specified; independent review welcome |
| G0 | Numerical correctness, causality and reference implementation | Scoped implementation and historical evidence available; independent review needed |
| G1 | Selective exact-record access benefit under matched budgets | Not started |
| G2 | Larger controlled learning experiments and fair language-model comparisons | Pending earlier gates |
| G3 | Real hardware cost, throughput, memory traffic and latency | Pending earlier gates |

Multilevel functional-region organization requires a separate future specification and validation decision; it is not an automatic extension of G0.

The next priority is independent review of G0 and a separately registered investigation capable of distinguishing relational mechanisms from controls. G1 and optimization must not begin automatically. Negative results and failed hypotheses are valuable research outcomes.

### Immediate collaboration priorities

1. Independently reproduce G0 numerical, causal and record-integrity checks against an identified commit.
2. Review the three-arm MREH protocol for unseen relation combinations, leakage, capacity matching and statistical power before generating data or training.
3. Review the G1 PRE protocol against flat Top-K and full scan, including all index, summary and record access costs.
4. Develop a separate mathematical specification for multilevel functional regions and cross-scale consistency before implementing H4.

## Reproduce the reference

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest -ra
```

macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest -ra
```

Dependencies are defined in [pyproject.toml](pyproject.toml). The registered integration experiment is run explicitly using [scripts/run_g0_integrated_experiment.py](scripts/run_g0_integrated_experiment.py). Neither the test suite nor that experiment starts G1.

## Call for research collaboration

NPSA originated as an independent investigation. I am opening this work to the wider research community because meaningful evaluation requires perspectives, expertise and computational resources beyond those available to one individual. My current access to experimental hardware is limited.

I welcome researchers, academics, engineers, students, independent contributors and research laboratories who are interested in investigating the hypothesis — including those who disagree with it.

| Area | Valuable contributions |
| --- | --- |
| Neuroscience and cognitive science | Assess biological motivation and identify misleading analogies |
| Mathematics and theoretical ML | Check derivations, stability, complexity and counterexamples |
| Architecture research | Identify prior work, stronger baselines and discriminating ablations |
| Software engineering | Review correctness, causality, numerical tests and reproducibility |
| Experimental research | Independently replicate results and design controlled experiments |
| Computing resources | Provide access to suitable CPU/GPU environments or collaborate on registered experiments |

Start with the [research documents](#research-documents), browse [open issues](https://github.com/MertGedik35/NPSA/issues), or submit a [pull request](https://github.com/MertGedik35/NPSA/pulls). A useful contribution can be a single counterexample, a relevant paper, a reproducible failure, or a careful mathematical correction. No specialized hardware is required for many forms of review.

### Where to start

1. Read the architecture specification or MREH note, depending on your expertise.
2. Identify a specific assumption, equation, implementation behavior, baseline or experiment worth investigating.
3. Open an issue with the relevant document version or commit, your reasoning, and a proposed verification method. Include reproducible evidence when available.
4. Discuss experimental scope and acceptance criteria before undertaking substantial implementation or training work.

Independent criticism is as welcome as implementation support. Contributors do not need to endorse the architecture to participate. Researchers with access to computational resources are invited to collaborate on controlled experiments; hardware access is not a prerequisite for theoretical review.

## Sponsorship, funding and strategic partnerships

NPSA is an independent research initiative seeking sustainable financial support as well as scientific collaboration. I welcome discussions with individual sponsors, research institutions, foundations, technology companies and potential commercial partners.

Support may include:

- Financial sponsorship supporting the founder's research time, development and project sustainability.
- Research grants and funded collaborations.
- CPU/GPU access, cloud credits and experimental infrastructure.
- Strategic partnerships, commissioned research, consulting and commercial products or services built around NPSA.

Financial support does not purchase scientific conclusions, favorable results, authorship or intellectual property rights. Research independence and transparent reporting of relevant conflicts of interest are essential. Commercial arrangements and intellectual property rights are subject to separate written agreements.

**Interested in supporting NPSA?** Contact [Mert Gedik](https://github.com/MertGedik35) through the contact channels available on his profile. Please do not post confidential commercial proposals in public issues.

## Open research questions

See the [research question register](docs/research/OPEN_QUESTIONS.md) for concrete entry points in mathematics, causality, relational ablation, prior art and cost accounting. See [CONTRIBUTING.md](CONTRIBUTING.md) for the review and experiment workflow.

## Scientific principles

- Separate hypotheses, mathematical results, implementation evidence and measured performance.
- Register experiments and acceptance criteria before execution; preserve negative results.
- Compare against strong baselines with matched budgets and account for routing and storage overhead.
- Preserve historical specifications and reports; document changes rather than rewriting evidence.
- Credit original work and individual contributions transparently.

## Citation and attribution

NPSA was initiated by **[Mert Gedik](https://github.com/MertGedik35)**. When referring to this work, cite the relevant document version and repository commit. Academic authorship and contribution credit should reflect substantive contributions and be agreed transparently. Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff). No DOI or peer-review status is claimed.

## Open science and open-source commitment

**Open Science. Open Source. Independent Research. Sustainable Innovation.**

NPSA aims to enable academic and commercial use, modification, redistribution and collaborative development without mandatory licensing fees. The intended licensing model is Apache License 2.0 for original source code and Creative Commons Attribution 4.0 International (CC BY 4.0) for original scientific documents, subject to a rights review and publication of the applicable license files. Third-party materials retain their respective terms. Until those license files are published, this statement describes the intended policy rather than granting a license.

Financial sustainability is intended to come from voluntary sponsorship, funded research, consulting, partnerships and optional products or services, not mandatory fees for exercising open-source rights.

---

**The objective is not to prove NPSA right. It is to discover whether the hypothesis survives rigorous investigation.**
