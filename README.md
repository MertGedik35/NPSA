# NPSA — Nested Predictive State Architecture

![NPSA research identity](assets/npsa-banner.svg)

**Open Science. Open Source. Independent Research. Sustainable Innovation.**

![Research status](https://img.shields.io/badge/research-experimental-blue)
![Validation](https://img.shields.io/badge/validation-G0%20reference-orange)
![Contributions](https://img.shields.io/badge/contributions-welcome-brightgreen)

[Research documents](#research-documents) · [Evidence](#experimental-status) · [Contribute](#research-opportunities) · [Support](#sponsorship-and-partnerships) · [Origin story](#authors-note--the-origin-of-npsa)

## The research vision

**What if an AI system could develop increasingly specialized computational regions without activating every region for every task?**

NPSA investigates an independent AI architecture combining local nonlinear computation, nested representations, selective memory access and relational state updates. Inspired by biological information processing and mathematical multiresolution representations, it asks whether computation can be organized more selectively without sacrificing quality.

```mermaid
flowchart LR
 subgraph N["Nested computational organization"]
 direction LR
 A["Local units"] --> B["Regional summaries"]
 B --> C["Selective detail access"]
 C --> D["Relational update"]
 D --> E["Updated summaries"]
 E -. proposed cross-scale reuse .-> B
 end
 classDef active fill:#126b78,color:#fff,stroke:#126b78
 class C,D active
```

*Conceptual vision, not an implemented multilevel system. NPSA is neither a brain simulation nor a chip design. Scientific novelty and performance advantages remain unestablished.*

[Read the architecture specification (PDF)](docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.pdf) · [Read the MREH research note (PDF)](docs/research/NPSA_MREH_v0_3_1.pdf)

## Architecture at a glance

| Mechanism | Role |
| --- | --- |
| Core | Nonlinear dendritic features, structured affine recurrence and causal delta-rule associative memory |
| PRE / KIA | Coarse-to-fine access to bounded, exact session-local records |
| MREH | Heterogeneous relational graph states and energy-based refinement |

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

The reference has D=2 processing stages and L=2 memory levels; neither denotes functional-region scales. PRE (Progressive Relational Expansion) is a proposed mechanism for selecting and expanding relevant detail to correct active state. The current flat block-start scan costs approximately O(Nr); logical access bytes are not physical memory traffic. Related work includes Transformers, structured state-space models, DeltaNet, hierarchical retrieval and relational energy models; systematic prior-art review is needed.

## Testable research hypotheses

| Hypothesis | Proposed evaluation |
| --- | --- |
| H1 — Selective memory access | Against full scan and per-token flat Top-K on identical records: at most 2 percentage points accuracy loss against each, and at least 10% fewer logical access bytes than flat Top-K, with at least three seeds. |
| H2 — Relational contribution | Test unseen relation combinations against graph-output-off and relation-disabled controls; fix practical and statistical thresholds before data generation. |
| H3 — Causality and integrity | Reject benefit claims if causality, record integrity or source fidelity fails. |
| H4 — Multiscale organization | Compare future selective functional regions with all-region activation at matched quality; define cross-scale consistency and total resource cost before implementation. |

These are proposed acceptance conditions, not achieved results. Logical bytes are not physical memory traffic. The current flat block-start index scan costs approximately O(Nr), where N is the visible record count and r the routing key dimension.

## Research documents

The broader research proposal, *Nested Predictive State Architecture (NPSA): A Scientific Research Proposal for Multiscale Local Computation, Selective Memory Access and Relational State Updates* (Mert Gedik, 11 November 2026; English title translation), sets out H1–H4, controlled experiments and a conditional research plan. An English translation draft is available for review; the technical documents below describe the existing reference.

| Document | Purpose |
| --- | --- |
| [Scientific research proposal v1.7 (English translation draft)](docs/research/NPSA_Scientific_Research_Proposal_v1_7_EN.pdf) | Research questions, H1–H4, experimental controls and conditional plan; translation and scientific review pending |
| [Mathematical and technical architecture v2.3.1 (English review draft)](docs/research/technical-architecture-v2.3.1-draft/NPSA_Mathematical_Technical_Architecture_v2_3_1_EN.pdf) | Complete technical architecture, mathematical contracts and appendices; independent review pending |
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

## Research opportunities

| Investigation | Concrete contribution |
| --- | --- |
| G0 independent replication | Run numerical, causal and record-integrity tests; report commit, environment and failures |
| Mathematics | Check scan equivalence, stability and complexity; provide proofs or counterexamples |
| MREH experiment design | Review three-arm protocol, unseen relations, leakage, capacity matching and statistical power |
| PRE / KIA evaluation | Review matched-budget full-scan and flat Top-K baselines, including routing and storage costs |
| Neuroscience and prior art | Identify relevant literature and misleading biological analogies |
| Future multiscale organization | Specify functional regions and cross-scale consistency before implementation |
| Experimental infrastructure | Offer CPU/GPU access or collaborate on registered experiments |

**Research entry points:** [G0 replication #34](https://github.com/MertGedik35/NPSA/issues/34) · [MREH #35](https://github.com/MertGedik35/NPSA/issues/35) · [Memory access #36](https://github.com/MertGedik35/NPSA/issues/36) · [Multiscale regions #37](https://github.com/MertGedik35/NPSA/issues/37) · [Prior art #38](https://github.com/MertGedik35/NPSA/issues/38) · [Compute collaboration #39](https://github.com/MertGedik35/NPSA/issues/39).

Start with the [research question register](docs/research/OPEN_QUESTIONS.md) and [contribution guide](CONTRIBUTING.md). [Open a research issue](https://github.com/MertGedik35/NPSA/issues/new) or [browse existing issues](https://github.com/MertGedik35/NPSA/issues). No specialized hardware is needed for theoretical review. Independent criticism and negative results are welcome. Agree on experimental scope and acceptance criteria before substantial implementation or training.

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

## Sponsorship and partnerships

Help sustain independent research. Financial support can fund Mert Gedik's research time, development, experimental compute and reproducibility work. Individuals, laboratories, foundations and companies are welcome to discuss sponsorship, grants, cloud credits, commissioned research, consulting and strategic partnerships.

**[Contact Mert Gedik](https://github.com/MertGedik35)** through the contact channels on his profile. For non-confidential compute or research collaboration, [open an issue](https://github.com/MertGedik35/NPSA/issues/new). A direct payment or GitHub Sponsors channel has not yet been configured; do not post confidential proposals in public issues.

See [Ways to support NPSA](docs/release/RESEARCH_SUPPORT.md) for funding routes, research-time support and collaboration principles.

Support does not purchase favorable conclusions, authorship or intellectual property rights. Relevant conflicts of interest should be disclosed; commercial arrangements are separate written agreements.

## Author's Note — The Origin of NPSA

NPSA did not begin with a mathematical equation, a research paper, or an attempt to improve an existing AI architecture.

It began with a simple observation.

When looking at a microchip under an electron microscope, I was fascinated by how increasingly complex structures emerged as the magnification increased. What appeared to be a tiny physical object contained an extraordinary world of interconnected structures, almost like a universe within a universe.

This led me to a question:

**If we can create such deeply nested and organized structures in the physical world, why couldn't we explore similar principles in the digital world?**

Could information and computation be organized into increasingly complex structures, from small local units to larger specialized regions? Could a system access the depth of its knowledge selectively, rather than processing every available detail for every task?

These questions led me toward the human brain.

I began exploring how biological systems process information, form memories, learn, organize specialized regions, and coordinate activity across multiple scales. I became particularly interested in whether some of these principles could inspire a fundamentally different mathematical architecture for artificial intelligence.

At the same time, I questioned the growing dependence of AI on computational power, hardware capacity, energy consumption, and increasingly expensive infrastructure.

Rather than continuously increasing computational resources, could we rethink how computation itself is organized?

My intention was not to simulate the human brain, design a physical chip, or simply optimize an existing Transformer. It was to investigate an independent AI architecture with its own mathematical foundations, learning mechanisms, memory organization, and computational principles.

This is how the Nested Predictive State Architecture (NPSA) emerged.

I do not claim to have discovered a superior architecture. NPSA is a research hypothesis that must be challenged, tested, and independently evaluated.

As an independent researcher with limited access to experimental hardware and resources, I recognize that meaningful scientific progress requires collaboration across disciplines.

That is why I have chosen to open NPSA to the world.

I invite researchers, scientists, mathematicians, engineers, students, institutions, and anyone driven by curiosity to investigate this idea together. I also welcome sponsors and strategic partners who wish to support the long-term sustainability of this research.

I believe that curiosity should not be limited by academic titles, institutional affiliations, financial resources, or access to technology.

Whether NPSA succeeds, evolves into something entirely different, or proves its own hypotheses wrong, the knowledge gained through this journey should benefit everyone.

**Think simply. Question deeply. Build boldly.**

**Mert Gedik**  
Independent Researcher · Originator of NPSA

## Scientific principles

- Separate hypotheses, mathematical results, implementation evidence and measured performance.
- Register experiments and acceptance criteria before execution; preserve negative results.
- Compare against strong baselines with matched budgets and account for routing and storage overhead.
- Preserve historical specifications and reports; document changes rather than rewriting evidence.
- Credit original work and individual contributions transparently.

## Citation and attribution

NPSA was initiated by **[Mert Gedik](https://github.com/MertGedik35)**. When referring to this work, cite the relevant document version and repository commit. Academic authorship and contribution credit should reflect substantive contributions and be agreed transparently. Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff). No DOI or peer-review status is claimed.

## Open science and open-source commitment

Publication readiness is tracked in the [public release checklist](docs/PUBLIC_RELEASE_CHECKLIST.md).

**Open Science. Open Source. Independent Research. Sustainable Innovation.**

NPSA aims to enable academic and commercial use, modification, redistribution and collaborative development without mandatory licensing fees. Original software is licensed under [Apache License 2.0](LICENSE); original scientific documents and illustrations are licensed under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). See [LICENSING.md](LICENSING.md) for scope and third-party exceptions.

Financial sustainability is intended to come from voluntary sponsorship, funded research, consulting, partnerships and optional products or services, not mandatory fees for exercising open-source rights.

---

**The objective is not to prove NPSA right. It is to discover whether the hypothesis survives rigorous investigation.**



For a consolidated index of versioned scientific documents and replication materials, see the [Research publication index](docs/release/PUBLICATION_INDEX.md).
