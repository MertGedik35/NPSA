<div align="center">

# NPSA — Nested Predictive State Architecture

<img src="assets/branding/npsa-logo.webp" alt="NPSA logo" width="224">

**Open Science · Open Source · Independent Research**

[![Software license](https://img.shields.io/badge/code-Apache%202.0-blue)](LICENSE)
[![Research license](https://img.shields.io/badge/research-CC%20BY%204.0-blue)](LICENSES/CC-BY-4.0.txt)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25507950.svg)](https://doi.org/10.5281/zenodo.25507950)
[![Stage](https://img.shields.io/badge/stage-reference%20implementation-orange)](#experimental-status)

[Documentation](docs/README.md) · [Research documents](#research-documents) · [Quick start](#quick-start) · [Architecture](#architecture-at-a-glance) · [Evidence](#experimental-status) · [Contribute](#research-opportunities) · [Support](#sponsorship-and-partnerships)

</div>

## The research vision

**What if we could improve AI not simply by increasing computational resources, but by rethinking how computation and information are organized?**

NPSA investigates an independent AI architecture combining local nonlinear computation, selective exact-record memory access and relational state updates. Inspired by biological information processing and mathematical multiresolution representations, it asks whether computation can be organized more selectively without sacrificing quality.

**Current status:** an initial, limited reference implementation with historical CPU evidence; not a validated replacement for existing architectures. Multiscale functional regions, efficiency gains and scientific novelty remain research questions.

![Proposed multiscale research vision](assets/npsa-research-vision.svg)

NPSA is neither a brain simulation nor a chip design. One long-term question is whether specialized computational regions can be activated selectively without sacrificing quality.

**[Explore open research questions](docs/research/OPEN_QUESTIONS.md) · [Join the research](#research-opportunities) · [Support independent research](#sponsorship-and-partnerships)**

## Architecture at a glance

### Core architecture

<p align="center">
  <img src="assets/npsa-architecture.png"
       alt="Nested Predictive State Architecture (NPSA)"
       width="850">
</p>

<p align="center">
  <em>Figure 1 — NPSA core architecture hypothesis.</em>
</p>

The figure illustrates the proposed core architecture, not a validated model or the complete integrated implementation. Processing depth and memory hierarchy are design dimensions, not fixed architectural constants. For an editable, explicitly causal companion diagram, see the [technical vector view](assets/npsa-core-hypothesis.svg) ([Graphviz source](assets/npsa-core-hypothesis.dot)). For the precise read/write timing, direction of state coupling and PRE selection boundaries, see the [figure interpretation notes](docs/release/EDITORIAL_ERRATA.md#figure-1--interpretation-boundaries).

### Key architectural principles

| Principle | Role in NPSA |
| --- | --- |
| Local nonlinear computation | Dendritic features transform local inputs before state updates. |
| Causal associative memory | Delta-rule updates maintain stage-local memory without access to future inputs. |
| Structured state dynamics | Structured affine recurrence propagates state through the sequence. |
| Selective hierarchical memory access | Progressive Relational Expansion (PRE) is the proposed mechanism; KIA provides bounded routing and exact-record retrieval in the reference implementation. |
| Relational state updates | MREH investigates whether explicit relational processing adds value beyond matched controls. |

These mechanisms are research design choices, not demonstrated advantages. Selective multiscale functional regions remain a separate future research direction.

### Integrated reference architecture

| Mechanism | Reference implementation |
| --- | --- |
| [Core](src/npsa/core/) | Nonlinear dendritic features, structured 2×2 affine recurrence and causal delta-rule associative memory |
| [KIA](src/npsa/kia/) | Two-level session-local index, bounded routing, immutable exact records and logical access-byte accounting |
| [MREH](src/npsa/mreh/) | Heterogeneous relational graph states and dense finite-round proximal energy updates |
| [Integrated model](src/npsa/model/) | Two learned stages, shared causal KIA snapshot, dense MREH late fusion and auditable traces |

![Integrated reference architecture](assets/npsa-g0-architecture.svg)

Each Core stage owns its own delta memory and structured scan state. MREH is ephemeral and does not feed back into Core or KIA. The [reference integration specification](docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md) defines the implemented behavior.

D=2 processing stages and L=2 memory levels do not denote functional-region scales. PRE (Progressive Relational Expansion) is the proposed mechanism; KIA is the established implementation identifier. Future selective functional regions require separate specification and validation.

## News

- **2026-12-21:** English research proposal v1.7 and technical architecture v2.3.1 review drafts added; contribution and research support documentation expanded.
- **2026-11:** Reference implementation and historical experimental reports documented.

## Research documents

The broader research proposal, *Nested Predictive State Architecture (NPSA): A Scientific Research Proposal for Multiscale Local Computation, Selective Memory Access and Relational State Updates* (Mert Gedik, 11 November 2026; English title translation), sets out H1–H4, controlled experiments and a conditional research plan. An English translation draft is available for review; the technical documents below describe the existing reference.

| Document | Purpose |
| --- | --- |
| [Scientific research proposal v1.7 (English translation draft)](docs/research/NPSA_Scientific_Research_Proposal_v1_7_EN.pdf) | Research questions, H1–H4, experimental controls and conditional plan; translation and scientific review pending |
| [Mathematical and technical architecture v2.3.1 — editorial r1 (English review draft)](docs/research/technical-architecture-v2.3.1-editorial-r1/NPSA_Mathematical_Technical_Architecture_v2_3_1_EN.pdf) | Complete technical architecture, mathematical contracts and appendices; independent review pending |
| [NPSA v1.4 — technical specification](docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.pdf) | Original architecture hypothesis, mathematics, related work and validation stages |
| [NPSA MREH v0.3.1](docs/research/NPSA_MREH_v0_3_1.pdf) | Foundational relational-energy research note |
| [v1.4.1 addendum](docs/spec/NPSA_v1.4.1_ADDENDUM.md) | Frozen KIA timing, exact storage and routing contract |
| [Reference integration contract](docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md) | Scoped reference integration |
| [Core mathematical map](docs/G0_CORE_MATH.md) | Equation-to-code mapping |
| [Integrated mathematical map](docs/G0_INTEGRATED_MATH.md) | Integrated equations, tensors and execution clocks |

The documents distinguish established mathematics and biological findings from proposed mechanisms and unresolved questions. Related work includes DeltaNet, structured state-space models, sparse attention, hierarchical retrieval and nested learning. Scientific novelty remains to be established.

## Developer navigation

[Software architecture](docs/architecture/README.md) · [API entry points](docs/reference/README.md) · [Developer guides](docs/guides/README.md) · [Examples](examples/README.md) · [Test map](tests/README.md) · [Benchmark status](benchmarks/README.md)

## Quick start

Clone the repository (access is required while it is private):

```bash
git clone https://github.com/MertGedik35/NPSA.git
cd NPSA
```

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

For a small untrained CPU forward pass, run `python examples/reference.py` using the activated environment (or its Python executable). See the [example source](examples/reference.py). Expected logits shape: `(1, 5, 17)`. This is a usage demonstration, not a training result or benchmark.

The full suite has a known Linux-only historical fingerprint mismatch (see below). For exact historical environment instructions and non-training diagnostics, see the [reproduction guide](docs/REPRODUCIBILITY.md).

Dependencies are defined in [pyproject.toml](pyproject.toml). The predefined controlled integration experiment is run explicitly using [scripts/run_g0_integrated_experiment.py](scripts/run_g0_integrated_experiment.py). Neither the test suite nor that experiment authorizes the next phase of selective memory evaluation.

## Experimental status

| Historical evidence | Reported result | Interpretation |
| --- | --- | --- |
| Core reference, 1 Nov 2026 | 75 passing CPU tests | Local reference correctness |
| Integrated implementation | 16 deterministic tests added to a 154-test baseline | Scoped integration checks |
| Integrated version, 2 Nov | 171 passing tests | Historical version |
| Experiment infrastructure version, 5 Nov | 447 passing tests | Different historical version |
| Tiny registered CPU/float64 experiment | Reduced next-token loss; 100% diagnostic recall | Graph-off and relation-disabled controls also reached 100% |

Counts are not additive and were not independently rerun for this README. The early training run predates parameter-definition corrections; it does not establish results for the corrected version. **Graph-specific benefit remains unconfirmed.** Formal controlled training with three comparison groups and final evaluation remain incomplete.

### Current automated verification

The [automated reference checks](https://github.com/MertGedik35/NPSA/actions/runs/50915351553) at commit `bcf0280` passed **492/492 tests on Windows CPU** and **490/492 tests in each of three Linux environments**. All three usage examples passed in all four environments (12/12 executions). A platform-associated model-state fingerprint mismatch remains unresolved. These checks do not establish scientific benefit or model quality.

<details>
<summary>Verification environment and reproducibility details</summary>

On 21 December 2026, [automated reference checks](https://github.com/MertGedik35/NPSA/actions/runs/50902501685) at commit `61998eb9d986dc1c6c2dfb0a3adc16b5eec8d5d7` passed **492/492 tests** on the recorded Windows CPU environment (Python 3.13.5, PyTorch 2.15.0+cpu, NumPy 2.5.4). Three Linux environments passed 490/492 tests, including the environment with matching recorded dependency versions. Both historical configuration fingerprints matched; both historical model-state fingerprints differed from Windows, with identical observed fingerprints across the three Linux jobs. The untrained CPU example passed in all four environments. The exact cause of the platform-associated state mismatch remains unresolved. A tensor-level comparison shows 55 differing randomly initialized tensors and 28 matching deterministic tensors; [read-only diagnostic procedure](docs/REPRODUCIBILITY.md) records the next isolation step. These checks do not establish scientific benefit or model quality.

</details>

The subsequent [fixed-state diagnostic](https://github.com/MertGedik35/NPSA/issues/34#issuecomment-7928408568) found identical synthetic state and configuration hashes across Windows and Linux, with a maximum absolute output difference of 2.22e-16 for one float64 input. Historical sealed fingerprints still differ; this is not a general equivalence guarantee.

### Evidence and reproducibility

- [Core implementation report](reports/G0_CORE_REPORT.md)
- [KIA implementation report](reports/G0_KIA_IMPLEMENTATION_REPORT_2026-11-01.md)
- [Registered integration experiment card and results](reports/G0_INTEGRATION_EXPERIMENT_CARD.md)
- [Integrated implementation report](reports/G0_INTEGRATED_IMPLEMENTATION_REPORT_2026-11-01.md)

## Testable research hypotheses

| Hypothesis | Proposed evaluation |
| --- | --- |
| H1 — Selective memory access | Against full scan and per-token flat Top-K on identical records: at most 2 percentage points accuracy loss against each, and at least 10% fewer logical access bytes than flat Top-K, with at least three seeds. |
| H2 — Relational contribution | Test unseen relation combinations against graph-output-off and relation-disabled controls; fix practical and statistical thresholds before data generation. |
| H3 — Causality and integrity | Reject benefit claims if causality, record integrity or source fidelity fails. |
| H4 — Multiscale organization | Compare future selective functional regions with all-region activation at matched quality; define cross-scale consistency and total resource cost before implementation. |

These are proposed acceptance conditions, not achieved results. Logical bytes are not physical memory traffic. The current flat block-start index scan costs approximately O(Nr), where N is the visible record count and r the routing key dimension.

## Research roadmap

[Explore the open research program by topic](docs/research/RESEARCH_PROGRAM.md) · [Browse all open issues](https://github.com/MertGedik35/NPSA/issues)

| Research phase | Objective | Status |
| --- | --- | --- |
| Mathematical foundations | Mathematical consistency and causal contracts | Specified; independent review welcome |
| Reference implementation | Numerical correctness, causality and reference implementation | Scoped implementation and historical evidence available; independent review needed |
| Selective memory evaluation | Selective exact-record access benefit under matched budgets | Not started |
| Learning and scalability | Larger controlled learning experiments and fair language-model comparisons | Pending earlier validation |
| Hardware performance | Real hardware cost, throughput, memory traffic and latency | Pending earlier validation |

Multilevel functional-region organization requires a separate future specification and validation decision; it is not an automatic extension of the reference implementation.

The next priority is independent review of the reference implementation and a separately registered investigation capable of distinguishing relational mechanisms from controls. Selective memory evaluation and optimization require a separate review and approval decision. Negative results and failed hypotheses are valuable research outcomes.

## Research opportunities

| Investigation | Concrete contribution |
| --- | --- |
| Independent reference replication | Run numerical, causal and record-integrity tests; report commit, environment and failures |
| Mathematics | Check scan equivalence, stability and complexity; provide proofs or counterexamples |
| MREH experiment design | Review the three-group comparison protocol, unseen relations, leakage, capacity matching and statistical power |
| PRE / KIA evaluation | Review matched-budget full-scan and flat Top-K baselines, including routing and storage costs |
| Neuroscience and prior art | Identify relevant literature and misleading biological analogies |
| Future multiscale organization | Specify functional regions and cross-scale consistency before implementation |
| Experimental infrastructure | Offer CPU/GPU access or collaborate on registered experiments |

**Research entry points:** [Independent replication #34](https://github.com/MertGedik35/NPSA/issues/34) · [MREH #35](https://github.com/MertGedik35/NPSA/issues/35) · [Memory access #36](https://github.com/MertGedik35/NPSA/issues/36) · [Multiscale regions #37](https://github.com/MertGedik35/NPSA/issues/37) · [Prior art #38](https://github.com/MertGedik35/NPSA/issues/38) · [Compute collaboration #39](https://github.com/MertGedik35/NPSA/issues/39).

Start with the [research question register](docs/research/OPEN_QUESTIONS.md) and [contribution guide](CONTRIBUTING.md). [Open a research issue](https://github.com/MertGedik35/NPSA/issues/new) or [browse existing issues](https://github.com/MertGedik35/NPSA/issues). No specialized hardware is needed for theoretical review. Independent criticism and negative results are welcome. Agree on experimental scope and acceptance criteria before substantial implementation or training.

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

NPSA was initiated by **[Mert Gedik](https://github.com/MertGedik35)**. When referring to this work, cite the relevant document version and repository commit. Academic authorship and contribution credit should reflect substantive contributions and be agreed transparently. Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff). The author reports the Zenodo archival release [v0.1.0](https://doi.org/10.5281/zenodo.25507951); the [concept DOI](https://doi.org/10.5281/zenodo.25507950) identifies all versions. Independent DOI resolution is pending. Archival publication does not imply peer review.

```bibtex
@misc{gedik2026npsa,
  author = {Gedik, Mert},
  title = {Nested Predictive State Architecture (NPSA)},
  year = {2026},
  version = {0.1.0},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.25507951},
  url = {https://doi.org/10.5281/zenodo.25507951}
}
```

## License and open science

Original software: [Apache 2.0](LICENSE). Original scientific documents and illustrations: [CC BY 4.0](LICENSES/CC-BY-4.0.txt). See [LICENSING.md](LICENSING.md) for scope and third-party exceptions. Academic and commercial use do not require mandatory licensing fees.

[Publication index](docs/release/PUBLICATION_INDEX.md) · [Editorial errata](docs/release/EDITORIAL_ERRATA.md) · [Release checklist](docs/PUBLIC_RELEASE_CHECKLIST.md) · [Security policy](SECURITY.md)

**The objective is not to prove NPSA right. It is to discover whether the hypothesis survives rigorous investigation.**
