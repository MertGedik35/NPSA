# NPSA — Nested Predictive State Architecture

**An open research initiative investigating brain-inspired, multiscale relational computation for artificial intelligence.**

![Research status](https://img.shields.io/badge/research-experimental-blue)
![Validation](https://img.shields.io/badge/validation-G0%20reference-orange)
![Contributions](https://img.shields.io/badge/contributions-welcome-brightgreen)

[Research documents](#research-documents) · [Experimental status](#experimental-status) · [Reproduce](#reproduce-the-reference) · [Contribute](#call-for-research-collaboration)

## An invitation to investigate

NPSA is an independent research project seeking critical review, experimental collaboration and reproducible evidence. The two primary research documents are available below. The project is deliberately presented as a testable proposal, not a finished AI system or a claim of superiority.

**Read the proposals:** [Architecture specification (PDF)](docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.pdf) · [MREH research note (PDF)](docs/research/NPSA_MREH_v0_3_1.pdf)

**Join the investigation:** [Report a finding or propose an experiment](https://github.com/MertGedik35/NPSA/issues/new) · [Review existing research questions](https://github.com/MertGedik35/NPSA/issues)

## Why NPSA?

Must an intelligent system actively process every available detail to produce a useful answer? Can it maintain a coarse representation of its context, recover relevant details on demand, and update relationships locally without sacrificing accuracy?

NPSA investigates these questions through an independent architecture candidate rather than a mandatory Transformer extension. Its inspiration comes from local nonlinear dendritic computation, hippocampal indexing, multiple memory timescales, and mathematical multiresolution representations. These are sources of design hypotheses, not claims of biological equivalence.

The long-term ambition is to understand whether selective access, nested representations and relational state dynamics can improve the quality–cost trade-off of learned computation.

## The research hypothesis

**Progressive Relational Expansion (PRE)** is the central hypothesis of the v1.4 specification: maintain an addressable coarse representation, select a bounded number of relevant details, expand them, and use them to correct the active state.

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

## Research documents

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

The historical G0-Core report records 75 passing CPU tests on 2026-11-01. The integrated implementation adds 16 deterministic tests to the existing 154-test Core/KIA/MREH baseline. A registered tiny CPU/float64 experiment reduced next-token loss and achieved 100% diagnostic recall; however, graph-off and relation-disabled controls also achieved 100%. **Graph-specific relational benefit remains unconfirmed.** These are historical reported results, not a new independent replication.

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
| G1 | Incremental benefit of PRE under matched budgets | Not started |
| G2 | Fair language-model comparisons | Pending earlier gates |
| G3 | Real hardware cost, throughput, memory traffic and latency | Pending earlier gates |

The next priority is independent review of G0 and a separately registered investigation capable of distinguishing relational mechanisms from controls. G1 and optimization must not begin automatically. Negative results and failed hypotheses are valuable research outcomes.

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

## Scientific principles

- Separate hypotheses, mathematical results, implementation evidence and measured performance.
- Register experiments and acceptance criteria before execution; preserve negative results.
- Compare against strong baselines with matched budgets and account for routing and storage overhead.
- Preserve historical specifications and reports; document changes rather than rewriting evidence.
- Credit original work and individual contributions transparently.

## Attribution

NPSA was initiated by **[Mert Gedik](https://github.com/MertGedik35)**. When referring to this work, cite the relevant document version and repository commit. Academic authorship and contribution credit should reflect substantive contributions and be agreed transparently.

---

**The objective is not to prove NPSA right. It is to discover whether the hypothesis survives rigorous investigation.**
