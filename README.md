# NPSA - Nested Predictive State Architecture

This repository contains the first technical implementation of the NPSA research
hypothesis. The current scope is deliberately restricted to **G0-Core numerical
correctness**. It is an independent computational architecture experiment, not a
Transformer extension.

Implemented G0-Core components:

- bounded nonlinear dendritic feature operator (specification Eq. 23);
- coordinate-wise lower-triangular 2x2 affine state transition (Eqs. 24-27);
- sequential reference recurrence and associative prefix scan (Eq. 28);
- causal delta-rule associative memory (Eqs. 29-32);
- deterministic tests for equivalence, closure, causality, gradients, and
  numerical stability.

PRE/KIA routing, G1 experiments, GPU performance work, language-model training,
parallel token generation, prefetching, and persistent global memory are not
implemented.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[test]"
```

## Run G0-Core tests

```powershell
python -m pytest
```

The equation-to-code map is in `docs/G0_CORE_MATH.md`. Test evidence and the
GO/NO-GO decision are recorded in `reports/G0_CORE_REPORT.md`.

## Scientific source of truth

The frozen English v1.4 PDF and LaTeX specifications in `docs/spec/` are the
scientific and mathematical references. Implementation choices not fixed by the
specification are documented explicitly; they must not be presented as frozen
NPSA mathematics.
