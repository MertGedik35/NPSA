# NPSA — Nested Predictive State Architecture

An independent research effort toward a learnable, multiscale relational AI architecture. **This repository is presently an operator-level G0 reference, not yet an integrated trained model** and not a Transformer add-on.

## Current actual code status

Implemented in `src/npsa/core/`:

- bounded nonlinear dendritic feature operator (`dendrite.py`);
- per-coordinate lower-triangular 2x2 affine recurrence and associative prefix scan (`scan.py`);
- causal delta-rule associative memory and correctness-oriented chunkwise implementation (`memory.py`).

The historical G0-Core report documents **75 passed** CPU tests on 2026-11-01. Re-run locally before making an updated passing-test claim. **KIA/PRE, MREH and a trainable full NPSA network have not yet been implemented in this repository.**

## Mathematical source and contract map

| File | Authority and role |
|---|---|
| `docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.tex` (+ `.pdf`) | frozen v1.4 original core |
| `docs/spec/NPSA_v1.4.1_ADDENDUM.md` | frozen G0-KIA timing, exact store, routing and 12 tests |
| `docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md` | proposed first **G0-MREH + integrated** reference bridge; review/freeze before implementation |
| `docs/research/NPSA_MREH_v0_3_1.pdf` (+ `.tex`) | foundational MREH research note; not itself a passed implementation |
| `docs/G0_CORE_MATH.md` | frozen G0-Core equation-to-code map and status annotations |
| `reports/G0_CORE_REPORT.md` | historical operator test evidence (do not rewrite) |
| `reports/G0_INTEGRATION_EXPERIMENT_CARD.md` | draft preregistration; no test results yet |

## Next development milestones

1. **G0-KIA:** implement v1.4.1's two-level session-local exact store, block snapshot routing and all 12 compulsory tests.
2. **G0-MREH:** implement a dense, synchronous finite-round graph energy update and test its gradients and causality.
3. **G0-Integrated:** implement the explicit minimal late-fusion reference from the new scoped contract, preserving verified scan/delta algebra and KIA clock.
4. **Tiny model learning:** after G0 correctness, train on a small causal next-token sequence and a controlled relational-recall task; report ablations honestly.

GPU acceleration, safe sparsity optimization, novel runtime methods, model-quality superiority and G1 are **not** part of this immediate milestone.

## Install and run the currently available operator tests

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

The present dependencies and test configuration are in `pyproject.toml`. The integration contract is a design and test contract, not an assertion that running this command already runs G0-KIA or MREH tests.
