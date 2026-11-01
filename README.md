# NPSA — Nested Predictive State Architecture

An independent research effort toward a learnable, multiscale relational AI architecture. **This repository presently contains G0-Core and G0-KIA reference implementations, not an integrated trained model** and not a Transformer add-on.

## Current actual code status

Implemented in `src/npsa/core/`:

- bounded nonlinear dendritic feature operator (`dendrite.py`);
- per-coordinate lower-triangular 2x2 affine recurrence and associative prefix scan (`scan.py`);
- causal delta-rule associative memory and correctness-oriented chunkwise implementation (`memory.py`).

Implemented in `src/npsa/kia/`:

- two-level session-local root plus immutable exact chunk store;
- absolute routing blocks, causal block-start snapshots and atomic publication;
- deterministic StableTopW/StableTopK with selected-score weighted reads;
- exact spans, hashes, encoder-version checks and logical access-byte accounting.

The historical G0-Core report documents **75 passed** CPU tests on 2026-11-01. Re-run locally before making an updated passing-test claim. G0-KIA is limited to the frozen v1.4.1 access contract; **MREH, late-fusion integration, training and G1 have not been implemented or run.**

## Mathematical source and contract map

| File | Authority and role |
|---|---|
| `docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.tex` (+ `.pdf`) | frozen v1.4 original core |
| `docs/spec/NPSA_v1.4.1_ADDENDUM.md` | frozen G0-KIA timing, exact store, routing and 12 tests |
| `docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md` | proposed first **G0-MREH + integrated** reference bridge; review/freeze before implementation |
| `docs/research/NPSA_MREH_v0_3_1.pdf` (+ `.tex`) | foundational MREH research note; not itself a passed implementation |
| `docs/G0_CORE_MATH.md` | frozen G0-Core equation-to-code map and status annotations |
| `reports/G0_CORE_REPORT.md` | historical operator test evidence (do not rewrite) |
| `reports/G0_KIA_IMPLEMENTATION_REPORT_2026-11-01.md` | G0-KIA implementation and compulsory-check evidence |
| `reports/G0_INTEGRATION_EXPERIMENT_CARD.md` | draft preregistration; no test results yet |

## Next development milestones

1. **Review G0-KIA:** independently review the reference, compulsory tests and report before merge.
2. **G0-MREH:** only after review, implement a dense, synchronous finite-round graph energy update and test its gradients and causality.
3. **G0-Integrated:** implement the explicit minimal late-fusion reference from the new scoped contract, preserving verified scan/delta algebra and KIA clock.
4. **Tiny model learning:** after all relevant G0 correctness gates, train on a small causal next-token sequence and a controlled relational-recall task; report ablations honestly.

GPU acceleration, safe sparsity optimization, novel runtime methods, model-quality superiority and G1 are **not** part of this immediate milestone.

## Install and run the current G0 reference tests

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

The dependencies and test configuration are in `pyproject.toml`. This command runs G0-Core and G0-KIA tests; it does not run MREH, integrated-model, training or G1 experiments.
