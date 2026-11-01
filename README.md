# NPSA — Nested Predictive State Architecture

An independent research effort toward a learnable, multiscale relational AI architecture. **This repository presently contains G0-Core, G0-KIA, and a dense standalone G0-MREH mathematical reference, not an integrated trained model** and not a Transformer add-on.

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

Implemented in `src/npsa/mreh/`:

- finite heterogeneous graph state and explicit cross-scale edge shapes;
- prototype-free cue and relational energies with the group-change penalty;
- dense, synchronous finite-round full-gradient proximal updates;
- causal standalone projection/readout harness for a minimal trainability smoke test.

The historical G0-Core report documents **75 passed** CPU tests on 2026-11-01. Re-run locally before making an updated passing-test claim. G0-KIA is limited to the frozen v1.4.1 access contract. The MREH code is an isolated dense mathematical reference; **late-fusion integration, end-to-end NPSA training and G1 have not been implemented or run.**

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

1. **Review G0-MREH:** independently review the dense reference, numerical tests and scoped report.
2. **Approve the integration contract:** freeze the proposed bridge before composing subsystems.
3. **G0-Integrated:** implement the explicit minimal late-fusion reference, preserving verified scan/delta algebra and the KIA clock.
4. **Tiny integrated model learning:** only after all relevant G0 correctness gates, train on a small causal next-token sequence and a controlled relational-recall task; report ablations honestly.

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

The dependencies and test configuration are in `pyproject.toml`. This command runs G0-Core, G0-KIA, and dense standalone G0-MREH tests; it does not run the integrated model, broad training experiments or G1.
