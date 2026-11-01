# NPSA — Nested Predictive State Architecture

An independent research effort toward a learnable, multiscale relational AI architecture. The repository now contains the first scoped **G0-Integrated D=2 reference** connecting G0-Core, G0-KIA and dense G0-MREH by late fusion. It is not a Transformer add-on and is not a model-quality or efficiency claim.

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

Implemented in `src/npsa/model/`:

- learned token/absolute-position input and two independent NPSA stages;
- per-stage causal delta memory, dendritic compute and full structured 2x2 state;
- one shared block-start KIA snapshot/query/shortlist with two stage reads;
- existing dense finite-round MREH followed by the scoped late-fusion head;
- independent session clocks, post-output exact publication and auditable traces.

The historical G0-Core report documents **75 passed** CPU tests on 2026-11-01. The integrated implementation adds 16 deterministic tests over the existing 154-test Core/KIA/MREH baseline. The first registered tiny CPU/float64 run reduced next-token loss and reached 100% diagnostic recall, but graph-off and relation-disabled controls also reached 100%; graph-specific relational benefit is therefore **unconfirmed**. See the timestamped report for exact executed evidence. G1 has not begun.

## Mathematical source and contract map

| File | Authority and role |
|---|---|
| `docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.tex` (+ `.pdf`) | frozen v1.4 original core |
| `docs/spec/NPSA_v1.4.1_ADDENDUM.md` | frozen G0-KIA timing, exact store, routing and 12 tests |
| `docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md` | scoped-frozen v0.2 first **G0-MREH + integrated** reference bridge |
| `docs/research/NPSA_MREH_v0_3_1.pdf` (+ `.tex`) | foundational MREH research note; not itself a passed implementation |
| `docs/G0_CORE_MATH.md` | frozen G0-Core equation-to-code map and status annotations |
| `reports/G0_CORE_REPORT.md` | historical operator test evidence (do not rewrite) |
| `reports/G0_KIA_IMPLEMENTATION_REPORT_2026-11-01.md` | G0-KIA implementation and compulsory-check evidence |
| `reports/G0_INTEGRATION_EXPERIMENT_CARD.md` | frozen preregistration and append-only first-run results |
| `docs/G0_INTEGRATED_MATH.md` | integrated equation, tensor, clock and code map |
| `reports/G0_INTEGRATED_IMPLEMENTATION_REPORT_2026-11-01.md` | implementation, verification and first training evidence |

## Next development milestones

1. **Review G0-Integrated:** independently review the scoped contract, code, tests and experiment evidence in the open PR.
2. **Investigate the unconfirmed mechanism only under a separately authorized experiment:** the first recall diagnostic did not distinguish graph-on from its controls.
3. **Decide G1 separately:** no G1 or optimization begins from this implementation automatically.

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

The dependencies and test configuration are in `pyproject.toml`. This command runs G0-Core, G0-KIA, dense standalone G0-MREH and G0-Integrated correctness/trainability tests. The registered experiment is run explicitly with `scripts/run_g0_integrated_experiment.py`; neither command starts G1.
