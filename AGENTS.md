# Repository instructions — NPSA

## Scope and document authority

- Preserve the frozen mathematical source of truth: `docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.tex` and its rendered PDF.
- For G0-KIA, follow the already frozen `docs/spec/NPSA_v1.4.1_ADDENDUM.md`, including its 12 mandatory G0 checks; do not silently change the root/chunk structure or causal clock.
- For the next **proposed** integrated reference, read `docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md`. It is a scoped freeze candidate; review/approve it before implementing the combined model. The research reference is `docs/research/NPSA_MREH_v0_3_1.pdf`.
- NPSA is independent: do not silently embed a Transformer or substitute attention/Transformer conventions for the frozen contracts.
- The currently implemented software contains **G0-Core operators, G0-KIA, and the dense standalone G0-MREH mathematical reference**. Do not describe late-fusion integration or end-to-end NPSA training as already implemented.

## Development order

1. Preserve and rerun existing **75 G0-Core tests**; keep the original historical report unchanged.
2. Preserve and independently review **G0-KIA** per v1.4.1, including absolute routing-block boundaries, exact records, atomic publication, selected-score weighting and all mandatory tests.
3. Implement the **dense, finite-round MREH mathematical reference**, initially without prototypes/screening, and test shapes, gradients and causality.
4. After approving the integration contract, implement its **late-fusion first reference** and G0-Integrated tests; do not interpret late fusion as NPSA's final architecture.
5. Run the **first tiny trainability/recall smoke tests only after the relevant G0 correctness gates pass**. Do not begin G1 or performance benchmarking without a recorded authorization/GO.

## Mathematical integrity

- Maintain delta-memory read-before-write: a read at `t` uses `M[t-1]` and the write produces `M[t]`.
- Maintain full lower-triangular 2x2 composition. Never force a composed bottom-left coefficient into the one-step `b * lambda` form.
- Keep `value` (delta-memory target) and `affine_bias` (scan offset) distinct, and separate NPSA scan states from MREH graph states.
- KIA's current block is invisible until its exact record is atomically published. Graph outputs cannot be substituted for exact token records.
- The initial integrated graph uses the causal final-stage representation **after D=2**, with **no hidden feedback** into routing, keys, delta writes, scans or block metadata.
- For unrolled gradient descent, do not accidentally detach gradients or imply that discrete Top-K routes are globally differentiable.
- Do not add Gap-Safe, learned selectors, asynchronous update, dynamic rounds, GPU optimizations, new persistent store tiers, NAR generation or unrelated methods to the first reference.

## Tests, claims and reports

- Use deterministic seeds, CPU float64 reference tests, and the registered float32 tolerance where applicable.
- Run `python -m pytest` before reporting any passing test result. Never report a test as passed without an actual run.
- Document new experiments in `reports/G0_INTEGRATION_EXPERIMENT_CARD.md`; record run commands, HEAD SHA, environment, exact pass/fail counts and scoped decisions in new timestamped reports. Do not rewrite historical reports.
- Preserve v1.4.1's 12 G0-KIA checks. Treat any future-token leakage, exact-record corruption, stale encoder metadata or wrong full-reference gradient as a stop condition.
- Successful G0 numerical correctness is not proof of semantic recall, model quality, speed, energy efficiency or a unique new mathematical law.
