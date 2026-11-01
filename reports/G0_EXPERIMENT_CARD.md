# G0-Core preregistered experiment card

Frozen before the first test execution on 2026-11-01 (Europe/Istanbul).

## Scope

- CPU-only numerical correctness; no GPU timing or throughput claims.
- Operators: dendritic Eq. 23, structured affine Eqs. 24-28, delta memory
  Eqs. 29-32.
- KIA/PRE, index access, G1, training, and model-performance experiments excluded.

## Environment and deterministic controls

- OS: Windows sandbox host.
- Python observed before setup: 3.13.5.
- PyTorch/pytest versions: to be recorded from the installed test environment in
  the final report.
- Primary dtype/device: `torch.float64` on CPU.
- Additional contract dtype: `torch.float32` on CPU using the v1.4 tolerance.
- Seeds: `0, 1, 7, 42` where parameterized; each test sets its seed explicitly.

## Cases

- Structured scan lengths include boundary, non-power-of-two, and longer cases.
- Chunk sizes include 1, non-divisors of sequence length, and whole-sequence
  chunks.
- Delta memory uses distinct key/value dimensions, read-before-write queries,
  and a write-then-read-later case inside one chunk.
- Closure compares stored 3-coefficient maps with explicit dense 2x2 products.
- Causality mutates only future inputs and compares all earlier readouts.
- Gradients use float64 finite differences via PyTorch `gradcheck` on continuous
  dendritic, scan, and memory paths.
- Stability uses bounded predetermined coefficients and normalized delta keys;
  it requires finite outputs and reference equivalence.

## Acceptance criteria

- Official v1.4 float32 comparison: elementwise
  `abs(delta) <= 1e-5 + 1e-4 * abs(reference)`.
- Float64 correctness target: `rtol=1e-10`, `atol=1e-11` for ordinary cases;
  long stability cases may use explicitly documented slightly wider float64
  tolerances.
- Closure top-right coefficient must remain exactly zero in explicit products.
- Any future-token change affecting an earlier output is a compulsory failure.
- Any non-finite value in the registered stability cases is a failure.
- All registered pytest tests must pass for a G0-Core GO. A GO does not authorize
  G1 and does not imply full G0 while KIA/index access remains deferred.

## Result schema

The final report records the command, timestamp, package versions, collected/
passed/failed test counts, warnings, observed maximum errors where instrumented,
unresolved mathematical issues, and a scoped GO/NO-GO decision.
