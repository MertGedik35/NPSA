# NPSA G0-Core technical report

**Date:** 2026-11-01 (Europe/Istanbul)

**Scope:** G0-Core only

**Decision:** **GO for G0-Core; NO-GO for G1/full-architecture G0**

## Executive result

The frozen v1.4 PDF (29 physical pages including the title page) and the complete
LaTeX source were reviewed. The G0-Core operators were implemented independently
in PyTorch and tested on CPU, with float64 as the primary correctness dtype and
the preregistered float32 tolerance retained as a separate contract check.

Final automated result:

```text
collected 75 items
75 passed in 2.85s
```

All registered G0-Core conditions passed: dendritic equation evaluation,
sequential/associative state-scan equivalence, lower-triangular 2x2 closure,
sequential/chunkwise delta-memory equivalence, within-chunk write-then-read,
chunk-boundary invariance, causality, finite-difference gradients, and bounded
long-sequence numerical stability.

This is not a full G0 pass. The v1.4 G0 table also requires exact index access,
but KIA/PRE is intentionally not implemented because its v1.4.1 routing/access
contract remains unresolved. The stop rule therefore forbids G1 and architecture
performance trials. A scoped G0-Core GO means only that the local continuous
mathematical substrate is ready for further core-level review.

## Environment

| Field | Value |
|---|---|
| OS | Windows 11, build 26200 |
| CPU | AMD64 Family 23 Model 24 Stepping 1, AuthenticAMD |
| Python | 3.13.5 |
| PyTorch | 2.15.0+cpu |
| pytest | 9.2.0 |
| NumPy | 2.5.4 |
| Device | CPU only |
| Primary dtype | float64 |
| Contract dtype | float32 |
| Determinism | explicit seeds; deterministic PyTorch algorithms; one test thread |
| Seeds | 0, 1, 7, 42 |

No GPU speed, latency, throughput, energy, or scaling claim was tested.

## Implemented mathematical contract

| Component | Spec source | Implementation decision |
|---|---|---|
| Dendritic operator | Eq. 23 | Exact branch sum; default `tanh` is explicitly an implementation choice because `phi_j` is not frozen. |
| Leaky and soma state | Eqs. 24-26 | Per-coordinate `(d,h)` state, with predetermined coefficients per block. |
| Structured transition | Eq. 27 | Three stored coefficients `(top-left, bottom-left, bottom-right)`; top-right remains zero. |
| Associative scan | Eq. 28 | Sequential reference plus Hillis-Steele inclusive prefix scan; no dense state matrix. |
| Delta read/write | Eqs. 29-30 | Strict read-before-write causality. |
| Delta composition | Eqs. 31-32 | Dense `A/B` prefix construction for correctness only; no efficiency claim. |

The full mapping, tensor shapes, assumptions, and source-level ambiguities are in
`docs/G0_CORE_MATH.md`.

## Test results by requirement

| Requirement | Evidence | Result |
|---|---|---|
| Dendritic Eq. 23 | direct manual tensor evaluation, branch-sum semantics, shape rejection | PASS |
| Sequential/parallel numerical equivalence | lengths 1, 2, 3, 8, 31, 64; four seeds; float64 | PASS |
| Preregistered float32 scan tolerance | lengths 3, 17, 65; three seeds; `1e-5 + 1e-4*abs(ref)` | PASS |
| 2x2 closure | structured composition versus explicit dense 2x2 multiplication; exact zero top-right | PASS |
| General composed bottom-left | verifies it is not projected back to one-step `b*lambda` | PASS |
| Delta sequential/chunkwise equivalence | lengths/chunks `(1,1)`, `(7,1)`, `(7,3)`, `(17,5)`, `(32,32)`; four seeds | PASS |
| Chunk-boundary invariance | chunk sizes 1, 2, 5, 13 | PASS |
| Same-chunk recall | write value 7 at token 0, read value 7 at token 1 before the second write | PASS |
| Preregistered float32 memory tolerance | length 33; three seeds | PASS |
| Causality | future mutations leave earlier structured states and memory readouts unchanged | PASS |
| Gradient correctness | PyTorch finite-difference `gradcheck` for dendrite, scan, and delta memory | PASS |
| Numerical stability | scan length 4096; delta-memory length 257; finite outputs and reference agreement | PASS |
| Exact index access | excluded with KIA/PRE per project constraint | NOT RUN / BLOCKS FULL G0 |

Test-file totals were: causality 2, dendrite 3, gradients 3, memory 29, scan 36,
and stability 2, for 75 tests overall.

## Measured numerical error

The reproducible command `python scripts/g0_metrics.py` measured these maximum
absolute differences between sequential and associative/chunkwise paths:

| Case | Maximum absolute difference |
|---|---:|
| Structured scan, float64, T=4096 | 2.220446049250313e-16 |
| Structured scan, float32, T=65 | 1.1920928955078125e-07 |
| Delta reads, float64, T=257 | 1.3877787807814457e-16 |
| Delta final memory, float64, T=257 | 8.326672684688674e-17 |
| Delta reads, float32, T=33 | 4.470348358154297e-08 |
| Delta final memory, float32, T=33 | 6.705522537231445e-08 |

All float32 observations are comfortably below the frozen v1.4 engineering
tolerance. These values characterize the registered bounded cases, not arbitrary
unstable coefficients or all possible sequence lengths.

## Commands executed

Environment setup:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
```

Collection and test runs:

```powershell
.\.venv\Scripts\python.exe -m pytest --collect-only -q
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m pytest tests\test_causality.py -ra
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe scripts\g0_metrics.py
```

The repeated full runs are intentional: the first exposed a test-isolation bug,
the second verified its fix, and the last verified the completed dependency
environment without warnings.

## Failures and corrections

### Initial full run: 1 failed, 74 passed

`test_future_changes_do_not_affect_earlier_delta_reads` initially changed both
future inputs **and** chunk size (reference 6, candidate 4), then demanded bitwise
equality (`atol=rtol=0`). It reported a maximum difference of
`3.3306690738754696e-16`. Because changing chunk size changes floating-point
parenthesization, the test did not isolate causality.

Correction: keep chunk size fixed at 6 while mutating only future keys, values,
gates, and queries. Chunk-size invariance remains covered independently with
float64 numerical tolerance. The corrected causality test passed 2/2, followed by
the final 75/75 pass. No mathematical implementation was changed for this issue.

### Environment warning

The first runs emitted PyTorch's optional NumPy initialization warning. NumPy was
added as an explicit scientific dependency and the final run completed without
warnings. This did not affect tensor results.

## Mathematical gaps and ambiguities

The implementation does not silently resolve these as NPSA theory:

1. **Activation is unspecified.** Eq. 23 leaves `phi_j` open. The module defaults
   to `tanh` and exposes the choice; no activation is claimed as frozen.
2. **Branch/output dimensions are incomplete.** Eq. 23 does not fix branch width
   or `p_t` output size. G0 integration requires an explicit `d_out=d_s` choice.
3. **Fast-transition stability is unspecified.** `A_t` must be diagonal, but its
   generator, valid range, and stability constraint are not defined. Tests use
   bounded predetermined coefficients without clipping caller inputs.
4. **Query/key shape wording conflicts.** Appendix A gives both `q_t` and `k_t`
   shape `d_k x 1` while saying they may have different dimensions. Eq. 29 needs
   the query compatible with `M`'s `d_k` columns; code enforces that compatibility.
5. **Delta composition argument order is not an API contract.** Eq. 32 gives the
   algebra but not a function argument convention. Code documents and tests the
   chronological “step 1 then step 2” convention.
6. **Efficient chunkwise delta memory is unresolved.** Dense prefix products are
   valid for G0 correctness but can cost too much. WY/triangular solvers remain a
   separate engineering task as the specification states.
7. **Parallel scan is algorithmic, not a kernel claim.** The Hillis-Steele tensor
   implementation validates associativity and gradients; measured hardware speed
   or ideal `O(log T)` wall-clock depth is not established.
8. **Discrete routing gradients are absent.** Continuous G0-Core paths pass
   gradcheck. Top-K KIA/PRE routing requires separate reporting after its contract
   is frozen.
9. **Exact index access is unresolved.** This compulsory full-G0 item cannot be
   tested without violating the instruction not to implement KIA yet.
10. **Editorial source defects exist.** Sec. 6.1 repeats its causal paragraph and
    Sec. 4.2 repeats a table header. These do not alter the implemented equations.

## GO/NO-GO rationale

**G0-Core: GO.** The continuous local core is dimensionally implemented, causal,
differentiable, closed under its frozen structured composition, numerically
equivalent across reference and associative/chunkwise paths, and stable in the
registered bounded CPU cases. The initial test failure was a documented test
design issue, not hidden or reclassified as a pass.

**Full G0 and G1: NO-GO.** Exact index access is not implemented or tested, KIA/PRE
v1.4.1 remains unresolved, and the v1.4 stop rule disallows architecture
performance trials when a compulsory G0 condition is missing. No claim is made
about PRE benefit, model quality, training success, compression, speed, energy,
GPU behavior, or biological fidelity.
