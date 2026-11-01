# G0-Core equation and tensor contract

This document maps the frozen NPSA v1.4 mathematics to the first executable
implementation. References are to the English v1.4 specification in `docs/spec/`
(PDF equation numbers and LaTeX source sections/labels).

## Scope boundary

The `npsa.core` package implements only the local numerical mechanisms required before PRE/KIA:
dendritic feature generation, structured affine state transport, associative
prefix scan, and causal delta-rule memory. PRE/KIA selection and exact episodic
index access remain absent from `npsa.core` and are implemented separately in
`npsa.kia` under the frozen `spec/NPSA_v1.4.1_ADDENDUM.md` contract. Consequently
the original evidence in this document remains evidence for **G0-Core**; the
separate G0-KIA report covers the access mechanism, not the full integrated G0 gate.

## Equation-to-code map

| Spec reference | Contract | Tensor shapes used here | Implementation |
|---|---|---|---|
| Eq. 23, `eq:dendrite`, Sec. 11.1 | `p_t = sum_j V_j phi_j(W_j x_t + U_j r_t + Q_j c_bar + b_j)` | `x[...,d_x]`, `r[...,d_r]`, `c[...,d_c]`, branch hidden `[...,R,d_b]`, `p[...,d_s]` | `npsa.core.dendrite.DendriticOperator` |
| Eqs. 24-26, `eq:leaky`, `eq:soma`, `eq:state` | leaky dendritic state plus integrated fast state | per coordinate state `z[...,d_s,2]` | `structured_affine_maps` and scan evaluators |
| Eq. 27, `eq:2x2`, Sec. 11.4 | one-step lower-triangular map `[lambda,0; b*lambda,a_t]` | coefficients `[...,T,d_s,3]` ordered `(top_left,bottom_left,bottom_right)` | `npsa.core.scan.structured_affine_maps` |
| Eq. 28, `eq:scan` | `(T2,xi2) o (T1,xi1) = (T2 T1, T2 xi1 + xi2)` | bias `[...,T,d_s,2]`; no dense state matrix is stored | `compose_affine`, `associative_prefix`, `parallel_affine_scan` |
| Eqs. 29-30, `eq:read`, `eq:delta` | read `M[t-1] q[t]`, then delta write | `M[...,d_v,d_k]`, `q,k[...,T,d_k]`, `value[...,T,d_v]`, scalar `beta[...,T]` | `delta_memory_sequential`, `delta_memory_chunkwise` |
| Eqs. 31-32, `eq:deltaaff`, `eq:deltaassoc` | row-affine memory update `M <- M A + B` and associative composition | `A[...,T,d_k,d_k]`, `B[...,T,d_v,d_k]` | `delta_affine_maps`, `associative_delta_prefix` |
| Appendix A | source tensor names and dimensions | value and affine bias remain distinct | all public APIs and tests |

For the structured state, the final axis is the pair `(d_t, h_t)`. Applying one
map with stored coefficients `(l, m, a)` and bias `(u, v)` means

```text
d_next = l * d + u
h_next = m * d + a * h + v
```

The composed prefix retains three independent lower-triangular coefficients.
In particular, its bottom-left coefficient is never forced back into `b*lambda`.

For delta memory, chronological steps 1 then 2 compose as

```text
A_12 = A_1 @ A_2
B_12 = B_1 @ A_2 + B_2
```

so that `M_2 = M_0 @ A_12 + B_12`. The chunkwise implementation uses this
dense correctness construction. The specification explicitly leaves an
efficient WY/triangular-solver implementation as future engineering work; no
near-linear performance claim is made here.

## Frozen and implementation-specific choices

Frozen by v1.4:

- memory reads precede writes at every token;
- `d_d = d_h = d_s` and `Lambda`, `A_t`, `B` are diagonal in G0-Core;
- composed structured maps are general lower-triangular 2x2 maps;
- scan coefficients must be predetermined within the processed block;
- delta gates satisfy `0 <= beta <= 1` for the scientific contract.

Not fixed by v1.4, therefore exposed rather than silently treated as theory:

- Eq. 23 does not select `phi_j`; the module defaults to `tanh` and also exposes
  `silu` and `relu` as implementation choices.
- Branch hidden width and the output width of Eq. 23 are unspecified. G0-Core
  chooses them explicitly at construction; integration with Eq. 24 requires
  `d_out = d_s`.
- No parameterization or stability domain for `a_t` is frozen. Stability tests
  sample bounded coefficients, but the implementation does not alter user input.
- The specification does not define a hardware-parallel scan kernel. The current
  Hillis-Steele implementation has logarithmic algorithmic depth in tensor
  operations and serves correctness/gradient validation, not a speed claim.
- Eq. 32 writes a `star` formula without an explicit API argument-order
  convention. Code uses the chronological convention stated above and tests it
  directly against the sequential recurrence.

## Specification issues recorded during original G0-Core work

1. Appendix A assigns both `q_t` and `k_t` shape `d_k x 1` but says they "may
   have different dimensions". Eq. 29 requires a query compatible with the
   `d_k` columns of `M`; G0-Core therefore requires both final dimensions to be
   `d_k` while allowing distinct values/projections.
2. The fast-state transition `A_t` is required to be diagonal but its generation,
   numerical range, and stability constraint are absent.
3. Eq. 23 leaves activation family, branch width, and the exact output dimension
   unspecified.
4. Efficient chunkwise delta memory is explicitly deferred. Dense prefix `A`
   products are mathematically valid but must not be cited as the intended
   practical complexity result.
5. Discrete PRE routing has no shared differentiable path; gradient checks here
   cover only G0-Core continuous operators.
6. Full G0 index-access testing cannot be performed without implementing the
   expressly deferred KIA/PRE contract.
7. Editorial defects observed in both source/rendering include the duplicated
   causal paragraph in Sec. 6.1 and a duplicated table header in Sec. 4.2. They
   do not change the equations implemented here.


## Status annotation — after v1.4.1 freeze and proposed integration contract

This section is a **new status annotation**, not a revision of the original 75-test numerical evidence. The original ambiguities and implementation choices above are retained for auditability.

- Issues **1, 2, 3** above were clarified for initial integrated implementation in `spec/NPSA_v1.4.1_ADDENDUM.md` (distinct route/fast dimensions, tanh branches, predetermined bounded state coefficient generation). These later decisions do not retroactively change what G0-Core's previous tests established.
- Issues **5 and 6** are no longer blocked by the *absence of a mathematical access contract*. They are implemented and tested separately in `npsa.kia`; this does not retroactively alter the original G0-Core evidence.
- The first MREH-to-NPSA bridge is proposed in `spec/NPSA_G0_INTEGRATION_CONTRACT.md`; the existing `scan.py`, `memory.py`, `dendrite.py` are not silently modified by this proposal.
- G0-Integrated and a learning smoke test are **not yet implemented, run or passed**.
- The originally identified dense delta-prefix cost and optional efficient implementations remain future engineering work, not blockers to CPU reference correctness.
