# G0-MREH dense mathematical reference map

## Status and authority

This document maps the standalone dense G0-MREH implementation to the existing
research mathematics. It does not freeze a new architecture and does not modify
the frozen v1.4 G0-Core or v1.4.1 G0-KIA contracts.

Authority for this milestone is:

1. MREH v0.3.1 Sections 4, 8-10, 12 and 17;
2. `docs/spec/NPSA_G0_INTEGRATION_CONTRACT.md`, Sections 1, 2, 4 and 7, only
   for its scoped dense standalone graph requirements;
3. frozen v1.4/v1.4.1 for the requirement that existing core and exact-store
   behavior remain unchanged.

The deferred MREH screening, regional certificates, learned acquisition,
asynchronous updates, predictive-reconstruction extension and runtime claims
are not binding requirements for this implementation.

## State and tensor contract

For a finite declared node order `V=(v_1,...,v_n)`:

| Object | Mathematical shape | Code |
|---|---|---|
| node state and preserved baseline | `z_v, z_v^0 in R^{d_v}` | tensors ending in `state_dim` |
| cue at an observed node | `q_v in R^{m_v}` | tensors ending in `cue_dim` |
| observation map | `C_v: R^{d_v} -> R^{m_v}` | `observation_maps[v]` |
| directed relation predictor | `F_uv: R^{d_u} -> R^{d_v}` | ordered `edge_predictors` |
| edge weight | `w_uv >= 0` | `EdgeSpec.weight` |
| cue scale | `sigma_v > 0` | `NodeSpec.sigma` |
| change cost | `c_v > 0` | `NodeSpec.cost` |
| graph output | `concat_v z_v^(R) in R^{sum_v d_v}` | `DenseMREHGraph.concatenate` |

Arbitrary leading batch/time axes are preserved. Every node shares those
leading axes, dtype and device, while final node widths may differ. The supplied
node order is preserved exactly; graph levels are metadata for explicit
coarse/fine tests and are not KIA store levels.

## Energy equations

`DenseMREHGraph.energy_terms` implements the v0.3.1 cue and relation equations:

```text
E_cue(z;q) = sum_(v in O(q)) ||C_v z_v - q_v||_2^2 / (2 sigma_v^2)
E_rel(z)   = sum_((u,v) in E) w_uv ||z_v - F_uv(z_u)||_2^2 / 2
```

The first reference fixes `alpha_v=0`; no prototype potential is evaluated.
`DenseMREHGraph.change_energy` implements:

```text
E_change(z) = lambda * sum_v c_v ||z_v-z_v^0||_2.
```

`total_energy` is the sum of those three prototype-free terms. All graph nodes
and all edges are evaluated. There is no screening, pruning or adaptive route.

## Synchronous finite-round transformation

`DenseMREHReference` starts with `delta_v^(0)=0` and runs a fixed `R>=1` with
fixed `eta>0` and `lambda>=0`:

```text
g_v^(r)     = d F(z^0 + delta^(r); q) / d z_v
y_v^(r)     = delta_v^(r) - eta g_v^(r)
delta_v^(r+1)
             = max(0, 1 - eta lambda c_v / ||y_v^(r)||_2) y_v^(r)
z_v^(r+1)   = z_v^0 + delta_v^(r+1).
```

`group_soft_threshold` defines zero input to produce exact zero without a
division by zero, and defines zero threshold as the exact identity. One
`torch.autograd.grad` call computes all node gradients from the same old-state
mapping in each round. Consequently both incoming and outgoing relation-error
terms are included, and no node update can affect another update within that
round.

The state/energy/derivative portion of every round runs inside a local
`torch.enable_grad()` context. This is mathematically necessary even during
ordinary inference: an enclosing `torch.no_grad()` suppresses parameter graph
retention but must not suppress the internal derivative that defines the MREH
state transformation. Normal and `torch.no_grad()` execution therefore have the
same forward values.

The default `create_graph=True` is required for training derivatives through
the unrolled gradient operations. `create_graph=False` is documented as an
inference-only memory tradeoff because it changes parameter-training paths,
while preserving the same forward numerical state updates.
PyTorch's ordinary derivative convention applies at the group-threshold kink;
finite-difference checks deliberately stay away from that boundary.

`torch.inference_mode()` is intentionally unsupported by this reference.
Unlike `torch.no_grad()`, inference mode disables additional autograd machinery
needed to form the energy derivative. Calls made in inference mode raise an
explicit `RuntimeError` directing callers to `torch.no_grad()`; they never
silently replace the mathematical gradient with zero.

## Isolated causal harness

`CausalPrefixEncoder` uses the cumulative mean of token embeddings, so position
`t` depends only on tokens `x_<=t`. `StandaloneMREHModel` then implements the
ordinary Section 4 interfaces:

```text
z_v,t^0 = A_v h_t
q_v,t   = Q_v h_t                 (observed nodes only)
u_t     = concat_v FullMREH(z^0_t, q_t; R, eta, lambda)
logits_t = W_o u_t + b_o.
```

This harness exists only for causality, gradient-flow and tiny trainability
checks. It is not late fusion, does not contain the D=2 NPSA stream, and neither
reads nor writes KIA records.

## Numerical and scientific limits

- CPU float64 is the correctness reference; deterministic seeds are set by the
  pytest fixture.
- Finite inputs, positive dimensions, nonnegative edge weights, positive cue
  scales/costs and valid shapes fail explicitly when violated.
- A finite number of rounds is not a converged or globally optimal solution.
- Energy descent is not asserted unless the research note's step-size and
  regularity assumptions hold.
- Passing tests do not prove semantic recall, model quality, sparse runtime,
  hardware efficiency, biological identity or mathematical novelty.
- G0-Integrated, MREH/KIA coupling, G1, GPU optimization and broad training are
  outside this milestone.
