# G0-Integrated equation and implementation map

This document maps the scoped-frozen integration contract v0.2 to the first
CPU reference. It does not alter frozen NPSA v1.4, v1.4.1 KIA, or MREH v0.3.1
mathematics. The reference is deliberately sequential and correctness-oriented.

## Tensor contract

| Object | Shape | Implementation |
|---|---:|---|
| token IDs | `[batch,time]` int64 | `IntegratedNPSA.forward` |
| `H^ell`, `ell=0,1,2` | `[batch,time,d_model]` | token/position embeddings and two `NPSAStage`s |
| stage fast memory | `[batch,d_value,d_fast]` | one `StageState.fast_memory` per stage/session |
| stage scan state | `[batch,d_state,2]` | one `StageState.scan_state` per stage/session |
| shared KIA shortlist | `[min(W,N_visible)]` | `KIAReference.prepare_block` |
| per-stage KIA context | `[batch,time,d_context]` | `KIAReference.read_prepared` |
| node state `z_v` | `[batch,time,d_v]` | existing `DenseMREHReference` |
| graph concatenation | `[batch,time,sum_v d_v]` | `DenseMREHGraph.concatenate` |
| fused hidden | `[batch,time,d_model]` | `H^2 + P_rel(concat(z_R))` |
| logits | `[batch,time,vocab_size]` | `vocabulary_head` |

Batch members are evaluated as independent session clocks in the mathematical
reference. Their stores, two fast memories and two scan states are never shared.

## D=2 stream

One-based learned absolute positions are used without restarting at routing
boundaries:

```text
H_t^0 = token_embedding[x_t] + absolute_position_embedding[t].
```

`IntegratedConfig.max_sequence_length` is checked before embedding lookup. For
each stage, `NPSAStage` implements the frozen v0.2 binding in this order:

1. `LN_in(H^ell)` produces only the fast-memory projections.
2. Normalized `d_fast` query/key, `d_value` target and sigmoid write gate feed
   `delta_memory_sequential`; its returned read is from `M[t-1]` and its final
   state is `M[t]`.
3. `DendriticOperator(H^ell, memory_read, KIA_context)` uses `tanh` branches.
4. A12 uses `concat(H^ell,p_dend,root_summary_snapshot)` and
   `(1-1e-4)*sigmoid(.)`.
5. A13 uses `tau=softplus(tau_raw)+tau_min`,
   `lambda=exp(-Delta/tau)` and `b=tanh(b_raw)`.
6. Existing `structured_affine_maps` and `sequential_affine_scan` evaluate the
   full lower-triangular 2x2 recurrence. No composed bottom-left coefficient is
   projected back to the one-step `b*lambda` form.
7. `LN_out(H^ell + W_out(flatten(scan_state)))` produces `H^(ell+1)`.

The bounded interaction parameter starts at `0.1` rather than exact zero. With
zero initial soma state, an exact-zero interaction would make the lower state
identically zero and remove the initial gradient to A12. This is a
nondegenerate parameter initialization within the frozen `tanh(b_raw)` domain,
not a changed transition equation.

## Shared KIA access and causal clock

At each absolute routing block, `prepare_block` validates one immutable store
snapshot, computes one past-only block query and performs one StableTopW scan.
Both stages call `read_prepared` with their own `H^ell` and therefore perform
separate token StableTopK/A7 reads against the same prepared object and shared
KIA parameters. The old `read_block` API composes these two operations and
retains the original 35-test behavior.

Logical block-index and root-summary preparation bytes are charged once.
Token/detail metadata, summaries and exact payload bytes are charged per stage;
the same payload opened twice is counted twice. `K=0` remains validated
root-only access. Frozen `W=N` and full-scan behavior remain unchanged.

After both stages and the token outputs for a block finish,
`encode_completed_block(H^2)` creates the exact record metadata. Publication is
atomic and only the next block can route to it. Neither fused hidden nor graph
state is written to the KIA store.

## MREH late fusion

For every causal `H_t^2`, learned `A_v` and `Q_v` maps create initial node states
and observed cues. The existing `DenseMREHReference` performs exactly the fixed
synchronous proximal-gradient rounds. The integration only concatenates the
declared node order and applies:

```text
H_t^fused = H_t^2 + P_rel concat_v(z_v^R)
logits_t = W_vocab H_t^fused + b_vocab.
```

There is no graph feedback into KIA queries, exact keys/summaries, delta-memory
writes, scan coefficients or later recurrent states. Setting `P_rel` to exact
zero produces bitwise-equal fused/unfused logits in the CPU float64 test.

## Gradient and discreteness boundary

The training path retains autograd through token/position embeddings, both
stages, selected KIA scores/context values, prior-block key/summary encoders,
finite MREH rounds, `P_rel` and the vocabulary head. The I4 test uses `K=2` and
nonidentical selected scores. Ordinary StableTopW/TopK membership remains hard:
excluded candidates have zero primary selection derivative, as already tested
by G0-KIA. This implementation does not claim globally differentiable routing.

## Scope limits

- Sequential CPU reference only; no performance claim or GPU kernel.
- Fresh task-local stores are rebuilt after every optimizer update.
- MREH is dense, finite-round and ephemeral; no screening or learned acquisition.
- The first recall smoke test can establish trainability but cannot by itself
  identify which of graph, fast memory, KIA or parametric token mapping caused a
  correct prediction.
- `torch.inference_mode()` remains unsupported by the derivative-based MREH
  reference; use `torch.no_grad()` for inference.

