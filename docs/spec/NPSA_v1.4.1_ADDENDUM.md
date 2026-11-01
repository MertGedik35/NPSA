# NPSA v1.4.1 Addendum: G-1 and KIA access contract

Status: frozen pre-implementation contract

Date: 2026-11-01

Applies to: the first G0-KIA implementation and the later G1 evaluation

Base specification: `NPSA_Nested_Predictive_State_Architecture_v1_4_EN.tex`

## 1. Purpose and authority

This addendum closes the G-1 ambiguities that block implementation of the
context-specific access mechanism labeled `eq:fixedkia` in v1.4. It does not
change the verified G0-Core equations or authorize G1 experiments.

The terms MUST, MUST NOT, SHOULD, and MAY are normative. Where this addendum is
more specific than v1.4, it controls only the initial G0-KIA implementation and
its G1 measurement contract. All other v1.4 scope exclusions remain in force.

KIA denotes the access mechanism associated with the v1.4 label
`eq:fixedkia`. This addendum does not introduce a new biological interpretation
or a new expansion of the acronym.

The following remain excluded:

- persistent cross-session world knowledge;
- a third stored region level;
- prefetching, online consolidation, and cache policy experiments;
- dynamic or unbounded retrieval rounds;
- non-autoregressive or parallel-token generation;
- GPU optimization and performance claims;
- G1 execution before all G0-KIA tests pass.

## 2. Resolved notation

The v1.4 equations overload several symbols. The initial implementation MUST use
the following unambiguous names in code and experiment records.

| Concept | Mathematical symbol | Required code name and shape |
|---|---|---|
| Routing block length | `B_route` | `routing_block_size: int` |
| Processing chunk size | `B_exec` | `execution_chunk_size: int`; it MUST NOT redefine routing boundaries |
| Route query | `q_t^route` | `route_query[..., d_route]` |
| Stored route key | `k_v^store` | `store_key[N, d_route]` |
| Fast-memory query/key | `q_t^fast`, `k_t^fast` | `fast_query[..., d_fast]`, `fast_key[..., d_fast]` |
| Delta write target | `v_t^fast` | `value[..., d_value]` |
| Fast-memory readout | `m_t^read` | `memory_read[..., d_value]` |
| Dendritic feature | `p_t^dend` | `dendritic_input[..., d_state]` |
| Position encoding | `e_t^pos` | `position_encoding[..., d_model]` |
| Stored residual payload | `rho_v` | `residual_payload`; non-binding in the initial exact store |
| State affine offset | `xi_t` | `affine_bias[..., d_state, 2]` |
| Dendrite-soma interaction | `b_j` | `interaction[..., d_state]`; distinct from byte count |
| Serialized record bytes | `n_v^bytes` | `record_nbytes[N]` |

The route and fast-memory dimensions are independent:

```text
q_t^route, k_v^store in R^d_route
q_t^fast,  k_t^fast  in R^d_fast
M_t^fast             in R^(d_value x d_fast)
```

Thus Appendix A's statement that query and key dimensions may differ is resolved
as follows: a query and the keys used in the same dot product MUST share their
final dimension. Route-space and fast-memory-space dimensions MAY differ because
they are separate operations and separate symbols.

## 3. Frozen two-level memory structure

The initial store has exactly two persistent logical levels:

1. Level 0: one root record containing a causal summary and an index over chunk
   records.
2. Level 1: immutable, independently addressable exact chunk records.

There is no stored region level between root and chunk. A block-level shortlist
is an ephemeral tensor of chunk identifiers, not a node, summary, record, or
memory level. `L=2` therefore continues to mean root plus chunks.

For the reference G0-KIA implementation, storage blocks and routing blocks MUST
use the same fixed, absolute token partition:

```text
B_store = B_route
block c covers token positions [c * B_route + 1, (c + 1) * B_route]
```

The final block MAY be shorter. `B_exec` is only an execution partition and MAY
change without changing these absolute storage/routing boundaries or results.

## 4. Causal clock and block query

Let routing block `c` start at token `s_c` and end at `e_c`. At block start, the
known history is exactly `x_1, ..., x_(s_c-1)`. The block query is

```text
q_c^block = normalize(
    W_block LN(concat(H_(s_c-1)^D, c_root^(nu_c)))
) in R^d_route.                                      (A1)
```

For the first block, `H_0^D` is a learned beginning-of-sequence state. `nu_c` is
the atomically published store version visible before `s_c`.

The following are binding:

- `q_c^block` MUST depend only on state available before `s_c`.
- It MUST NOT pool, average, encode, or otherwise inspect tokens or hidden states
  from `[s_c, e_c]`.
- The chunk-key matrix and root record used to form the block shortlist MUST be
  the read-only version `M_store^(nu_c)` captured at block start.
- Changing any token at position `t >= s_c` while keeping prior state fixed MUST
  leave `q_c^block` and the block shortlist bitwise unchanged under deterministic
  execution.
- Token-level route queries MAY use the currently available causal representation
  `H_t^ell`, which contains only `x_<=t`.

The current block's exact record is staged while the block is processed. It is
not routable from that block. Same-block relational recall remains the role of
the already verified causal delta fast memory.

## 5. `M_store^ctx` record and tensor contract

### 5.1 Store snapshot

At published version `nu`, the session-local store is

```text
M_store^ctx(nu) = (RootRecord(nu), ChunkRecord_1, ..., ChunkRecord_N).  (A2)
```

It is append-only during the initial experiment. It contains no records from a
different session and no parametric world knowledge. A snapshot is immutable for
the lifetime of a routing block.

The root record MUST have this form:

```text
RootRecord = {
    session_id:      opaque fixed identifier,
    store_version:   int64,
    encoder_version: fixed identifier,
    chunk_count:     int64,
    chunk_ids:       int64[N],
    root_summary:    float[d_summary],
    store_key:       float[N, d_route],
    chunk_summary:   float[N, d_summary],
    record_nbytes:   int64[N]
}
```

The arrays are ordered by ascending `chunk_id`. The root index is this flat key
matrix and metadata; it is not a tree of hidden region records.

### 5.2 Exact chunk record

Each committed record MUST contain:

```text
ChunkRecord = {
    chunk_id:          int64,
    session_id:        opaque fixed identifier,
    token_start:       int64,       # inclusive, one-based
    token_end:         int64,       # inclusive
    token_ids:         int64[n_v],  # exact, uncompressed token sequence
    tokenizer_version: fixed identifier or content hash,
    source_id:         opaque identifier,
    source_byte_start: int64 or null,
    source_byte_end:   int64 or null,
    source_bytes:      bytes or null,
    content_hash:      bytes[32],
    store_version:     int64,
    encoder_version:   fixed identifier,
    key:               float[d_route],
    summary:           float[d_summary],
    record_nbytes:     int64
}
```

For one record, `key` has shape `[d_route]` and `summary` has shape
`[d_summary]`. Batched index tensors have the following shapes:

| Tensor | Shape | Dtype |
|---|---|---|
| `chunk_id` | `[N]` | int64 |
| `token_span` | `[N, 2]` | int64 |
| `store_version` | `[N]` | int64 |
| `record_nbytes` | `[N]` | int64 |
| `store_key` | `[N, d_route]` | model dtype |
| `chunk_summary` | `[N, d_summary]` | model dtype |
| optional batch mask | `[batch, N_max]` | bool |

`token_ids` and optional `source_bytes` are ragged payloads addressed by
`chunk_id`; they MUST NOT be silently padded into the scoring matrix and counted
as free access.

When present, source byte offsets use a zero-based half-open range
`[source_byte_start, source_byte_end)`. `record_nbytes` is the deterministic
serialized size of the record excluding the `record_nbytes` field itself; the
serializer and integer/float widths MUST be recorded on the experiment card.

The mandatory lossless claim is token-exact: `(tokenizer_version, token_ids,
token_start, token_end)` reproduces the exact model input token span. Byte-exact
source reconstruction MAY be claimed only when the matching raw `source_bytes`
and byte offsets are present. If they are absent, the system MUST report
`token_exact=true, byte_exact=false` and MUST NOT score a byte-exact metric.

`content_hash` MUST cover the mandatory exact fields and MUST be verified on
read. Missing identifiers, missing spans, invalid hashes, version mismatches, or
out-of-range addresses MUST raise an explicit error. The implementation MUST NOT
guess a neighboring record or synthesize missing exact content.

### 5.3 Key and summary production

The completed block hidden states are pooled only after the block output has
been computed:

```text
h_bar_v = mean(H_t^D for t in [token_start_v, token_end_v])
k_v^store = normalize(W_key LN(h_bar_v)) in R^d_route
c_v       = W_summary LN(h_bar_v)        in R^d_summary.             (A3)
```

For `N > 0`, the root summary is the deterministic running mean

```text
c_root = (1 / N) * sum_v c_v.                                      (A4)
```

For an empty store it is a learned `c_empty in R^d_summary`. More complex root
aggregation, recursive summaries, residual codecs, or learned consolidation are
new hypotheses and are not required for G0-KIA.

Keys and summaries are derived metadata. They do not replace `token_ids` and do
not support an exact-reconstruction claim.

### 5.4 Versioning and publication

The initial store uses monotonic append-only versions:

1. At block start, capture published version `nu_c` for all reads.
2. During the block, stage exact token IDs and causal hidden states in a record
   not visible to routing.
3. After the last token output for the block is computed, construct and hash the
   record, derive its key and summary, and validate its span.
4. Atomically publish the new chunk, updated root mean, index row, and version
   `nu_c + 1`.
5. The record becomes visible at the next absolute routing block.

A reader MUST observe either the complete old version or the complete new
version, never a mixed root/index/payload state. In the initial implementation,
records are not updated or deleted in place.

`encoder_version` identifies the parameter snapshot that produced key and summary
tensors. A store built under a different encoder version MUST be rebuilt or
explicitly re-encoded before reuse; stale learned keys MUST cause an error. This
contract does not require general MVCC or online tree consolidation.

## 6. Learnable two-stage routing without a third level

Let `N_c` be the number of visible chunks at block start. The block query scores
every visible chunk key:

```text
g_(c,v) = <q_c^block, k_v^store> / sqrt(d_route)
C_c     = StableTopW({g_(c,v)} for v = 1..N_c), |C_c| <= W.          (A5)
```

`StableTopW` breaks equal scores by ascending `chunk_id`. It MUST read and score
all `N_c` keys in the exact reference implementation. `C_c` is only an ephemeral
list of chunk IDs. It MUST NOT acquire its own summary, residual, children, or
version and MUST NOT be described as a region level.

For token `t` in the block:

```text
q_t^route = normalize(W_query LN(H_t^ell)) in R^d_route
s_(t,v)   = <q_t^route, k_v^store> / sqrt(d_route), v in C_c
r_(t,v)   = s_(t,v) + g_(c,v)
A_t       = StableTopK({r_(t,v)} for v in C_c), |A_t| <= K
alpha_(t,v) = softmax({r_(t,u) / tau : u in A_t})_v, tau = 1.       (A6)
```

The KIA read is

```text
c_t^KIA = G_root(q_t^route, c_root)
          + sum_(v in A_t) alpha_(t,v)
              G_chunk(q_t^route, token_ids_v, c_v).                 (A7)
```

`G_root` maps `(R^d_route, R^d_summary)` to `R^d_context`.
`G_chunk` maps a route query, one exact token payload, and its summary to the
same `R^d_context`, so the weighted sum is dimensionally defined.

The exact combined score used for final Top-K selection MUST also produce the
normalized read weight. Including `g_(c,v)` in `r_(t,v)` gives selected block
scores a continuous primary-loss path after their discrete selection. An
implementation MUST NOT select by a learned score and then read selected chunks
with unrelated uniform or hidden weights.

For the initial reference, `tau=1` and `lambda_byte=0`. A byte penalty, learned
temperature, stochastic exploration, straight-through estimator, or auxiliary
teacher router is a separately preregistered hypothesis.

### 6.1 Gradient boundary

Conditional on fixed selected sets, gradients flow through `alpha`, selected
combined scores, selected block/token queries, selected keys, summaries, and
`G_chunk`. Ordinary discrete Top-W and Top-K provide no primary-loss gradient to
excluded candidates:

```text
d L_primary / d r_(t,v) = 0 for v not in A_t
d L_primary / d g_(c,v) = 0 for v not in A_t                      (A8)
```

apart from effects of an explicitly registered auxiliary objective. This is a
known limitation, not evidence that inactive records were trained. G1 MUST report
candidate inclusion rate, selected-chunk recall, dead-key frequency, and score
margin at the W/K boundaries.

## 7. Honest cost contract

The exact reference router performs a flat scan over all visible keys once per
routing block. Its work is not `O(log N)`:

```text
block scoring work       = O(N_c * d_route)
token scoring work       = O(W * d_route)
amortized scoring work   = O(N_c * d_route / B_route + W * d_route)
payload work             = sum_(v in A_t) cost(G_chunk(v)).          (A9)
```

The report MUST include actual tensor sizes and measured logical bytes:

```text
index_bytes  = bytes of every key and metadata field actually inspected
payload_bytes = bytes of every exact token/source payload opened
summary_bytes = bytes of root/chunk summaries read
access_bytes  = index_bytes + payload_bytes + summary_bytes.        (A10)
```

Byte counts MUST use serialized sizes or `numel * element_size` for tensors, not
an asymptotic proxy. Block-scoring index bytes are counted once per block and
reported both per block and amortized per token. Re-reading shortlist keys for
token scoring is counted. Cache or operating-system residency MUST NOT turn a
logical read into zero bytes. Physical DRAM/HBM traffic is a separate G3 metric.

If `W=N_c`, KIA has no block-shortlist routing-byte advantage over the flat
candidate set. If `K=N_c`, opening all payloads is a full scan. These degenerate
cases MUST be tested for numerical equivalence to their corresponding baselines.

## 8. Exact records versus optional residual coding

The exact `ChunkRecord.token_ids` payload is compulsory for G0-KIA and the first
G1 comparison. It is not a compressed reconstruction and is never generated from
the summary.

The v1.4 residual equations `eq:residual`, `eq:errorrec`, and `eq:errorbound`, the
rate-distortion objective `eq:rd`, version-visibility equation `eq:version`,
prefetch/cache equations, eligibility/plasticity equations, consolidation
equation, and `L_PRE` are not binding implementation requirements for G0-KIA.
They remain hypotheses, analyses, or deferred options.

An experiment MAY later add `rho_v` only if it preserves the exact token record
or explicitly changes the task to lossy recall. It MUST report residual/codec
bytes separately and MUST NOT count reconstructed text as exact source recall.
Adding a lossy codec is a new experiment, not an implementation detail.

## 9. Resolved local mathematical choices

These choices close v1.4 ambiguities without modifying the already verified
G0-Core implementation.

### 9.1 Dendritic activation

For the initial integrated reference model, every branch in `eq:dendrite` uses

```text
phi_j(u) = tanh(u).                                                   (A11)
```

This matches the current G0-Core default and is bounded. ReLU, SiLU, mixed branch
activations, or learned activation selection are ablations/new hypotheses.

### 9.2 Predetermined stable state coefficients

For `eq:soma` and `eq:2x2`, the diagonal coefficient is generated before the
structured scan from causal features that do not depend on the still-uncomputed
scan state:

```text
a_(j,t) = (1 - epsilon_a) * sigmoid(a_tilde_(j,t))
epsilon_a = 1e-4
a_tilde_t = W_a LN(concat(H_t^ell, p_t^dend, block_snapshot_c)) + b_a. (A12)
```

Therefore `0 < a_(j,t) < 1 - epsilon_a`. The block snapshot is fixed at block
start. `a_tilde_t` MUST NOT read `h_(t-1)` from the same not-yet-scanned block.

The existing leaky coefficient remains

```text
lambda_j = exp(-Delta / tau_j),
tau_j = softplus(tau_raw_j) + tau_min, tau_min > 0, Delta > 0,        (A13)
```

so `0 < lambda_j < 1`. The interaction coefficient is bounded as
`b_j = tanh(b_raw_j)`. These bounds control the reference parameterization but do
not prove arbitrary long-horizon semantic stability; numerical stability remains
an empirical G0 requirement.

### 9.3 Symbol consistency

`value` is reserved for delta-memory write targets and `affine_bias` for `xi`.
`chunk_id` is used for store nodes; the symbol `v` MUST NOT be used as both a
chunk identifier and a value tensor in code. `position_encoding` and
`dendritic_input` replace the two uses of `p`. `memory_read` and
`residual_payload` replace the two uses of `r`.

## 10. Mandatory G0-KIA verification before G1

No G1 experiment may begin until all of the following pass on CPU/float64 first,
with deterministic seeds and the v1.4 float32 tolerance where applicable:

1. Future-token mutation leaves `q_c^block`, `C_c`, earlier token scores,
   selections, and readouts unchanged.
2. Varying `B_exec` while retaining the absolute `B_route` partition leaves all
   KIA results unchanged within the declared numerical tolerance.
3. Every selected `chunk_id` returns the exact registered token span and hash;
   missing, corrupt, or stale-version records fail explicitly.
4. Current-block records are invisible until atomic publication and visible at
   the next routing block.
5. Root, index, and payload readers never observe mixed versions.
6. Stable Top-W/Top-K tie breaking is deterministic across repeated runs.
7. Selected read weights equal the softmax of the selected final scores and sum
   to one when `K>0`; `K=0` produces root-only context.
8. Finite-difference gradients agree on selected continuous paths. Tests must
   separately confirm zero primary-loss gradient for unselected scores under
   ordinary Top-K, not misreport this as global router differentiability.
9. `W=N` matches flat Top-K results; `W=N, K=N` matches full-scan results with
   the same score/weight/decoder functions.
10. Access-byte counters equal independently serialized/tensor-derived byte
    counts for root, keys, metadata, summaries, and exact payloads.
11. Empty store, one record, final short block, duplicate score, and invalid
    address cases are covered.
12. The existing 75 G0-Core tests continue to pass unchanged.

## 11. G1 measurement contract

G1 is not executed by this addendum. When authorized after G0-KIA, it MUST use the
same exact records, keys, summaries, root, query networks, chunk transform, model
parameters, data order, and seeds for these access policies:

### 11.1 Policy A: KIA block shortlist

- Score all `N` keys once per routing block with `q_c^block`.
- Keep `W` chunk IDs.
- Score those `W` keys per token, select `K`, and read weighted exact chunks.
- Count the complete block scan, per-token shortlist scan, and opened payloads.

### 11.2 Policy B: flat per-token Top-K

- Do not use a block shortlist.
- Compute the same block scores once, then compute the same combined score
  `r_(t,v)` for all `N` keys independently for every token.
- Select the same `K`, use the same softmax weighting and `G_chunk`, and open the
  same record format.
- Count all `N` key/metadata reads per token and selected payload reads.

When `W=N`, Policies A and B MUST be numerically equivalent except for permitted
floating-point parenthesization.

### 11.3 Policy C: full scan

- Score and weight all `N` chunks for every token using the same combined score.
- Open and process all exact payloads with the same `G_chunk`.
- Treat this as an access/quality reference, not a fair active-compute baseline.

### 11.4 Primary measurements and decision

For each policy report at least three seeds and paired confidence intervals for:

- task accuracy and exact-match recall;
- router false negatives and selected-chunk recall;
- `index_bytes`, `summary_bytes`, `payload_bytes`, and total `access_bytes`;
- block and per-token score FLOPs, chunk-transform FLOPs, and total active FLOPs;
- `N`, `W`, `K`, `B_route`, dimensions, parameter count, and encoder version.

The preregistered exploratory G1 pass condition is:

```text
accuracy_KIA >= accuracy_full_scan - 2 percentage points
accuracy_KIA >= accuracy_flat_topk - 2 percentage points
access_bytes_KIA <= 0.90 * access_bytes_flat_topk                 (A14)
```

at matched task difficulty and `K`, with no hidden exclusion of block-scan or
metadata bytes. If byte savings come only from a quality loss beyond the threshold,
the KIA variant fails. If `W=N` or small `N` removes the expected byte benefit,
that outcome is reported rather than normalized away.

Oracle routing MAY be included only as a labeled diagnostic. It is not a trained
KIA result and its unavailable information is not free.

### 11.5 Storeless model comparisons

Gated DeltaNet, Mamba-like, or other models without the same episodic store are
not assigned zero accessed-store bytes and are not used to claim a KIA byte win.
Comparisons with them are limited to metrics that have the same meaning:

- task accuracy, exact-match rate, loss/perplexity where applicable;
- total and active parameter count;
- active arithmetic FLOPs under one declared counting method;
- end-to-end latency/throughput and peak memory only on matched hardware in a
  later authorized performance phase;
- training tokens, data, dtype, batch size, and seeds.

Store construction, key generation, and serialization costs MUST be reported for
NPSA and MUST NOT be hidden. Store-specific index/payload byte metrics are used
only among policies that share the same store.

## 12. G-1 compliance matrix

| G-1 requirement | v1.4 source | v1.4.1 binding resolution | Status before code |
|---|---|---|---|
| Symbols and shapes are compatible | `eq:node`, `eq:storescope`, Appendix A | Sections 2 and 5 separate route/fast spaces and define every store tensor | CLOSED BY CONTRACT |
| Store is session/task local, not global knowledge | `eq:storescope`, Sec. 5.1 | Sections 3 and 5 bind an append-only per-session root+chunk store | CLOSED BY CONTRACT |
| Reads precede writes; no future leakage | Sec. 5.2, Eqs. `eq:read` and `eq:delta` | Sections 4 and 5.4 define block snapshots, staging, and next-block visibility | CLOSED BY CONTRACT |
| `D=2` processing and `L=2` memory remain separate | Sec. 6 and G-1 item 3 | Section 3 binds exactly root+chunks; shortlist is not a level | CLOSED BY CONTRACT |
| Structured 2x2 composition stays closed | `eq:state`, `eq:2x2`, `eq:scan` | Section 9 leaves G0-Core algebra unchanged and only freezes causal coefficient generation | VERIFIED BY EXISTING G0-CORE TESTS |
| PRE/KIA has fixed budgets and no deferred features | `eq:fixedroute`, `eq:fixedkia`, G-1 item 5 | Sections 3 and 6 bind fixed `B_route`, `W`, `K`, one shortlist, and one read | CLOSED BY CONTRACT |
| Exact retrieval retains source records | Sec. 5.2, `eq:fixedkia`, G-1 item 6 | Sections 5 and 8 require exact token records, spans, hashes, and explicit failure | CLOSED BY CONTRACT |
| Block coarse routing is causal | Sec. 12.4 and frozen pseudocode | Section 4 forbids any current/future block input and registers a mutation test | CLOSED BY CONTRACT |
| Learned scores affect reads; Top-K gradient limit is explicit | `eq:fixedroute`, `eq:fixedkia`, routing risk box | Section 6 uses selected combined-score softmax weights and Eq. A8 records zero excluded gradient | CLOSED BY CONTRACT |
| Flat scan cost is not hidden | Sec. 17, `eq:cost` | Section 7 states `O(N*d_route)` block scan and exact byte accounting | CLOSED BY CONTRACT |
| G1 uses fair access baselines | G1 table and Sec. 21.6 | Section 11 binds same-store KIA/flat/full policies and common-only storeless metrics | CLOSED BY CONTRACT |

## 13. Remaining open questions and decision

No mathematical-contract blocker remains for implementing G0-KIA as specified.
The following remain empirical questions, not missing definitions:

- whether the learned shortlist preserves recall at useful `W` and `K`;
- whether zero gradient to excluded candidates creates dead keys;
- whether KIA reduces measured bytes at realistic `N` after counting the full
  block key scan;
- whether the exact store and derived summaries fit practical memory budgets;
- whether the fixed root mean is adequate for G1 quality;
- whether any later optimized index preserves the exact reference results.

Decision: **GO for G0-KIA implementation only.** The implementation MUST satisfy
Section 10 and keep all existing G0-Core tests green. Decision: **NO-GO for G1**
until those tests, byte counters, and exact-record failure paths are implemented
and independently reviewed.
