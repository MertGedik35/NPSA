# G0-Integrated implementation and first training report

**Report ID:** `NPSA-G0-INT-IMPL-001`<br>
**Implementation period:** 2026-11-01 to 2026-11-02 (Europe/Istanbul)<br>
**Baseline main:** `30077eb53b145478481b5e60e970aa1bec5826da`<br>
**Contract freeze:** v0.2, commit `39d1075dad89065ebb3d4f01a079a1be7cdcc45e`<br>
**Clean tested implementation commit:** `0232e8610eb666431ac79090e20c27612088419d`<br>
**P1 mathematical correction commit:** `167c4a25f941f59b2c5992d45d3b26102f73f30b`<br>
**P1 projection-binding correction commit:** `82a650343a9b3b2a2bd8ff057ec4989196b9c15e`<br>
**Device/dtype:** CPU / float64 reference; existing registered float32 tests unchanged

## Scope and implementation

This milestone implements only the scoped first trainable D=2 reference. It
does not change frozen v1.4/v1.4.1 mathematics, duplicate MREH's numerical
algorithm, start G1, or claim that late fusion is the final architecture.

| Contract/equation | Code |
|---|---|
| learned one-based token + absolute position stream | `src/npsa/model/integrated.py` |
| two independent A11/A12/A13 stages | `src/npsa/model/stage.py` |
| delta read-before-write, v1.4 Eqs. 29–30 | reused `npsa.core.delta_memory_sequential` |
| dendritic Eq. 23, `tanh` | reused `npsa.core.DendriticOperator` |
| full lower-triangular 2x2 Eqs. 24–28 | reused `structured_affine_maps` and `sequential_affine_scan` |
| one block snapshot/query/StableTopW, two stage reads | `KIAReference.prepare_block/read_prepared` |
| post-output exact H2 record publication | `IntegratedNPSA._forward_session` |
| finite synchronous MREH rounds | reused `DenseMREHReference` |
| `H_fused=H2+P_rel(u)` and vocabulary head | `IntegratedNPSA` |

The pre-existing `KIAReference.read_block` API now composes the prepared/read
operations and retained all 35 original KIA tests. Shared block scan bytes are
counted once; actual token/detail/payload reads are counted per stage.

## Verification chronology and commands

Baseline before implementation:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 154 passed in 4.22s
```

After the KIA refactor:

```powershell
.\.venv\Scripts\python.exe -m pytest -k kia -q
# 35 passed, 119 deselected in 2.97s
```

Integrated correctness gate before learning:

```powershell
.\.venv\Scripts\python.exe -m pytest -k integrated -q
# 15 passed, 154 deselected in 3.04s
```

After adding I6 trainability regression:

```powershell
.\.venv\Scripts\python.exe -m pytest -k integrated -q
# 16 passed, 154 deselected in 5.52s
```

Final full-suite result on that clean commit:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
# collected 170 items; 170 passed, 0 failed, 0 skipped in 7.52s
```

The same clean commit reproduced the frozen training script with exactly the
losses, predictions and update norms reported below; only wall-clock durations
varied between repetitions.

### PR #3 P1 review correction — delta write residual

The review of PR #3 found one documentation inconsistency in the v0.2
executable stage binding. The displayed delta-memory write subtracted
`M_fast,t-1 @ q_fast_t`; frozen v1.4 Eq. 30 requires the write prediction
`M_fast,t-1 @ k_fast_t`. The contract now reads:

```text
p_t = M_fast,t-1 q_fast_t
M_fast,t = M_fast,t-1
    + beta_t (value_t - M_fast,t-1 k_fast_t) k_fast_t^T.
```

No implementation mathematics changed. Before this correction,
`delta_memory_sequential` already computed the externally visible read with
`memory @ query` and the write prediction with `memory @ key`; the chunkwise
affine map already used `I-beta*k*k^T` and `beta*v*k^T`.

The new deterministic CPU/float64 regression sets `q_fast != k_fast` with
`M@q=3` and `M@k=2`. It verifies the read is `3`, the correct final memory is
`[7,3]`, and rejects the `[6,3]` result that the incorrect query-residual would
produce. Both sequential and chunkwise paths are checked exactly (`rtol=0`,
`atol=0`).

Verification on correction commit
`167c4a25f941f59b2c5992d45d3b26102f73f30b`:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_memory.py -ra
# 30 passed in 11.77s

.\.venv\Scripts\python.exe -m pytest -ra
# collected 171 items; 171 passed, 0 failed, 0 skipped in 10.40s
```

This resolves the mathematical inconsistency without changing frozen v1.4 or
v1.4.1, adding architecture, rerunning the registered experiment, or entering
G1.

### Final Codex review P1 correction — fast projection biases

The requested fresh Codex review of `d08466d` found a second equation-binding
inconsistency. Contract v0.2 defines `W_q_fast u`, `W_k_fast u`, and
`W_value u` without additive offsets, while the implementation had inherited
PyTorch `nn.Linear`'s default biases. The gate is different: its equation
explicitly includes `b_beta`.

Commit `82a650343a9b3b2a2bd8ff057ec4989196b9c15e` sets `bias=False` only for
the fast query, key, and value maps and retains the fast-gate bias. A direct
contract test asserts those four conditions for both stages. No recurrent,
routing, memory, graph, objective, or optimization equation was added or
changed.

Verification on that commit:

```powershell
.\.venv\Scripts\python.exe -m pytest -k integrated -ra
# 16 passed, 155 deselected in 5.20s

.\.venv\Scripts\python.exe -m pytest -ra
# collected 171 items; 171 passed, 0 failed, 0 skipped in 7.74s
```

The previously registered full training/ablation run below was executed before
this bias correction and is retained as historical evidence rather than silently
rewritten. It is not an exact training result for the final bias-free parameter
binding. Per the task constraint, the registered experiment was not rerun. The
deterministic I6 trainability regression did run on the bias-free model and
passed as part of the 171-test suite.

## I0–I6 evidence

| Gate | Result | Evidence |
|---|---|---|
| I0 shapes/depth | PASS | exact D=2, state/store/graph/logit widths and declared graph order |
| I1 clock/integrity | PASS | zero states, read-before-write, shared snapshot, current-block invisibility, atomic publication, exact source tokens |
| I2 causality/partition | PASS | future mutation and `B_exec=1/4` comparisons were bitwise equal on protected outputs/routes |
| I3 graph-off | PASS | exact-zero `P_rel` gave bitwise-equal fused/unfused hidden and logits |
| I4 gradients | PASS | nonzero finite gradients reached embeddings, both fast memories, dendrites, A12/output maps, selected KIA paths, A/Q, edge maps, `P_rel`, vocabulary head |
| I5 versions | PASS | stale encoder/store rejected explicitly |
| I6 trainability | PASS, mechanism unconfirmed | tiny CE decreased; recall 4/4 in full and both ablations |

Additional direct controls pass for independent batch sessions, cross-block
state carry, `K=0`, `W=N/K=N` versus full policy, graph direct-reference states,
and normal versus `torch.no_grad()` inference. The new tests use deterministic
CPU float64. Exact comparisons above had maximum observed absolute difference
`0.0`; no new tolerance was substituted for the frozen subsystem tolerances.

One test-driven correction was required before I4 passed: initializing
`interaction_raw` at exact zero together with a zero soma state made the lower
scan state identically zero and removed the initial A12 gradient. A deterministic
`interaction_raw=0.1` initialization keeps the frozen `tanh` parameterization
and equations unchanged while making the permitted reference nondegenerate.

## First registered learning run

Executed with:

```powershell
.\.venv\Scripts\python.exe scripts\run_g0_integrated_experiment.py
```

Environment: Python 3.13.5, PyTorch 2.15.0+cpu, NumPy 2.5.4, pytest 9.2.0,
Windows 11 build 26200, CPU float64, deterministic algorithms, one thread.

| Condition | Initial loss | Final loss | Recall initial/final | Parameter update L2 |
|---|---:|---:|---:|---:|
| cyclic next-token, graph on | 2.4055776781 | 0.0000007326 | n/a | 12.3897628 |
| masked KV, graph on | 2.6335104704 | 0.0000798340 | 0/4 → 4/4 | 11.3709282 |
| masked KV, `P_rel=0` frozen | 2.6184054387 | 0.0038182060 | 1/4 → 4/4 | 10.8502038 |
| masked KV, relation weights zero | 2.6354218571 | 0.0000826174 | 0/4 → 4/4 | 11.1176494 |

Every condition had finite decreasing loss and a nonzero parameter update.
Expected first-step graph gradients were present in the full condition. They
were absent behind frozen `P_rel=0`; edge-predictor gradients were zero when edge
weights were zero. A fresh versioned store was built for every optimizer step.

The 4/4 recall result is **not graph-specific evidence**: both graph-off and
relation-disabled controls also learned it. The task can be solved through the
remaining parametric, fast-memory and/or KIA paths. The relational mechanism
hypothesis is therefore unconfirmed, not failed mathematical correctness and not
evidence for superiority.

## Remaining risks and limitations

- Hard Top-W/Top-K exclusions retain zero primary selection derivative.
- CPU reference execution is sequential; no speed, memory-efficiency or GPU claim.
- Batch items are independent reference loops, not an optimized batched clock.
- `torch.inference_mode()` is deliberately rejected by derivative-based MREH;
  `torch.no_grad()` is supported and tested.
- The registered recall task does not isolate the graph mechanism.
- The recorded full training/ablation run predates the final fast-projection
  bias correction; only the deterministic I6 training regression has been run
  on the exact bias-free final binding.
- No language-model quality, generalization, biological fidelity or G1 claim is made.

## Scoped decision

**GO for independent review of G0-Integrated:** the contract is executable, all
mandatory correctness categories pass, the original 154 tests remain green,
and a real deterministic training run completed with finite improving loss.

**NO-GO for G1, optimization, or a graph-specific recall claim:** the PR must be
reviewed first, and the first ablation cannot attribute recall to MREH relations.

