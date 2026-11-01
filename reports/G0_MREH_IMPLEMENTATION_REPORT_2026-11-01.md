# NPSA G0-MREH implementation report — 2026-11-01

## Scope and decision boundary

This report records the CPU correctness result for the dense, synchronous,
finite-round MREH v0.3.1 mathematical reference. It does not report G0-Integrated
late fusion, MREH/KIA coupling, semantic recall, G1, GPU performance, screening,
asynchronous execution or full NPSA model training.

**Scoped decision: GO for independent G0-MREH reference review only.** The 12
required mathematical-test categories passed, the original 75 G0-Core tests and
35 G0-KIA tests remained green, and the isolated finite unrolled path was
trainable on the declared tiny deterministic sequence. There is **NO-GO for
G0-Integrated, G1, performance claims or broad training** under this report.

## Phase 1 baseline and exact tested revision

| Field | Recorded value |
|---|---|
| Approved G0-KIA PR | `MertGedik35/NPSA#1` |
| Reviewed PR head | `6b1b827c13f8c42cda91fd6e2907f885a1a61347` |
| Pre-merge local result | `110 passed in 3.75s` |
| Squash merge / updated `main` | `ff616ffd71f4473e9c60c15e18eec8ae5672a7fc` |
| MREH branch | `feat/g0-mreh-reference` |
| Exact clean implementation commit under test | `2db265fa6dd15bba73f53e644a80985cdc8d0e11` |
| Date / timezone | 2026-11-01 / Europe/Istanbul |
| OS | Windows 11 `10.0.26200` |
| CPU | AMD Ryzen 7 3750H with Radeon Vega Mobile Gfx |
| Python | 3.13.5 |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.5.4 |
| pytest | 9.2.0 |
| Reference device / dtype | CPU / float64 |
| CUDA | unavailable and not used |
| Determinism | seed 0, deterministic algorithms, one pytest thread |

The implementation commit was clean before this report was added. Frozen v1.4,
v1.4.1, G0-Core/KIA sources and their 110 tests, and historical result reports
were not modified.

## Implemented modules and equation-to-code map

| Source mathematics | Implementation |
|---|---|
| MREH Sec. 8 heterogeneous graph and dimensions | `NodeSpec`, `EdgeSpec`, `DenseMREHGraph` in `src/npsa/mreh/graph.py` |
| Eq. (4), cue energy | `DenseMREHGraph.energy_terms` cue component |
| Eq. (5), directed relational energy | `DenseMREHGraph.energy_terms` relation component |
| Eqs. (7)-(8), prototype-free change/total energy with `alpha_v=0` | `change_energy` and `total_energy` |
| Eqs. (9)-(11), synchronous finite-round proximal update | `DenseMREHReference.forward` in `src/npsa/mreh/reference.py` |
| Eq. (10), exact group soft threshold and zero-norm convention | `group_soft_threshold` |
| Eq. (12), incoming and outgoing relation contributions | one full scalar energy plus a single all-node `torch.autograd.grad` call per snapshot |
| Sec. 4, causal `A_v`, `Q_v`, fixed concat and ordinary output head | `CausalPrefixEncoder` and `StandaloneMREHModel` in `src/npsa/mreh/standalone.py` |

Each round computes every cue and edge factor from one common old-state mapping.
No node is updated before all gradients for that round are obtained. The default
`create_graph=True` preserves higher-order dependency through the unrolled
gradient calculations. Setting it false is explicitly documented as an
inference-only tradeoff that changes training derivatives.

Graph states are ephemeral per input position. They are not NPSA 2x2 scan
states, delta fast-memory tensors, KIA roots or immutable exact chunk records.
The standalone cumulative-mean embedding encoder is only the simple causal
feature extractor permitted for this smoke-test harness; it is not a new NPSA
operator or an integrated D=2 model.

## Required G0-MREH checks

| # | Required category | Main evidence | Outcome |
|---:|---|---|---|
| 1 | Node/cue/edge shapes with heterogeneous widths | `test_heterogeneous_shapes_and_declared_concatenation_order`, batched shape test | PASS |
| 2 | Independently calculated energy examples | scalar cue/relation test and group-change/total-energy test | PASS |
| 3 | Incoming and outgoing relational gradients | explicit manual three-node gradient test | PASS |
| 4 | `lambda=0` full-gradient equivalence | one-round direct reference test | PASS |
| 5 | Positive-`lambda` direct block shrinkage | one-round direct reference and prox tests | PASS |
| 6 | Exact-zero groups and zero-norm stability | zero group, identity and finite backward tests | PASS |
| 7 | Sequential correctness across finite `R` | exact two-round worked example and recorded trajectory | PASS |
| 8 | Automatic differentiation vs finite differences | smooth and unrolled `lambda=0/0.1` tests away from kinks | PASS |
| 9 | Nonzero graph/cue/initialization training gradients | explicit edge, cue, initial projection and readout gradient test | PASS |
| 10 | Future-token causality | encoder plus earlier cue/state/logit mutation tests | PASS |
| 11 | Cross-scale edges and fixed node ordering | coarse/fine `4 -> 3`, `3 -> 4`, `4 -> 5` map checks | PASS |
| 12 | Numerical finiteness and invalid input/configuration | finite multi-round test and explicit shape/value/config failures | PASS |

Additional coverage checks empty/missing factor cases allowed by the finite graph,
dynamic observed cue subsets, a single-token short sequence, fixed synchronous
rather than in-place updates, and exact `lambda=0` identity behavior.

## Actual commands and results

Correct interpreter, exact implementation commit:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result: **148 passed, 0 failed, 0 skipped in 4.38s**.

Independent group runs also produced:

| Group | Collected | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| unchanged G0-Core | 75 | 75 | 0 | 0 |
| frozen G0-KIA | 35 | 35 | 0 | 0 |
| new dense G0-MREH | 38 | 38 | 0 | 0 |
| total | 148 | 148 | 0 | 0 |

Before the correct environment run, the command `python -m pytest -ra` selected
the system interpreter where the editable `npsa` package was not installed. It
collected zero tests and reported 12 import errors. This invocation failure is
retained here and was not counted as a mathematical result. Re-running through
`.venv\Scripts\python.exe` produced the results above.

## Numerical errors

The diagnostic used central differences with `eps=1e-6`, CPU float64 and the
same deterministic reference configurations as the tests.

| Comparison | Absolute / maximum error |
|---|---:|
| smooth heterogeneous energy gradient | `1.594580023578e-11` |
| two-round unrolled parameter gradient, `lambda=0` | `8.419431818396e-12` |
| two-round unrolled parameter gradient, `lambda=0.1` | `1.506478275459e-11` |
| direct group soft threshold | `4.440892098501e-16` |
| v0.3.1 two-node worked example after two rounds | `0.0` |

No float32 sequential/parallel comparison is claimed because this dense MREH
milestone does not define an alternative parallel scan implementation. The
registered v1.4 float32 tolerance therefore was not repurposed for unrelated
checks.

## Isolated trainability smoke result

Configuration: seed 0, CPU float64, two scalar relational nodes, `R=2`,
`eta=0.1`, `lambda=0.1`, vocabulary size 4, hidden width 5, two deterministic
length-8 cyclic token sequences, ordinary next-token cross-entropy, Adam
`lr=0.04`, 50 updates.

| Measurement | Result |
|---|---:|
| initial loss | `1.518771701423` |
| final loss | `0.271463013574` |
| maximum absolute parameter update | `1.958460552916` |
| forward finite / terminating | PASS |
| backward to intended parameters | PASS |

The automated gate requires only finite loss, a nonzero parameter update and a
final loss below the same-run initial loss; it introduces no arbitrary accuracy
or superiority threshold. This smoke test demonstrates code-level trainability
on one tiny sequence only. It is not evidence of semantic recall, language-model
quality, generalization or graph-dependent superiority.

## Remaining limitations and explicit non-blockers

- MREH v0.3.1 remains a research hypothesis under a REVISE decision for
  efficiency/recall claims. Passing this numerical reference does not change
  that scientific status.
- Prototype potentials are intentionally disabled with `alpha_v=0`; this is the
  prescribed initial configuration, not a result about prototypes.
- Edge and observation maps are supplied differentiable PyTorch modules. The
  caller remains responsible for the research note's local differentiability
  and regularity assumptions.
- No global convergence or energy decrease is claimed for arbitrary configured
  `eta`; the conditional Lipschitz step-size assumptions were not estimated.
- PyTorch's ordinary autograd convention applies at a proximal threshold kink.
  Finite-difference tests avoid those nondifferentiable boundaries.
- Cross-scale structure is expressed by explicit heterogeneous directed factors
  and declared node levels. Deferred restriction/prolongation, screening and
  certified-region machinery were not implemented.
- The isolated smoke task did not test exact records, semantic/key-value recall,
  KIA access, D=2 late fusion or the proposed integrated contract.

No remaining issue above violates the scoped dense mathematical-reference
contract. Each becomes relevant only for its separately authorized later
milestone.

## Scoped decision

**GO:** submit the dense standalone G0-MREH reference for independent review.
The required equations, shapes, synchronous clock, differentiable path,
causality and numerical checks are executable and all 148 repository tests pass.

**NO-GO:** do not merge automatically, do not begin G0-Integrated implementation,
G1, GPU optimization, screening/runtime claims or full model training until this
PR is reviewed and the proposed integration contract is separately approved.

## PR #2 review correction — inference gradient context

### Finding and root cause

The review of PR #2 at `e85837920fd4e01f5b20e1fbfd452c92fa863f85`
identified a P1 inference correctness defect. `DenseMREHReference.forward()` set
round states to `requires_grad=True`, but an enclosing `torch.no_grad()` still
prevented the energy operations from being recorded. The subsequent
`smooth_energy.requires_grad` check was false, so the implementation treated
every round gradient as absent and substituted zeros. Ordinary inference then
returned the initial graph states rather than evaluating Eqs. (9)-(11).

Six newly added regression tests were executed before the correction. They
failed against the reviewed implementation exactly as expected: normal/no-grad
graph-state equivalence, the no-grad worked example, `create_graph=False`
equivalence, the disconnected-node distinction, explicit inference-mode
handling, and standalone-logit equivalence. The targeted pre-fix result was
`6 failed, 15 passed`.

### Correction

Correction commit: `444bcce4e0174d49c3624c943266a1618b75e843`.

Each round now executes only its state construction, smooth-energy evaluation
and `torch.autograd.grad` call inside `torch.enable_grad()`. The existing
all-node synchronous snapshot, energy, proximal formula, `R`, `eta`, `lambda`
and `allow_unused=True` handling are unchanged. Update application remains in
the caller's surrounding gradient mode:

- normal training with `create_graph=True` retains differentiable unrolling;
- `torch.no_grad()` still performs the defining internal energy derivative and
  produces correct inference values;
- `create_graph=False` produces the same forward values without retaining the
  higher-order training path;
- a genuinely disconnected node receives `None` from `autograd.grad`, is
  converted to its mathematically valid zero gradient, and remains unchanged;
- a connected node can no longer be mistaken for disconnected merely because
  the caller disabled ordinary gradient recording.

`torch.inference_mode()` is not supported by this gradient-defined reference.
It now raises an explicit `RuntimeError` directing callers to
`torch.no_grad()`, instead of silently returning incorrect unchanged states.

### Added regression evidence

| Check | Result | Maximum absolute difference |
|---|---|---:|
| normal vs `torch.no_grad()` graph states | PASS | `0.0` |
| two-node/two-round no-grad result | PASS: `(0.3375, 0.03125)` | `0.0` |
| `create_graph=False` vs `create_graph=True` forward | PASS | `0.0` |
| normal vs no-grad standalone logits | PASS | `0.0` |
| connected plus genuinely disconnected node | PASS | disconnected update `0.0` |
| `torch.inference_mode()` explicit limitation | PASS | explicit error, no state result |

The existing finite-difference and training-gradient tests also remained green;
no tolerance, equation or expected worked-example value was changed.

### Post-correction execution

Exact command at the clean correction commit:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result: **154 passed, 0 failed, 0 skipped in 5.43s**.

| Group | Passed | Change from original report |
|---|---:|---:|
| unchanged G0-Core | 75 | 0 |
| frozen G0-KIA | 35 | 0 |
| G0-MREH | 44 | +6 regression tests |
| total | 154 | +6 |

The earlier 148-test evidence above remains the historical pre-review run. This
154-test result supersedes it for the corrected PR head.

### Updated scoped decision

**GO for renewed independent review of G0-MREH.** The P1 inference defect is
corrected and the regression would fail on the reviewed prior implementation.
There is still **NO-GO for automatic merge, G0-Integrated, G1, GPU optimization
or full NPSA training** until PR #2 review is complete.
