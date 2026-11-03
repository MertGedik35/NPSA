# G0-MREH Mechanism Isolation WP3 — Implementation Report

Date: 2026-11-03
Repository: `MertGedik35/NPSA`
Normative contract: `NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md`, version `0.1.1-draft`
Baseline `main`: `b08ca39cc273ad09e037e50dd6dfc8915bbbefc9`
Implementation commit: `983cca5` (`feat: add MREH isolation WP3 arm controls`)
Review-correction commits: `59b3789`, `1229d6836dda6f6a0e4f8934f34ed5257b989a4e`
Independently reviewed code HEAD: `1229d6836dda6f6a0e4f8934f34ed5257b989a4e`

## Scope and decision boundary

WP3 implements only registered A/B/C construction, intervention verification,
state/configuration fingerprints and active-capacity accounting. It performs
deterministic synthetic forward/backward software probes but contains no
`optimizer.step()`, training loop, outcome-bearing dataset generation,
scientific evaluation or experiment runner.

The frozen G0-Integrated, MREH, KIA and Core implementations were not changed.
No normative or historical document was rewritten.

## Implemented interfaces

- `arms.py`: registered CPU float64 model constructor; one-init/deep-copy arm
  construction; exact B/C interventions; nominal Adam construction; canonical
  model-state and complete module/configuration SHA-256 fingerprints.
- `intervention_audit.py`: fail-closed state tensor, node/edge, module shape,
  MREH setting, trainability, optimizer membership/configuration, tensor,
  buffer, module-object and optimizer-state separation audit.
- `capacity.py`: per-arm and per-component stored, trainable,
  optimizer-member, forward-exercised and observed non-zero-gradient element
  accounting, plus module call and relation-energy diagnostics.

## Registered construction

All arms use `vocab=66`, length 24, D=2, model width 12, fast/value/state
widths 8, route/summary/context widths 6/8/8, two dendritic branches of width
6, routing block 8 and `W=K=2`.

The graph order and dimensions are `root(4), part_a(3), part_b(5)`, every node
has cue width 3, and the ordered edges are:

```text
root -> part_a
root -> part_b
part_a -> root
part_b -> root
```

A/B edge weights are exactly 0.5. C edge weights are exactly zero. All arms
retain the same four relation predictor modules. MREH uses two synchronous
rounds, step 0.05, sparsity zero and differentiable unrolling. B alone has a
zero, frozen `relational_output_projection.weight`; the graph call remains.

Every arm optimizer is a fresh Adam instance with learning rate 0.005, betas
0.9/0.999, epsilon `1e-8` and zero weight decay. All stored parameters remain
optimizer members, including B's frozen projection; trainability and observed
gradient accounting report its inactive status separately. The audit also
freezes `amsgrad=False`, `maximize=False`, `foreach=None`,
`capturable=False`, `differentiable=False`, `fused=None` and
`decoupled_weight_decay=False` when the installed Adam exposes that option.
The constructor inspects the Adam signature and omits the newer optional key
on the declared PyTorch 2.2 minimum, where absence has the same registered
non-decoupled behavior.

## Fingerprint evidence

The fingerprints below are the deterministic seed-101 software fixtures. They
are model/configuration identities and are separate from WP1 dataset hashes.

| Stage/arm | State SHA-256 | Configuration SHA-256 |
|---|---|---|
| common pre-intervention | `3f4c736a8b924741ab80802bed6da3925368b4033aecc4a463d2dc09b1fcf786` | `51bfddb4fa4ea059831d1f996471ebd0ae5b9dc5f21a436c0a1fde5c649712eb` |
| A post-intervention | `3f4c736a8b924741ab80802bed6da3925368b4033aecc4a463d2dc09b1fcf786` | `51bfddb4fa4ea059831d1f996471ebd0ae5b9dc5f21a436c0a1fde5c649712eb` |
| B post-intervention | `87eb52c53571a8f0cc8cb0e0e262a7c6d610c1ed2116d39c02061e7867133aa4` | `75de33b1b61caf4a39e55c87ee49c15daa155d2f457f5f3381cb980be43cf53d` |
| C post-intervention | `3f4c736a8b924741ab80802bed6da3925368b4033aecc4a463d2dc09b1fcf786` | `7b265154fe57caeb944e2cfd0ec4bdd760d352577e45532745ca56211dd299be` |

The only A-to-B state difference is the relational projection tensor. The
only A-to-B configuration difference is that tensor's trainability flag. A
and C have identical state dictionaries because edge weights are `EdgeSpec`
configuration values; the only four configuration differences are
`edges.0.weight` through `edges.3.weight`.

## Capacity and diagnostic-gradient evidence

One deterministic length-24 CPU float64 probe was used. No optimizer update
occurred. Counts are scalar parameter elements, not parameter-tensor counts.

| Arm | Stored | Trainable | Optimizer member | Forward exercised | Non-zero gradient elements | Gradient-bearing tensors |
|---|---:|---:|---:|---:|---:|---:|
| A | 6,374 | 6,374 | 6,374 | 6,374 | 5,446 | 82 |
| B | 6,374 | 6,230 | 6,374 | 6,374 | 4,950 | 68 |
| C | 6,374 | 6,374 | 6,374 | 6,374 | 5,382 | 78 |

For all arms, each of the four edge predictor modules and three observation
maps was called six times: three routing blocks times two synchronous rounds.
B therefore retains graph evaluation even though graph output cannot affect
its logits. B graph, cue, initialization and output-projection gradient counts
were zero under the diagnostic loss.

C relation energy was exactly zero and all 64 relation-predictor parameter
elements had zero observed relation-path gradients. C observation maps,
relational cue maps and the 144-element late-fusion projection all retained
non-zero gradients. This establishes the registered structural intervention
plus a positive cue-path probe; it does not claim that every future input must
produce a non-zero gradient.

## Functional and negative-test evidence

- A exactly matched a separately constructed registered `IntegratedNPSA`
  reference for logits, hidden states, graph states and route evidence.
- B fused hidden states exactly equalled pre-fusion D=2 states, and B logits
  exactly equalled unfused logits. Perturbing B relation predictors changed
  graph states but not logits.
- C retained a non-zero trainable late-fusion projection and cue energy while
  producing exact-zero relation energy.
- A/B/C pre-fusion states, causal snapshots, selected chunks, KIA contexts and
  routing-boundary audits remained identical.
- The audit rejected unintended parameter/init changes, edge weight/endpoint
  changes, non-zero B projection, an instance-level B forward override, active
  C edges, disabled C cue trainability, altered rounds/step size and optimizer
  membership/configuration changes.
- Complete module fingerprints include public scalar/sequence behavior
  settings as well as type, training mode, parameter and buffer metadata. Tests
  reject changed dendritic activation and LayerNorm epsilon values.
- Optimizer tests independently reject altered learning rate, `maximize`,
  `amsgrad` and parameter-group membership.

## Independent-review corrections

The first Codex review of PR `#8` found two P2 audit omissions. Tensor metadata
alone did not cover behavior-changing public module attributes such as
dendritic activation and LayerNorm epsilon, and the optimizer audit did not
cover every update-semantic Adam option. Both findings were accepted and
corrected with the complete behavior-attribute fingerprint and full registered
Adam option allowlist described above.

The next review found a PyTorch-minimum compatibility issue with directly
passing the newer `decoupled_weight_decay` keyword and a P1 gap for the
stage-local `IntegratedConfig` objects. The constructor now gates optional
Adam arguments by the installed signature, every stage configuration is
serialized and compared with the registered root configuration, and negative
tests cover stage-local transition-epsilon changes and an enabled decoupled
weight-decay mode. A fresh review is required on the corrected final HEAD.

Codex then reviewed exact code HEAD
`1229d6836dda6f6a0e4f8934f34ed5257b989a4e` and reported no major issues.
All four review threads are resolved. This report-only update changes no code,
mathematics, registered configuration or test fixture.

## Executed verification

Focused command:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra tests/test_mreh_isolation_arms.py tests/test_mreh_isolation_capacity.py tests/test_mreh_isolation_intervention_audit.py
```

Result after review corrections: `28 passed in 8.06s`, zero failures and zero
skips.

Complete command:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result on reviewed code HEAD: `271 passed in 16.65s`, zero failures and zero
skips, with one sandbox-only `PytestCacheWarning` because `.pytest_cache`
could not be written. This comprises the 243-test baseline plus 28 WP3 tests.
`git diff --check` passed.

Environment:

- Windows, CPU
- Python `3.13.5`
- PyTorch `2.15.0+cpu`
- NumPy `2.5.4`
- pytest `9.2.0`

## Limitations and authorization

The gradient counts come from one explicitly identified correctness probe and
are not scientific outcomes or universal activity claims. Structural edge and
projection verification supplies the binding inactivity evidence. No paired
run, batch schedule, optimization step, scientific manifest, accuracy or loss
comparison was executed.

- WP3 merge: not authorized in this task
- WP4–WP6: not authorized
- outcome-bearing dataset generation: NO-GO
- model training and scientific evaluation: NO-GO
- G1, architecture expansion and performance optimization: NO-GO

Independent Codex review of the exact code HEAD completed with no major issues,
and all review threads are resolved. WP3 is technically ready for a scoped
merge decision, but merge remains explicitly unauthorized in this task.
