# G0-MREH Mechanism Isolation WP3 — Post-Merge Verification

Date: 2026-11-03  
Repository: `MertGedik35/NPSA`  
Pull request: `#8`  
Normative contract: `NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md`, version `0.1.1-draft`

## Repository state

- Expected and reviewed PR HEAD: `b3ac76510a95ebd1966a67ea6330604039c38cc1`
- Independently reviewed code HEAD: `1229d6836dda6f6a0e4f8934f34ed5257b989a4e`
- Base `main` before merge: `b08ca39cc273ad09e037e50dd6dfc8915bbbefc9`
- WP3 squash merge: `e18ca98f5455856001de22e2cf9cea6f95259096`
- GitHub merge time: `2026-11-03T15:43:05Z`
- PR state after merge: `MERGED`

This report is a post-merge evidence commit and is distinct from the WP3
squash commit above. It changes no model, test, mathematical or normative
source.

Before merge, GitHub reported the exact expected HEAD as non-draft, `CLEAN`
and mergeable against the expected base. The final report-only PR commit
changed only the WP3 implementation report relative to the independently
reviewed code HEAD. The complete PR changed only WP3 support modules, package
exports, focused tests and the implementation report. No frozen architecture,
normative contract or historical evidence file changed.

GitHub had no Actions/status-check entries configured for this PR. Local
verification below is therefore the available executable evidence; absence of
CI is not reported as a passing CI result.

## Review evidence

Codex independently reviewed both the corrected code HEAD and the final PR
HEAD and reported no major issues on either. Four findings were corrected and
their threads resolved before merge:

1. behavior-changing module settings were added to configuration audits;
2. behavior-relevant Adam options were added to optimizer audits;
3. optional `decoupled_weight_decay` handling was made compatible with the
   declared PyTorch 2.2 minimum;
4. stage-local `IntegratedConfig` objects were added to fingerprints and
   fail-closed comparisons.

Negative regressions cover dendritic activation, LayerNorm epsilon,
stage-local configuration, Adam `maximize`/`amsgrad`, optional decoupled
weight decay, edge endpoints and weights, tensor mutation, initialization,
projection/cue interventions, optimizer membership and unintended arm-local
forward behavior.

## Arm and intervention verification

A fresh deterministic seed-101 CPU float64 probe reproduced the registered
fingerprints and capacity counts. It performed one software-correctness
forward/backward probe per arm and no optimizer update.

### Arm A

- unchanged registered D=2 G0-Integrated reference;
- four ordered relation edges at weight `0.5`;
- full finite-round MREH relation computation and trainable late fusion;
- exact reference equivalence is covered for logits, pre-fusion hidden state,
  graph states and routing evidence.

### Arm B

- all four relation edges remain at weight `0.5` and MREH calls are retained;
- the 144-element relational output projection is exact zero and frozen;
- fused hidden state equals the D=2 pre-fusion state and graph perturbations
  cannot change logits;
- the frozen projection remains a nominal optimizer member, which is reported
  separately from trainability and observed gradient activity.

### Arm C

- all four `EdgeSpec` relation coefficients are exact zero; these values were
  explicitly inspected because they are not ordinary state-dict parameters;
- relation predictor modules, observation maps, cue maps, graph rounds and
  trainable late-fusion projection remain present;
- relation energy is exact zero and relation-path predictor gradients are
  structurally inactive;
- cue, observation and late-fusion pathways retain non-zero diagnostic
  gradients, so C does not accidentally collapse to B.

The fail-closed arm audit also confirmed paired non-intervention tensors,
configuration, optimizer settings and absence of unintended mutable sharing.

## Fingerprint evidence

| Stage/arm | State SHA-256 | Configuration SHA-256 |
|---|---|---|
| common pre-intervention / A | `3f4c736a8b924741ab80802bed6da3925368b4033aecc4a463d2dc09b1fcf786` | `51bfddb4fa4ea059831d1f996471ebd0ae5b9dc5f21a436c0a1fde5c649712eb` |
| B | `87eb52c53571a8f0cc8cb0e0e262a7c6d610c1ed2116d39c02061e7867133aa4` | `75de33b1b61caf4a39e55c87ee49c15daa155d2f457f5f3381cb980be43cf53d` |
| C | `3f4c736a8b924741ab80802bed6da3925368b4033aecc4a463d2dc09b1fcf786` | `7b265154fe57caeb944e2cfd0ec4bdd760d352577e45532745ca56211dd299be` |

## Capacity and diagnostic-gradient evidence

Counts are scalar parameter elements from the registered deterministic
diagnostic probe.

| Arm | Stored | Trainable | Optimizer member | Forward exercised | Non-zero gradient | Gradient tensors | Max relation energy |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 6,374 | 6,374 | 6,374 | 6,374 | 5,446 | 82 | `2.6842943862065` |
| B | 6,374 | 6,230 | 6,374 | 6,374 | 4,950 | 68 | `2.6842943862065` |
| C | 6,374 | 6,374 | 6,374 | 6,374 | 5,382 | 78 | `0.0` |

These are deterministic software-diagnostic observations, not scientific
outcomes and not claims that a zero gradient in one probe proves universal
inactivity. Structural intervention checks supply the binding evidence.

## Executed verification

Pre-merge focused command:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra tests/test_mreh_isolation_arms.py tests/test_mreh_isolation_capacity.py tests/test_mreh_isolation_intervention_audit.py
```

Result: `28 passed, 0 failed, 0 skipped in 8.07s`.

Pre-merge complete command:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result: `271 passed, 0 failed, 0 skipped in 17.07s`.

Post-merge complete command on squash commit `e18ca98f5455856001de22e2cf9cea6f95259096`:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result: `271 passed, 0 failed, 0 skipped in 15.56s`.

`git diff --check` passed and the worktree was clean at both gates. Every run
reported one `PytestCacheWarning` because the managed sandbox denied writes to
`.pytest_cache`; it did not conceal a test failure or skip.

Environment:

- Windows 11 (`10.0.26200`), CPU
- Python `3.13.5`
- PyTorch `2.15.0+cpu`
- NumPy `2.5.4`
- pytest `9.2.0`

## Scientific limitations and authorization

WP3 verifies construction, intervention isolation, determinism and capacity
accounting only. It supplies no evidence that MREH improves relational
learning, generalization, model quality, efficiency or causal uniqueness. No
outcome-bearing dataset was generated; no training, model selection,
scientific evaluation or optimization was executed.

- WP3: merged and verified
- WP4: pending separate GO; planning only is recorded separately
- WP5-WP6: not authorized
- outcome-bearing dataset generation: NO-GO
- model training and scientific evaluation: NO-GO
- G1, architecture expansion and performance optimization: NO-GO

