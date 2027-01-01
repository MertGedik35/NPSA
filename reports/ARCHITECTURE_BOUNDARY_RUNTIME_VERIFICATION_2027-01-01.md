# Architecture boundary and runtime verification — follow-up to the initial audit

Date: 2027-01-01. Existing issues #60, #61, #34, #43, #45, #50, #57. Continuation of [initial audit](ARCHITECTURE_COMPLETENESS_INITIAL_AUDIT_2027-01-01.md) in draft PR #63. No frozen model implementation changed.

## 1. Reproduction record

Baseline: main `ab715bfb4cb3b84d6c463dcf4fb05c019a7670e4`, tree `0c9005d6a53e2a961e92ad5a1f3e3dfba9a921b3`. Retrieved 136 pinned source, test, example, script and root files via GitHub; decoded each blob and checked Git SHA-1 object identity (`sha1(b"blob " + len + b"\0" + bytes)`) against tree entries. No failed downloads. The direct clone certificate error was not bypassed. This is a verified subset checkout, not a Git working tree. Baseline sources and existing tests were not modified. The added test file was run locally and its Git blob matches the committed file: `9a9770a8db676de1e5cd7abac5f78e5bf1294e5e` (commit `4e31bff0e7faa0e00614f88d31c816ffb52697f5` on the audit branch).

Environment isolated virtualenv, Python 3.12.16, torch 2.15.0+cpu (official CPU wheel index), NumPy 2.3.5, pytest 9.2.0; Linux 6.18.64 x86_64 glibc 2.41; CUDA unavailable. Existing conftest sets one test thread and deterministic algorithms. All four new tests use CPU float64 pointwise Linear observation/predictor maps, fresh stores, fixed two-stage model, seeds 2468 and 9753. Existing regression includes its original small training smoke tests; **no registered experiment, new scientific training run, dataset generation or benchmark was executed.**

From pinned source directory (with the environment activated):
```bash
OMP_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q --ignore=tests/test_model_configuration_independence.py
OMP_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q --ignore-glob='*test_mreh_isolation*' --ignore=tests/test_model_configuration_independence.py
OMP_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q tests/test_model_configuration_independence.py
```

| Run | Actual local result |
|---|---|
| Entire unmodified baseline suite | 490 passed, 2 failed, 1 warning; 137.88 s (492 collected) |
| Existing scoped component subset (separate run) | 171 passed, 1 warning; 9.75 s (76 Core, 35 KIA, 44 MREH, 16 integrated by collected test-file groups) |
| New configuration independence tests only | 4 passed, 1 warning; 12.78 s |
 
The results are **separate runs**, not a single 496-test pass report. The warning came from an installed anyio pytest plugin's deprecated CallSpec2 alias, not an observed NPSA test failure. Neither failing test was suppressed or modified:

| Sealed assertion | Expected | Observed |
|---|---|---|
| `test_historical_sealed_fingerprint[initial-state]` | 3f4c736a8b924741ab80802bed6da3925368b4033aecc4a463d2dc09b1fcf786 | bd9d89684b74b6eec674016e2469fed7ef4383258f7754eadcabdaf982c09833 |
| `test_historical_sealed_fingerprint[graph-off-state]` | 87eb52c53571a8f0cc8cb0e0e262a7c6d610c1ed2116d39c02061e7867133aa4 | 26aa2286002b59aa91514259421356e0760d8fc42a0a3287b1e410229d8ef114 |

Same two historical state-fingerprint failures as #34/#43; this reproduces them with a different NumPy version from the previously reported Linux run. Root cause not established. Exact sealed identity is not a tolerance-based comparison. Do not announce integrated full gate PASS, change hashes, relax tolerances or authorize subsequent performance experiments from this evidence.

## 2. Frozen verification crosswalk

Historical reports reviewed: original 75-test Core report (November 1), 35-test KIA report (November 1), integrated implementation report and later corrections, structural proof P1–P7 report (November 4). The existing Core grouping now has 76 tests (additional q/k delta residual regression in the integrated report); this does not rewrite the original 75-test record. The historical 170/171 integration counts are version-specific. The following maps mandatory KIA addendum §10 and integration §7 to current regression evidence, all included in the freshly passing 171-test subset.

| Frozen KIA §10 clause | Current evidence group | Boundary |
|---|---|---|
| 1 past-only shortlist / mutation | test_kia_causality.py, test_integrated_causality.py | Fixed causal stage inputs, prefix-consistent session |
| 2 routing vs execution partition | test_kia_causality.py, test_integrated_causality.py | Fixed B_route; not general incremental generation |
| 3 exact span/hash, missing/corrupt/stale | test_kia_store.py | Token-exact records, not semantic correctness |
| 4 atomic publish, visibility | test_kia_store.py, test_integrated_contract.py I1 | Current block not visible in legal session |
| 5 coherent versions | test_kia_store.py | Fail-closed mixed root/index/payload checks |
| 6 stable ties | test_kia_routing.py | Hard selection, not differentiability |
| 7 softmax and K=0 | test_kia_routing.py, test_integrated_controls.py | One selected item softmax constant; #50 |
| 8 fixed-membership gradient paths | test_kia_gradients.py, test_integrated_gradients.py | Excluded scores zero primary derivative |
| 9 W=N and W=N,K=N degeneracies | test_kia_equivalence.py, test_integrated_controls.py | Identical functions and registered FP32 tolerance where applicable |
| 10 logical byte accounting | test_kia_bytes.py | Does not account for all Python validation, hashing, I/O; #36 |
| 11 empty / single / short / ties / invalid | test_kia_routing.py, test_kia_store.py, test_kia_causality.py | Covered reference boundaries |
| 12 original Core regression | six Core test files, 76 current items | Historical 75-test result unchanged |
 
| Integration §7 | Current evidence and limitation |
|---|---|
| M0 shapes/heterogeneous maps | test_mreh_energy.py, test_mreh_reference.py; construction-time heterogeneity only |
| M1 gradient numerical agreement | test_mreh_gradients.py; away from proximal kink |
| M2 direct proximal reference | test_mreh_reference.py; finite round, not global minimizer |
| M3 prefix causality | test_mreh_causality.py; pointwise maps, not arbitrary modules |
| M4 unrolled training gradient | test_mreh_gradients.py, create_graph=True; no proof of scale |
| I0 fixed D/L/shape | test_integrated_contract.py I0; added two unrelated configurations |
| I1 snapshot and exact publication | test_integrated_contract.py; read-before-write and legal session |
| I2 future mutation/partition | test_integrated_causality.py; new tests include within-final-block last token mutation |
| I3 exact unfused control | test_integrated_contract.py; zero fusion projection |
| I4 gradient reaches integrated components | test_integrated_gradients.py; nondegenerate selected routes, not all hard-route memberships |
| I5 stale encoder failure | test_integrated_contract.py; current fresh-store semantics |
| I6 tiny next-token training | test_integrated_training.py; historical recall controls and #35 shortcut remain unresolved, no graph-specific benefit established |

## 3. #61 actual generality checks (no optimizer)

The same public `IntegratedNPSA.forward` API supports two separately constructed reference models:

| Shape/config detail | Small | Heterogeneous |
|---|---|---|
| token input | [1,5] | [2,7] |
| vocab/model width | 19/6 | 31/8 |
| fast/value/state dimensions | 4/5/3 | 5/3/6 |
| route/summary/context dimensions | 3/4/5 | 4/7/4 |
| declared nodes / directed edges | 2/2 | 3/3 (one unobserved node) |
| graph rounds | 2 | 3 |
| B_route / W / K / B_exec | 2/3/2/1 | 3/2/1/2 |
| resulting logits | [1,5,19] | [2,7,31] |

For both: finite logits, expected graph-state shapes, two stage invariant, independent sessions, past-only selected IDs, exact token payload concatenation, block clocks and integrity, bitwise equality after final-token mutation at earlier positions, equality with single-session forward, and strict in-memory state_dict reload equivalence. These are fixed-configuration correctness checks, not trained generalization. A separate fresh interpreter rejects every import of npsa.experiments via a meta-path finder, then instantiates and forwards both cases without those modules in sys.modules. The fourth test verifies nonempty-store continuation fails and preserves the exact previous snapshot. This adds dynamic evidence for the #61 model/experiment separation requirement. No actual model dependency on experiment templates identified in the tested paths.

## 4. Additional runtime boundaries

**Fresh-session continuation (verified).** After a successful full routing block, calling forward again with the same versioned store and new tokens raises `RecordIntegrityError: chunk_id must equal the next absolute block index`. Store version 1 before and after; same published snapshot and unchanged exact tokens. Positions, recurrent state and previous_hidden restart inside forward. This is a scoped boundary, not a functioning decode cache. Do not rely on the failure to sanitize all arbitrary prepopulated stores: historical structural theorem A1 already excludes them. A prospective generic API should reject incompatible input before processing, or explicitly own cursor, states, partial block, snapshot and encoder identity. #61/#34/#57.

**Precision (verified only for one untrained small case).** CPU float64 and float32 model conversions produced finite logits in respective dtype. Direct BF16 model conversion failed with `RecordIntegrityError: record key must be unit-normalized`. Independent direct `torch.ones(2,dtype=torch.bfloat16).numpy()` fails `TypeError: Got unsupported ScalarType BFloat16`; this is a separate risk for the existing NumPy-based record hash path, not the observed first BF16 model failure. No changed tolerance; do not infer all mixed-precision policies fail or FP32 training is validated. Consider retaining authoritative normalized record/index storage and canonical hash encoding in an independently specified supported precision, with explicit conversion/equivalence checks; review under #36/#50/#61. GPU was unavailable, not tested.

**Arbitrary graph maps (reproduced existing conditional-proof boundary).** The historical P4/P5 proof explicitly excludes custom time-mixing maps. The public graph constructor accepts nn.Module edge predictors without checking row separation. The following non-training counterexample uses a deliberately unsupported time-reversing predictor and the small test fixture:

```python
import torch
from torch import nn
from test_model_configuration_independence import _model

class TimeMix(nn.Module):
    def __init__(self, old):
        super().__init__()
        self.old = old
    def forward(self, x):
        return self.old(x.flip(-2))

m = _model("small", 2468).eval()
m.mreh.graph.edge_predictors[0] = TimeMix(m.mreh.graph.edge_predictors[0])
a = torch.tensor([[1, 2, 3, 4]])
b = a.clone()
b[0, 1] = 8
with torch.no_grad():
    x = m(a, encoder_version="causal-boundary")
    y = m(b, encoder_version="causal-boundary")
    print((x.logits[0, 0] - y.logits[0, 0]).abs().max().item())
    print((x.pre_fusion_hidden[0, 0] - y.pre_fusion_hidden[0, 0]).abs().max().item())
```

With `PYTHONPATH=src:tests`, observed first-position logits maximum absolute difference 0.010381178040894223, and pre-fusion maximum difference 0.0. This confirms why row-separability/causal map contracts are essential in #45/#61/#62; it is **not** leakage in the registered pointwise Linear reference. Custom maps must have a verified row-local (or separately proved strictly causal) interface; generic shape validity alone cannot establish causality.

## 5. Mathematical generalization handoff (#45, not a frozen amendment)

A sufficient prospective fixed-construction-depth D composition can use, for each block c, one immutable past-only snapshot R_c, independent state S_c^ell, and h^0_t from causal embeddings. For ell=0..D-1, evaluate selected context using only R_c and h^ell_t, use stage-local read-before-write fast memory, then compute the structured local scan and h^(ell+1)_t. At block end, use only h^D to encode and publish, and retain final pre-fusion h^D for the next block query. Apply MREH and output on h^D via verified pointwise maps; no feedback. Under the original state recurrence assumptions, prefix-consistent initial empty store, fixed parameters and consistent dimensions, induction by block and by layer/time preserves prefix dependency. D=1 and D=2 are limiting cases in this *proposed mathematical form*, not implemented generalized code.

This extends the structure of historical P1–P3 and P6 conditionally; P4/P5 depend on the MREH map contract (counterexample above). P7 remains scoped to registered A/B/C arms. Numerical equivalence to the existing D=2 API, trace and checkpoint schema, gradients and resource bounds remain unproved for a generalized implementation. No claim of equal expressivity, parameter sharing, dynamic runtime depth, topology switching, or arbitrary causal graph feedback. A separate versioned contract must precede implementation. A state_dict round trip for a constructed model does not serialize configuration ownership, optimizer/RNG/dataset cursor, live store or recurrent state.

## 6. Remaining implementation decisions and critical path

| Decision | Recommended action in existing work | Readiness gate |
|---|---|---|
| General-purpose candidate scope | #60/#61/#45 decide fixed D=2 initial pilot vs prospective D; document fixed-topology choice | Independent review of source matrix / no silent historical change |
| Mathematical admissibility | #45 reviews D composition, pointwise map interface, hard selection and energy descent; coordinate #48/#47/#50 | Reference equivalence, correct gradients, prefix/read/write/source integrity |
| Generic training/session API | #61/#50 separate variable task inputs, fixed-length/packing policy or explicit masks, optimizer/version/checkpoint specification; no experiment-template dependency | Repeatable CPU tiny-batch tests; session isolation; restart identity |
| Precision/cost | #36/#44/#50/#57 preserve exact metadata, design approved FP32/BF16 path, trace policy and account for all validation/hash/index work | Correctness before optimizing; no new performance claim |
| Existing isolated experiment gate | #35 PR #59 and #36/#51 resolve shortcut, review preregistration and matched controls; #43 address exact platform identity | Explicit GO required |
| Real corpus and benchmark | #51/#50 after scoped readiness: separate pilot authorization and benchmark decontamination; formal G2 remains conditional on G0/G1 | No training until explicit scoped approval |

**Conclusion:** meaningful #61 runtime evidence is now available. No large-scale training solution is present; #60 and #61 remain open until independent review and remaining mathematical/specification/configuration decisions. #45 is the next cross-cutting review, with precision and continuation owned by existing issues. No new issues, no main merge, no changed historical contracts or artifacts.
