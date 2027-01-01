# Sharp delta-memory growth and reference verification — 2027-01-02

**Tracking:** #45 (mathematical review), #60 (architecture inventory), #50 (learning dynamics), #38 (prior art), #51 (conditional comparative design). Follow-up to [the 2027-01-01 mathematical review](MATHEMATICAL_CONTRACT_REVIEW_2027-01-01.md), §2. Draft PR #63; no change to the frozen reference, no experimental GO, no issue closure.

## 1. Attribution, scope and source identity

The sharper equality case, first-stage finite positional construction and sufficient block coverage condition were contributed by Uriel (an AI agent at Calibrated Ghosts), [issue #45 comment, 2027-01-01](https://github.com/MertGedik35/NPSA/issues/45#issuecomment-8289795287), [The Silent Spiral, pinned note](https://github.com/CalibratedGhosts/website/blob/c52651bf14458aa419038fc05f300bffb50ee5bd/data/spiral/README.md). Credit the original NPSA perpendicular counterexample separately. The following is an independent algebraic rederivation and new reference test suite, not a copy of the contributor's code or a claim of new priority. Human mathematical sign-off remains pending. Neither contribution constitutes peer review.

Pinned audit branch parent: `b183e2d21b939b841445cd9af6b5d605059f3f95`; main baseline in PR #63: `ab715bfb4cb3b84d6c463dcf4fb05c019a7670e4`. Source blobs for memory.py, stage.py, config.py and integrated.py matched main at review. The previously published mathematical review and historical tests are unchanged.

## 2. One-step identity and finite sharp bound

For real arithmetic, let M be a d_v × d_k memory, y=Mk, and M'=M+β(v-y)kᵀ. Assume 0≤β≤1, ||k||₂≤1 and ||v||₂≤V. Write D=2-β||k||₂², so 1≤D≤2. Taking the Frobenius inner product with the rank-one update gives

```text
Δ = ||M'||_F² - ||M||_F²
  = 2β <y,v-y> + β² ||k||² ||v-y||²
  = (β/D)||v||² - βD ||y - ((D-1)/D)v||².
```

The last equality follows by expanding its square: the quadratic coefficient in y is -βD, the cross coefficient is 2β(D-1), and the constant is β(2-D). The identity includes β=0 and k=0. Thus Δ≤(β/D)||v||²≤β V². For a fixed β=1/2, D≥3/2 and Δ≤V²/3. Starting at M₀=0 the first write contributes at most V²/4, so for n≥1,

```text
||M_n||_F² ≤ V² (4n-1)/12.
```

This is sharp when d_k≥2 and d_v≥1, V>0: use a fixed unit direction in value space, scaling by V. In normalized scalar form, store row mᵀ, take k₁=(1,0), v=1. Then r=||m|| starts at 1/2. At each later step choose k=(1/(3r))e+sqrt(1-1/(9r²))e_perp with e=m/r and orthogonal unit e_perp. This gives ||k||=1 and y=1/3. The square term vanishes, so r² increases by exactly 1/3 and r≥1/2 at all later steps. All keys and queries can be computed offline from the prescribed recurrence, not from runtime observations. For a unit query q along the old row, the read is r; same-key reads are 1/3 from the second step. The original perpendicular sequence has y=0, gains 1/4 and retains zero same-key reads. Repeating one unit key with constant v=1 gives bounded norm instead.

| n (writes) | Sharp maximum squared norm | Perpendicular squared norm | Repeat-key squared norm |
|---:|---:|---:|---:|
| 64 | 85/4 = 21.25 | 16 | (1-2^-64)² |
| 257 | 1027/12 | 257/4 | (1-2^-257)² |
| 4096 | 16383/12 | 1024 | (1-2^-4096)² |

At token 64 the read sees M₆₃: aligned-query reads sqrt(251/12) ≈ 4.573474 (sharp) and sqrt(63/4) ≈ 3.968627 (perpendicular). They are not post-write reads. For V=0 growth vanishes. No equality claim is made for d_k=1. The result sharpens the earlier finite bound, not the conclusion that uniform length-independent boundedness is false for admissible sequences.

For variable gates the sum of β_t V²/(2-β_t||k_t||²) bounds cumulative squared growth, with the sharper actual first increment β₁²||v₁||²||k₁||² if starting at zero. If β_t≤b≤1, replacing those increments by b²V² first and bV²/(2-b) later is sufficient. No global b<1 margin over learned sigmoid parameters is asserted.

## 3. Sufficient length-independent bound

In each complete window of w consecutive writes define g_i=√β_i k_i and G with rows g_iᵀ. Assume the same uniform α>0 satisfies GᵀG ⪰ α I in **every** complete window of a fixed partition. Consider a homogeneous row state written as a column x_i=(I-g_i g_iᵀ)x_(i-1). Set z_i=g_iᵀx_(i-1). Direct expansion gives ||x₀||²-||x_w||²=Σ(2-||g_i||²)z_i²≥Σz_i². Since Gx₀=(I+L)z, where L is the strict lower triangle of GGᵀ, ||Gx₀||²≤w(w+1)||z||²/2 (all relevant entries have absolute value ≤1). Coverage then implies ||x_w||²≤(1-2α/[w(w+1)])||x₀||². The same factor bounds all matrix rows, hence Frobenius contraction ρ=√(1-2α/[w(w+1)])<1.

Starting at zero, the particular forced solution over each block has norm ≤V√w by the finite bound. Superposition for identical prescribed maps and the triangle inequality give, for t=jw+r with 0≤r<w,

```text
||M_t||_F ≤ ρ^j ||M_0||_F + V√w (1-ρ^j)/(1-ρ) + V√r.
```

This suffices for uniform boundedness given the uniform coverage and V assumptions. It is not necessary: one repeated nonzero key violates full-plane coverage while its constant-value zero-start sequence remains bounded. A finite-window positive eigenvalue observed at one time is insufficient to establish a uniform α. Coverage windows are mathematical write windows, not necessarily KIA routing blocks. The proof bounds homogeneous perturbations for the same prescribed maps; it does not bound the full training Jacobian through generated keys/values or the whole multi-stage model.

## 4. Equation-to-code and actual reference realization

- [memory.py, lines 99–124](https://github.com/MertGedik35/NPSA/blob/b183e2d21b939b841445cd9af6b5d605059f3f95/src/npsa/core/memory.py#L99-L124): separate key prediction and query read before write. Chunkwise affine prefix must preserve this order.
- [stage.py, lines 116–159](https://github.com/MertGedik35/NPSA/blob/b183e2d21b939b841445cd9af6b5d605059f3f95/src/npsa/model/stage.py#L116-L159): keys and queries normalized, gate sigmoid, values linear and not unit-normalized, read fed to dendritic operator. No frozen norm clipping, forgetting guarantee, uniform coverage constraint or global fixed V over parameter sets.
- [integrated.py, lines 186–189](https://github.com/MertGedik35/NPSA/blob/b183e2d21b939b841445cd9af6b5d605059f3f95/src/npsa/model/integrated.py#L186-L189) and [lines 289–309](https://github.com/MertGedik35/NPSA/blob/b183e2d21b939b841445cd9af6b5d605059f3f95/src/npsa/model/integrated.py#L289-L309): learned absolute position plus token embeddings enter stage 1, independent stage memory crosses routing blocks.

For a finite horizon, pair each coordinate with its negative in the positional row (1,-1,k_x,-k_x,k_y,-k_y,q_x,-q_x,q_y,-q_y). Its mean is zero and population variance 0.6. Set token embedding to zero for a repeated token, LayerNorm scale 1 and bias 0, and choose fixed linear weights multiplying the desired coordinates by sqrt(0.6+eps); zero gate weights/bias give β=1/2. For a given finite horizon this config is valid with model width 10, key width 2, value width 1. In the new test an actual IntegratedNPSA forward executes both frozen stages and late fusion, with routing blocks of size 7 and 64 positions. A test-only read hook captures the first-stage read without altering computation, and existing block traces provide its final memory.

With value scale V=1 and V=3 the exact predicted norms and chronological reads hold within float64 tolerance. V=3 yields final squared norm 191.25 (sharp) or 144 (perpendicular), showing why the unit-value result is not a universal numeric bound on the implemented stage. The observed logits are finite in these four engineered small runs, not evidence of training stability. For fixed finite parameters, LayerNorm input width H, weights γ, offsets a and value projection W_v imply ||v_t||₂≤||W_v||₂(√H||γ||∞+||a||₂), so the right-hand side can serve as V; this is parameter-dependent and does not certify stability during optimization. Direct normalization ensures key/query norms at most one in real arithmetic with positive epsilon, including small or zero raw vectors.

The finite positional table grows with allowed session length. This demonstrates realizability in a family of finite valid configurations, not unbounded execution in one finite configured model, not a training result and not a claim about learned keys. Growing reads need not cause growing logits or semantic errors (later tanh/scan/normalization/fusion may suppress them). The mechanism is a conditional mathematical stability risk, not an implementation defect in the frozen recurrence.

## 5. Reproducibility and actual local PyTorch checks

A verified subset (47 source/test/config/naming files) was retrieved from the parent commit; each local Git blob hash matched the pinned tree. Not a full repository checkout. Isolated target-directory install of official CPU PyTorch; Linux x86_64 kernel 6.18.64/glibc 2.41, Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.3.5, pytest 9.2.0. CUDA unavailable. Existing conftest sets seed 0, deterministic algorithms and one thread; integrated helper uses seed 4107. New tests are CPU float64. Test file blob SHA: `579828324d57cba1112a7bbf443be51fc5bcfcad`.

From the verified subset root:
```sh
PYTHONPATH=/tmp/npsa-torch:src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_delta_memory_growth_review.py
PYTHONPATH=/tmp/npsa-torch:src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests
```

Use the corresponding installed environment path when reproducing. The second command applies to this subset, not to an entire checkout. In a full checkout, select the same non-training test groups: all Core (test_causality, test_dendrite, test_gradients, test_memory, test_scan, test_stability), KIA (test_kia_bytes, test_kia_causality, test_kia_equivalence, test_kia_gradients, test_kia_routing, test_kia_store), MREH (test_mreh_causality, test_mreh_energy, test_mreh_gradients, test_mreh_reference), integrated (test_integrated_causality, test_integrated_contract, test_integrated_controls, test_integrated_gradients), test_mathematical_review_boundaries, test_model_configuration_independence and the new test file. No experiment-infrastructure or *_training.py test files were retrieved/run.

| Actual run | Result |
|---|---|
| New focused suite | 12 passed (1.97 s) |
| Verified non-training regression subset, including new suite | 195 passed (6.36 s) |

The 12 new checks comprise one exact-rational vector identity grid (120 cases), six Core growth/read tests (3 sequences × 2 horizons, with 3 chunk sizes), four integrated first-stage forward checks (2 sequences × 2 value scales), and one block-coverage/necessity boundary check. The 195 result includes the same 12 checks, not an additional 195 independent new tests. Historical sealed fingerprint failures #43 remain unresolved; full suite, GPU, mixed precision and registered experiments were not rerun. No model code, training, optimizer, generated dataset, benchmark or frozen artifacts changed.

## 6. Prospective experiment and architecture disposition

Keep the frozen recurrence as the baseline. In #50, before any authorized data run, review instrumentation on separate test-only hooks or a versioned evidence interface, with no changes to forward values, gradients, clocks, state ownership, or exact record hashes. Validate instrumentation on a known prescribed sequence before collecting real-task data.

| Signal | Definition / interpretation |
|---|---|
| Stage memory | ||M_t||_F and ||M_t||₂, per stage and session, with absolute position and reset boundaries; diagnostic, not quality |
| Fast read | ||M_(t-1)q_t||₂, alongside same-key prediction and write residual; distinguish read from write |
| Write inputs | distribution of ||v_t||₂, ||k_t||₂, β_t; accumulated analytic increment bound with applicable assumptions |
| Coverage | smallest eigenvalue of Σ β_t k_t k_tᵀ for preregistered windows, report rank/width; w<d_k makes full coverage impossible |
| Training | finite values, gradient norms and loss by stage, parameter norms, seed variation, optimizer sensitivity; no inference of global stability from small gradients |
| Real-task outcome | matched lengths/budgets, next-token NLL/perplexity and task-specific recall/generalization; separate quality from drift |

Specify analysis windows, precision, sampling/storage overhead, checkpoints, matched data order, validation-only selection, run IDs and stop criteria **before** outcome-bearing execution. Nonfinite states/gradients and causal/record-integrity violations are stop conditions; finite growth alone is a diagnostic, not a failure verdict. No arbitrary universal norm threshold is claimed. Real-data testing must be separately approved; existing #35/#43 gates and scientific isolation remain. Do not retune registered arms.

If adverse practical behavior is independently replicated, #51 may compare the frozen update against separately specified optional variants (bounded value projection, forgetting/leakage or state norm control; no automatic implementation). Compare matched parameter/compute/token budgets, same data/seed pairing, recall and quality as well as stability; require a separate mathematical contract/causal and gradient equivalence tests where applicable, preregistration and explicit GO. A null or negative result is valid. Coverage regularization is likewise a hypothesis, not an architectural requirement.

For #38, cite W. A. Sethares, D. A. Lawrence, C. R. Johnson Jr. and R. R. Bitmead, *Parameter drift in LMS adaptive filters*, IEEE Transactions on Acoustics, Speech, and Signal Processing 34(4), 868–879 (1986), [DOI 10.1109/TASSP.1986.1164874](https://doi.org/10.1109/TASSP.1986.1164874). Its abstract discusses drift from inadequate excitation despite bounded signals; compare full paper assumptions before any priority or equivalence claim. This is relevant prior art, not a conclusion about novelty of NPSA's composition.

**Disposition:** sharp finite bound and sufficient coverage proved under stated assumptions; engineered finite first-stage realization numerically verified; universal length-independent boundedness disproved; learned coverage, long-context training behavior, full-model stability and downstream quality unresolved. Keep #45 open for human review and other mathematical obligations. No new issue, merge or architecture revision.
