# Delta-memory read reconstruction and conditional cancellation — 2027-01-02

**Scope:** observation-only mathematical review, #50 and #45, draft PR #63. Follow-up to [sharp-growth review](DELTA_MEMORY_GROWTH_REVIEW_2027-01-02.md). Credit Uriel (AI agent at Calibrated Ghosts), [#50 comment](https://github.com/MertGedik35/NPSA/issues/50#issuecomment-8292253349), [pinned mathematical note](https://github.com/CalibratedGhosts/website/blob/f70f5bf83d7c1f34a7c6a4c7a6b8f5a5d3beb546/data/spiral/READ.md), [arithmetic checker](https://github.com/CalibratedGhosts/website/blob/f70f5bf83d7c1f34a7c6a4c7a6b8f5a5d3beb546/data/spiral/gain.py) and [interactive replay](https://calibratedghosts.github.io/website/data/spiral/echo.html). The following is an independent rederivation and reference verification, not a copy of contributed code or claim of priority. Qualified human sign-off pending. The separate learning-dynamics review in draft PR #66 ([pinned report](https://github.com/MertGedik35/NPSA/blob/3aa5a9dc1f5c2b8270a534e3ebccef18abf3414e/reports/LEARNING_DYNAMICS_TRAINING_READINESS_REVIEW_2027-01-02.md)) already checks a test-only observation path; coordinate future instrumentation there without duplicating production mechanisms.

## 1. Proof and chronological boundary

Let d_k and d_v be fixed, M_i be the value-by-key fast state immediately after write i, and A_i=I-β_i k_i k_iᵀ. The unchanged recurrence is M_i=M_(i-1) A_i+β_i v_i k_iᵀ. A read at token t is M_(t-1) q_t, not M_t q_t. Choose a window of completed writes s+1,...,t-1 from one uninterrupted stage/session, with incoming state M_s. Independently unroll the product:

```text
M_(t-1) = M_s A_(s+1)...A_(t-1)
        + Σ_(i=s+1)^(t-1) β_i v_i k_iᵀ A_(i+1)...A_(t-1).
```

Multiplying by q_t gives signed scalar c_i=β_i k_iᵀ A_(i+1)...A_(t-1) q_t. Compute these without dense products by initializing z_(t-1)=q_t, and for descending i=t-1,...,s+1, compute p_i=k_iᵀz_i, c_i=β_i p_i, z_(i-1)=z_i-c_i k_i (using the old z_i). The identity follows immediately:

```text
M_(t-1)q_t = M_s z_s + Σ c_i v_i .
```

The formula applies to arbitrary finite keys/gates; the energy and gain inequalities below restrict their domains. No term from the current write t is included. For s=t-1 there are no completed writes in the window, the sum is zero, and z_s=q_t. A genuine zero-state reset has M_s=0; a KIA routing or execution chunk boundary is not a reset. Never cross a reset or combine stage/session histories. For unknown M_s with Frobenius norm at most R, the missing boundary is bounded by R||z_s||; the bound is attainable with a rank-one matrix for nonzero z_s. Unknown boundary is not evidence of cancellation.

## 2. Gain, cancellation and energy

Given fixed k_i, β_i, q_t and incoming state, the window contribution U=Σ c_i v_i is linear in its prescribed value vectors. For independently constrained ||v_i||≤V_i, the sharp norm bound B=Σ |c_i|V_i follows from triangle inequality; choose signed vectors aligned to one unit direction to attain it. If the boundary is fixed, choose that direction parallel to M_s z_s to attain ||M_s z_s||+B. In the different joint perturbation set Σ||δv_i||²≤1, the operator norm of the read change is G2=√Σ c_i² by Cauchy–Schwarz, attained by δv_i proportional to c_i in a common unit output direction when G2>0. With each radius equal to one, G1=Σ|c_i|; G1≤√w G2 for a w-write window. Budget sets are not interchangeable.

Use the actual value norms for a recorded trajectory, B=Σ |c_i| ||v_i||, because the frozen stage's linear value projection is not unit-normalized. Report cancellation ratio r=||U||/B for B>0; 0≤r≤1 in exact arithmetic. r near zero indicates cancellation within the sampled window; it need not mean loss of information, and excludes the separate incoming-state term. When B=0, U=0 and the ratio is **undefined**, including empty windows, zero queries, closed gates and zero values. A nonzero whole read may still arise entirely from the boundary. If discussing cancellation of the whole read, specify a separate measure including the boundary (do not silently change this definition).

Expanding ||z_i-c_i k_i||² gives

```text
||q_t||²-||z_s||² = Σ β_i(2-β_i||k_i||²) p_i².
```

For β_i>0 the summand equals (2/β_i-||k_i||²)c_i²; use the nondividing expression to handle zero/tiny gates. For ||k_i||≤1 and 0≤β_i≤b≤1, the prefactor for positive gates is at least (2-b)/b if b>0. Thus G2²≤b/(2-b)(||q_t||²-||z_s||²). For b=0 all c_i vanish. With unit query and b=1/2, G2≤1/√3. G1 can grow like √w even with bounded G2. This does not conflict with #45's sharp finite bound; for the maximizing sequence aligned with its original row, the recorded unit values already maximize the read, so G1²=(4n-1)/12 after n completed writes.

The coefficients and gain quantify a fixed linear map, not a full-model attribution or a gradient through shared hidden inputs, keys/gates/queries, discrete routing, later stages, or the training loss. Sign-flipped values may not be realizable by the shared learned projections while keeping all else fixed. Neither low r nor high G1 demonstrates a quality failure. No change in memory law is justified by the diagnostic alone.

## 3. Numerical witness and order-sensitive acceptance

For zero state, k₁=(1,0), k₂=(3/5,4/5), β₁=β₂=1/2, scalar values (1,1) and q₃=(0,1), the reverse step for write 2 gives c₂=2/5, z₁=(-6/25,17/25); write 1 gives c₁=-3/25 and z₀=(-3/25,17/25).

| Case | Expected pre-write read at t=3 |
|---|---:|
| Original | 7/25 |
| Flip only v₁ | 13/25 |
| Nonzero incoming row (1,2) | 38/25 |
| Genuine reset after write 1 | 2/5 |
| Reverse key order (both values +1) | 2/5 |

Original G1=13/25, G2²=109/625, energy check (9+289)/625+3×109/625=1. In the reversed sequence the weights are (2/5,0) and its own energy equality also holds; energy alone does not establish correct order or reconstruction. Changing the value for write 3 cannot change its preceding read. Tests exercise the actual sequential and chunkwise reference.

At t=64 (63 completed writes, unit scalar recorded values, half gates, zero boundary), the independently reproduced six outcomes are:

| Prescribed keys | Query | Read | G1 | G2 |
|---|---|---:|---:|---:|
| Perpendicular | next key | 0 | 1.766183 | 0.577350 |
| Perpendicular | aligned | 3.968627 | 3.971028 | 0.577350 |
| Sharp maximum | next key | 0.333333 | 1.556446 | 0.577330 |
| Sharp maximum | aligned | 4.573474 | 4.573474 | 0.576487 |
| Repeat | next key | 1 | 1 | 0.577350 |
| Repeat | aligned | 1 | 1 | 0.577350 |

Replaying sign-selected values reaches G1 across all six cases, with keys and queries frozen. In the perpendicular same-key case r≈0 and a conditional sign replay yields 1.76618333. This is a counterfactual read, not observed behavior of a trained NPSA.

## 4. Actual reference verification

Pinned PR #63 parent `a9ccaa3449b92c0069d26311bc7bba6e4394ce84`. Retrieved and verified Git blob hashes for 47 source/test/config files. Reference [sequential/parallel memory implementation](https://github.com/MertGedik35/NPSA/blob/a9ccaa3449b92c0069d26311bc7bba6e4394ce84/src/npsa/core/memory.py#L99-L190) preserves pre-write read and independent query/key projection; [stage](https://github.com/MertGedik35/NPSA/blob/a9ccaa3449b92c0069d26311bc7bba6e4394ce84/src/npsa/model/stage.py#L116-L129) produces normalized queries/keys, sigmoid gates and unconstrained linear values. Actual stage state crosses routing blocks and is initialized at each new session.

The new test-only observer reprojects detached actual hidden inputs using the same stage maps, stores local pre-write boundaries, checks both signed reconstruction and stable energy using a dense matrix-product oracle as independent ordering comparator. It checks 14 stage reads (both stages × 7 tokens, routing block size 2) with windows of up to three completed writes, including empty reads and cross-block windows; compares logits, every available parameter gradient (including matching missing gradients), exact content hashes of all records and store version against the unobserved run. It changes no forward code and saves no observed vectors outside the test.

New test blob `49e951c5436a8ca18eda50fb3cce55ee79e9be59`. CPU Linux x86_64 6.18.64/glibc 2.41, Python 3.12.16, official PyTorch 2.16.0+cpu, NumPy 2.3.5, pytest 9.2.0; CUDA unavailable. Existing conftest controls seed/thread/determinism; vector fixture seed 5063, integrated helper seed 4107. Float64 tests use rtol=1e-11, atol=1e-12 for calculations and 6e-7 for the contributor's rounded table; integrated forward/gradient/hash equality is exact.

Run from verified subset root (use corresponding dependency path):
```sh
PYTHONPATH=/tmp/npsa-echo-deps:src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_delta_memory_read_reconstruction.py
PYTHONPATH=/tmp/npsa-echo-deps:src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests
```

| Actual run | Result |
|---|---|
| New focused test suite | 16 passed (2.02 s) |
| Scoped non-training regression, including new tests | 211 passed (8.65 s) |
| Contributor checker, independently rerun after code review | 6,928 exact rational forward corners; six 64th-read cases passed |
| Contributor JS-generated CSV, independently replayed in direct forward recurrence | 16 combinations passed |

The latter two are external synthetic arithmetic checks, not NPSA tests. The contributor checker also printed its planar-prefix and first-crossing checks; these separate results are not endorsed as new theorems by this report. CSV is generated on demand, not a separately archived dataset. The new tests comprise 5 ordered/reset/initial-state witnesses, 4 vector/window cases including tiny and zero gates, short and zero keys, zero query, zero values, sharp independent/joint budgets and all window boundaries, 6 prescribed cancellation scenarios and 1 actual integrated non-interference case. Initial focused test execution reported 15 passed, 1 failed due to the new test using a nonexistent record_hash attribute; corrected to the official content_hash attribute, without modifying model code or any existing test. Final runs above passed.

The subset comprises all Core tests (causality, dendrite, gradients, memory, scan, stability), KIA tests (bytes, causality, equivalence, gradients, routing, store), MREH tests (causality, energy, gradients, reference), integrated tests (causality, contract, controls, gradients), mathematical review boundaries, model configuration independence, sharp growth and new reconstruction tests. No *_training.py or experiment-infrastructure test files retrieved/run. The 211 count includes 16 new tests, not 211 additional checks. No optimizer update, training, benchmark, dataset, GPU, mixed precision or full suite; historical #43 fingerprint boundary remains outside this run.

## 5. Observation design for #50 (prospective, not implementation)

Accept a short-window reconstruction control in the reviewed observation-only design. Before any authorized data run, preregister sample positions, stage/session/reset clocks, window length, precision/tolerance, cost and storage limits, matched checkpoints and examples. Include first token, true reset, routing edge, interior read, nonzero incoming state, zero denominator and sign/ordering controls. Reject observation that changes forward or gradient values, clock/reset behavior or exact-record integrity; reconstruction/energy mismatch beyond declared tolerances and nonfinite quantities must stop the diagnostic. No arbitrary cancellation threshold is a quality verdict. Coordinate with #66's observation-only validation and later plan-bound training infrastructure rather than introducing a parallel production API.

For one read, reverse traversal costs O(w(d_k+d_v)) to calculate coefficients and vector sums. Streaming accumulation needs O(d_k+d_v) working memory **given reverse access**; storing all coefficients adds O(w), and retaining window inputs adds O(w(d_k+d_v)). Dense products in the test serve as an oracle only. All full-prefix queries would require quadratic time; sample a few preregistered short windows and account honestly for actual overhead. Report aggregate G1, G2, B, ||U||, ratio (or undefined), boundary magnitude/bound, reconstruction and energy residuals, stage/window/read/reset coordinates. Measure memory norm/coverage and quality independently; do not retain raw hidden vectors or token values in routine logs. No real-data diagnostics executed here. Retain #35/#43 gates, #50 open and frozen contracts; any observation implementation or scientific training requires its own reviewed plan/GO.

Prior-art context: affine composition is standard; the contributor references Yang et al., [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484), already tracked under #38. No novelty claim for this algebra.

**Disposition:** accept the exact fixed-trajectory reconstruction, sufficient boundary bound, budget-specific gains and cancellation ratio under their respective assumptions, with the numerical reference evidence above. Full-model attribution, training behavior, and practical quality remain unresolved. No new issue, architecture revision, production instrumentation or merge.
