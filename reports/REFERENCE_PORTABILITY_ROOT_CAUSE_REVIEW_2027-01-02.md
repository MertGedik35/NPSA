# Cross-platform reference fingerprint diagnostic — 2027-01-02

Issue #43; independent reproduction context #34. **Author-side read-only diagnostic and remediation proposal**, not experimental authorization or a historical replay. Source baseline `ab715bfb4cb3b84d6c463dcf4fb05c019a7670e4`; pinned source previously retrieved and Git-blob-verified, not a local Git clone. New comparator and synthetic tests only; no modification of reference code, historical assertions, expected digests, tolerances, registered identities, training or scientific outcomes.

## 1. Evidence and method

Retrieved the original GitHub Actions [run 50934480315](https://github.com/MertGedik35/NPSA/actions/runs/50934480315) at the baseline commit, specifically [Ubuntu job 157234821541](https://github.com/MertGedik35/NPSA/actions/runs/50934480315/job/157234821541) and [Windows job 157234822033](https://github.com/MertGedik35/NPSA/actions/runs/50934480315/job/157234822033). Both completed the original `scripts/diagnose_reference_fingerprints.py` step. Ubuntu failed the two existing sealed state assertions; Windows passed. No new Windows execution was performed. The historical diagnostic JSON objects in the logs give per-tensor digest, shape and dtype, primitive initializer hex values/digests, and fixed-state output hex values/digests. They do not supply original trained checkpoints or all historical parameter bytes. The log reports Python 3.13.5, PyTorch 2.15.0+cpu, NumPy 2.5.4; PyTorch source commit d0f2af8b66b20da4baa50644c0cd3f887a2eae2e, AVX512 for both. Linux GCC 13.3/MKL 2024.2; Windows MSVC 194234444/MKL 2026.2. Matching nominal package versions do not imply matching binary builds.

Local execution: Linux 6.18.64 x86_64 glibc 2.41, Python 3.12.16, PyTorch 2.15.0+cpu (same source commit, GCC 13.3, MKL 2024.2), NumPy 2.3.5, pytest 9.2.0. Single-thread environment. Historical script Git blob 91aad396aff2e59197a25261edf51f31ba5332b4; historical arms test blob 5ca62d29e5ed176de16a43d7e5da72085f3435f4, both unchanged.

New read-only `scripts/compare_reference_portability.py` accepts JSON diagnostic outputs or timestamp-prefixed GitHub Actions logs. It verifies the raw primitive/output binary64 or int64 values against their reported little-endian SHA-256, checks configuration and tensor metadata, reports unequal tensor digests, and only compares fixed-state outputs after matching state/configuration digests, tokens, output keys and shapes. It cannot authenticate arbitrary input logs, rederive historical full-state digests from per-tensor hashes alone, or establish causal equivalence from numeric closeness. It intentionally does not emit model weights/checkpoints or replacement expected fingerprints.

## 2. Most initialization differences have a concrete arithmetic explanation

Comparison of the original CI diagnostics:

| Evidence | Exact matches across original CI jobs |
|---|---:|
| Primitive integer RNG samples | 16/16 |
| Primitive uniform [0,1) binary64 samples | 16/16 |
| Normal binary64 samples | 15/16 |
| Per-tensor model state digests | 28/83 |
| Model configuration digest | identical |

55 of 83 tensor digests differ: 52 uniformly initialized linear/bias/dendritic tensors and three normally initialized embeddings. This rules out divergence of the **tested raw RNG draws** as an explanation for these particular uniform probes, not every possible RNG path.

The local installed PyTorch header `ATen/core/TransformationHelper.h` implements the affine transform of a uniform sample as a multiplication followed by addition in source notation. Two plausible finite-precision evaluations are:

- one-round: round64(u * (2b) - b) using exact operands and a single final rounding;
- two-round: round64(round64(u * (2b)) - b).

The comparator uses Python Fraction to emulate exact rational one-round arithmetic (not the machine's FMA) and separate Python floating-point operations for two-round arithmetic. For the 4→3 Linear initializer, the actual bound from the Kaiming gain/std calculation is binary64 `0x1.fffffffffffffp-2` (not exactly 0.5). The Xavier 3×4 bound is `0x1.da05179501504p-1`. Predictions on the **same CI raw samples**, exact binary64 matches:

| Probe | Linux one-round | Linux two-round | Windows one-round | Windows two-round |
|---|---:|---:|---:|---:|
| Linear weight, 12 samples | 12/12 | 4/12 | 4/12 | 12/12 |
| Xavier uniform, 12 samples | 12/12 | 5/12 | 5/12 | 12/12 |

Minimal discriminating sample: u=`0x1.2b35f8d73460bp-1`, b=`0x1.fffffffffffffp-2`. One-round output `0x1.59afc6b9a3057p-4` matches Linux; two-round `0x1.59afc6b9a3054p-4` matches Windows. This reproduces the observed discrepancy without NPSA model computation. It is strong evidence consistent with fused versus unfused arithmetic; it does not disassemble either historical binary or prove the precise compiler flag.

### Controlled local intervention

Ran the **unchanged** diagnostic script in fresh processes with CPU dispatch requested through `ATEN_CPU_CAPABILITY=default/avx2/avx512`. Also, in an isolated read-only exploratory process, temporarily monkeypatched Tensor.uniform_ to generate the original [0,1) draws and perform two separate tensor operations mul_ then add_. No code or state was saved from that process. The default dispatch and two-round monkeypatch produce identical local state digests, and both match 80/83 Windows tensors. AVX2/AVX512 match all 83 historical Linux tensors (same aggregate state digest) and 28/83 historical Windows tensors.

| Local diagnostic | Windows tensor digest matches | Residual |
|---|---:|---|
| AVX2 | 28/83 | 55 |
| AVX512 | 28/83 | 55 |
| default CPU dispatch | 80/83 | 3 |
| isolated two-round uniform diagnostic | 80/83 | 3 |

The actual dispatch labels returned DEFAULT, AVX2, AVX512, respectively. This explains all 52 uniform-init tensor discrepancies in the tested reference initialization, including across the complete model manifest. **It is not a fix**: default dispatch still does not reproduce the historical aggregate state hash, and changing it for official runs would alter the recorded environment. Do not use the alternate diagnostic digest as a golden reference.

### Remaining three tensors

Only `kia.token_embedding.weight`, `position_embedding.weight`, and `token_embedding.weight` remain different. The installed `ATen/native/cpu/DistributionTemplates.h` describes the binary64 normal fill as a 16-sample Box–Muller transform, using log/sqrt/cos/sin and a final scale/offset. On the same 16 CI uniform inputs, a local Python scalar Box–Muller calculation (using local math library) reproduces 16/16 Linux and 15/16 Windows samples. At zero-based index 7, local/Linux output `0x1.4a31d2c393244p-2`; Windows `0x1.4a31d2c393245p-2`, one binary64 ULP apart. This isolates the **remaining probe discrepancy to the normal transformation**, consistent with platform-dependent transcendental evaluation. It does not identify exactly which Windows math operation caused the rounding difference or recreate all three Windows embedding tensors. Header SHA-256s for local wheel: TransformationHelper.h `8eff8a994ada7b28c0f0ed8c6564d232160de78b211ba49e49145bc586259260`; CPU DistributionTemplates.h `6cbb87ccd43dcbeb5fef5237e56a356fdadbdc06e96657d990b8f375c6d02415`.

## 3. Exact starting bytes do not guarantee exact forward arithmetic

The existing fixed-state diagnostic replaces trainable parameters by exactly representable dyadic values and checks a serialization round-trip. Across the two historical CI jobs, the fixed state digest is identical:
`ab364997d2cd47121789f6b28cd4fd7625ad1c4291eb5af2883e7a05db83acd3`.
Configuration and token IDs also match. After checking every output digest against its hex values, the comparison is:

| Tensor | Unequal elements / total | Max absolute difference |
|---|---:|---:|
| stage 0 (input embedding) | 0/288 | 0 |
| stage 1 | 163/288 | 1.6653345369377348e-16 |
| stage 2 / pre-fusion | 196/288 | 8.847089727481716e-17 |
| fused hidden | 222/288 | 8.847089727481716e-17 |
| logits | 817/1584 | 1.6653345369377348e-16 |
| unfused logits | 752/1584 | 1.3877787807814457e-16 |
| graph root | 71/96 | 3.469446951953614e-17 |
| graph part a | 57/72 | 1.734723475976807e-17 |
| graph part b | 92/120 | 2.7755575615628914e-17 |

Input embedding equality and subsequent divergence demonstrate a separate forward arithmetic boundary. In local default dispatch versus historical Windows, fixed-state logits still differ at 1,098/1,584 elements (maximum 1.1102230246251565e-16). A smaller maximum difference does not imply more exact matches. These are synthetic one-input diagnostics, not training metrics or a claim that all inputs, routes or gradients agree. Hard top-k boundaries may amplify tiny differences; exact record integrity, causal visibility, discrete selected IDs and registered reference correctness must be evaluated separately, not excused by continuous-output error.

## 4. Proposed remediation for independent review (no change yet)

Preserve three distinct propositions:

1. **Historical reproduction:** bitwise identity with existing sealed evidence, using original environment/source/recorded identities. Preserve both existing exact assertions and their red Linux status. No xfail, tolerance relaxation or replacement golden digest in this PR. Archive an actual historical checkpoint only if one already exists and can be verified against its original digest; do not manufacture one from a seed or silently relabel the existing diagnosis. Retain original results if historical environment or bytes cannot be recovered.
2. **Portable prospective initialization:** for a new independently versioned experiment, generate the paired initial state once in a pinned reproducible build, serialize only state_dict with stable tensor name/shape/dtype/content digests and artifact hash; publish immutable provenance (code commit, wheel hashes, CPU/OS/build flags/dispatch, RNG algorithm/seed/order, exact data/tokenizer identity, optimizer initial state, dependencies). Load strictly with safe weights-only semantics and verify hash before and after load, then derive all controls from the same immutable within-seed state. Require byte identity at step zero for all arms before interventions, and verify exact intended intervention diffs. This eliminates the observed initial-state variation across approved loaders but does not guarantee bitwise forward/training portability. A prospective canonical initializer independent of PyTorch math is a separate design option, needing distribution validation; not implemented here.
3. **Cross-platform numerical/behavioral replication:** keep within-platform deterministic replay and full/reference correctness as separate gates. Preregister comparison domains, recorded platform/build, dtype and numerical criteria from authoritative existing contracts or reviewed new criteria, never tune tolerances to pass this observation. Compare fixed state forward/gradients and one-step optimizer transitions on predeclared synthetic fixtures; exact transferred state bytes, source records, route IDs, clocks, interventions and data identity remain exact. Explicitly test near ties/threshold kinks and report divergence rather than silently accepting a route change. Compare performance outcomes only after separate authorization, with paired same-platform comparisons and statistical uncertainty; cross-platform numerical closeness is not a proof of training trajectory or scientific replication. Existing historical CI remains unchanged.

See official PyTorch [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) and [Numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) notes for the framework's limits on cross-platform bitwise equality. Do not rely on package version or seed alone.

## 5. Reproduction and validation

From root with reference dependencies installed:
```sh
# Use the actual downloaded job logs or raw JSON exported from the diagnostic step.
python scripts/compare_reference_portability.py ubuntu-job.log windows-job.log
# Local diagnostics, three independent processes (POSIX shell):
for cap in default avx2 avx512; do
  ATEN_CPU_CAPABILITY=$cap PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python scripts/diagnose_reference_fingerprints.py > "local-$cap.json"
done
python scripts/compare_reference_portability.py local-default.json windows-job.log
# Tests:
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q tests/test_reference_portability_diagnostics.py tests/test_mreh_isolation_arms.py
```

New comparator tested against the complete JSON extracted from the two actual CI logs, and local default vs Windows, not just fixtures. Unit tests verify an exact one-round/two-round sample, evidence identity vs numeric difference, raw digest checks, incompatible state/token/shape rejection and parser ambiguity rejection. Combined targeted run: **17 passed, 2 failed (2.89s)**; the failures remain exactly `test_historical_sealed_fingerprint[initial-state]` and `[graph-off-state]`. The 8 new checks are part of the 17 passes. Code commit `4b95e4144be514ab31ad4b3b5bdc98886977d3a3`; comparator Git blob `bcaaf869ffaa04d360da017a51857a906d4cd350`, test blob `6f1953e997ad55d1c3ff039cd8e3690f4af88b49`.

Full candidate branch regression (excluded the four locally retained tests from unrelated draft PRs #59/#63, not the historical failures):
```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q --ignore=tests/test_model_configuration_independence.py \
  --ignore=tests/test_mathematical_review_boundaries.py \
  --ignore=tests/test_relation_protocol_feasibility.py \
  --ignore=tests/test_mreh_isolation_relation_shortcut_proposal.py
```
**498 passed, 2 failed of 500 in 102.80s**, exactly the two historical assertions named above. No new failure. The prior main baseline had 492 tests (490 passed, 2 failed). This is a regression result, not an experiment. 

## 6. Disposition

Root cause localized substantially: evidence supports single versus separate rounding in the 52 uniform tensors, with a controlled local CPU dispatch intervention matching those Windows digests. Normal-transform platform difference and complete forward arithmetic boundary still require review; no true Windows runtime rerun. Do not close #43 until independent review and an agreed portable prospective initialization/replication contract. #34 remains independent replication; #60/#61 real-data readiness must distinguish configured deterministic structure from science-level results. No training or benchmark authorized by this report.
