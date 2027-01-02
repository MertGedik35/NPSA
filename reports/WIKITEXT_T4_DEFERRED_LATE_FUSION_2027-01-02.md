# T4 deferred late-fusion replay — 2027-01-02

Diagnostic only. Frozen reference 14f48eb4bf30062628592c3fcc473b0936a8db8f; candidate 10c0195bbf99c418d7a04726264e1521d7515b6f. Context KIA fixed for paired comparison, no snapshot or MREH finite batching. Two registered WikiText-2 train batches [22423,82824], [93114,78843]; verified prior MREH result, pair, manifest, initial weights and T4 FP32 runtime. Five interleaved timing repeats on first batch; separate profiled passes excluded from timing. No optimizer, training rerun, no held-out test.

## Method and boundaries

Graph and output projections depend only on causal post-D=2 per-position states and no feedback enters routing or memory updates. Preserve original block execution and KIA publication order; run dense synchronous graph and output projections once per session after concatenating pre-fusion states. Only fresh disposable stores created within diagnostic scope; no preexisting/reused store, observer, custom graph module, custom hooks or inference path. Caller must discard disposable stores if deferral fails; graph failure may occur after publication inside such a store, so this is not a persistent-store or streaming implementation. No architecture change. Accumulation/GEMM order differs; not bit-exact for late-fusion outputs and gradients.

Local: PYTHONPATH=src:scripts/experimental python -m pytest -q tests/test_integrated_contract.py tests/test_integrated_causality.py tests/test_integrated_gradients.py tests/test_integrated_controls.py tests/test_integrated_training.py scripts/experimental/test_deferred_late_fusion_candidate.py — 22 passed, 6 CUDA skipped. Colab exported candidate tests: 12 passed (6 CPU/6 CUDA), full outputs and parameter gradients, exact records, future mutation, short tail, external store/hook fallback. Real replay: all outputs/gradients passed rtol 1e-5, atol 1e-6 against original and context. Largest combined absolute loss/logit/gradient/state difference to frozen reference 4.768e-7 on first batch, 1.220703125e-4 on second, within registered elementwise tolerance. KIA publication hashes, byte counts, pre-fusion/stage states, routes exact relative to context. Initial model unchanged; no failed checks.

## Results

| Mode | Median forward+backward s | Range s |
|---|---:|---:|
| Context | 3.096583 | 3.079817–3.311497 |
| Deferred | 2.737248 | 2.536935–3.192636 |

11.60% reduction; ranges overlap and sample size is limited. Paired first-batch detailed inclusive MREH host forward 0.361452 -> 0.023532 s (15.36x); second batch 0.353562 -> 0.023611 s (14.97x). Not isolated GPU kernel time. MREH calls 32 -> 2 on both. Frozen original used for correctness only, not timed here.

Separate CPU/CUDA profiler pass on first batch, excluding timing:

| Runtime events | Context | Deferred |
|---|---:|---:|
| cudaLaunchKernel | 139240 | 115466 |
| cudaStreamSynchronize | 10110 | 8760 |
| cudaMemcpyAsync | 14494 | 12724 |
| CUDA device events | 153734 | 128190 |

Actual measured API event counts, not GPU utilization, transfer bytes or disjoint elapsed-time attribution. Remaining overhead substantial.

Raw [JSON](WIKITEXT_T4_DEFERRED_LATE_FUSION_2027-01-02.json) SHA-256 3285d8567a194c420620eec322f5fc5370df384c10ca1513297676b7be25f017, byte-verified from Colab output.

## Decision

Retain context+deferred as preferred *experimental integration candidate*, not a promoted implementation. Next: controlled combination against context and individual candidates, investigate remaining launch/sync overhead without changing frozen mathematics, and verify multi-step optimizer-state and trajectory parity with fresh evidence before full registered paired training. No main modification, issue creation or merge.
