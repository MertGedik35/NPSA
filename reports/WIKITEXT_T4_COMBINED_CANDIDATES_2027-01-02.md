# T4 combined candidate screen — 2027-01-02

Decision: carry **context KIA + deferred MREH** forward to multi-step optimizer parity. Keep snapshot and finite checks as diagnostics only; no promotion, merge, frozen reference change, or training claim.

- Candidate source: fd08581020593069c8b70c5dc247c1295b4305ba
- Frozen reference: 14f48eb4bf30062628592c3fcc473b0936a8db8f
- Raw artifact: WIKITEXT_T4_COMBINED_CANDIDATES_2027-01-02.json (commit a9d8ead1801d129a1b955f4348501a78f9aa5aa3), SHA-256 ce023e075fc96d9f50d07b0909cf3829d8b714ad6c4ee71d155b0e6c513f79b9, verified after lossless export.
- Runtime matches the original T4 runtime; pair and initial weights verified, unchanged.
- Local CPU regression: 34 passed, 23 CUDA skipped. Colab mixed CPU/CUDA candidate suite: 47 passed in 14.01s.
- Both registered batches passed FP32 tolerances (rtol 1e-5, atol 1e-6). Exact KIA publications, stage states and routes against context for deferred paths; extra combinations bit-exact against deferred, including all gradients. Max absolute discrepancy of deferred vs original across captured tensor comparisons was 0.0001220703125, within the specified elementwise tolerance.
- Three interleaved repeats per batch; medians of forward + backward wall time, no optimizer.

| Mode | Batch [22423,82824] seconds | Batch [93114,78843] seconds | Mean of medians |
|---|---:|---:|---:|
| reference | 6.151377 | 5.845990 | 5.998683 |
| context | 3.047478 | 3.055499 | 3.051488 |
| deferred | 2.482900 | 2.483308 | 2.483104 |
| snapshot_deferred | 2.955314 | 2.535585 | 2.745450 |
| finite_deferred | 2.513152 | 2.697469 | 2.605311 |
| combined | 2.531162 | 2.482707 | 2.506934 |

Deferred is 2.416x faster than frozen reference in this narrow diagnostic (58.61% lower latency); no optimizer or full corpus timing. Peak torch allocated bytes reference 75193344/75225088 versus deferred 73767936/73799680 (not reserved or device-wide). The combined path did not improve latency consistently or reduce median peak allocation further; avoid unnecessary complexity.

Next gate: multi-step deterministic optimizer trajectory parity at identical registered initialization and batch order, compare per-step losses, gradients, update state, weights, causal/session invariants; then only if passed, full matched training rerun. No held-out data accessed here. No generalization or Transformer parity claim from this screen.
