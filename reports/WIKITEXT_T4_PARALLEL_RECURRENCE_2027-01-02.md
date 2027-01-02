# T4 parallel recurrence diagnostic — January 2, 2027

Engineering diagnostic only; no optimizer, test evaluation, training continuation, or frozen-reference change.

- Original source: `14f48eb4bf30062628592c3fcc473b0936a8db8f`.
- Candidate source bundle: `c7d65ab621a3ab6af407208377fcbfe3d2a230a2`.
- Raw evidence: `WIKITEXT_T4_PARALLEL_RECURRENCE_2027-01-02.json`, SHA-256 `79c567523ed188a5f056ea5dbb570eba68cd17528fb10b31e29fbf566bca6294`.
- Independent new Colab Tesla T4 session: same original runtime fingerprint, deterministic FP32, matched train manifest and initial model state. The former runtime's full segment was unavailable; the two recorded batch indices were recovered from the checksum-verified previous vector diagnostic. A diagnostic encoder label rather than the original history label was used. No historical training state is reconstructed.
- Local CPU PyTorch regression: 75 passed, 3 CUDA-skipped. Colab candidate tests: 7 passed (CPU and CUDA).
- Every candidate passed comparison to the original on both real batches at initial weights: loss, logits, all parameter gradients, complete KIAReadResult fields, selected IDs and access metadata. Floating tensors used rtol=1e-5, atol=1e-6; integer/other metadata exact. Largest absolute difference across compared loss/logits/gradients in the combined candidate was 0.0001220703125; this is not bit-exact.

| Path | Median synchronized forward+backward seconds |
| --- | ---: |
| Reference | 5.712701903 |
| Context optimized | 3.017957065 |
| Context + associative delta | 3.131286260 |
| Context + affine scan | 3.080034740 |
| Context + both | 2.969679322 |

Three interleaved timed repeats per path. The combined median is 1.92x faster than original, but only 1.60% lower latency than context alone, with overlapping ranges. Neither individual recurrence replacement shows a median speed benefit. Do not promote parallel recurrences based on these measurements. The context-only path remains preferred for further optimization; the experimental recurrences remain available for longer block studies.

Inclusive instrumented host timings (overlapping, not additive) indicate remaining KIA read and record validation/hash work, MREH and backward overhead; prioritize scoped integrity transfer/validation batching without bypassing hashes and causal guarantees before hardware kernel work.

Run:
```sh
PYTHONPATH=src:scripts/experimental python -m pytest -q tests/test_scan.py tests/test_memory.py tests/test_causality.py tests/test_gradients.py scripts/experimental/test_parallel_recurrence_candidate.py
# From pinned checkout, with candidate scripts external to its tree:
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$REFERENCE/src:$EXPERIMENT" python "$EXPERIMENT/profile_parallel_recurrence_replay.py" --reference "$REFERENCE" --directory "$DATASET" --pair "$PAIR_JSON" --proposal "$PROPOSAL_JSON" --segment "$PRIOR_VECTOR_RESULT_JSON" --output "$NEW_OUTPUT_JSON" --candidate-revision c7d65ab621a3ab6af407208377fcbfe3d2a230a2
```
