# T4 optimizer trajectory gate — 2027-01-02

**STOP_TOLERANCE_OR_CONTRACT.** Do not promote deferred MREH or repeat the full paired benchmark on it under the current gate. This is a failed engineering acceptance check, not evidence that the mathematical architecture is incorrect or that quality degrades.

- Diagnostic source revision: 0ed47ebbceecf6148baea2364c50205c5b678318
- Frozen reference: 14f48eb4bf30062628592c3fcc473b0936a8db8f
- Raw: WIKITEXT_T4_OPTIMIZER_TRAJECTORY_2027-01-02.json, commit eb80139a4abe4340d72d453ebf2d01c3b5fff6ad, SHA-256 26248ab2a6a8a8f61205043426ebd0b793972d913fb9a2cc5e1682b0fb88a7f6, verified after lossless export.
- Same T4 runtime, original pair and seed, pinned training manifest and initial state; first five registered batch indices preselected, stop upon any failed comparison. Only step 1 executed (indices [22423,82824], 192 target bytes). No validation/test, checkpoint promotion or authorized full pilot rerun.
- Local regression: 32 passed, 5 CUDA skipped. Colab candidate suite: 14 passed in 11.21s.
- Three independent models, AdamW unchanged (lr 0.001, weight decay 0.01, foreach=False, fused=False); frozen adapter and matching finite-state, moment and norm checks. Disposable diagnostic, not full production engine execution. Per-arm encoder digests bound to exact weights.
- Elementwise abs(candidate-reference) <= 1e-6 + 1e-5*abs(reference); exact structural checks.

| Comparison | max absolute gradient difference | max absolute post-update parameter difference | failing parameter elements | Verdict |
|---|---:|---:|---:|---|
| Reference vs context KIA | 2.235174e-8 | 8.530915e-7 | 0 | PASS step 1 |
| Context vs deferred | 1.490116e-8 | 5.699694e-7 | 0 | PASS step 1 |
| Reference vs deferred | 2.421439e-8 | 1.423061e-6 | 1 | FAIL step 1 |

Loss sum identical 1104.1085205078125. All gradients, activations, logits, optimizer moments, KIA routes and exact record spans/token IDs passed their respective comparisons; no structural failures. Deferred actually ran two sessions. Reference-to-deferred position_embedding.weight had one element over its elementwise threshold by 2.6988% (ratio 1.0269877707). Do not assume the cause solely from this observation: near-zero gradient sensitivity of AdamW and accumulation order are hypotheses requiring coordinate-level replay. No relaxing tolerance after observing it; no optimizer hyperparameter change. Reported instrumented seconds are diagnostic only, not a speed benchmark.

Next: independent reference vs context-only trajectory with same planned 5 steps and unchanged gate. Coordinate-level first-step replay to isolate the contribution of KIA read and deferred graph accumulation; if needed implement an order-preserving backward candidate and repeat the strict trajectory. Only promote a path with a passing multi-step gate, then register a separate paired pilot. No main merge or new issue.
