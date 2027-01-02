# T4 KIA fallback trajectory and coordinate replay — 2027-01-02

Decision: **Rank KIA is the preferred candidate for the next separately registered paired engineering pilot.** Context KIA also passed the five-step numerical gate, but Rank KIA preserved bitwise tensor equality and exact model/encoder digests. Deferred MREH remains rejected under the previously fixed gate. No frozen code changes, checkpoint promotion, new issue or main merge.

- Diagnostic source cd32a8c4f586fcf19f36714722a8fb12599314e2; reference 14f48eb4bf30062628592c3fcc473b0936a8db8f.
- Raw artifact WIKITEXT_T4_KIA_OPTIMIZER_FALLBACK_2027-01-02.json, commit 1c96a413d0ed00122578f3998ac3006a3588cc9b, SHA256 3fbbe384d54a9983f7bed3aec36dce7adcbff819fc197142174c88cdbe82af62 verified after lossless export.
- Prior stop reproduced at identical per-arm weight digests; runtime, pair, train manifest and initial weights verified. Original tolerances rtol 1e-5, atol 1e-6; original AdamW settings unchanged. Local 34 pass, 6 skip (CUDA unavailable); Colab candidate suite 17 pass in 5.73s.
- Five independent consecutive original train batches, 192 target bytes each. Context and rank completed 5/5; deferred only first-step replay.
- Rank: exact losses, logits, graph/stage activations, routes, record spans/token IDs, gradient tensors, optimizer tensors, model weights, and before/after encoder/model digests on every step. Final model digest 831e6e74aff7819feb741ca5a604e8afd984fb7b022f5df123858433a695997b.
- Context: all tolerance checks and discrete structural checks passed. Max absolute weight difference 8.530914783477783e-7 on each step; maximum tolerance ratio 0.6236902912414687. Loss sums identical to reference at every step.

| Step | Original batch indices | Loss sum (all accepted arms) |
|---|---|---:|
| 1 | 22423, 82824 | 1104.1085205078125 |
| 2 | 78340, 49720 | 1082.959716796875 |
| 3 | 27313, 70439 | 1070.232666015625 |
| 4 | 5210, 49371 | 1089.379638671875 |
| 5 | 64997, 102337 | 1078.997314453125 |

Coordinate-level reproduction: position_embedding.weight[71,15], initial 0.0380098782479763; reference and rank gradient -1.257285475730896e-8, context -1.261651050299406e-8, deferred -1.2645614333450794e-8; eps 1e-8. The FP64 first-step AdamW analytic prediction agrees with each observed weight to within 1.43e-9; reference-to-deferred difference 1.4230608940124512e-6 exceeded elementwise tolerance 1.385664887726307e-6. Evidence establishes amplification of the small gradient difference by the optimizer at this coordinate; it does not isolate the individual accumulation operations causing the difference. Rank preserves the reference value, no tolerance or epsilon change.

Instrumented mean per-step times over five registered steps: reference 6.696828 s, context 3.639127 s, rank 3.777011 s. Instrumentation includes detailed captures; not benchmark timing. Prior independent initial-state vector-read screen rank median 3.938723 s vs reference 5.653906 s (forward+backward). Do not extrapolate to full training or Transformer comparison before synchronized production-engine benchmark. No validation/test executed.

Next: bind rank candidate code/digests and execution scope into a new experimental paired-pilot plan, verify engine integration, authorization and resume/rollback integrity, then run matched full 100-step comparison with unchanged baseline. Do not reuse old GO for changed code. Keep Context KIA as tolerance-passing research candidate; future investigation of order-preserving MREH backward is independent, not a blocker for rank pilot.
