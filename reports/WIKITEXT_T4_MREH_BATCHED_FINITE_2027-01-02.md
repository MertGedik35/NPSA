# T4 MREH batched finite checks — 2027-01-02

Diagnostic only, not training. Frozen reference 14f48eb4bf30062628592c3fcc473b0936a8db8f, candidate 1a56919f72768e47b810c236a0096ace168a1657. Context KIA kept fixed for candidate comparison, not snapshot variant. Prior bulk result verified. Registered initial weights, training manifest, pair and Colab T4 FP32 runtime hash verified. Two recorded train batches [22423,82824] and [93114,78843], five interleaved timing repeats on the first only. No optimizer.

## Method and correctness

Batch the unchanged finite predicates into stage-local concatenated checks before energy differentiation or next synchronous round. Only eligible dense linear graphs in grad-enabled FP32/FP64; fallback to reference for unsupported or invalid inputs. No changes to mathematical operations, synchronous rounds, or KIA. Single-threaded, no concurrent mutation or custom hooks; experimental monkeypatch scope only. No production claim.

Local command: PYTHONPATH=src:scripts/experimental python -m pytest -q tests/test_mreh_reference.py tests/test_mreh_gradients.py tests/test_mreh_energy.py tests/test_mreh_causality.py tests/test_mreh_training.py scripts/experimental/test_mreh_batched_finite_candidate.py — 53 passed, 9 CUDA skipped. Colab: python -m pytest -q <exported test_mreh_batched_finite_candidate.py> — 18 passed (9 CPU, 9 CUDA); exact round trajectory, first/second derivatives, malformed nonfinite/overflow rejection, inference and hook fallback. Full model parity: both batches, loss/logits/parameter gradients, KIA read routes, publications and record bytes exact relative to context; original reference tolerance rtol 1e-5, atol 1e-6; maximum absolute difference 2.2351741790771484e-08. No parameter update. Raw [result](WIKITEXT_T4_MREH_BATCHED_FINITE_2027-01-02.json) SHA-256 e1a3f6b5942a7c7a67e986d4c29bcf23f457eadbdad009681aa595fb46c9336c, byte-verified from Colab output.

## Results

Detailed inclusive MREH forward host time (includes instrumentation, not isolated CUDA event time): 0.350855 → 0.253290 s on first batch (-27.81%); 0.337856 → 0.240337 s on second (-28.86%). 1,344 finite predicates grouped into 160 decisions per batch; all predicates retained. Does not measure physical transfer count across the entire model.

Synchronized model forward+backward, no optimizer, first batch:

| Mode | Median s | Range s |
|---|---:|---:|
| Context | 3.330811 | 2.988335–3.348724 |
| Context + MREH batching | 3.238025 | 2.863177–3.408480 |

2.79% reduction in total median, overlapping ranges. Standalone forward median 1.678463 → 1.977890 s; backward 1.610629 → 1.291080 s. Component attribution is uncertain due to timing variation; report total median rather than sum of independently computed medians. Frozen original not timed in this run (only used for correctness). No training throughput, quality, Transformer or energy claim.

## Decision

Retain candidate for later controlled profiling; do not promote based on small noisy total speed improvement. Main unmodified, no issue creation/merge. Next priority: measure Python/host scheduling and CUDA launch/synchronization overhead with a wider paired, instrumented workload. Explore deferring and batching independent post-D=2 late-fusion graph work only if causality, exact records, trajectory and all gradients remain verified; do not change mathematical architecture or scope. Before actual training, require optimizer-state and multi-step parity, stable performance and a new registered training run.
