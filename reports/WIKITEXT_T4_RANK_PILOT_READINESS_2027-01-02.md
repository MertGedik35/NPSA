# Rank KIA paired WikiText engineering pilot — readiness, 2027-01-02

**Decision: PREPARED_NO_GO.** No real-data optimizer step, benchmark or test-set evaluation was performed in this readiness session. No change to the frozen reference or main branch.

## Evidence and source

- Frozen reference: `14f48eb4bf30062628592c3fcc473b0936a8db8f`.
- Candidate and fixtures: `0641ac70c5911b3ebb4cae964270cda704465a38`.
- Previous five-step fallback diagnostic: `3fbbe384d54a9983f7bed3aec36dce7adcbff819fc197142174c88cdbe82af62` (Rank bit-identical on observed trajectory; deferred failed tolerance).
- New pair: `d8f80be680e3ea59ce06618947e826595bb28f202c9f2bca29801fbda619742a`.
- Pair JSON file SHA-256: `4edeb3dda49a9a9ed3498025e851005ebf58b9e62004fa27cf3f58af0352fa61`; raw file commit `ff1c92222be50baf666807a7b1fe59bfd0cf1320`.
- Implementation manifest SHA-256: `ac9063d28d7d3d36d607bd3bcd52b762cf52732d3ea0e2e6502698f6a6212af3`.

## Actual verification

Local CPU (Python 3.12): 19 passed, 1 skipped (CUDA unavailable), 1 pytest-plugin deprecation warning, 3.51 s.
Colab Tesla T4, PyTorch 2.14.1+cu130, Python 3.13.18, deterministic float32, TF32 off: 20 passed in 12.22 s.
Both commands, from frozen checkout with experimental source and tests on PYTHONPATH:

```sh
python -m pytest -q scripts/experimental/test_rank_pilot_runner.py tests/test_wikitext_cuda_runner.py tests/test_cuda_training.py
```

Synthetic fixture checks shared Rank step mixin and frozen CUDA hooks: step metrics, checkpoint/resume, validation, optimizer moments, model state, injected failure rollback and scoped patch restoration; old GO/schema, altered GO hashes and missing arms rejected. Fixture subclass is not the real-data constructor; production execution still untested. The process-scoped patch requires a dedicated single-threaded process without concurrent reference execution or mutation. It is not a production native backend.

In Colab, experimental modules were extracted from the candidate revision, reference checked out detached and tracked-clean, then:

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/experimental:$PWD/tests"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/experimental/rank_pilot_runner.py \
  --directory /content/wikitext2-pinned \
  --proposal reports/WIKITEXT_PILOT_PROPOSAL_2027-01-02.json \
  --proposal-sha256 c4edf62c6f08cf905128bd196cc0f9180df835f186c5b5b24a17b33afa2b003d \
  --candidate-revision 0641ac70c5911b3ebb4cae964270cda704465a38 \
  --output-dir /content/npsa-rank-pair-0641ac70
```

Preparation succeeded on actual T4; the original pair digest was independently reconstructed and matched, including identical data, weight initialization, runtime, order, budget and fixed validation selection. The locally reconstructed new JSON matches the T4 output byte SHA-256.

## Registered next action, contingent on external GO

WikiText-2 raw, 100 steps per arm, batch size 2, same initial weights and respective parameter budgets, same order and AdamW settings, 128 fixed validation windows (12,215 targets), held-out test not evaluated. Rank scope affects only NPSA training; both arms use frozen reference validation. Compare synchronized step time including integrity/rollback overhead, target-byte throughput, peak allocated/reserved memory and fixed-sample bits/byte. Report scope as engineering pilot, not general benchmark.

A fresh exact pair GO is required, separately registered and SHA-pinned; old GO cannot transfer. Run engine segments using --execute --arm and the exact --pair, --pair-sha256, --go, --go-sha256, --segment-steps. For any resume, register the exact checkpoint SHA first and use --resume and --resume-sha256. If runtime or source differs, stop rather than reuse the pair. No relaxation of mathematical tolerances or main merge authorized.
