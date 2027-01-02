# CUDA training-engine fixture — 2027-01-02

Refs #44, #50, #61, #71 and #72. Engineering fixture only; no actual corpus, benchmark, scientific outcome or experiment GO. The frozen NPSA mathematical reference remains unchanged. The tested scope is the existing late-fusion reference and independent Transformer.

## Corrected device-parity gate

GitHub Actions run 53236233235, job 164860768938, found one additional numerical failure in Transformer post-update parity on Linux/Python 3.13 (597 passed, 3 failed, including the two registered historical fingerprints). AdamW near-zero gradient normalization is sensitive to roundoff; the prospective diagnostic fixture uses explicit epsilon 1e-6 instead of 1e-8. Neither the registered tolerance (atol 1e-5, rtol 1e-4) nor the actual training engine optimizer settings were changed. The earlier dated evidence remains historical.

Actual Colab Tesla T4, revised source `45a5776bc72673c86865d2a85c51edd3a837c04b`, clean tracked checkout, command `python scripts/run_cuda_preflight.py`: returned CUDA_FIXTURE_PASS. Seed 1, 25 fixed tokens, PyTorch 2.14.1+cu130, Python 3.13.18, CUDA 13.0. Discrete routing, exact record, publication clock and prefix checks passed.

| Comparison | NPSA max abs forward / gradient / post-update | Transformer max abs forward / gradient / post-update |
|---|---|---|
| CPU32 to CUDA32 | 1.430511474609375e-6 / 5.960464477539063e-8 / 7.450580596923828e-8 | 4.76837158203125e-7 / 2.9802322387695312e-8 / 1.1920928955078125e-7 |
| CPU64 to CPU32 | 8.876846693262053e-7 / 3.337537354819453e-8 / 1.9360889291775152e-7 | 4.7244163781101634e-7 / 3.979763463224373e-8 / 1.8441389793011354e-7 |

## Actual four-step training and checkpoint fixture

Exact code revision `13492ed06b9ecd2aa1c356958c1a98a32a2081c9` fetched and detached in the same Colab runtime; command `python scripts/run_cuda_training_fixture.py` succeeded with CUDA_TRAINING_FIXTURE_PASS. Two independent runs per model, one uninterrupted and one saved after step two and restored into a freshly initialized model. Identical optimizer state, model digest, per-step history and validation result; budget guard accepted no fifth step. 14 training targets over 4 steps; 3 validation targets for each model. This is *same environment* exact continuation, not parity of entire training trajectories between CPU and CUDA or across hardware.

Observed JSON (transcribed from visible notebook output, not independently authenticated telemetry):

```json
{
  "code_revision": "13492ed06b9ecd2aa1c356958c1a98a32a2081c9",
  "npsa": {
    "budget_guard": true,
    "exact_resume": true,
    "final_state_sha256": "3c80e9fd554c5efcb8ffed830e33ef908b21f4155fc6046256873a5558714321",
    "optimizer_exact": true,
    "plan_sha256": "3de4253164bd7cbc3b9030d9f3cf0bfa4126bd9b1407e25a58089279b352a742",
    "steps": 4,
    "targets": 14,
    "validation_targets": 3
  },
  "runtime": {
    "byteorder": "little",
    "capability": [7, 5],
    "cublas_workspace": ":4096:8",
    "cuda": "13.0",
    "cudnn": 92400,
    "default_dtype": "torch.float32",
    "deterministic": true,
    "device": "cuda:0",
    "gpu": "Tesla T4",
    "interop_threads": 1,
    "machine": "x86_64",
    "matmul_precision": "highest",
    "python": "3.13.18",
    "system": "Linux",
    "tf32_cudnn": false,
    "tf32_matmul": false,
    "threads": 1,
    "torch": "2.14.1+cu130",
    "torch_build_sha256": "195c121a46c8b52ca26321c0b086496f808d0b573daa57cac536e73f30c9e6a6",
    "total_memory": 15637086208,
    "warn_only": false
  },
  "status": "CUDA_TRAINING_FIXTURE_PASS",
  "transformer": {
    "budget_guard": true,
    "exact_resume": true,
    "final_state_sha256": "19222b2a73a740eeb529b9614664f037c2befc4f3f23835d7c14fdd6ff70a920",
    "optimizer_exact": true,
    "plan_sha256": "ef4f2daf2a08c9a69817648d9920b9f0d4060b1b5929db3be425d54968ad3d4b",
    "steps": 4,
    "targets": 14,
    "validation_targets": 3
  }
}
```

Local targeted regression: Python 3.12.16, torch 2.15.0+cpu, one CPU thread; `PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_cuda_training.py tests/test_causal_training.py tests/test_causal_data_adapter.py tests/test_comparison_models.py tests/test_cuda_preflight.py`: 70 passed, 0 failed, 0 skipped. Full local regression (same environment and `python -m pytest -q`): 602 passed, 2 failed, 0 skipped in 76.03 seconds. Both failures exactly match the historical Linux fingerprint identities (initial-state and graph-off-state) documented in #43, including expected and observed hashes. No additional failure. Hosted runs pending at recording time. No driver version collected, cross-session continuation untested, no mixed precision or multi-GPU support, runtime fingerprint does not authenticate a unique physical device. Do not merge before hosted gate review. No dataset download or real-data training; CUDA engine explicitly rejects recorded-go permits pending a separate reviewed experiment runner.
