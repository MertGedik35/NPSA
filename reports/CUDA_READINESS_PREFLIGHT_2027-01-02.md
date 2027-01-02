# Prospective CUDA readiness — 2027-01-02

Refs #44, #50 and #61. Base main c038c15643e0da521e364e17c3320ec6a5bc3879. This is a device-parity **engineering preflight**, not production CUDA support, a registered experiment, a performance benchmark, or an experiment GO.

## Why separate the path

Existing causal data/training engines explicitly enforce CPU float64, and the first reference contract remains frozen. No NPSA core, KIA, MREH, registered assertions or historical evidence changed. The separate preflight builds the already proposed models on CPU, casts once to float32, verifies exact transferred tensor bytes, and then exercises the existing reference on the target device. The independent Transformer input guard now requires the input and embedding to share the device, rather than requiring CPU; the original CPU-only batch/engine contracts remain unchanged. No kernel optimization, batching redesign, mixed precision, or relaxed record validation.

The fixed 25-token synthetic fixture compares CPU float64 vs CPU float32 and CPU float32 vs target float32 for both models. Compare forward tensors, loss, gradient presence/values and one AdamW fixture update. Verify prefix causality, exact KIA spans/tokens/metadata, snapshot validity, publication clock and selected route IDs; no current/future record is allowed. Compare continuous tensors with a **prospective** atol=1e-5, rtol=1e-4, not a registered global threshold; discrete identities must be exact. A single fixture is not an exhaustive parity proof. No timings are taken. Strict deterministic algorithms, one CPU thread, full float32 precision and disabled TF32 on CUDA; startup sets CUBLAS_WORKSPACE_CONFIG before import. No silent CPU fallback.

## Local evidence

Linux x86_64, Python 3.12.16, torch 2.15.0+cpu, NumPy 2.3.5, pytest 9.2.0. Local extraction verified all 146 unchanged tracked Python/pyproject paths against base blobs; candidate edits and new files separately tested. No GPU or CUDA runtime available.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
 python -m pytest -q tests/test_cuda_preflight.py tests/test_comparison_models.py tests/test_causal_training.py tests/test_wikitext_adapter.py tests/test_causal_data_adapter.py
```

86 passed, zero skipped (5.00s). Local CPU self-test outcome CPU_SELF_TEST_ONLY, not CUDA evidence. Maximum absolute differences CPU float64 vs float32 on this one fixture:

| Model | Forward | Gradients | Post-update |
|---|---:|---:|---:|
| NPSA | 8.877e-7 | 3.338e-8 | 9.859e-7 |
| Transformer | 4.724e-7 | 3.980e-8 | 9.245e-6 |

CPU32 vs CPU32 exact for compared tensors and trace. Six new tests cover CPU-only label, no CUDA fallback, tensor identity, gradient presence, nonfinite and numerical mismatch. Notebook JSON/code syntax checked only. Actual CUDA execution, driver/platform dependency compatibility and full current PR CI remain to verify. Full local regression started; record final status separately.

## External GPU run

Use notebooks/cuda_readiness.ipynb in Colab/Kaggle with an actual GPU and repository/package internet access. Enter the exact review head SHA; the notebook checks out that revision, uses the platform's CUDA-enabled torch, and executes scripts/run_cuda_preflight.py in a fresh process. The notebook saves JSON on success; retain traceback and environment on failure. A clean tracked checkout and actual CUDA are required. GPU runtime dependencies are not pinned by this notebook yet. No dataset download or training loop is included.

Next: run real hardware preflight, review any numerical/discrete mismatch without loosening thresholds post-hoc, extend to more seeds, edge/tie cases, context lengths and checkpoint/optimizer validation, then separately implement a CUDA-aware training path and register fixed software/hardware/metrics. Actual WikiText acquisition, training and benchmark authorization are still separate gates. Do not merge solely on CPU evidence.
