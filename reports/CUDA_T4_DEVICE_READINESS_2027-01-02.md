# Actual CUDA device readiness — 2027-01-02

Refs #71, #44, #50 and #61. Actual Google Colab Tesla T4 run of `6ece021fb7e7b19df5bea5f58e146809fd5edd06` (clean tracked checkout; notebook entered exact SHA). Local source and prior dated report remain unchanged. Observed checkout and editable install returned zero; final cell completed and produced `CUDA_FIXTURE_PASS`. Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0. No raw hardware logs or driver version collected; this is a transcription of the displayed JSON, not independently authenticated telemetry.

The fixed 25-token synthetic fixture used seed 1 and matched initial weights. The gate checked numerical outputs, gradients and a single AdamW fixture update for both models; discrete KIA route/record identities, publication clock and prefix causality succeeded. Thresholds remained the prospective ones fixed before execution. This does not establish general CUDA correctness, mixed precision, cross-platform training equivalence, throughput, quality, energy, or an experimental GO. The 21s notebook cell duration includes setup and is not a performance measurement.

## Observed JSON

```json
{
  "atol": 0.00001,
  "code_revision": "6ece021fb7e7b19df5bea5f58e146809fd5edd06",
  "cuda_runtime": "13.0",
  "device": "cuda",
  "hardware": "Tesla T4",
  "npsa": {
    "cpu32_to_target": {
      "forward": {
        "max_abs_error": 0.000001430511474609375,
        "tensors": 27
      },
      "gradients": {
        "max_abs_error": 5.960464477539063e-8,
        "tensors": 82
      },
      "post_update": {
        "max_abs_error": 0.0000013336539268493652,
        "tensors": 83
      }
    },
    "cpu64_to_cpu32": {
      "forward": {
        "max_abs_error": 8.876846693262053e-7,
        "tensors": 27
      },
      "gradients": {
        "max_abs_error": 3.337537354819453e-8,
        "tensors": 82
      },
      "post_update": {
        "max_abs_error": 9.859086716329513e-7,
        "tensors": 83
      }
    },
    "parameters": 42563
  },
  "python": "3.13.18",
  "rtol": 0.0001,
  "seed": 1,
  "status": "CUDA_FIXTURE_PASS",
  "token_count": 25,
  "torch": "2.14.1+cu130",
  "transformer": {
    "cpu32_to_target": {
      "forward": {
        "max_abs_error": 4.76837158203125e-7,
        "tensors": 2
      },
      "gradients": {
        "max_abs_error": 2.9802322387695312e-8,
        "tensors": 30
      },
      "post_update": {
        "max_abs_error": 0.000007168306183302775,
        "tensors": 30
      }
    },
    "cpu64_to_cpu32": {
      "forward": {
        "max_abs_error": 4.7244163781101634e-7,
        "tensors": 2
      },
      "gradients": {
        "max_abs_error": 3.979763463224373e-8,
        "tensors": 30
      },
      "post_update": {
        "max_abs_error": 0.000009244649843337177,
        "tensors": 30
      }
    },
    "parameters": 42145
  }
}
```

## CI and next gate

[Reference checks 53232936441](https://github.com/MertGedik35/NPSA/actions/runs/53232936441): Windows 600/600; three Linux full suites 598 passed, 2 known historical failures, 0 skipped/errors. [Strict identity 53232936421](https://github.com/MertGedik35/NPSA/actions/runs/53232936421) remains genuinely failed. Actual CUDA evidence applies to the exact source revision above. Next: separately review a GPU-aware training engine, additional seeds and route boundary cases, CPU/GPU checkpoint/optimizer identity, then actual corpus preparation and a preregistered benchmark protocol. No real corpus training or benchmark performed.
