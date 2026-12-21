# Python API entry points

The package is a research reference (version 0.1.0), not a stable production API. The following names are exported by [npsa](../../src/npsa/__init__.py).

| Entry point | Purpose |
| --- | --- |
| `IntegratedConfig`, `IntegratedNPSA` | Configure and run the integrated reference |
| `DendriticOperator` | Local nonlinear transformation |
| `delta_memory_sequential`, `delta_memory_chunkwise` | Associative memory implementations |
| `sequential_affine_scan`, `parallel_affine_scan` | Structured recurrence implementations |
| `KIAReference`, `SessionStore`, `run_kia_session` | Exact-record memory reference |
| `DenseMREHGraph`, `DenseMREHReference` | Dense relational refinement |

For constructor arguments and tensor contracts, consult the linked [source map](../architecture/README.md), [mathematical map](../G0_INTEGRATED_MATH.md) and [integration contract](../spec/NPSA_G0_INTEGRATION_CONTRACT.md). The [runnable example](../../examples/reference.py) shows model construction and a CPU forward pass. No trained checkpoint or performance guarantee is implied.
