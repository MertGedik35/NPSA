# Test map

Run the full suite from the repository root with `python -m pytest -ra` after installing the test extra.

| Area | Focused command |
| --- | --- |
| Core | `python -m pytest tests/test_dendrite.py tests/test_memory.py tests/test_scan.py tests/test_causality.py tests/test_gradients.py tests/test_stability.py` |
| Selective memory | `python -m pytest tests -k kia` |
| Relational refinement | `python -m pytest tests -k "mreh and not isolation"` |
| Integration | `python -m pytest tests -k integrated` |
| Experiment infrastructure | `python -m pytest tests -k mreh_isolation` |

Focused selections are navigation aids, not substitutes for the full suite. Existing paths and helper imports are preserved to avoid disrupting historical reproduction. The [reproduction guide](../docs/REPRODUCIBILITY.md) documents the known historical fingerprint mismatch.
