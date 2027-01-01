# WikiText Parquet CI dependency verification — 2027-01-02

## Scope
Related to #61, #50 and draft PR #68 (stacked on #67), with downstream drafts #69 and #70. Parent #68: `41186a766dbd0ba98cc38d4fb952ebb2a7b4dd0f`.

Two provider-shaped Parquet tests formerly used `pytest.importorskip`, allowing missing PyArrow to hide coverage. Add pinned `pyarrow==25.0.1` to the existing test extra installed by every reference-check job, and an optional data extra for offline ingestion (`python -m pip install -e '.[data]'`). Keep PyArrow out of base runtime dependencies. Replace both skip-on-import paths with required imports. Clarify the missing-data-extra error. No CI workflow, frozen contract, tokenizer, dataset pin, model or historical evidence change. PyArrow package metadata locally declares Python >=3.10; hosted platform installation remains to be verified.

## Local verification
Linux x86_64, Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.3.5, pytest 9.2.0, PyArrow 25.0.1. Source/test/script/example Python files matched the parent tree blob hashes apart from the stated changes; documentation outside this test checkout was not materialized. Commands from the candidate root:

- `python -m pip install --dry-run --no-build-isolation --no-index -e '.[test,data]'`: editable metadata and dependency resolution succeeded using installed packages (not an independent clean install).
- `PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_wikitext_adapter.py tests/test_causal_data_adapter.py`: 45 passed, zero skipped.
- Same environment, `python -m pytest -q`: 535 passed, 2 failed, zero skipped, 537 total (97.22 s). Both failures are the existing strict historical state digest tests in `tests/test_mreh_isolation_arms.py::test_historical_sealed_fingerprint[initial-state]` and `[graph-off-state]`. The full run began before a final error-message-only wording edit.
- After final wording edit, the same scoped command including `tests/test_causal_training.py tests/test_comparison_models.py` on the cumulative #70 checkout: 80 passed, zero skipped.

The former skipped tests exercise exact bytes, schema/null rejection, and the public three-split loader on locally generated provider-shaped Parquet fixtures. They do not establish verified ingestion of the official dataset.

## Decision and next gates
Keep #68 and its descendants draft. Propagate the identical patch through the existing stacked branches without changing downstream-only files. Hosted CI must actually install and run the tests, including Windows and the supported Python matrix. #64's separate historical-identity/portable gate remains independent; the raw historical failures above are not waived. No experiment authorization, actual corpus download, training, benchmark, main merge or issue closure.
