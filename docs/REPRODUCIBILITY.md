# Reproduction and platform diagnostics

## Untrained smoke test

Use Python 3.10+ (see the package metadata). From the repository root, in an activated virtual environment:

```sh
python -m pip install -e '.[test]'
python examples/reference.py
python -m pytest -ra
```

Expected example shape: `(1, 5, 17)`. The example is not training or a benchmark. The full suite includes exact historical digest checks; two are known to fail on Linux.

## Historical registered environment

Record the commit, OS, CPU, Python, dependency versions and build details. The recorded passing Windows CPU environment used Python 3.13.5, NumPy 2.5.4 and PyTorch 2.15.0+cpu. With Python 3.13.5 selected, install the CPU build from the official PyTorch CPU index and NumPy from PyPI:

```sh
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.4
python -m pip install -e '.[test]'
python -m pip freeze
python scripts/diagnose_reference_fingerprints.py
python -m pytest -ra
```

The commands express the observed version constraints, not a complete lockfile or a guarantee of wheel availability. The matching Linux environment did not reproduce the Windows byte-exact state. See the [historical CI run](https://github.com/MertGedik35/NPSA/actions/runs/50902501685) and [issue #34](https://github.com/MertGedik35/NPSA/issues/34).

## Fingerprint mismatch

Both registered configuration hashes matched. The tensor-level comparison of matching-version Windows and Linux jobs found 55 differing randomly initialized parameters and 28 matching deterministic tensors. Divergence is present during initialization; the precise cause has not been established. This is not evidence of a training or routing failure, nor proof of numerical equivalence.

The read-only diagnostic prints tensor hashes and isolated seeded CPU RNG and initializer probes; compare the same probe keys and build details between platforms. These are diagnostic outputs, never replacement expected hashes. Preserve the sealed tests and original registered evidence. Do not train, generate evaluation data or activate the next research phase on the basis of this guide.

## Scientific reproduction

Use the [registered experiment cards](../reports/README.md) and [integration contract](spec/NPSA_G0_INTEGRATION_CONTRACT.md). Historical experiments and pending independent evaluation are distinct; new controlled runs require the applicable protocol and authorization.
