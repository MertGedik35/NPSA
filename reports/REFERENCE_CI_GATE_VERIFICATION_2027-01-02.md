# Portable reference CI separation — 2027-01-02

## Decision and scope

Follow-up to #43, #34 and the existing diagnostic report in draft PR #64. Main baseline `ab715bfb4cb3b84d6c463dcf4fb05c019a7670e4`; prior diagnostic head `bb985d138292e416cd6476cfbbdc5023b5380df7`; gate/test/workflow candidate `69d3b6ae1515b59b785e70569d23cbdf89979f04`. This is an explicit CI policy proposal for review, not a fix of historical bitwise initialization identity, not a tolerance change, and not a claim that Linux passes every assertion. No frozen model/specification, historical test, expected digest, dataset, training or experiment outcome changed.

The original GitHub Actions baseline and every reviewed recent Linux candidate reproduce the same two sealed fingerprint assertions. The original Windows historical job passes. The previous report localizes 52 of the 55 differing tensor digests to uniform initializer rounding in the tested case; three normal-init embedding tensor differences and forward arithmetic differences remain. There is no evidence that seed-only cross-platform replay gives bitwise equivalence.

## New gate policy (requires maintainer review)

- `Reference checks` Linux jobs run complete unchanged pytest suite with fresh JUnit output. No deselection, xfail, replacement historical golden digest, tolerance change or blanket continue-on-error. A raw all-pass report is classified `PASS_ALL_TESTS`. If the raw exit is 1, the gate permits ONLY the exact pair of issue #43 assertion identities **and exact previously observed failure messages** (including legacy expected and observed mismatch digests); labels outcome `PORTABLE_PASS_WITH_KNOWN_HISTORICAL_FAILURES`, explicitly reports raw exit 1 and `historical_identity=FAIL_KNOWN_ISSUE_43`. These observed digests are a failure signature, never an expected state or successful historical reproduction. Any new failure, changed signature, only one mismatch, error, skip, invalid/absent XML, nonstandard pytest exit, missing historical case, inconsistent counts or fewer than 492 collected tests fails the gate. Windows still runs strict full pytest, without this classifier.
- The new independently visible workflow `Historic Linux identity (strict)` runs the original four sealed historical assertions on the recorded Linux dependency versions, without any exit-code override. It retains genuine FAIL status while the issue is unresolved. Both workflows trigger on PRs, main pushes and manual dispatch. No branch-protection rule, required-check policy, or experimental authorization has changed.
- Raw pytest output and gate outcome remain in CI logs; a step summary records the split status. This is not a substitute for portable initial-state artifacts for new experiments. If the Linux observed failure changes, stop and review rather than update signatures to obtain a green gate.
- The portable gate intentionally rejects skipped tests. The prospective WikiText PRs #68–70 currently skip two PyArrow tests in CI; add a reviewed optional dependency/CI installation before integrating that stack. Do not weaken this gate to allow those skips.

## Local evidence

Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.3.5, pytest 9.2.0; Linux x86_64 glibc 2.41. Copied the previously blob-verified main source/test extraction and the exact #64 diagnostic files into a separate local candidate tree; removed unrelated local draft fixtures and modules (#59, #63, #65–70). Historic arms test unchanged. The local candidate collected the 492 original tests + 8 prior comparator tests + 14 new gate tests.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python scripts/check_reference_ci.py
```

Raw pytest: **512 passed, 2 failed, 0 skipped of 514 (106.05 s)**. Raw exit 1; portable gate exit 0 with `PORTABLE_PASS_WITH_KNOWN_HISTORICAL_FAILURES` and explicit historical failure. Both exact failure signatures match baseline. New classifier tests cover complete pass vs recognized historical fail, changed or extra failure, missing one, skip/error, missing historical case, duplicate, totals mismatch, invalid exit, non-Linux and insufficient count. A separately executed genuine arms JUnit report (9 passed, 2 failed, 3.27s) is classified without changing its verdict.

## Remote evidence as of this candidate

[Strict Linux identity run 53210842339](https://github.com/MertGedik35/NPSA/actions/runs/53210842339), job 164779102375: **2 passed, 2 failed in 1.37s**; both exact historic assertions failed, raw job conclusion failure. This confirms the failure remains visible. [Reference checks run 53210842230](https://github.com/MertGedik35/NPSA/actions/runs/53210842230) was in progress when this report was drafted; no remote portable success is claimed here. A subsequent docs-only commit triggers new checks; assess actual final head results.

## Disposition

Keep #43 open: full bitwise historical identity on Linux is still unachieved, and portable prospective state transfer/replication requires separate review. The new gate separates current engineering regression from unresolved historical identity; it does not make all tests green or authorize experiments. Review CI policy explicitly before merging #64; preserve historical Linux strict reporting and original assertions. Next fix PyArrow test availability and review the staged engineering PRs in dependency order. No issue closure or merge by this report.
