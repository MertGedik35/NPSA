"""Engineering tests of strict JUnit classification; no historical goldens changed."""
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from scripts.check_reference_ci import (
    HISTORICAL_CLASS, HISTORICAL_CASES, KNOWN_FAILURES, classify_report,
)


def make_report(path: Path, *, failures=None, remove=None, skip=None, error=None,
                duplicate=False, totals_override=None):
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite")
    failures = {} if failures is None else failures
    rows = [(HISTORICAL_CLASS, n) for n in sorted(HISTORICAL_CASES)]
    rows.append(("tests.test_other", "test_fixture"))
    rows += [("tests.test_other", "test_fixture")] if duplicate else []
    counts = {"tests": 0, "failures": 0, "skipped": 0, "errors": 0}
    for cls, name in rows:
        if name == remove:
            continue
        c = ET.SubElement(suite, "testcase", classname=cls, name=name)
        counts["tests"] += 1
        if name in failures:
            ET.SubElement(c, "failure", message=failures[name] + "\nassert details")
            counts["failures"] += 1
        if name == skip:
            ET.SubElement(c, "skipped")
            counts["skipped"] += 1
        if name == error:
            ET.SubElement(c, "error")
            counts["errors"] += 1
    counts.update(totals_override or {})
    for key, value in counts.items():
        suite.set(key, str(value))
    ET.ElementTree(root).write(path, encoding="utf-8")
    return path


def classify(path, exit_code=1, platform="linux", minimum_tests=4):
    return classify_report(path, exit_code, platform=platform, minimum_tests=minimum_tests)


def test_known_exact_failures_are_not_historical_pass(tmp_path):
    report = make_report(tmp_path/"report.xml", failures=KNOWN_FAILURES)
    result = classify(report)
    assert result.outcome == "PORTABLE_PASS_WITH_KNOWN_HISTORICAL_FAILURES"
    assert result.historical_identity == "FAIL_KNOWN_ISSUE_43"
    assert (result.passed, result.failed, result.raw_pytest_exit_code) == (3, 2, 1)


def test_all_pass_is_separate(tmp_path):
    result = classify(make_report(tmp_path/"report.xml"), exit_code=0)
    assert result.outcome == "PASS_ALL_TESTS"
    assert result.historical_identity == "PASS"
    assert result.passed == 5


@pytest.mark.parametrize("fault", ["extra", "one", "changed", "skip", "error",
                                  "missing", "duplicate", "totals", "exit", "windows",
                                  "too_few", "false_success"])
def test_gate_fails_closed(tmp_path, fault):
    kw = {"failures": dict(KNOWN_FAILURES)}
    args = {}
    name = next(iter(KNOWN_FAILURES))
    if fault == "extra":
        kw["failures"]["test_fixture"] = "AssertionError: unexpected"
    elif fault == "one":
        del kw["failures"][name]
    elif fault == "changed":
        kw["failures"][name] += " altered"
    elif fault == "skip":
        kw["skip"] = "test_fixture"
    elif fault == "error":
        kw["error"] = "test_fixture"
    elif fault == "missing":
        kw["remove"] = "test_historical_sealed_fingerprint[initial-configuration]"
    elif fault == "duplicate":
        kw["duplicate"] = True
    elif fault == "totals":
        kw["totals_override"] = {"failures": 1}
    elif fault == "exit":
        args["exit_code"] = 2
    elif fault == "windows":
        args["platform"] = "win32"
    elif fault == "too_few":
        args["minimum_tests"] = 6
    elif fault == "false_success":
        args["exit_code"] = 0
    with pytest.raises(ValueError):
        classify(make_report(tmp_path/"report.xml", **kw), **args)
