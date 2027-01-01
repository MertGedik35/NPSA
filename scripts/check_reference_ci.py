"""Fail-closed Linux portable-reference gate, not historical identity certification.

Run the complete unchanged pytest suite and classify only the exact two known
historical assertion failures from issue #43. The strict historical Linux
workflow runs those assertions separately and retains their genuine exit code.
The observed digests below identify a known failure, NOT new golden hashes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

HISTORICAL_CLASS = "tests.test_mreh_isolation_arms"
HISTORICAL_CASES = {
    "test_historical_sealed_fingerprint[initial-state]",
    "test_historical_sealed_fingerprint[initial-configuration]",
    "test_historical_sealed_fingerprint[graph-off-state]",
    "test_historical_sealed_fingerprint[relation-off-configuration]",
}
KNOWN_FAILURES = {
    "test_historical_sealed_fingerprint[initial-state]": (
        "AssertionError: pre_intervention/A/state_sha256: "
        "bd9d89684b74b6eec674016e2469fed7ef4383258f7754eadcabdaf982c09833 != "
        "3f4c736a8b924741ab80802bed6da3925368b4033aecc4a463d2dc09b1fcf786"
    ),
    "test_historical_sealed_fingerprint[graph-off-state]": (
        "AssertionError: post_intervention/B/state_sha256: "
        "26aa2286002b59aa91514259421356e0760d8fc42a0a3287b1e410229d8ef114 != "
        "87eb52c53571a8f0cc8cb0e0e262a7c6d610c1ed2116d39c02061e7867133aa4"
    ),
}
# The original main suite at the pinned baseline collected 492 tests.
MINIMUM_REFERENCE_TEST_COUNT = 492


@dataclass(frozen=True)
class GateResult:
    outcome: str
    raw_pytest_exit_code: int
    passed: int
    failed: int
    skipped: int
    errors: int
    historical_identity: str


def classify_report(path: Path, exit_code: int, *, platform: str,
                    minimum_tests: int = MINIMUM_REFERENCE_TEST_COUNT) -> GateResult:
    """Classify a fresh pytest JUnit report; reject unexpected or missing evidence."""
    if platform != "linux":
        raise ValueError("known mismatch classification is Linux-only")
    if exit_code not in (0, 1):
        raise ValueError(f"unexpected pytest exit code: {exit_code}")
    root = ET.parse(path).getroot()
    if root.tag != "testsuites" or len(root) != 1 or root[0].tag != "testsuite":
        raise ValueError("unexpected pytest JUnit structure")
    suite = root[0]
    cases = suite.findall("testcase")
    if len(cases) < minimum_tests:
        raise ValueError("incomplete reference test count")
    seen = set()
    failures = {}
    historical = set()
    skipped = errors = 0
    for case in cases:
        key = (case.get("classname"), case.get("name"))
        if not all(key) or key in seen:
            raise ValueError("missing or duplicate test identity")
        seen.add(key)
        if key[0] == HISTORICAL_CLASS and key[1] in HISTORICAL_CASES:
            historical.add(key[1])
        outcomes = [child for child in case if child.tag in ("failure", "error", "skipped")]
        if len(outcomes) > 1:
            raise ValueError("ambiguous test result")
        if not outcomes:
            continue
        outcome = outcomes[0]
        if outcome.tag == "failure":
            failures[key] = outcome.get("message", "").splitlines()[:1]
        elif outcome.tag == "error":
            errors += 1
        else:
            skipped += 1
    if historical != HISTORICAL_CASES:
        raise ValueError("missing historical assertion cases")
    expected_counts = {"tests": len(cases), "failures": len(failures),
                       "errors": errors, "skipped": skipped}
    if any(suite.get(k) != str(v) for k, v in expected_counts.items()):
        raise ValueError("inconsistent pytest JUnit totals")
    if errors or skipped:
        raise ValueError("reference gate rejects errors and skipped tests")
    if exit_code == 0 and not failures:
        return GateResult("PASS_ALL_TESTS", exit_code, len(cases), 0, 0, 0, "PASS")
    expected = {(HISTORICAL_CLASS, name): [message]
                for name, message in KNOWN_FAILURES.items()}
    if exit_code != 1 or failures != expected:
        raise ValueError("unexpected failure set or historical mismatch signature")
    return GateResult("PORTABLE_PASS_WITH_KNOWN_HISTORICAL_FAILURES", exit_code,
                      len(cases)-len(failures), len(failures), 0, 0,
                      "FAIL_KNOWN_ISSUE_43")


def main() -> int:
    if sys.platform != "linux":
        print("This gate is Linux-only; run strict pytest on other platforms.", file=sys.stderr)
        return 2
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="npsa-reference-ci-") as temp:
        report = Path(temp) / "pytest.xml"
        env = dict(os.environ)
        env.pop("PYTEST_ADDOPTS", None)
        result = subprocess.run([sys.executable, "-m", "pytest", "-ra",
                                 "--junitxml", str(report)], cwd=repo, env=env)
        try:
            verdict = classify_report(report, result.returncode, platform=sys.platform)
        except (OSError, ET.ParseError, ValueError) as error:
            print(f"Portable reference gate FAILED: {error}", file=sys.stderr)
            return 1
    summary = json.dumps(asdict(verdict), sort_keys=True)
    print(f"Portable reference gate: {summary}")
    if verdict.failed:
        print("Historical identity remains FAILED (#43); no assertion was skipped or rewritten.")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write("### Linux portable reference gate\n\n"
                    f"- Outcome: `{verdict.outcome}`\n"
                    f"- Raw pytest exit: {verdict.raw_pytest_exit_code}\n"
                    f"- Passed: {verdict.passed}; failed: {verdict.failed}; "
                    f"skipped: {verdict.skipped}; errors: {verdict.errors}\n"
                    f"- Historical identity: `{verdict.historical_identity}`\n"
                    "- Strict historical identity is tracked separately; "
                    "this is not an experimental GO.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
