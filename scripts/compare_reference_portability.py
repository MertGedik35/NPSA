"""Read-only comparison of two diagnose_reference_fingerprints.py reports.

Accept raw JSON or timestamp-prefixed GitHub Actions job logs. This compares
diagnostic evidence, never changes a model or replaces a historical digest.
Binary64 and int64 report digests use little-endian bytes (the recorded x86
jobs); other encodings require a separately specified diagnostic.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import struct

TIMESTAMP = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ")
SHA256 = re.compile(r"[0-9a-f]{64}")


def read_report(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8-sig")
    try:
        report = json.loads(raw)
    except json.JSONDecodeError:
        lines = [TIMESTAMP.sub("", line) for line in raw.splitlines()]
        # A complete diagnostic is a single unindented JSON object.
        starts = [i for i, line in enumerate(lines) if line == "{"]
        matches = []
        for start in starts:
            try:
                end = lines.index("}", start + 1)
                candidate = json.loads("\n".join(lines[start:end + 1]))
            except (ValueError, json.JSONDecodeError):
                continue
            if isinstance(candidate, dict) and "initializer_probes" in candidate:
                matches.append(candidate)
        if len(matches) != 1:
            raise ValueError("expected exactly one complete diagnostic JSON object")
        report = matches[0]
    if not isinstance(report, dict):
        raise ValueError("diagnostic must be a JSON object")
    return report


def _digest(value: str) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError("invalid SHA-256")
    return value


def _floats(entry: dict, key: str) -> list[float]:
    values = [float.fromhex(x) for x in entry[key]]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite float")
    raw = b"".join(struct.pack("<d", v) for v in values)
    if hashlib.sha256(raw).hexdigest() != _digest(entry["sha256"]):
        raise ValueError("binary64 values do not match diagnostic digest")
    if "shape" in entry and math.prod(entry["shape"]) != len(values):
        raise ValueError("shape/value length mismatch")
    return values


def _integers(entry: dict) -> list[int]:
    values = entry["values"]
    if any(type(x) is not int for x in values):
        raise ValueError("expected integer values")
    raw = b"".join(struct.pack("<q", v) for v in values)
    if hashlib.sha256(raw).hexdigest() != _digest(entry["sha256"]):
        raise ValueError("integer values do not match diagnostic digest")
    return values


def _exact_matches(a: list[float], b: list[float]) -> int:
    if len(a) != len(b):
        raise ValueError("different vector lengths")
    return sum(struct.pack("<d", x) == struct.pack("<d", y)
               for x, y in zip(a, b, strict=True))


def float_comparison(a: list[float], b: list[float]) -> dict:
    return {"elements": len(a), "bitwise_equal": _exact_matches(a, b),
            "max_abs_difference": max((abs(x-y) for x, y in zip(a, b, strict=True)), default=0.)}


def rounding_hypotheses(u: list[float], bound: float) -> tuple[list[float], list[float]]:
    """One-round exact rational emulation vs two binary64 rounded operations."""
    if not math.isfinite(bound) or bound <= 0 or any(not 0 <= x < 1 for x in u):
        raise ValueError("invalid uniform probe inputs")
    width = 2 * bound
    fused = [float(Fraction(x) * Fraction(width) - Fraction(bound)) for x in u]
    separate = [x * width - bound for x in u]
    return fused, separate


def compare(left: dict, right: dict) -> dict:
    if _digest(left["configuration_sha256"]) != _digest(right["configuration_sha256"]):
        raise ValueError("different registered model configurations")
    tensor_names = set(left["tensors"])
    if tensor_names != set(right["tensors"]):
        raise ValueError("different tensor manifests")
    different = []
    for name in sorted(tensor_names):
        a, b = left["tensors"][name], right["tensors"][name]
        if (a["dtype"], a["shape"]) != (b["dtype"], b["shape"]):
            raise ValueError("different tensor metadata: " + name)
        if _digest(a["sha256"]) != _digest(b["sha256"]):
            different.append(name)

    lp, rp = left["initializer_probes"], right["initializer_probes"]
    if set(lp) != set(rp):
        raise ValueError("different initializer probe names")
    probes = {}
    floats = {}
    for name in sorted(lp):
        if name == "integers":
            a, b = _integers(lp[name]), _integers(rp[name])
            if len(a) != len(b):
                raise ValueError("different integer vector lengths")
            probes[name] = {"elements": len(a), "bitwise_equal": sum(x == y for x, y in zip(a, b))}
        else:
            a, b = _floats(lp[name], "values"), _floats(rp[name], "values")
            floats[name] = (a, b)
            probes[name] = float_comparison(a, b)

    bounds = {
        "linear_weight_float64": math.sqrt(3) * (math.sqrt(2 / (1 + math.sqrt(5)**2)) / math.sqrt(4)),
        "xavier_uniform_float64": math.sqrt(3) * math.sqrt(2/7),
    }
    hypotheses = {}
    for name, bound in bounds.items():
        ua, ub = floats["uniform_float64"]
        a, b = floats[name]
        if len(ua) < len(a) or len(ub) < len(b):
            raise ValueError("not enough raw uniform samples")
        predictions = [rounding_hypotheses(ua[:len(a)], bound), rounding_hypotheses(ub[:len(b)], bound)]
        hypotheses[name] = {
            side: {"samples": len(v), "fused_matches": _exact_matches(v, p[0]),
                   "separate_matches": _exact_matches(v, p[1])}
            for side, v, p in zip(("left", "right"), (a, b), predictions, strict=True)
        }
        hypotheses[name]["bound_hex"] = bound.hex()

    lf, rf = left["fixed_state_probe"], right["fixed_state_probe"]
    # Fail closed: comparing outputs without the same exact input bytes would
    # conflate initialization and forward arithmetic.
    for key in ("state_sha256", "configuration_sha256"):
        if _digest(lf[key]) != _digest(rf[key]):
            raise ValueError("fixed-state input mismatch: " + key)
    if lf["tokens"] != rf["tokens"] or set(lf["outputs"]) != set(rf["outputs"]):
        raise ValueError("different fixed-state tokens/output keys")
    outputs = {}
    for name in sorted(lf["outputs"]):
        a, b = lf["outputs"][name], rf["outputs"][name]
        if a["shape"] != b["shape"]:
            raise ValueError("different fixed-state output shape: " + name)
        outputs[name] = float_comparison(_floats(a, "values_hex"), _floats(b, "values_hex"))

    return {
        "left_state_sha256": _digest(left["state_sha256"]),
        "right_state_sha256": _digest(right["state_sha256"]),
        "tensor_count": len(tensor_names),
        "different_tensor_names": different,
        "initializer_probes": probes,
        "rounding_hypotheses": hypotheses,
        "fixed_state_sha256": lf["state_sha256"],
        "fixed_state_outputs": outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(read_report(args.left), read_report(args.right)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
