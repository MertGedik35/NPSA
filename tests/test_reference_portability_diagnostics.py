"""Test-only arithmetic and evidence-integrity checks; no changed sealed hashes."""
import copy
import hashlib
import json
import struct

import pytest
from scripts.compare_reference_portability import compare, read_report, rounding_hypotheses


def entry(values, key="values", integer=False):
    return {"sha256": hashlib.sha256(b"".join(
        struct.pack("<q" if integer else "<d", x) for x in values
    )).hexdigest(), key: values if integer else [x.hex() for x in values]}


def fixture():
    # One real CI uniform sample/linear bound; remaining fields deliberately
    # synthetic, never a replacement for registered state evidence.
    u = float.fromhex("0x1.2b35f8d73460bp-1")
    left = {
        "state_sha256": "a"*64, "configuration_sha256": "b"*64,
        "tensors": {"p": {"dtype": "torch.float64", "shape": [1], "sha256": "c"*64}},
        "initializer_probes": {
            "integers": entry([1], integer=True),
            "uniform_float64": entry([u]),
            "linear_weight_float64": entry([float.fromhex("0x1.59afc6b9a3057p-4")]),
            "xavier_uniform_float64": entry([float.fromhex("0x1.400b2b1d4cb3ep-3")]),
            "normal_float64": entry([0.25]),
        },
        "fixed_state_probe": {
            "state_sha256": "d"*64, "configuration_sha256": "b"*64, "tokens": [[1]],
            "outputs": {"logits": {**entry([0.5], "values_hex"), "shape": [1]}},
        },
    }
    right = copy.deepcopy(left)
    right["state_sha256"] = "e"*64
    right["tensors"]["p"]["sha256"] = "f"*64
    right["initializer_probes"]["linear_weight_float64"] = entry([float.fromhex("0x1.59afc6b9a3054p-4")])
    right["initializer_probes"]["xavier_uniform_float64"] = entry([float.fromhex("0x1.400b2b1d4cb40p-3")])
    return left, right


def test_exact_single_round_distinguishes_observed_linear_values():
    fused, separate = rounding_hypotheses(
        [float.fromhex("0x1.2b35f8d73460bp-1")], float.fromhex("0x1.fffffffffffffp-2"))
    assert fused[0].hex() == "0x1.59afc6b9a3057p-4"
    assert separate[0].hex() == "0x1.59afc6b9a3054p-4"


def test_comparison_keeps_identity_and_numeric_difference_separate():
    a, b = fixture()
    result = compare(a, b)
    assert result["different_tensor_names"] == ["p"]
    assert result["initializer_probes"]["uniform_float64"]["bitwise_equal"] == 1
    assert result["fixed_state_outputs"]["logits"]["bitwise_equal"] == 1
    for p in result["rounding_hypotheses"].values():
        assert p["left"]["fused_matches"] == 1
        assert p["right"]["separate_matches"] == 1


@pytest.mark.parametrize("fault", ["state", "tokens", "float", "shape", "integer"])
def test_comparison_rejects_incomparable_or_corrupt_evidence(fault):
    a, b = fixture()
    if fault == "state":
        b["fixed_state_probe"]["state_sha256"] = "0"*64
    elif fault == "tokens":
        b["fixed_state_probe"]["tokens"] = [[2]]
    elif fault == "float":
        b["fixed_state_probe"]["outputs"]["logits"]["values_hex"] = [0.75.hex()]
    elif fault == "shape":
        b["fixed_state_probe"]["outputs"]["logits"]["shape"] = [2]
    else:
        b["initializer_probes"]["integers"]["values"] = [2]
    with pytest.raises(ValueError):
        compare(a, b)


def test_reader_accepts_json_and_single_timestamped_log(tmp_path):
    a, _ = fixture()
    p = tmp_path / "report.json"
    log = tmp_path / "job.log"
    p.write_text(json.dumps(a, indent=2))
    timestamped = "\n".join("2026-12-22T00:24:11.9216497Z " + line
                            for line in p.read_text().splitlines())
    log.write_text("unrelated\n" + timestamped + "\nend")
    assert read_report(p) == read_report(log) == a
    log.write_text(timestamped + "\n" + timestamped)
    with pytest.raises(ValueError, match="exactly one"):
        read_report(log)
