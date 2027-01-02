import pytest
import torch

from npsa.experiments.cuda_preflight import compare_tensors, run_preflight


def test_cpu_self_test_is_not_cuda_evidence():
    report = run_preflight(device="cpu", code_revision="a"*40)
    assert report["status"] == "CPU_SELF_TEST_ONLY"
    assert report["npsa"]["cpu32_to_target"]["gradients"]["tensors"] > 0
    assert report["transformer"]["cpu32_to_target"]["post_update"]["tensors"] > 0


def test_cuda_missing_fails_not_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        run_preflight(device="cuda", code_revision="a"*40)


@pytest.mark.parametrize("bad", [None, torch.tensor([float("nan")]), torch.tensor([2.])])
def test_numeric_or_presence_difference_fails(bad):
    with pytest.raises((ValueError, AssertionError)):
        compare_tensors({"x": torch.tensor([1.])}, {"x": bad}, label="fixture")


def test_identity_diff_fails():
    with pytest.raises(ValueError, match="identities"):
        compare_tensors({"a": torch.ones(1)}, {"b": torch.ones(1)}, label="fixture")
