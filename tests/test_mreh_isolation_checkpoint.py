from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile

import pytest
import torch

from npsa.experiments.mreh_isolation.checkpoint import (
    deserialize_checkpoint_metadata,
    encode_diagnostic_checkpoint,
    validate_checkpoint_bundle,
)
from npsa.experiments.mreh_isolation.runner_config import (
    ExecutionAuthorization,
    ExecutionMode,
)
from npsa.experiments.mreh_isolation.schema import ContractValidationError
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    canonical_json_line,
    sha256_hex,
)


H64 = "a" * 64


def _encoder_version(*, step: int = 600, state_sha256: str = H64) -> str:
    return (
        f"g0-mreh-iso/encoder-v1/seed-101/arm-A/step-{step:03d}"
        f"/state-{state_sha256}"
    )


@pytest.fixture
def workspace_tmp_path() -> Path:
    root = Path("tmp/wp4-checkpoint-tests").resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="case-", dir=root))
    try:
        yield path
    finally:
        shutil.rmtree(path)


def _encoded_checkpoint():
    return encode_diagnostic_checkpoint(
        authorization=ExecutionAuthorization.synthetic_fixture(),
        run_id="synthetic/run",
        result_id="synthetic/result",
        paired_run_seed=101,
        arm="A",
        encoder_version=_encoder_version(),
        model_state_sha256=H64,
        model_configuration_sha256=H64,
        optimizer_configuration_sha256=H64,
        tensors={
            "model.weight": ("model", torch.tensor([[1.0, 2.0]], dtype=torch.float64)),
            "optimizer.step": ("optimizer", torch.tensor(1, dtype=torch.int64)),
        },
    )


def _write_bundle(root: Path) -> None:
    encoded = _encoded_checkpoint()
    (root / "metadata.json").write_bytes(encoded.metadata_bytes)
    for relative, data in encoded.tensor_bytes.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def _allowlist() -> dict[str, tuple[str, str, tuple[int, ...]]]:
    return {
        "model.weight": ("model", "float64", (1, 2)),
        "optimizer.step": ("optimizer", "int64", ()),
    }


def test_safe_checkpoint_round_trip_and_validation_without_tensor_restore(
    workspace_tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = workspace_tmp_path
    encoded = _encoded_checkpoint()
    assert deserialize_checkpoint_metadata(encoded.metadata_bytes) == encoded.metadata
    _write_bundle(root)

    def forbidden(*args, **kwargs):
        raise AssertionError("torch.load must not be used")

    monkeypatch.setattr(torch, "load", forbidden)
    validated = validate_checkpoint_bundle(
        root=root,
        metadata_bytes=(root / "metadata.json").read_bytes(),
        allowlist=_allowlist(),
    )
    assert validated == encoded.metadata


def test_checkpoint_rejects_corrupt_bytes_extra_files_and_allowlist_drift(
    workspace_tmp_path: Path,
) -> None:
    root = workspace_tmp_path
    _write_bundle(root)
    tensor_path = root / "tensors/model.weight.bin"
    tensor_path.write_bytes(tensor_path.read_bytes() + b"x")
    with pytest.raises(ContractValidationError, match="byte count"):
        validate_checkpoint_bundle(
            root=root,
            metadata_bytes=(root / "metadata.json").read_bytes(),
            allowlist=_allowlist(),
        )

    shutil.rmtree(root / "tensors")
    _write_bundle(root)
    (root / "extra.bin").write_bytes(b"unexpected")
    with pytest.raises(ContractValidationError, match="file count"):
        validate_checkpoint_bundle(
            root=root,
            metadata_bytes=(root / "metadata.json").read_bytes(),
            allowlist=_allowlist(),
        )

    (root / "extra.bin").unlink()
    bad_allowlist = _allowlist()
    bad_allowlist["model.weight"] = ("model", "float32", (1, 2))
    with pytest.raises(ContractValidationError, match="allowlist"):
        validate_checkpoint_bundle(
            root=root,
            metadata_bytes=(root / "metadata.json").read_bytes(),
            allowlist=bad_allowlist,
        )


def test_checkpoint_rejects_unsafe_paths_before_read_or_allocation() -> None:
    encoded = _encoded_checkpoint()
    value = json.loads(encoded.metadata_bytes)
    value["payload"]["tensors"][0]["relative_path"] = "../escape.bin"
    value["checkpoint_metadata_sha256"] = sha256_hex(
        canonical_json_bytes(value["payload"])
    )
    with pytest.raises(ContractValidationError, match="normalized relative"):
        deserialize_checkpoint_metadata(canonical_json_line(value))

    value = json.loads(encoded.metadata_bytes)
    value["payload"]["tensors"][0]["relative_path"] = "tensors/other.bin"
    value["checkpoint_metadata_sha256"] = sha256_hex(
        canonical_json_bytes(value["payload"])
    )
    with pytest.raises(ContractValidationError, match="derived from"):
        deserialize_checkpoint_metadata(canonical_json_line(value))


def test_checkpoint_rejects_out_of_band_metadata_bundle_mismatch(
    workspace_tmp_path: Path,
) -> None:
    root = workspace_tmp_path
    encoded = _encoded_checkpoint()
    _write_bundle(root)
    (root / "metadata.json").write_bytes(b'{}\n')
    with pytest.raises(ContractValidationError, match="bundle metadata"):
        validate_checkpoint_bundle(
            root=root,
            metadata_bytes=encoded.metadata_bytes,
            allowlist=_allowlist(),
        )


def test_checkpoint_binds_encoder_version_to_seed_arm_step_and_model_state() -> None:
    metadata = _encoded_checkpoint().metadata
    with pytest.raises(ContractValidationError, match="seed, arm"):
        replace(metadata, encoder_version=_encoder_version(step=599))
    with pytest.raises(ContractValidationError, match="does not match model state"):
        replace(metadata, encoder_version=_encoder_version(state_sha256="b" * 64))


def test_checkpoint_authorization_and_step600_boundaries() -> None:
    synthetic = ExecutionAuthorization.synthetic_fixture()
    with pytest.raises(PermissionError, match="synthetic identities"):
        encode_diagnostic_checkpoint(
            authorization=synthetic,
            run_id="g0-mreh-iso/run-v1/" + H64,
            result_id="g0-mreh-iso/result-v1/" + H64,
            paired_run_seed=101,
            arm="A",
            encoder_version="v",
            model_state_sha256=H64,
            model_configuration_sha256=H64,
            optimizer_configuration_sha256=H64,
            tensors={"x": ("model", torch.zeros(1, dtype=torch.float64))},
        )
    preflight = ExecutionAuthorization(
        mode=ExecutionMode.PREFLIGHT,
        authorization_sha256=H64,
        reviewed=True,
        test_only=False,
    )
    with pytest.raises(PermissionError, match="cannot produce"):
        encode_diagnostic_checkpoint(
            authorization=preflight,
            run_id="synthetic/run",
            result_id="synthetic/result",
            paired_run_seed=101,
            arm="A",
            encoder_version="v",
            model_state_sha256=H64,
            model_configuration_sha256=H64,
            optimizer_configuration_sha256=H64,
            tensors={"x": ("model", torch.zeros(1, dtype=torch.float64))},
        )


def test_checkpoint_module_exposes_no_resume_or_restore_api() -> None:
    import npsa.experiments.mreh_isolation.checkpoint as checkpoint

    assert not hasattr(checkpoint, "resume_checkpoint")
    assert not hasattr(checkpoint, "load_checkpoint")
    assert not hasattr(checkpoint, "restore_checkpoint")
