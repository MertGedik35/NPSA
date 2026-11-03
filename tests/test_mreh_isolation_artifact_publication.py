from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

import pytest

from npsa.experiments.mreh_isolation.artifact_validation import (
    PublicationInterrupted,
    atomic_publish_directory,
    decode_canonical_json_line,
    finite_float64_hex,
    parse_float64_hex,
)
from npsa.experiments.mreh_isolation.schema import ContractValidationError
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    sha256_hex,
)


@pytest.fixture
def workspace_tmp_path() -> Path:
    root = Path("tmp/wp4-artifact-tests").resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="case-", dir=root))
    try:
        yield path
    finally:
        shutil.rmtree(path)


def test_canonical_parser_rejects_duplicate_keys_crlf_and_noncanonical_float() -> None:
    with pytest.raises(ContractValidationError, match="duplicate JSON key"):
        decode_canonical_json_line(b'{"a":1,"a":2}\n', name="fixture")
    with pytest.raises(ContractValidationError, match="one LF"):
        decode_canonical_json_line(b'{"a":1}\r\n', name="fixture")
    assert parse_float64_hex("loss", finite_float64_hex(1.25)) == 1.25
    with pytest.raises(ContractValidationError, match="canonical"):
        parse_float64_hex("loss", "0x1.4p+0")


def test_atomic_publication_writes_final_manifest_last_and_never_clobbers(
    workspace_tmp_path: Path,
) -> None:
    tmp_path = workspace_tmp_path
    manifest = b'{"schema":"fixture"}\n'

    def validate(staging: Path) -> None:
        assert (staging / "child.bin").read_bytes() == b"child"
        assert (staging / "result_manifest.json").read_bytes() == manifest

    result = atomic_publish_directory(
        root=tmp_path,
        relative_directory="runs/101/A",
        child_artifacts={"child.bin": b"child"},
        final_manifest_name="result_manifest.json",
        final_manifest_bytes=manifest,
        validate=validate,
    )
    assert result.final_directory.is_dir()
    assert set(result.artifact_sha256) == {"child.bin", "result_manifest.json"}
    with pytest.raises(FileExistsError):
        atomic_publish_directory(
            root=tmp_path,
            relative_directory="runs/101/A",
            child_artifacts={"child.bin": b"replacement"},
            final_manifest_name="result_manifest.json",
            final_manifest_bytes=manifest,
        )


def test_interrupted_publication_is_quarantined_without_final_manifest(
    workspace_tmp_path: Path,
) -> None:
    tmp_path = workspace_tmp_path
    with pytest.raises(PublicationInterrupted):
        atomic_publish_directory(
            root=tmp_path,
            relative_directory="runs/101/B",
            child_artifacts={"metrics.jsonl": b'{"step":1}\n'},
            final_manifest_name="result_manifest.json",
            final_manifest_bytes=b'{"status":"completed"}\n',
            inject_interruption=True,
        )
    assert not (tmp_path / "runs/101/B").exists()
    quarantined = list((tmp_path / ".quarantine").iterdir())
    assert len(quarantined) == 1
    assert (quarantined[0] / "metrics.jsonl").is_file()
    assert not (quarantined[0] / "result_manifest.json").exists()
    assert len(list((tmp_path / ".reservations").iterdir())) == 1
    with pytest.raises(FileExistsError):
        atomic_publish_directory(
            root=tmp_path,
            relative_directory="runs/101/B",
            child_artifacts={"metrics.jsonl": b'{"step":1}\n'},
            final_manifest_name="result_manifest.json",
            final_manifest_bytes=b'{"status":"completed"}\n',
        )


@pytest.mark.parametrize("interruption", [KeyboardInterrupt(), SystemExit()])
def test_process_control_interruption_is_quarantined_and_reserved(
    workspace_tmp_path: Path, interruption: BaseException
) -> None:
    def interrupt_after_final_manifest(staging: Path) -> None:
        assert (staging / "result_manifest.json").is_file()
        raise interruption

    with pytest.raises(type(interruption)) as caught:
        atomic_publish_directory(
            root=workspace_tmp_path,
            relative_directory="runs/101/C",
            child_artifacts={"metrics.jsonl": b'{"step":1}\n'},
            final_manifest_name="result_manifest.json",
            final_manifest_bytes=b'{"status":"completed"}\n',
            validate=interrupt_after_final_manifest,
        )

    assert not (workspace_tmp_path / "runs/101/C").exists()
    quarantined = list((workspace_tmp_path / ".quarantine").iterdir())
    assert len(quarantined) == 1
    assert (quarantined[0] / "metrics.jsonl").is_file()
    assert (quarantined[0] / "result_manifest.json").is_file()
    assert len(list((workspace_tmp_path / ".reservations").iterdir())) == 1
    inventory_path = caught.value.quarantine_inventory_path
    assert inventory_path.parent == workspace_tmp_path / ".quarantine-inventories"
    inventory = decode_canonical_json_line(
        inventory_path.read_bytes(), name="quarantine inventory"
    )
    assert inventory["quarantine_inventory_sha256"] == (
        caught.value.quarantine_inventory_sha256
    )
    assert inventory["quarantine_inventory_sha256"] == sha256_hex(
        canonical_json_bytes(inventory["payload"])
    )
    assert inventory["payload"]["publication_identity"] == "runs/101/C"
    files = inventory["payload"]["files"]
    assert [item["relative_path"] for item in files] == [
        "metrics.jsonl",
        "result_manifest.json",
    ]
    for item in files:
        data = (quarantined[0] / item["relative_path"]).read_bytes()
        assert item["byte_count"] == len(data)
        assert item["sha256"] == sha256_hex(data)
    with pytest.raises(FileExistsError):
        atomic_publish_directory(
            root=workspace_tmp_path,
            relative_directory="runs/101/C",
            child_artifacts={"metrics.jsonl": b'{"step":1}\n'},
            final_manifest_name="result_manifest.json",
            final_manifest_bytes=b'{"status":"completed"}\n',
        )


@pytest.mark.parametrize("path", ["../escape", "/absolute", "bad\\path"])
def test_atomic_publication_rejects_unsafe_paths(
    workspace_tmp_path: Path, path: str
) -> None:
    tmp_path = workspace_tmp_path
    with pytest.raises(ContractValidationError):
        atomic_publish_directory(
            root=tmp_path,
            relative_directory="run",
            child_artifacts={path: b"bad"},
            final_manifest_name="result_manifest.json",
            final_manifest_bytes=b"{}\n",
        )
