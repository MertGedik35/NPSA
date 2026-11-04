from __future__ import annotations

import json

import pytest

from npsa.experiments.mreh_isolation.analysis_schema import (
    CorrectnessEvidence,
    FinalCountTable,
    ValidatedStudyInput,
)
from npsa.experiments.mreh_isolation.analysis_serialization import (
    build_analysis_artifact,
    build_registered_analysis,
    deserialize_analysis_artifact,
    deserialize_paired_effects_csv,
    serialize_analysis_artifact,
    serialize_paired_effects_csv,
)
from npsa.experiments.mreh_isolation.classification import (
    classify_registered_study,
)
from npsa.experiments.mreh_isolation.paired_statistics import analyze_paired_counts
from npsa.experiments.mreh_isolation.runner_config import (
    REGISTERED_EVALUATION_DOMAINS,
    build_study_id,
)
from npsa.experiments.mreh_isolation.schema import (
    ContractValidationError,
    REGISTERED_PAIRED_RUN_SEEDS,
)
from npsa.experiments.mreh_isolation.serialization import (
    canonical_json_bytes,
    canonical_json_line,
    sha256_hex,
)


def _analysis_inputs():
    values = {}
    for seed in REGISTERED_PAIRED_RUN_SEEDS:
        for arm in ("A", "B", "C"):
            for domain in REGISTERED_EVALUATION_DOMAINS:
                value = 461 if domain == "memorization" else 300
                if arm == "A" and domain in (
                    "unseen_binding",
                    "heldout_composition",
                ):
                    value += 64
                values[(seed, arm, domain)] = value
    counts = FinalCountTable.synthetic(values)
    evidence = CorrectnessEvidence.synthetic_all_pass()
    dataset_manifest_sha256 = "3" * 64
    execution_authorization_sha256 = "4" * 64
    experiment_commit = "5" * 40
    study = ValidatedStudyInput(
        study_id=build_study_id(
            dataset_manifest_sha256=dataset_manifest_sha256,
            execution_authorization_sha256=execution_authorization_sha256,
            experiment_commit=experiment_commit,
        ),
        result_manifest_sha256="2" * 64,
        dataset_manifest_sha256=dataset_manifest_sha256,
        execution_authorization_sha256=execution_authorization_sha256,
        experiment_commit=experiment_commit,
        final_counts=counts,
        correctness_evidence=evidence,
    )
    statistics = analyze_paired_counts(counts)
    classification = classify_registered_study(
        statistics, counts=counts, correctness_evidence=evidence
    )
    paired = serialize_paired_effects_csv(statistics)
    artifact = build_analysis_artifact(
        study=study,
        statistics=statistics,
        classification=classification,
        analysis_commit="6" * 40,
        paired_effects_bytes=paired,
    )
    return study, statistics, classification, paired, artifact


def test_paired_effects_csv_is_deterministic_round_trip_and_integer_coherent() -> None:
    _, statistics, _, paired, _ = _analysis_inputs()
    rows = deserialize_paired_effects_csv(paired)
    assert len(rows) == 41
    assert rows[1][2] == "A-B/unseen_binding"
    assert rows[-1][2] == "A-C/heldout_composition"
    assert serialize_paired_effects_csv(statistics) == paired
    assert b"\r" not in paired

    changed = paired.replace(b",64,0x1.0000000000000p-3\n", b",63,0x1.0000000000000p-3\n", 1)
    with pytest.raises(ContractValidationError, match="proportion/count"):
        deserialize_paired_effects_csv(changed)


def test_analysis_summary_round_trip_hash_stability_and_acyclic_identity() -> None:
    study, _, _, paired, artifact = _analysis_inputs()
    encoded = serialize_analysis_artifact(artifact)
    decoded = deserialize_analysis_artifact(encoded)
    assert decoded == artifact
    assert serialize_analysis_artifact(decoded) == encoded
    assert artifact.analysis_sha256 == sha256_hex(
        canonical_json_bytes(artifact.payload)
    )
    assert "analysis_sha256" not in artifact.payload
    assert artifact.payload["paired_effects_sha256"] == sha256_hex(paired)
    assert artifact.payload["synthetic_fixture"] is True
    outputs = build_registered_analysis(study=study, analysis_commit="6" * 40)
    assert outputs.paired_effects_bytes == paired
    assert outputs.summary == artifact


def test_analysis_summary_rejects_digest_corruption_unknown_fields_and_reordering() -> None:
    _, _, _, _, artifact = _analysis_inputs()
    value = json.loads(serialize_analysis_artifact(artifact))
    value["analysis_sha256"] = "0" * 64
    with pytest.raises(ContractValidationError, match="analysis SHA-256"):
        deserialize_analysis_artifact(canonical_json_line(value))

    value = json.loads(serialize_analysis_artifact(artifact))
    value["payload"]["unexpected"] = True
    value["analysis_sha256"] = sha256_hex(canonical_json_bytes(value["payload"]))
    with pytest.raises(ContractValidationError, match="keys mismatch"):
        deserialize_analysis_artifact(canonical_json_line(value))

    value = json.loads(serialize_analysis_artifact(artifact))
    rows = value["payload"]["exact_integer_count_table"]
    rows[0], rows[1] = rows[1], rows[0]
    value["analysis_sha256"] = sha256_hex(canonical_json_bytes(value["payload"]))
    with pytest.raises(ContractValidationError, match="out of order"):
        deserialize_analysis_artifact(canonical_json_line(value))


def test_analysis_summary_rejects_invalid_classification_and_changed_paired_file() -> None:
    study, statistics, classification, paired, artifact = _analysis_inputs()
    value = json.loads(serialize_analysis_artifact(artifact))
    value["payload"]["classification"]["overall"] = "favorable"
    value["analysis_sha256"] = sha256_hex(canonical_json_bytes(value["payload"]))
    with pytest.raises(ContractValidationError, match="overall classification"):
        deserialize_analysis_artifact(canonical_json_line(value))

    with pytest.raises(ContractValidationError, match="paired-effects bytes"):
        build_analysis_artifact(
            study=study,
            statistics=statistics,
            classification=classification,
            analysis_commit="6" * 40,
            paired_effects_bytes=paired + b"\n",
        )


def test_analysis_summary_recomputes_statistics_classification_and_child_digest() -> None:
    _, _, _, _, artifact = _analysis_inputs()

    value = json.loads(serialize_analysis_artifact(artifact))
    value["payload"]["contrasts"][0]["mean_hex"] = 0.0.hex()
    value["analysis_sha256"] = sha256_hex(canonical_json_bytes(value["payload"]))
    with pytest.raises(ContractValidationError, match="reconstruct from integer"):
        deserialize_analysis_artifact(canonical_json_line(value))

    value = json.loads(serialize_analysis_artifact(artifact))
    value["payload"]["classification"]["contrast_labels"][0][
        "evidence_of_harm"
    ] = True
    value["analysis_sha256"] = sha256_hex(canonical_json_bytes(value["payload"]))
    with pytest.raises(ContractValidationError, match="classification does not reconstruct"):
        deserialize_analysis_artifact(canonical_json_line(value))

    value = json.loads(serialize_analysis_artifact(artifact))
    value["payload"]["paired_effects_sha256"] = "f" * 64
    value["analysis_sha256"] = sha256_hex(canonical_json_bytes(value["payload"]))
    with pytest.raises(ContractValidationError, match="paired-effects digest"):
        deserialize_analysis_artifact(canonical_json_line(value))


def test_analysis_summary_rejects_forged_study_identity() -> None:
    _, _, _, _, artifact = _analysis_inputs()
    value = json.loads(serialize_analysis_artifact(artifact))
    value["payload"]["input"]["study_id"] = "g0-mreh-iso/study-v1/" + "0" * 64
    value["analysis_sha256"] = sha256_hex(canonical_json_bytes(value["payload"]))
    with pytest.raises(
        ContractValidationError, match="study identity does not match"
    ):
        deserialize_analysis_artifact(canonical_json_line(value))
