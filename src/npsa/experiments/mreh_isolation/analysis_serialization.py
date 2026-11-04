"""Canonical, acyclic WP5 analysis result serialization."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from fractions import Fraction
import io
from typing import Any, Iterable

from .analysis_schema import (
    ANALYSIS_IMPLEMENTATION_VERSION,
    ANALYSIS_SCHEMA,
    CORRECTNESS_GATES,
    ContrastStatistics,
    CorrectnessEvidence,
    EvidenceState,
    FinalCountTable,
    FinalRunCounts,
    GateEvidence,
    OverallClassification,
    REGISTERED_ARMS,
    REGISTERED_CONTRASTS,
    ScientificClassification,
    ValidatedStudyInput,
)
from .artifact_validation import (
    decode_canonical_json_line,
    finite_float64_hex,
    parse_float64_hex,
    require_exact_keys,
    require_git_sha,
    require_sha256,
)
from .classification import classify_registered_study
from .paired_statistics import analyze_paired_counts
from .runner_config import (
    CONTRACT_VERSION,
    REGISTERED_EVALUATION_DOMAINS,
    build_study_id,
)
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS
from .serialization import canonical_json_bytes, canonical_json_line, sha256_hex


PAIRED_EFFECTS_SCHEMA = "npsa-g0-mreh-paired-effects-v1"
_CSV_HEADER = (
    "schema",
    "contrast_index",
    "contrast",
    "paired_run_seed",
    "difference_count",
    "difference_proportion_hex",
)
_ENVELOPE_KEYS = {"analysis_sha256", "payload"}
_PAYLOAD_KEYS = {
    "analysis_implementation",
    "classification",
    "contract_version",
    "contrast_order",
    "contrasts",
    "correctness_evidence",
    "exact_integer_count_table",
    "input",
    "paired_effects_sha256",
    "schema",
    "seed_order",
    "synthetic_fixture",
}


def _fraction_payload(value: Fraction) -> dict[str, int]:
    return {"denominator": value.denominator, "numerator": value.numerator}


def serialize_paired_effects_csv(
    statistics: tuple[ContrastStatistics, ...],
) -> bytes:
    if tuple(item.spec for item in statistics) != REGISTERED_CONTRASTS:
        raise ContractValidationError(
            "paired-effects CSV requires registered contrast order"
        )
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(_CSV_HEADER)
    for contrast_index, item in enumerate(statistics):
        for seed, count, proportion in zip(
            REGISTERED_PAIRED_RUN_SEEDS,
            item.difference_counts,
            item.difference_proportions,
            strict=True,
        ):
            writer.writerow(
                (
                    PAIRED_EFFECTS_SCHEMA,
                    str(contrast_index),
                    item.spec.name,
                    str(seed),
                    str(count),
                    finite_float64_hex(proportion),
                )
            )
    return stream.getvalue().encode("utf-8")


def deserialize_paired_effects_csv(data: bytes) -> tuple[tuple[str, ...], ...]:
    if not isinstance(data, bytes) or not data.endswith(b"\n") or b"\r" in data:
        raise ContractValidationError("paired-effects CSV must use UTF-8 LF framing")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ContractValidationError("paired-effects CSV is not UTF-8") from error
    rows = tuple(tuple(row) for row in csv.reader(io.StringIO(text, newline="")))
    if not rows or rows[0] != _CSV_HEADER or len(rows) != 41:
        raise ContractValidationError("paired-effects CSV shape/header mismatch")
    for row_index, row in enumerate(rows[1:]):
        if len(row) != len(_CSV_HEADER):
            raise ContractValidationError("paired-effects CSV column count mismatch")
        contrast_index = row_index // 10
        seed_index = row_index % 10
        if (
            row[0] != PAIRED_EFFECTS_SCHEMA
            or row[1] != str(contrast_index)
            or row[2] != REGISTERED_CONTRASTS[contrast_index].name
            or row[3] != str(REGISTERED_PAIRED_RUN_SEEDS[seed_index])
        ):
            raise ContractValidationError("paired-effects CSV order/identity mismatch")
        try:
            count = int(row[4])
        except ValueError as error:
            raise ContractValidationError("paired-effects count is not an integer") from error
        if row[4] != str(count):
            raise ContractValidationError("paired-effects count is not canonical")
        proportion = parse_float64_hex("difference_proportion_hex", row[5])
        if proportion != count / 512:
            raise ContractValidationError("paired-effects proportion/count mismatch")
    encoded = io.StringIO(newline="")
    writer = csv.writer(encoded, lineterminator="\n")
    writer.writerows(rows)
    if encoded.getvalue().encode("utf-8") != data:
        raise ContractValidationError("paired-effects CSV bytes are not canonical")
    return rows


@dataclass(frozen=True)
class AnalysisArtifact:
    payload: dict[str, Any]
    analysis_sha256: str

    def __post_init__(self) -> None:
        _validate_analysis_payload(self.payload)
        require_sha256("analysis_sha256", self.analysis_sha256)
        expected = sha256_hex(canonical_json_bytes(self.payload))
        if self.analysis_sha256 != expected:
            raise ContractValidationError("analysis SHA-256 mismatch")

    def envelope(self) -> dict[str, Any]:
        return {"analysis_sha256": self.analysis_sha256, "payload": self.payload}


@dataclass(frozen=True)
class AnalysisOutputs:
    paired_effects_bytes: bytes
    summary: AnalysisArtifact


def _contrast_payload(item: ContrastStatistics) -> dict[str, Any]:
    if item.holm_adjusted_p is None:
        raise ContractValidationError("analysis serialization requires adjusted p-values")
    return {
        "bootstrap": {
            "first_row": list(item.bootstrap_first_row),
            "lower_hex": finite_float64_hex(item.bootstrap_lower),
            "matrix_sha256": item.bootstrap_matrix_sha256,
            "upper_hex": finite_float64_hex(item.bootstrap_upper),
        },
        "control_arm": item.spec.control_arm,
        "difference_counts": list(item.difference_counts),
        "difference_proportions_hex": [
            finite_float64_hex(value) for value in item.difference_proportions
        ],
        "domain": item.spec.domain,
        "holm_adjusted_p": _fraction_payload(item.holm_adjusted_p),
        "mean_hex": finite_float64_hex(item.mean),
        "median_hex": finite_float64_hex(item.median),
        "name": item.spec.name,
        "sample_standard_deviation_hex": finite_float64_hex(
            item.sample_standard_deviation
        ),
        "sign_flip": {
            "p_value": _fraction_payload(item.sign_flip.p_value),
            "qualifying_assignments": item.sign_flip.qualifying_assignments,
            "total_assignments": item.sign_flip.total_assignments,
        },
    }


def _classification_payload(
    classification: ScientificClassification,
) -> dict[str, Any]:
    return {
        "contrast_labels": [
            {
                "evidence_against_ten_point_benefit": (
                    label.evidence_against_ten_point_benefit
                ),
                "evidence_of_harm": label.evidence_of_harm,
                "name": name,
            }
            for name, label in classification.contrast_labels
        ],
        "interpretability": None
        if classification.interpretability is None
        else {
            "failing_seeds": list(classification.interpretability.failing_seeds),
            "passed": classification.interpretability.passed,
        },
        "overall": classification.overall.value,
    }


def build_analysis_artifact(
    *,
    study: ValidatedStudyInput,
    statistics: tuple[ContrastStatistics, ...],
    classification: ScientificClassification,
    analysis_commit: str,
    paired_effects_bytes: bytes,
) -> AnalysisArtifact:
    require_git_sha("analysis_commit", analysis_commit)
    if tuple(item.spec for item in statistics) != REGISTERED_CONTRASTS:
        raise ContractValidationError("analysis contrasts are missing or out of order")
    if classification.synthetic_fixture != study.final_counts.synthetic_fixture:
        raise ContractValidationError("analysis synthetic provenance disagrees")
    if serialize_paired_effects_csv(statistics) != paired_effects_bytes:
        raise ContractValidationError("paired-effects bytes differ from statistics")
    payload = {
        "analysis_implementation": {
            "source_commit": analysis_commit,
            "version": ANALYSIS_IMPLEMENTATION_VERSION,
        },
        "classification": _classification_payload(classification),
        "contract_version": CONTRACT_VERSION,
        "contrast_order": [spec.name for spec in REGISTERED_CONTRASTS],
        "contrasts": [_contrast_payload(item) for item in statistics],
        "correctness_evidence": [
            {
                "artifact_sha256": item.artifact_sha256,
                "gate": item.gate,
                "state": item.state.value,
            }
            for item in study.correctness_evidence.gates
        ],
        "exact_integer_count_table": [
            {
                "arm": row.arm,
                "counts": [
                    {"correct_count": count, "domain": domain}
                    for domain, count in row.counts
                ],
                "paired_run_seed": row.paired_run_seed,
            }
            for row in study.final_counts.rows
        ],
        "input": {
            "dataset_manifest_sha256": study.dataset_manifest_sha256,
            "execution_authorization_sha256": (
                study.execution_authorization_sha256
            ),
            "experiment_commit": study.experiment_commit,
            "result_manifest_sha256": study.result_manifest_sha256,
            "study_id": study.study_id,
        },
        "paired_effects_sha256": sha256_hex(paired_effects_bytes),
        "schema": ANALYSIS_SCHEMA,
        "seed_order": list(REGISTERED_PAIRED_RUN_SEEDS),
        "synthetic_fixture": study.final_counts.synthetic_fixture,
    }
    return AnalysisArtifact(payload, sha256_hex(canonical_json_bytes(payload)))


def build_registered_analysis(
    *, study: ValidatedStudyInput, analysis_commit: str
) -> AnalysisOutputs:
    """Run only the frozen WP5 analysis over already validated inputs."""

    statistics = analyze_paired_counts(study.final_counts)
    classification = classify_registered_study(
        statistics,
        counts=study.final_counts,
        correctness_evidence=study.correctness_evidence,
    )
    paired_effects = serialize_paired_effects_csv(statistics)
    summary = build_analysis_artifact(
        study=study,
        statistics=statistics,
        classification=classification,
        analysis_commit=analysis_commit,
        paired_effects_bytes=paired_effects,
    )
    return AnalysisOutputs(paired_effects, summary)


def _require_fraction(name: str, value: object) -> Fraction:
    item = require_exact_keys(name, value, {"denominator", "numerator"})
    numerator = item["numerator"]
    denominator = item["denominator"]
    if (
        isinstance(numerator, bool)
        or not isinstance(numerator, int)
        or isinstance(denominator, bool)
        or not isinstance(denominator, int)
        or denominator <= 0
    ):
        raise ContractValidationError(f"{name} is not an exact fraction")
    value_fraction = Fraction(numerator, denominator)
    if (value_fraction.numerator, value_fraction.denominator) != (
        numerator,
        denominator,
    ):
        raise ContractValidationError(f"{name} fraction is not reduced")
    return value_fraction


def _validate_analysis_payload(payload: object) -> None:
    item = require_exact_keys("analysis payload", payload, _PAYLOAD_KEYS)
    if item["schema"] != ANALYSIS_SCHEMA or item["contract_version"] != CONTRACT_VERSION:
        raise ContractValidationError("analysis schema/contract version mismatch")
    if not isinstance(item["synthetic_fixture"], bool):
        raise ContractValidationError("analysis synthetic_fixture must be boolean")
    implementation = require_exact_keys(
        "analysis implementation",
        item["analysis_implementation"],
        {"source_commit", "version"},
    )
    require_git_sha("analysis source commit", implementation["source_commit"])
    if implementation["version"] != ANALYSIS_IMPLEMENTATION_VERSION:
        raise ContractValidationError("analysis implementation version mismatch")
    input_value = require_exact_keys(
        "analysis input",
        item["input"],
        {
            "dataset_manifest_sha256",
            "execution_authorization_sha256",
            "experiment_commit",
            "result_manifest_sha256",
            "study_id",
        },
    )
    for key in (
        "dataset_manifest_sha256",
        "execution_authorization_sha256",
        "result_manifest_sha256",
    ):
        require_sha256(key, input_value[key])
    require_git_sha("experiment_commit", input_value["experiment_commit"])
    if not isinstance(input_value["study_id"], str) or not input_value[
        "study_id"
    ].startswith("g0-mreh-iso/study-v1/"):
        raise ContractValidationError("analysis study ID is invalid")
    expected_study_id = build_study_id(
        dataset_manifest_sha256=input_value["dataset_manifest_sha256"],
        execution_authorization_sha256=input_value[
            "execution_authorization_sha256"
        ],
        experiment_commit=input_value["experiment_commit"],
    )
    if input_value["study_id"] != expected_study_id:
        raise ContractValidationError(
            "analysis study identity does not match dataset/authorization/commit provenance"
        )
    require_sha256("paired_effects_sha256", item["paired_effects_sha256"])
    if item["seed_order"] != list(REGISTERED_PAIRED_RUN_SEEDS) or item[
        "contrast_order"
    ] != [spec.name for spec in REGISTERED_CONTRASTS]:
        raise ContractValidationError("analysis seed/contrast order mismatch")

    table = item["exact_integer_count_table"]
    if not isinstance(table, list) or len(table) != 30:
        raise ContractValidationError("analysis count table must contain 30 runs")
    expected_keys = tuple(
        (seed, arm)
        for seed in REGISTERED_PAIRED_RUN_SEEDS
        for arm in REGISTERED_ARMS
    )
    actual_keys = []
    count_rows = []
    for row in table:
        row_value = require_exact_keys(
            "analysis count row", row, {"arm", "counts", "paired_run_seed"}
        )
        actual_keys.append((row_value["paired_run_seed"], row_value["arm"]))
        counts = row_value["counts"]
        if not isinstance(counts, list) or len(counts) != 4:
            raise ContractValidationError("analysis count row domain count mismatch")
        domains = []
        for count_row in counts:
            count_value = require_exact_keys(
                "analysis domain count", count_row, {"correct_count", "domain"}
            )
            domains.append(count_value["domain"])
            count = count_value["correct_count"]
            if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 512:
                raise ContractValidationError("analysis correct count is invalid")
        if tuple(domains) != REGISTERED_EVALUATION_DOMAINS:
            raise ContractValidationError("analysis count domains are out of order")
        count_rows.append(
            FinalRunCounts(
                row_value["paired_run_seed"],
                row_value["arm"],
                tuple(
                    (count_row["domain"], count_row["correct_count"])
                    for count_row in counts
                ),
            )
        )
    if tuple(actual_keys) != expected_keys:
        raise ContractValidationError("analysis count rows are out of order")

    evidence = item["correctness_evidence"]
    if not isinstance(evidence, list) or [row.get("gate") for row in evidence] != list(
        CORRECTNESS_GATES
    ):
        raise ContractValidationError("analysis correctness evidence is incomplete")
    evidence_rows = []
    for row in evidence:
        value = require_exact_keys(
            "analysis correctness evidence",
            row,
            {"artifact_sha256", "gate", "state"},
        )
        if value["state"] not in {"pass", "fail", "missing"}:
            raise ContractValidationError("analysis correctness state is invalid")
        if value["state"] == "missing":
            if value["artifact_sha256"] is not None:
                raise ContractValidationError("missing evidence cannot have a digest")
        else:
            require_sha256("correctness evidence digest", value["artifact_sha256"])
        evidence_rows.append(
            GateEvidence(
                value["gate"],
                EvidenceState(value["state"]),
                value["artifact_sha256"],
            )
        )

    contrasts = item["contrasts"]
    if not isinstance(contrasts, list) or len(contrasts) != 4:
        raise ContractValidationError("analysis contrasts must contain four entries")
    for expected, row in zip(REGISTERED_CONTRASTS, contrasts, strict=True):
        value = require_exact_keys(
            "analysis contrast",
            row,
            {
                "bootstrap",
                "control_arm",
                "difference_counts",
                "difference_proportions_hex",
                "domain",
                "holm_adjusted_p",
                "mean_hex",
                "median_hex",
                "name",
                "sample_standard_deviation_hex",
                "sign_flip",
            },
        )
        if (value["name"], value["control_arm"], value["domain"]) != (
            expected.name,
            expected.control_arm,
            expected.domain,
        ):
            raise ContractValidationError("analysis contrast identity/order mismatch")
        counts = value["difference_counts"]
        proportions = value["difference_proportions_hex"]
        if not isinstance(counts, list) or not isinstance(proportions, list) or len(counts) != 10 or len(proportions) != 10:
            raise ContractValidationError("analysis paired-difference count mismatch")
        for count, proportion_hex in zip(counts, proportions, strict=True):
            if isinstance(count, bool) or not isinstance(count, int):
                raise ContractValidationError("analysis difference count is invalid")
            if parse_float64_hex("difference proportion", proportion_hex) != count / 512:
                raise ContractValidationError("analysis difference proportion mismatch")
        for key in ("mean_hex", "median_hex", "sample_standard_deviation_hex"):
            parse_float64_hex(key, value[key])
        bootstrap = require_exact_keys(
            "analysis bootstrap",
            value["bootstrap"],
            {"first_row", "lower_hex", "matrix_sha256", "upper_hex"},
        )
        require_sha256("bootstrap matrix digest", bootstrap["matrix_sha256"])
        if not isinstance(bootstrap["first_row"], list) or len(bootstrap["first_row"]) != 10:
            raise ContractValidationError("analysis bootstrap first row is invalid")
        parse_float64_hex("bootstrap lower", bootstrap["lower_hex"])
        parse_float64_hex("bootstrap upper", bootstrap["upper_hex"])
        sign_flip = require_exact_keys(
            "analysis sign flip",
            value["sign_flip"],
            {"p_value", "qualifying_assignments", "total_assignments"},
        )
        if sign_flip["total_assignments"] != 1024 or not 0 <= sign_flip[
            "qualifying_assignments"
        ] <= 1024:
            raise ContractValidationError("analysis sign-flip counts are invalid")
        if _require_fraction("sign-flip p-value", sign_flip["p_value"]) != Fraction(
            sign_flip["qualifying_assignments"], 1024
        ):
            raise ContractValidationError("analysis sign-flip p-value mismatch")
        adjusted = _require_fraction("Holm-adjusted p-value", value["holm_adjusted_p"])
        if not 0 <= adjusted <= 1:
            raise ContractValidationError("analysis adjusted p-value is invalid")

    classification = require_exact_keys(
        "analysis classification",
        item["classification"],
        {"contrast_labels", "interpretability", "overall"},
    )
    if classification["overall"] not in {
        value.value for value in OverallClassification
    }:
        raise ContractValidationError("analysis overall classification is invalid")
    interpretation = classification["interpretability"]
    if interpretation is not None:
        interpretation_value = require_exact_keys(
            "analysis interpretability",
            interpretation,
            {"failing_seeds", "passed"},
        )
        if not isinstance(interpretation_value["passed"], bool):
            raise ContractValidationError("analysis interpretability pass is invalid")
        failing = interpretation_value["failing_seeds"]
        if not isinstance(failing, list) or failing != sorted(set(failing)) or any(
            seed not in REGISTERED_PAIRED_RUN_SEEDS for seed in failing
        ):
            raise ContractValidationError("analysis failing-seed list is invalid")
    labels = classification["contrast_labels"]
    if not isinstance(labels, list) or [row.get("name") for row in labels] != [
        spec.name for spec in REGISTERED_CONTRASTS
    ]:
        raise ContractValidationError("analysis contrast classifications are invalid")
    for row in labels:
        label = require_exact_keys(
            "analysis contrast classification",
            row,
            {
                "evidence_against_ten_point_benefit",
                "evidence_of_harm",
                "name",
            },
        )
        if not isinstance(label["evidence_against_ten_point_benefit"], bool) or not isinstance(
            label["evidence_of_harm"], bool
        ):
            raise ContractValidationError("analysis contrast label flags are invalid")

    count_table = FinalCountTable(
        tuple(count_rows), synthetic_fixture=item["synthetic_fixture"]
    )
    correctness = CorrectnessEvidence(
        tuple(evidence_rows), synthetic_fixture=item["synthetic_fixture"]
    )

    expected_statistics = analyze_paired_counts(count_table)
    expected_contrasts = [_contrast_payload(value) for value in expected_statistics]
    if item["contrasts"] != expected_contrasts:
        raise ContractValidationError(
            "analysis statistics do not reconstruct from integer counts"
        )
    expected_classification = classify_registered_study(
        expected_statistics,
        counts=count_table,
        correctness_evidence=correctness,
    )
    if item["classification"] != _classification_payload(expected_classification):
        raise ContractValidationError(
            "analysis classification does not reconstruct from registered gates"
        )
    expected_paired_effects = serialize_paired_effects_csv(expected_statistics)
    if item["paired_effects_sha256"] != sha256_hex(expected_paired_effects):
        raise ContractValidationError(
            "paired-effects digest does not reconstruct from integer counts"
        )


def serialize_analysis_artifact(artifact: AnalysisArtifact) -> bytes:
    artifact.__post_init__()
    return canonical_json_line(artifact.envelope())


def deserialize_analysis_artifact(data: bytes) -> AnalysisArtifact:
    envelope = require_exact_keys(
        "analysis envelope",
        decode_canonical_json_line(data, name="analysis summary"),
        _ENVELOPE_KEYS,
    )
    artifact = AnalysisArtifact(
        payload=envelope["payload"], analysis_sha256=envelope["analysis_sha256"]
    )
    if serialize_analysis_artifact(artifact) != data:
        raise ContractValidationError("analysis summary bytes are not canonical")
    return artifact


__all__ = [
    "ANALYSIS_SCHEMA",
    "AnalysisArtifact",
    "AnalysisOutputs",
    "PAIRED_EFFECTS_SCHEMA",
    "build_analysis_artifact",
    "build_registered_analysis",
    "deserialize_analysis_artifact",
    "deserialize_paired_effects_csv",
    "serialize_analysis_artifact",
    "serialize_paired_effects_csv",
]
