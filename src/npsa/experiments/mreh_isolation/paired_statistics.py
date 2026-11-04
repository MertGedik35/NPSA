"""Integer-exact and float64-frozen WP5 paired statistical reference."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import itertools
from typing import Iterable, Sequence

import numpy as np

from .analysis_schema import (
    ContrastStatistics,
    FinalCountTable,
    REGISTERED_CONTRASTS,
    SignFlipResult,
)
from .schema import ContractValidationError, REGISTERED_PAIRED_RUN_SEEDS


BOOTSTRAP_SEED = 314159
BOOTSTRAP_SHAPE = (10000, 10)
BOOTSTRAP_BYTE_COUNT = 800_000
BOOTSTRAP_FIRST_ROWS = (
    (8, 9, 9, 3, 2, 6, 6, 8, 4, 1),
    (4, 4, 9, 7, 4, 9, 0, 8, 1, 0),
    (5, 1, 6, 8, 8, 1, 7, 0, 0, 0),
    (0, 1, 0, 7, 9, 1, 7, 2, 5, 7),
)
BOOTSTRAP_SHA256 = (
    "dae4b3852d2ee6a7c39fe9f1b59596f9f3be84af1c6b42cbcef2fb3d175539d5",
    "5f763bb5acfe8655d8e1281f1ba53ef9d1c5d758f4af06f254328aa0bda2aabf",
    "376197661cbca4a4ecc29a58f5727f64a7893ece05b060926bafac4c2bf306a2",
    "86905cb76fe3dee74c42ee62a1da2fd677bef48d91e37c5fd90632c44e9e5b7a",
)


@dataclass(frozen=True)
class BootstrapReference:
    contrast_index: int
    indices: np.ndarray
    matrix_sha256: str

    @property
    def first_row(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.indices[0])


def _matrix_bytes(indices: np.ndarray) -> bytes:
    value = np.asarray(indices, dtype="<i8", order="C").tobytes(order="C")
    if len(value) != BOOTSTRAP_BYTE_COUNT:
        raise ContractValidationError("bootstrap matrix byte count mismatch")
    return value


def validate_bootstrap_reference(
    contrast_index: int, indices: np.ndarray
) -> BootstrapReference:
    if isinstance(contrast_index, bool) or not isinstance(contrast_index, int):
        raise ContractValidationError("bootstrap contrast index must be an integer")
    if not 0 <= contrast_index < len(REGISTERED_CONTRASTS):
        raise ContractValidationError("bootstrap contrast index is out of range")
    if not isinstance(indices, np.ndarray):
        raise ContractValidationError("bootstrap indices must be a NumPy array")
    if indices.shape != BOOTSTRAP_SHAPE or indices.dtype != np.dtype(np.int64):
        raise ContractValidationError(
            "bootstrap matrix must have shape (10000, 10) and dtype int64"
        )
    if bool(np.any(indices < 0)) or bool(np.any(indices >= 10)):
        raise ContractValidationError("bootstrap indices must be in 0..9")
    digest = hashlib.sha256(_matrix_bytes(indices)).hexdigest()
    if digest != BOOTSTRAP_SHA256[contrast_index]:
        raise ContractValidationError("bootstrap matrix SHA-256 mismatch")
    first_row = tuple(int(value) for value in indices[0])
    if first_row != BOOTSTRAP_FIRST_ROWS[contrast_index]:
        raise ContractValidationError("bootstrap matrix first row mismatch")
    frozen = np.array(indices, dtype=np.int64, order="C", copy=True)
    frozen.flags.writeable = False
    return BootstrapReference(contrast_index, frozen, digest)


def registered_bootstrap_references() -> tuple[BootstrapReference, ...]:
    """Generate the four registered matrices with one sequential RNG."""

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    references = []
    for contrast_index in range(len(REGISTERED_CONTRASTS)):
        indices = rng.integers(
            0,
            10,
            size=BOOTSTRAP_SHAPE,
            dtype=np.int64,
            endpoint=False,
        )
        references.append(validate_bootstrap_reference(contrast_index, indices))
    return tuple(references)


def descriptive_sample_standard_deviation(
    paired_differences: Sequence[float],
) -> float:
    values = np.asarray(paired_differences, dtype=np.float64)
    if values.shape != (10,) or not bool(np.all(np.isfinite(values))):
        raise ContractValidationError(
            "descriptive standard deviation requires ten finite paired differences"
        )
    return float(np.std(values, ddof=1, dtype=np.float64))


def _canonical_sign_assignments() -> tuple[tuple[int, ...], ...]:
    return tuple(itertools.product((-1, 1), repeat=10))


def exact_sign_flip(
    difference_counts: Sequence[int],
    *,
    assignments: Iterable[Sequence[int]] | None = None,
) -> SignFlipResult:
    counts = tuple(difference_counts)
    if len(counts) != 10 or any(
        isinstance(value, bool) or not isinstance(value, int) for value in counts
    ):
        raise ContractValidationError(
            "sign-flip test requires ten integer paired-count differences"
        )
    canonical = _canonical_sign_assignments()
    if assignments is None:
        signs = canonical
    else:
        signs = tuple(tuple(item) for item in assignments)
        if len(signs) != 1024 or len(set(signs)) != 1024 or set(signs) != set(canonical):
            raise ContractValidationError(
                "sign-flip assignments must contain every unique 10-sign vector"
            )
    observed = abs(sum(counts))
    qualifying = sum(
        abs(sum(sign * value for sign, value in zip(vector, counts, strict=True)))
        >= observed
        for vector in signs
    )
    return SignFlipResult(int(qualifying))


def holm_adjust_exact(raw_p_values: Sequence[Fraction]) -> tuple[Fraction, ...]:
    if len(raw_p_values) != 4:
        raise ContractValidationError("Holm correction requires exactly four p-values")
    values = tuple(Fraction(value) for value in raw_p_values)
    if any(value < 0 or value > 1 for value in values):
        raise ContractValidationError("Holm p-values must be in [0, 1]")
    order = sorted(range(4), key=lambda index: (values[index], index))
    adjusted = [Fraction(0) for _ in values]
    running = Fraction(0)
    for rank, index in enumerate(order, start=1):
        candidate = min(Fraction(1), Fraction(5 - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return tuple(adjusted)


def analyze_paired_counts(
    counts: FinalCountTable,
) -> tuple[ContrastStatistics, ...]:
    """Compute all four registered contrasts in the only permitted order."""

    references = registered_bootstrap_references()
    preliminary: list[ContrastStatistics] = []
    for spec, reference in zip(REGISTERED_CONTRASTS, references, strict=True):
        differences = tuple(
            counts.count(seed, "A", spec.domain)
            - counts.count(seed, spec.control_arm, spec.domain)
            for seed in REGISTERED_PAIRED_RUN_SEEDS
        )
        proportions = np.asarray(differences, dtype=np.float64) / np.float64(512)
        bootstrap_means = np.mean(
            proportions[reference.indices], axis=1, dtype=np.float64
        )
        interval = np.percentile(
            bootstrap_means,
            np.asarray((2.5, 97.5), dtype=np.float64),
            method="linear",
        )
        preliminary.append(
            ContrastStatistics(
                spec=spec,
                difference_counts=differences,
                difference_proportions=tuple(float(value) for value in proportions),
                mean=float(np.mean(proportions, dtype=np.float64)),
                median=float(np.median(proportions)),
                sample_standard_deviation=descriptive_sample_standard_deviation(
                    proportions
                ),
                bootstrap_lower=float(interval[0]),
                bootstrap_upper=float(interval[1]),
                bootstrap_matrix_sha256=reference.matrix_sha256,
                bootstrap_first_row=reference.first_row,
                sign_flip=exact_sign_flip(differences),
            )
        )
    adjusted = holm_adjust_exact(
        tuple(item.sign_flip.p_value for item in preliminary)
    )
    return tuple(
        replace(item, holm_adjusted_p=value)
        for item, value in zip(preliminary, adjusted, strict=True)
    )


__all__ = [
    "BOOTSTRAP_BYTE_COUNT",
    "BOOTSTRAP_FIRST_ROWS",
    "BOOTSTRAP_SEED",
    "BOOTSTRAP_SHA256",
    "BOOTSTRAP_SHAPE",
    "BootstrapReference",
    "analyze_paired_counts",
    "descriptive_sample_standard_deviation",
    "exact_sign_flip",
    "holm_adjust_exact",
    "registered_bootstrap_references",
    "validate_bootstrap_reference",
]
