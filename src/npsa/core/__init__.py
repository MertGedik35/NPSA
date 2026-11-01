"""G0-Core numerical operators."""

from npsa.core.dendrite import DendriticOperator
from npsa.core.memory import (
    associative_delta_prefix,
    delta_affine_maps,
    delta_memory_chunkwise,
    delta_memory_sequential,
)
from npsa.core.scan import (
    apply_affine,
    associative_prefix,
    compose_affine,
    parallel_affine_scan,
    sequential_affine_scan,
    structured_affine_maps,
)

__all__ = [
    "DendriticOperator",
    "apply_affine",
    "associative_delta_prefix",
    "associative_prefix",
    "compose_affine",
    "delta_affine_maps",
    "delta_memory_chunkwise",
    "delta_memory_sequential",
    "parallel_affine_scan",
    "sequential_affine_scan",
    "structured_affine_maps",
]
