"""Nested Predictive State Architecture research package."""

from npsa.core.dendrite import DendriticOperator
from npsa.core.memory import delta_memory_chunkwise, delta_memory_sequential
from npsa.core.scan import parallel_affine_scan, sequential_affine_scan

__all__ = [
    "DendriticOperator",
    "delta_memory_chunkwise",
    "delta_memory_sequential",
    "parallel_affine_scan",
    "sequential_affine_scan",
]

__version__ = "0.1.0"
