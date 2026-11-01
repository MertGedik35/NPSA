"""Nested Predictive State Architecture research package."""

from npsa.core.dendrite import DendriticOperator
from npsa.core.memory import delta_memory_chunkwise, delta_memory_sequential
from npsa.core.scan import parallel_affine_scan, sequential_affine_scan
from npsa.kia import KIAReference, SessionStore, run_kia_session
from npsa.model import IntegratedConfig, IntegratedNPSA
from npsa.mreh import DenseMREHGraph, DenseMREHReference

__all__ = [
    "DendriticOperator",
    "DenseMREHGraph",
    "DenseMREHReference",
    "KIAReference",
    "IntegratedConfig",
    "IntegratedNPSA",
    "SessionStore",
    "delta_memory_chunkwise",
    "delta_memory_sequential",
    "parallel_affine_scan",
    "run_kia_session",
    "sequential_affine_scan",
]

__version__ = "0.1.0"
