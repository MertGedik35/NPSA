"""Scoped diagnostic using already implemented associative reference operators.

The scientific recurrence is unchanged; FP summation/multiplication order may
differ. This is not an efficient WY implementation or a fused CUDA kernel.
Never modifies the frozen reference or persists an altered state.
"""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch

from npsa.core.memory import delta_memory_chunkwise
from npsa.core.scan import parallel_affine_scan
from npsa.model import stage
from kia_vector_read_candidate import vector_scope


def delta_associative(initial_memory, keys, values, beta, queries=None):
    # One associative prefix per already-causal routing block. No change to
    # absolute block boundaries or read-before-write; no future keys visible.
    return delta_memory_chunkwise(initial_memory, keys, values, beta, queries,
                                  chunk_size=keys.shape[-2])


@contextmanager
def recurrence_scope(mode="both"):
    """Compare on top of the strongest measured context candidate."""
    if mode not in ("context", "delta", "scan", "both"):
        raise ValueError("unknown recurrence mode")
    with vector_scope(mode="context"), ExitStack() as stack:
        if mode in ("delta", "both"):
            stack.enter_context(patch.object(stage, "delta_memory_sequential", delta_associative))
        if mode in ("scan", "both"):
            stack.enter_context(patch.object(stage, "sequential_affine_scan", parallel_affine_scan))
        yield
