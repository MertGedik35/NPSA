"""Individually switchable composition of previously tested diagnostics.

No reference edits, persistent caches or extra mechanism. Same single-threaded
and fresh-disposable-store restrictions as the constituent scopes apply.
"""
from contextlib import contextmanager, ExitStack
from kia_bulk_integrity_candidate import bulk_scope
from deferred_late_fusion_candidate import deferred_scope
from mreh_batched_finite_candidate import mreh_scope

MODES = ("context", "deferred", "snapshot_deferred", "finite_deferred", "combined")

@contextmanager
def combined_scope(mode):
    if mode not in MODES:
        raise ValueError("unknown combination")
    with ExitStack() as stack:
        stack.enter_context(bulk_scope("snapshot" if mode in ("snapshot_deferred","combined") else "context"))
        if mode != "context":
            stack.enter_context(deferred_scope())
        if mode in ("finite_deferred","combined"):
            stack.enter_context(mreh_scope())
        yield
