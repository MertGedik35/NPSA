"""Opt-in dense linear MREH verification batching; reference math unchanged.

Single-threaded diagnostic scope, no concurrent mutation or custom hooks.
All original graph finite predicates are retained and checked before the
energy derivative; all update predicates before the next synchronous round.
"""
from contextlib import contextmanager
from unittest.mock import patch

import torch
from torch import nn
from npsa.mreh.graph import DenseMREHGraph
from npsa.mreh.reference import DenseMREHReference, group_soft_threshold

_ORIGINAL_FORWARD = DenseMREHReference.forward
_ORIGINAL_FINITE = DenseMREHGraph._require_finite

def _eligible(self, initial, cues):
    graph = self.graph
    if (type(self) is not DenseMREHReference or type(graph) is not DenseMREHGraph
            or not self.create_graph or not torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled()
            or torch.is_autocast_enabled("cpu")
            or type(initial) is not dict or type(cues) is not dict
            or any(getattr(nn.modules.module, name, {}) for name in
                   ("_global_forward_hooks", "_global_forward_pre_hooks",
                    "_global_backward_hooks", "_global_backward_pre_hooks"))
            or not initial or set(initial) != set(graph.node_order)
            or not set(cues).issubset(graph.observed_node_order)
            or any(type(m) is not nn.Linear for m in
                   (*graph.observation_maps.values(), *graph.edge_predictors))
            or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                   or m._backward_pre_hooks for m in self.modules())):
        return False
    values = (*initial.values(), *cues.values())
    ref = values[0]
    if not all(type(t) is torch.Tensor and t.layout == torch.strided
               and not t.is_conj() and not t.is_neg() and not t.is_inference()
               and t.dtype in (torch.float32, torch.float64)
               and t.dtype == ref.dtype and t.device == ref.device
               and t.ndim >= 1 and t.shape[:-1] == ref.shape[:-1]
               for t in values):
        return False
    return (all(initial[n.name].shape[-1] == n.state_dim for n in graph.nodes)
            and all(t.shape[-1] == graph.node_spec(n).cue_dim for n,t in cues.items()))

def _flush(pending):
    if not pending:
        return
    # One exact isfinite reduction and host decision, not an approximate norm.
    with torch.no_grad():
        packed = torch.cat([t.detach().reshape(-1) for _,t in pending])
        ok = bool(torch.isfinite(packed).all())
    if not ok:
        for name, value in pending:
            _ORIGINAL_FINITE(name, value)
    pending.clear()

def batched_forward(self, initial_states, cues, *, return_trajectory=False):
    if not _eligible(self, initial_states, cues):
        return _ORIGINAL_FORWARD(self, initial_states, cues,
                                 return_trajectory=return_trajectory)
    graph = self.graph
    pending = []
    def collect(name, tensor):
        pending.append((name, tensor))
    try:
        with patch.object(DenseMREHGraph, "_require_finite", staticmethod(collect)):
            graph.validate_states(initial_states)
            reference = initial_states[graph.node_order[0]]
            graph.validate_cues(cues, tuple(reference.shape[:-1]), reference)
            _flush(pending)
            baseline = {n: initial_states[n] for n in graph.node_order}
            delta = {n: torch.zeros_like(baseline[n]) for n in graph.node_order}
            trajectory = [dict(baseline)]
            for _ in range(self.rounds):
                states = {}
                for name in graph.node_order:
                    state = baseline[name] + delta[name]
                    if not state.requires_grad:
                        state.requires_grad_(True)
                    states[name] = state
                smooth_energy = graph.smooth_energy(states, cues)
                _flush(pending)
                state_tuple = tuple(states[n] for n in graph.node_order)
                raw_gradients = (torch.autograd.grad(smooth_energy, state_tuple,
                    create_graph=True, allow_unused=True) if smooth_energy.requires_grad
                    else (None,) * len(state_tuple))
                next_delta = {}
                for node, state, grad in zip(graph.nodes, state_tuple, raw_gradients, strict=True):
                    if grad is None:
                        grad = torch.zeros_like(state)
                    candidate = delta[node.name] - self.step_size * grad
                    next_delta[node.name] = group_soft_threshold(candidate,
                        self.step_size * self.sparsity * node.cost)
                    collect(f"MREH update for node {node.name!r}", next_delta[node.name])
                _flush(pending)
                delta = next_delta
                trajectory.append({n: baseline[n] + delta[n] for n in graph.node_order})
        return (trajectory[-1], tuple(trajectory)) if return_trajectory else trajectory[-1]
    except (FloatingPointError, TypeError, ValueError, RuntimeError):
        # Pure linear modules only; recompute on invalid input for the original
        # validation ordering and error messages, including overflow.
        return _ORIGINAL_FORWARD(self, initial_states, cues,
                                 return_trajectory=return_trajectory)

@contextmanager
def mreh_scope():
    with patch.object(DenseMREHReference, "forward", batched_forward):
        yield
