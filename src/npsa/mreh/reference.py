"""Synchronous finite-round proximal-gradient MREH reference."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from npsa.mreh.graph import DenseMREHGraph


def group_soft_threshold(value: Tensor, threshold: float | Tensor) -> Tensor:
    """Apply the node-wise group proximal map from MREH v0.3.1 Eq. ``prox``.

    The final tensor axis is one node group.  Zero input maps to exact zero
    without division by zero.  A zero threshold is the identity, including at
    zero, which makes the ``lambda=0`` control exact rather than approximate.
    """

    if isinstance(threshold, Tensor):
        if not bool(torch.isfinite(threshold).all()) or bool((threshold < 0).any()):
            raise ValueError("threshold must be finite and nonnegative")
        if threshold.numel() == 1 and float(threshold.detach()) == 0.0:
            return value
    else:
        if not torch.isfinite(torch.tensor(threshold)) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        if threshold == 0:
            return value

    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    scale = torch.clamp(1.0 - torch.as_tensor(threshold, dtype=value.dtype, device=value.device) / safe_norm, min=0.0)
    scale = torch.where(norm > 0, scale, torch.zeros_like(scale))
    return scale * value


class DenseMREHReference(nn.Module):
    """Evaluate every graph term for a fixed number of synchronous rounds.

    Gradients of the smooth energy are obtained with ``torch.autograd.grad``.
    ``create_graph=True`` is the default and is required for the documented
    training path through the unrolled gradient computations.  Setting it to
    false is an explicit inference-only memory tradeoff: it detaches those
    gradient values and therefore changes parameter-training derivatives.
    """

    def __init__(
        self,
        graph: DenseMREHGraph,
        *,
        rounds: int,
        step_size: float,
        sparsity: float,
        create_graph: bool = True,
    ) -> None:
        super().__init__()
        if rounds < 1:
            raise ValueError("rounds must be at least one")
        if not torch.isfinite(torch.tensor(step_size)) or step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        if not torch.isfinite(torch.tensor(sparsity)) or sparsity < 0:
            raise ValueError("sparsity must be finite and nonnegative")
        self.graph = graph
        self.rounds = rounds
        self.step_size = float(step_size)
        self.sparsity = float(sparsity)
        self.create_graph = create_graph

    def forward(
        self,
        initial_states: Mapping[str, Tensor],
        cues: Mapping[str, Tensor],
        *,
        return_trajectory: bool = False,
    ) -> dict[str, Tensor] | tuple[dict[str, Tensor], tuple[dict[str, Tensor], ...]]:
        """Run Eqs. ``ystep``--``recover`` from ``delta^(0)=0``.

        All gradients in a round come from one common state mapping before any
        node is updated, so the implementation is synchronous (Jacobi-style).
        """

        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "DenseMREHReference does not support torch.inference_mode(); "
                "use torch.no_grad() for inference because each round requires "
                "an internal energy derivative"
            )

        self.graph.validate_states(initial_states)
        reference = initial_states[self.graph.node_order[0]]
        self.graph.validate_cues(cues, tuple(reference.shape[:-1]), reference)
        baseline = {name: initial_states[name] for name in self.graph.node_order}
        delta = {name: torch.zeros_like(baseline[name]) for name in self.graph.node_order}
        trajectory: list[dict[str, Tensor]] = [dict(baseline)]

        for _ in range(self.rounds):
            with torch.enable_grad():
                states: dict[str, Tensor] = {}
                for name in self.graph.node_order:
                    state = baseline[name] + delta[name]
                    if not state.requires_grad:
                        state.requires_grad_(True)
                    states[name] = state

                smooth_energy = self.graph.smooth_energy(states, cues)
                state_tuple = tuple(states[name] for name in self.graph.node_order)
                if smooth_energy.requires_grad:
                    raw_gradients = torch.autograd.grad(
                        smooth_energy,
                        state_tuple,
                        create_graph=self.create_graph,
                        allow_unused=True,
                    )
                else:
                    raw_gradients = (None,) * len(state_tuple)

            next_delta: dict[str, Tensor] = {}
            for node, state, gradient in zip(
                self.graph.nodes, state_tuple, raw_gradients, strict=True
            ):
                if gradient is None:
                    gradient = torch.zeros_like(state)
                candidate = delta[node.name] - self.step_size * gradient
                next_delta[node.name] = group_soft_threshold(
                    candidate, self.step_size * self.sparsity * node.cost
                )
                if not bool(torch.isfinite(next_delta[node.name]).all()):
                    raise FloatingPointError(
                        f"MREH update for node {node.name!r} became non-finite"
                    )

            delta = next_delta
            trajectory.append(
                {name: baseline[name] + delta[name] for name in self.graph.node_order}
            )

        result = trajectory[-1]
        if return_trajectory:
            return result, tuple(trajectory)
        return result
