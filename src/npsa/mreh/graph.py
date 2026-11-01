"""Dense heterogeneous MREH graph and smooth energy terms.

This module implements the prototype-free smooth energy from MREH v0.3.1
Eqs. ``cue`` and ``rel``.  It intentionally contains no screening, routing,
asynchronous update, persistent store, or NPSA-stream integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class NodeSpec:
    """Shape and scalar coefficients for one heterogeneous graph node."""

    name: str
    state_dim: int
    cue_dim: int | None = None
    sigma: float = 1.0
    cost: float = 1.0
    level: int = 0

    def __post_init__(self) -> None:
        if not self.name or "." in self.name:
            raise ValueError("node names must be non-empty and cannot contain '.'")
        if self.state_dim <= 0:
            raise ValueError("state_dim must be positive")
        if self.cue_dim is not None and self.cue_dim <= 0:
            raise ValueError("cue_dim must be positive when provided")
        if not torch.isfinite(torch.tensor(self.sigma)) or self.sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        if not torch.isfinite(torch.tensor(self.cost)) or self.cost <= 0:
            raise ValueError("cost must be finite and positive")
        if self.level < 0:
            raise ValueError("level must be nonnegative")


@dataclass(frozen=True)
class EdgeSpec:
    """A directed relational prediction factor ``source -> target``."""

    source: str
    target: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.source or not self.target:
            raise ValueError("edge endpoints must be non-empty")
        if not torch.isfinite(torch.tensor(self.weight)) or self.weight < 0:
            raise ValueError("edge weight must be finite and nonnegative")


class EnergyTerms(NamedTuple):
    """Per-leading-index prototype-free energy components."""

    cue: Tensor
    relation: Tensor

    @property
    def smooth(self) -> Tensor:
        return self.cue + self.relation


class DenseMREHGraph(nn.Module):
    """Finite full-evaluation graph for the dense MREH reference.

    ``observation_maps`` contains ``C_v`` for every node whose ``cue_dim`` is
    declared. ``edge_predictors`` is in exactly the same order as ``edges`` and
    contains ``F_uv``.  The supplied node order is preserved and is the only
    order used for concatenated graph outputs.
    """

    def __init__(
        self,
        nodes: Sequence[NodeSpec],
        edges: Sequence[EdgeSpec],
        observation_maps: Mapping[str, nn.Module],
        edge_predictors: Sequence[nn.Module],
    ) -> None:
        super().__init__()
        if not nodes:
            raise ValueError("the graph must contain at least one node")
        names = [node.name for node in nodes]
        if len(set(names)) != len(names):
            raise ValueError("node names must be unique")

        self.nodes = tuple(nodes)
        self.edges = tuple(edges)
        self.node_order = tuple(names)
        self._node_by_name = {node.name: node for node in nodes}

        expected_observed = {node.name for node in nodes if node.cue_dim is not None}
        if set(observation_maps) != expected_observed:
            raise ValueError(
                "observation_maps keys must exactly match nodes with cue_dim"
            )
        if len(edge_predictors) != len(edges):
            raise ValueError("one edge predictor is required for every edge")
        for edge in edges:
            if edge.source not in self._node_by_name or edge.target not in self._node_by_name:
                raise ValueError(f"unknown edge endpoint in {edge}")

        self.observation_maps = nn.ModuleDict(dict(observation_maps))
        self.edge_predictors = nn.ModuleList(edge_predictors)

    @property
    def total_state_dim(self) -> int:
        return sum(node.state_dim for node in self.nodes)

    @property
    def observed_node_order(self) -> tuple[str, ...]:
        return tuple(node.name for node in self.nodes if node.cue_dim is not None)

    def node_spec(self, name: str) -> NodeSpec:
        try:
            return self._node_by_name[name]
        except KeyError as error:
            raise KeyError(f"unknown graph node {name!r}") from error

    def validate_states(self, states: Mapping[str, Tensor]) -> tuple[int, ...]:
        if set(states) != set(self.node_order):
            raise ValueError("states must contain exactly the declared graph nodes")
        leading_shape: tuple[int, ...] | None = None
        reference: Tensor | None = None
        for node in self.nodes:
            tensor = states[node.name]
            self._validate_tensor(f"state[{node.name}]", tensor, node.state_dim)
            if leading_shape is None:
                leading_shape = tuple(tensor.shape[:-1])
                reference = tensor
            elif tuple(tensor.shape[:-1]) != leading_shape:
                raise ValueError("all graph states must have identical leading dimensions")
            elif tensor.dtype != reference.dtype or tensor.device != reference.device:
                raise ValueError("all graph states must share dtype and device")
        assert leading_shape is not None
        return leading_shape

    def validate_cues(
        self,
        cues: Mapping[str, Tensor],
        leading_shape: tuple[int, ...],
        reference: Tensor,
    ) -> None:
        if not set(cues).issubset(set(self.observed_node_order)):
            raise ValueError("cues can only address nodes with declared observation maps")
        for name, cue in cues.items():
            cue_dim = self.node_spec(name).cue_dim
            assert cue_dim is not None
            self._validate_tensor(f"cue[{name}]", cue, cue_dim)
            if tuple(cue.shape[:-1]) != leading_shape:
                raise ValueError("cue and graph-state leading dimensions must match")
            if cue.dtype != reference.dtype or cue.device != reference.device:
                raise ValueError("cues and graph states must share dtype and device")

    def energy_terms(
        self, states: Mapping[str, Tensor], cues: Mapping[str, Tensor]
    ) -> EnergyTerms:
        """Return Eq. ``cue`` and Eq. ``rel`` without reducing leading axes."""

        leading_shape = self.validate_states(states)
        reference = states[self.node_order[0]]
        self.validate_cues(cues, leading_shape, reference)
        cue_energy = torch.zeros(leading_shape, dtype=reference.dtype, device=reference.device)
        relation_energy = torch.zeros_like(cue_energy)

        for name, cue in cues.items():
            node = self.node_spec(name)
            observed = self.observation_maps[name](states[name])
            self._validate_output(f"C[{name}]", observed, cue.shape)
            residual = observed - cue
            cue_energy = cue_energy + residual.square().sum(dim=-1) / (2.0 * node.sigma**2)

        for edge, predictor in zip(self.edges, self.edge_predictors, strict=True):
            predicted = predictor(states[edge.source])
            target = states[edge.target]
            self._validate_output(
                f"F[{edge.source}->{edge.target}]", predicted, target.shape
            )
            residual = target - predicted
            relation_energy = (
                relation_energy + 0.5 * edge.weight * residual.square().sum(dim=-1)
            )

        self._require_finite("cue energy", cue_energy)
        self._require_finite("relation energy", relation_energy)
        return EnergyTerms(cue=cue_energy, relation=relation_energy)

    def smooth_energy(
        self, states: Mapping[str, Tensor], cues: Mapping[str, Tensor]
    ) -> Tensor:
        """Return the scalar batch sum of the prototype-free smooth energy."""

        return self.energy_terms(states, cues).smooth.sum()

    def change_energy(
        self,
        states: Mapping[str, Tensor],
        baselines: Mapping[str, Tensor],
        sparsity: float,
    ) -> Tensor:
        """Return ``lambda * sum_v c_v ||z_v-z_v^0||_2`` as a scalar sum."""

        if not torch.isfinite(torch.tensor(sparsity)) or sparsity < 0:
            raise ValueError("sparsity must be finite and nonnegative")
        state_leading = self.validate_states(states)
        baseline_leading = self.validate_states(baselines)
        if state_leading != baseline_leading:
            raise ValueError("states and baselines must have identical leading dimensions")
        value = states[self.node_order[0]].new_zeros(state_leading)
        for node in self.nodes:
            if (
                states[node.name].dtype != baselines[node.name].dtype
                or states[node.name].device != baselines[node.name].device
            ):
                raise ValueError("states and baselines must share dtype and device")
            value = value + (
                sparsity
                * node.cost
                * torch.linalg.vector_norm(states[node.name] - baselines[node.name], dim=-1)
            )
        self._require_finite("change energy", value)
        return value.sum()

    def total_energy(
        self,
        states: Mapping[str, Tensor],
        cues: Mapping[str, Tensor],
        baselines: Mapping[str, Tensor],
        sparsity: float,
    ) -> Tensor:
        """Return the prototype-free unified objective from Eq. ``total``."""

        return self.smooth_energy(states, cues) + self.change_energy(
            states, baselines, sparsity
        )

    def concatenate(self, states: Mapping[str, Tensor]) -> Tensor:
        """Concatenate states using the declared, never inferred, node order."""

        self.validate_states(states)
        return torch.cat([states[name] for name in self.node_order], dim=-1)

    @staticmethod
    def _validate_tensor(name: str, tensor: Tensor, final_dim: int) -> None:
        if not isinstance(tensor, Tensor) or tensor.ndim < 1 or tensor.shape[-1] != final_dim:
            shape = tuple(tensor.shape) if isinstance(tensor, Tensor) else type(tensor)
            raise ValueError(f"{name} must end in dimension {final_dim}, got {shape}")
        if not tensor.is_floating_point():
            raise TypeError(f"{name} must be floating point")
        DenseMREHGraph._require_finite(name, tensor)

    @staticmethod
    def _validate_output(name: str, tensor: Tensor, expected_shape: torch.Size) -> None:
        if tensor.shape != expected_shape:
            raise ValueError(
                f"{name} returned shape {tuple(tensor.shape)}, expected {tuple(expected_shape)}"
            )
        DenseMREHGraph._require_finite(name, tensor)

    @staticmethod
    def _require_finite(name: str, tensor: Tensor) -> None:
        if not bool(torch.isfinite(tensor).all()):
            raise FloatingPointError(f"{name} contains a non-finite value")
