"""Minimal causal, isolated MREH trainability harness from research Section 4."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from npsa.mreh.reference import DenseMREHReference


class CausalPrefixEncoder(nn.Module):
    """A deliberately small causal embedding encoder for the isolated harness."""

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if vocab_size <= 1 or hidden_dim <= 0:
            raise ValueError("vocab_size must exceed one and hidden_dim must be positive")
        self.embedding = nn.Embedding(
            vocab_size, hidden_dim, dtype=dtype, device=device
        )

    def forward(self, token_ids: Tensor) -> Tensor:
        if token_ids.ndim != 2 or token_ids.shape[1] < 1:
            raise ValueError("token_ids must have shape (batch, time) with time >= 1")
        if token_ids.dtype != torch.long:
            raise TypeError("token_ids must use torch.long")
        embedded = self.embedding(token_ids)
        counts = torch.arange(
            1,
            token_ids.shape[1] + 1,
            dtype=embedded.dtype,
            device=embedded.device,
        ).view(1, -1, 1)
        return embedded.cumsum(dim=1) / counts


class StandaloneMREHModel(nn.Module):
    """Causal feature projections, dense MREH rounds, and an ordinary readout.

    This is the isolated smoke-test harness permitted by MREH v0.3.1 Section 4.
    It is not the NPSA late-fusion model and does not read or write KIA memory.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_dim: int,
        reference: DenseMREHReference,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.encoder = CausalPrefixEncoder(
            vocab_size, hidden_dim, dtype=dtype, device=device
        )
        self.reference = reference
        graph = reference.graph
        self.initial_projections = nn.ModuleDict(
            {
                node.name: nn.Linear(
                    hidden_dim, node.state_dim, bias=False, dtype=dtype, device=device
                )
                for node in graph.nodes
            }
        )
        self.cue_projections = nn.ModuleDict(
            {
                node.name: nn.Linear(
                    hidden_dim,
                    node.cue_dim,
                    bias=False,
                    dtype=dtype,
                    device=device,
                )
                for node in graph.nodes
                if node.cue_dim is not None
            }
        )
        self.readout = nn.Linear(
            graph.total_state_dim, vocab_size, dtype=dtype, device=device
        )

    def forward_features(
        self, causal_features: Tensor, *, return_states: bool = False
    ) -> Tensor | tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
        if causal_features.ndim < 2:
            raise ValueError("causal_features must include a final hidden dimension")
        hidden_dim = self.encoder.embedding.embedding_dim
        if causal_features.shape[-1] != hidden_dim:
            raise ValueError(
                f"causal_features must end in dimension {hidden_dim}"
            )
        graph = self.reference.graph
        initial = {
            name: self.initial_projections[name](causal_features)
            for name in graph.node_order
        }
        cues = {
            name: self.cue_projections[name](causal_features)
            for name in graph.observed_node_order
        }
        states = self.reference(initial, cues)
        assert isinstance(states, dict)
        logits = self.readout(graph.concatenate(states))
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("standalone MREH logits became non-finite")
        if return_states:
            return logits, states, cues
        return logits

    def forward(
        self, token_ids: Tensor, *, return_states: bool = False
    ) -> Tensor | tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
        return self.forward_features(
            self.encoder(token_ids), return_states=return_states
        )
