"""Configuration for the scoped G0-Integrated D=2 reference."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IntegratedConfig:
    """All finite dimensions and fixed numerical choices for one reference."""

    vocab_size: int
    max_sequence_length: int
    model_dim: int
    fast_dim: int
    value_dim: int
    state_dim: int
    route_dim: int
    summary_dim: int
    context_dim: int
    dendrite_branches: int
    dendrite_branch_dim: int
    routing_block_size: int
    shortlist_width: int
    top_k: int
    execution_chunk_size: int
    delta_time: float = 1.0
    tau_min: float = 1.0e-3
    transition_epsilon: float = 1.0e-4
    norm_epsilon: float = 1.0e-12

    def __post_init__(self) -> None:
        integer_fields = (
            self.vocab_size,
            self.max_sequence_length,
            self.model_dim,
            self.fast_dim,
            self.value_dim,
            self.state_dim,
            self.route_dim,
            self.summary_dim,
            self.context_dim,
            self.dendrite_branches,
            self.dendrite_branch_dim,
            self.routing_block_size,
            self.execution_chunk_size,
        )
        if any(value <= 0 for value in integer_fields):
            raise ValueError("all dimensions and block sizes must be positive")
        if self.vocab_size <= 1:
            raise ValueError("vocab_size must exceed one")
        if self.shortlist_width < 0 or self.top_k < 0:
            raise ValueError("shortlist_width and top_k must be nonnegative")
        if self.delta_time <= 0 or self.tau_min <= 0:
            raise ValueError("delta_time and tau_min must be positive")
        if not 0 < self.transition_epsilon < 1:
            raise ValueError("transition_epsilon must lie strictly between zero and one")
        if self.norm_epsilon <= 0:
            raise ValueError("norm_epsilon must be positive")

