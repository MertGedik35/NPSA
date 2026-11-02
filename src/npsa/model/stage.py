"""One contract-bound NPSA processing stage."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from npsa.core.dendrite import DendriticOperator
from npsa.core.memory import delta_memory_sequential
from npsa.core.scan import sequential_affine_scan, structured_affine_maps
from npsa.model.config import IntegratedConfig


@dataclass(frozen=True)
class StageState:
    """Causal state carried across absolute routing-block boundaries."""

    fast_memory: Tensor
    scan_state: Tensor


@dataclass(frozen=True)
class StageResult:
    """Outputs and auditable intermediates for one routing block."""

    hidden: Tensor
    state: StageState
    memory_read: Tensor
    dendritic_input: Tensor
    transition: Tensor
    coefficients: Tensor
    affine_bias: Tensor


class NPSAStage(nn.Module):
    """A12/A13-bound local compute, delta memory and 2x2 state scan."""

    def __init__(
        self,
        config: IntegratedConfig,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        factory = {"dtype": dtype, "device": device}
        self.input_norm = nn.LayerNorm(config.model_dim, **factory)
        self.fast_query = nn.Linear(
            config.model_dim, config.fast_dim, bias=False, **factory
        )
        self.fast_key = nn.Linear(
            config.model_dim, config.fast_dim, bias=False, **factory
        )
        self.fast_value = nn.Linear(
            config.model_dim, config.value_dim, bias=False, **factory
        )
        self.fast_gate = nn.Linear(config.model_dim, 1, **factory)
        self.dendrite = DendriticOperator(
            config.model_dim,
            config.value_dim,
            config.context_dim,
            config.state_dim,
            branches=config.dendrite_branches,
            branch_dim=config.dendrite_branch_dim,
            activation="tanh",
            dtype=dtype,
            device=device,
        )
        transition_dim = config.model_dim + config.state_dim + config.summary_dim
        self.transition_norm = nn.LayerNorm(transition_dim, **factory)
        self.transition_projection = nn.Linear(
            transition_dim, config.state_dim, **factory
        )
        self.tau_raw = nn.Parameter(torch.zeros(config.state_dim, **factory))
        self.interaction_raw = nn.Parameter(
            torch.full((config.state_dim,), 0.1, **factory)
        )
        self.output_projection = nn.Linear(
            2 * config.state_dim, config.model_dim, **factory
        )
        self.output_norm = nn.LayerNorm(config.model_dim, **factory)

    def initial_state(self, reference: Tensor) -> StageState:
        return StageState(
            fast_memory=reference.new_zeros(
                self.config.value_dim, self.config.fast_dim
            ),
            scan_state=reference.new_zeros(self.config.state_dim, 2),
        )

    def forward(
        self,
        hidden: Tensor,
        context_read: Tensor,
        root_summary: Tensor,
        state: StageState,
    ) -> StageResult:
        if hidden.ndim != 2 or hidden.shape[-1] != self.config.model_dim:
            raise ValueError("hidden must have shape [time, model_dim]")
        if context_read.shape != (hidden.shape[0], self.config.context_dim):
            raise ValueError("context_read has an invalid shape")
        if root_summary.shape != (self.config.summary_dim,):
            raise ValueError("root_summary has an invalid shape")
        if state.fast_memory.shape != (
            self.config.value_dim,
            self.config.fast_dim,
        ):
            raise ValueError("fast_memory has an invalid shape")
        if state.scan_state.shape != (self.config.state_dim, 2):
            raise ValueError("scan_state has an invalid shape")

        normalized = self.input_norm(hidden)
        query = F.normalize(
            self.fast_query(normalized), dim=-1, eps=self.config.norm_epsilon
        )
        key = F.normalize(
            self.fast_key(normalized), dim=-1, eps=self.config.norm_epsilon
        )
        value = self.fast_value(normalized)
        beta = torch.sigmoid(self.fast_gate(normalized)).squeeze(-1)
        memory_read, final_memory = delta_memory_sequential(
            state.fast_memory, key, value, beta, query
        )

        dendritic_input = self.dendrite(hidden, memory_read, context_read)
        root_rows = root_summary.expand(hidden.shape[0], -1)
        transition_features = torch.cat(
            (hidden, dendritic_input, root_rows), dim=-1
        )
        transition = (1.0 - self.config.transition_epsilon) * torch.sigmoid(
            self.transition_projection(self.transition_norm(transition_features))
        )
        tau = F.softplus(self.tau_raw) + self.config.tau_min
        decay = torch.exp(-self.config.delta_time / tau).expand_as(transition)
        interaction = torch.tanh(self.interaction_raw).expand_as(transition)
        coefficients, affine_bias = structured_affine_maps(
            decay, interaction, transition, dendritic_input
        )
        scan = sequential_affine_scan(
            coefficients, affine_bias, state.scan_state
        )
        residual = self.output_projection(scan.flatten(start_dim=-2))
        output = self.output_norm(hidden + residual)
        return StageResult(
            hidden=output,
            state=StageState(
                fast_memory=final_memory,
                scan_state=scan[-1],
            ),
            memory_read=memory_read,
            dendritic_input=dendritic_input,
            transition=transition,
            coefficients=coefficients,
            affine_bias=affine_bias,
        )

