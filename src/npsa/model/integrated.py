"""First causal, trainable D=2 NPSA + dense MREH late-fusion reference."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from npsa.kia.routing import (
    AccessByteCount,
    KIAReadResult,
    KIAReference,
    PreparedKIAAccess,
    RoutingPolicy,
)
from npsa.kia.store import SessionStore, absolute_block_spans
from npsa.model.config import IntegratedConfig
from npsa.model.observation import BlockEvidenceObserver
from npsa.model.stage import NPSAStage, StageResult, StageState
from npsa.mreh.reference import DenseMREHReference


def _unique_nonneg_ids(values: Tensor) -> tuple[int, ...]:
    ordered: list[int] = []
    seen: set[int] = set()
    for raw in values.detach().to("cpu").reshape(-1).tolist():
        value = int(raw)
        if value < 0:
            raise ValueError("observed routing ids must be nonnegative")
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return tuple(ordered)


@dataclass(frozen=True)
class IntegratedBlockTrace:
    chunk_id: int
    token_start: int
    token_end: int
    snapshot_version: int
    published_version: int
    prepared: PreparedKIAAccess
    stage_reads: tuple[KIAReadResult, KIAReadResult]
    stage_initial_states: tuple[StageState, StageState]
    stage_final_states: tuple[StageState, StageState]
    access_bytes: AccessByteCount


@dataclass(frozen=True)
class IntegratedSessionTrace:
    session_id: str
    blocks: tuple[IntegratedBlockTrace, ...]
    final_store_version: int


@dataclass(frozen=True)
class IntegratedOutput:
    logits: Tensor
    unfused_logits: Tensor
    pre_fusion_hidden: Tensor
    fused_hidden: Tensor
    stage_hidden: tuple[Tensor, Tensor, Tensor]
    graph_states: dict[str, Tensor]
    session_traces: tuple[IntegratedSessionTrace, ...]


class IntegratedNPSA(nn.Module):
    """Scoped v0.2 late-fusion reference; no MREH feedback into NPSA state."""

    def __init__(
        self,
        config: IntegratedConfig,
        mreh: DenseMREHReference,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        factory = {"dtype": dtype, "device": device}
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.model_dim, **factory
        )
        # Index zero is intentionally unused: session positions are one-based.
        self.position_embedding = nn.Embedding(
            config.max_sequence_length + 1, config.model_dim, **factory
        )
        self.kia = KIAReference(
            model_dim=config.model_dim,
            route_dim=config.route_dim,
            summary_dim=config.summary_dim,
            context_dim=config.context_dim,
            vocab_size=config.vocab_size,
            dtype=dtype,
            device=device,
        )
        self.stages = nn.ModuleList(
            [
                NPSAStage(config, dtype=dtype, device=device),
                NPSAStage(config, dtype=dtype, device=device),
            ]
        )
        self.mreh = mreh
        graph = mreh.graph
        self.relational_initial = nn.ModuleDict(
            {
                node.name: nn.Linear(
                    config.model_dim,
                    node.state_dim,
                    bias=False,
                    **factory,
                )
                for node in graph.nodes
            }
        )
        self.relational_cue = nn.ModuleDict(
            {
                node.name: nn.Linear(
                    config.model_dim,
                    node.cue_dim,
                    bias=False,
                    **factory,
                )
                for node in graph.nodes
                if node.cue_dim is not None
            }
        )
        self.relational_output_projection = nn.Linear(
            graph.total_state_dim, config.model_dim, bias=False, **factory
        )
        self.vocabulary_head = nn.Linear(
            config.model_dim, config.vocab_size, **factory
        )

    def create_store(self, *, session_id: str, encoder_version: str) -> SessionStore:
        return self.kia.create_store(
            session_id=session_id,
            encoder_version=encoder_version,
            routing_block_size=self.config.routing_block_size,
        )

    def forward(
        self,
        token_ids: Tensor,
        *,
        encoder_version: str,
        session_ids: Sequence[str] | None = None,
        stores: Sequence[SessionStore] | None = None,
        tokenizer_version: str = "g0-integrated-tokenizer-v1",
        source_id: str = "g0-integrated",
        policy: RoutingPolicy = "kia",
        execution_chunk_size: int | None = None,
        block_evidence_observer: BlockEvidenceObserver | None = None,
    ) -> IntegratedOutput:
        if token_ids.dtype != torch.int64 or token_ids.ndim != 2:
            raise TypeError("token_ids must be an int64 tensor with shape [batch, time]")
        batch_size, length = token_ids.shape
        if batch_size < 1 or length < 1:
            raise ValueError("batch and time dimensions must be nonempty")
        if length > self.config.max_sequence_length:
            raise ValueError("sequence exceeds configured absolute position range")
        if torch.any(token_ids < 0) or torch.any(token_ids >= self.config.vocab_size):
            raise ValueError("token_ids contain an out-of-vocabulary token")
        if not encoder_version:
            raise ValueError("encoder_version must be nonempty")
        if execution_chunk_size is None:
            execution_chunk_size = self.config.execution_chunk_size
        if execution_chunk_size <= 0:
            raise ValueError("execution_chunk_size must be positive")

        if session_ids is None:
            session_ids = tuple(f"session-{index}" for index in range(batch_size))
        if len(session_ids) != batch_size or len(set(session_ids)) != batch_size:
            raise ValueError("session_ids must be unique and match batch size")
        if stores is None:
            stores = tuple(
                self.create_store(session_id=name, encoder_version=encoder_version)
                for name in session_ids
            )
        if len(stores) != batch_size:
            raise ValueError("stores must match batch size")

        positions = torch.arange(
            1, length + 1, dtype=torch.int64, device=token_ids.device
        )
        embedded = self.token_embedding(token_ids) + self.position_embedding(positions)

        session_outputs = [
            self._forward_session(
                token_ids[index],
                embedded[index],
                store=stores[index],
                session_id=session_ids[index],
                encoder_version=encoder_version,
                tokenizer_version=tokenizer_version,
                source_id=f"{source_id}:{index}",
                policy=policy,
                execution_chunk_size=execution_chunk_size,
                block_evidence_observer=block_evidence_observer,
            )
            for index in range(batch_size)
        ]
        logits = torch.stack([item[0] for item in session_outputs])
        unfused_logits = torch.stack([item[1] for item in session_outputs])
        pre_fusion = torch.stack([item[2] for item in session_outputs])
        fused = torch.stack([item[3] for item in session_outputs])
        stage_hidden = tuple(
            torch.stack([item[4][stage] for item in session_outputs])
            for stage in range(3)
        )
        graph_states = {
            name: torch.stack([item[5][name] for item in session_outputs])
            for name in self.mreh.graph.node_order
        }
        return IntegratedOutput(
            logits=logits,
            unfused_logits=unfused_logits,
            pre_fusion_hidden=pre_fusion,
            fused_hidden=fused,
            stage_hidden=stage_hidden,
            graph_states=graph_states,
            session_traces=tuple(item[6] for item in session_outputs),
        )

    def _forward_session(
        self,
        token_ids: Tensor,
        embedded: Tensor,
        *,
        store: SessionStore,
        session_id: str,
        encoder_version: str,
        tokenizer_version: str,
        source_id: str,
        policy: RoutingPolicy,
        execution_chunk_size: int,
        block_evidence_observer: BlockEvidenceObserver | None = None,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        tuple[Tensor, Tensor, Tensor],
        dict[str, Tensor],
        IntegratedSessionTrace,
    ]:
        if store.snapshot(expected_encoder_version=encoder_version).root.session_id != session_id:
            raise ValueError("store session_id does not match the requested session")
        stage_states: list[StageState] = [
            stage.initial_state(embedded) for stage in self.stages
        ]
        h0_parts: list[Tensor] = []
        h1_parts: list[Tensor] = []
        h2_parts: list[Tensor] = []
        fused_parts: list[Tensor] = []
        logits_parts: list[Tensor] = []
        unfused_parts: list[Tensor] = []
        graph_parts: dict[str, list[Tensor]] = {
            name: [] for name in self.mreh.graph.node_order
        }
        block_traces: list[IntegratedBlockTrace] = []
        previous_final: Tensor | None = None

        for chunk_id, (token_start, token_end) in enumerate(
            absolute_block_spans(token_ids.numel(), self.config.routing_block_size)
        ):
            start, stop = token_start - 1, token_end
            snapshot = store.snapshot(expected_encoder_version=encoder_version)
            prepared = self.kia.prepare_block(
                snapshot,
                expected_encoder_version=encoder_version,
                width=self.config.shortlist_width,
                k=self.config.top_k,
                previous_hidden=previous_final,
                policy=policy,
            )
            if block_evidence_observer is not None:
                block_evidence_observer.observe_prepare(
                    session_id=session_id,
                    encoder_version=encoder_version,
                    block_index=chunk_id,
                    chunk_id=chunk_id,
                    snapshot=snapshot,
                    shortlist_ids=_unique_nonneg_ids(prepared.shortlist_ids),
                )
            hidden = embedded[start:stop]
            h0_parts.append(hidden)
            block_initial_states = (stage_states[0], stage_states[1])
            stage_reads: list[KIAReadResult] = []
            stage_results: list[StageResult] = []
            for stage_index, stage in enumerate(self.stages):
                read = self.kia.read_prepared(
                    prepared,
                    hidden,
                    execution_chunk_size=execution_chunk_size,
                )
                result = stage(
                    hidden,
                    read.context_read,
                    snapshot.root.root_summary,
                    stage_states[stage_index],
                )
                stage_states[stage_index] = result.state
                stage_reads.append(read)
                stage_results.append(result)
                hidden = result.hidden
                (h1_parts if stage_index == 0 else h2_parts).append(hidden)

            pre_fusion = hidden
            initial = {
                name: self.relational_initial[name](pre_fusion)
                for name in self.mreh.graph.node_order
            }
            cues = {
                name: self.relational_cue[name](pre_fusion)
                for name in self.mreh.graph.observed_node_order
            }
            states = self.mreh(initial, cues)
            assert isinstance(states, dict)
            graph_output = self.mreh.graph.concatenate(states)
            fused = pre_fusion + self.relational_output_projection(graph_output)
            logits = self.vocabulary_head(fused)
            unfused = self.vocabulary_head(pre_fusion)
            fused_parts.append(fused)
            logits_parts.append(logits)
            unfused_parts.append(unfused)
            for name in self.mreh.graph.node_order:
                graph_parts[name].append(states[name])

            encode_input = pre_fusion
            key, summary = self.kia.encode_completed_block(encode_input)
            if block_evidence_observer is not None:
                selected_chunk_ids = _unique_nonneg_ids(
                    torch.cat(
                        [
                            stage_reads[0].selected_chunk_ids.reshape(-1),
                            stage_reads[1].selected_chunk_ids.reshape(-1),
                        ]
                    )
                )
                block_evidence_observer.observe_encode(
                    session_id=session_id,
                    encoder_version=encoder_version,
                    block_index=chunk_id,
                    chunk_id=chunk_id,
                    selected_chunk_ids=selected_chunk_ids,
                    encode_input=encode_input,
                    pre_fusion_hidden=pre_fusion,
                    fused_hidden=fused,
                )
            staged = store.stage_chunk(
                base_version=snapshot.root.store_version,
                chunk_id=chunk_id,
                token_start=token_start,
                token_end=token_end,
                token_ids=token_ids[start:stop],
                tokenizer_version=tokenizer_version,
                source_id=f"{source_id}:{chunk_id}",
                key=key,
                summary=summary,
            )
            published = store.publish(staged)
            if block_evidence_observer is not None:
                block_evidence_observer.observe_publish(
                    session_id=session_id,
                    encoder_version=encoder_version,
                    block_index=chunk_id,
                    chunk_id=chunk_id,
                    published=published,
                )
            access = prepared.access_bytes + stage_reads[0].access_bytes
            access = access + stage_reads[1].access_bytes
            block_traces.append(
                IntegratedBlockTrace(
                    chunk_id=chunk_id,
                    token_start=token_start,
                    token_end=token_end,
                    snapshot_version=snapshot.root.store_version,
                    published_version=published.root.store_version,
                    prepared=prepared,
                    stage_reads=(stage_reads[0], stage_reads[1]),
                    stage_initial_states=block_initial_states,
                    stage_final_states=(stage_states[0], stage_states[1]),
                    access_bytes=access,
                )
            )
            previous_final = pre_fusion[-1]

        trace = IntegratedSessionTrace(
            session_id=session_id,
            blocks=tuple(block_traces),
            final_store_version=block_traces[-1].published_version,
        )
        return (
            torch.cat(logits_parts),
            torch.cat(unfused_parts),
            torch.cat(h2_parts),
            torch.cat(fused_parts),
            (torch.cat(h0_parts), torch.cat(h1_parts), torch.cat(h2_parts)),
            {name: torch.cat(parts) for name, parts in graph_parts.items()},
            trace,
        )

