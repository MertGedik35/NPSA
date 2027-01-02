"""Experimental session-wide late fusion; no change to the reference.

D=2 and KIA execute exactly in reference block order. All late-fusion graph
operations are separable across positions and are deferred until the session's
pre-fusion states are available. The scope allows only disposable stores made
inside it; callers MUST discard them on failure. Never use with external or
persistent stores, evidence observers, custom modules or concurrent calls.
Different GEMM and parameter-gradient accumulation orders require tolerance
checks. This is not a streaming/online inference path.
"""
from contextlib import contextmanager
from unittest.mock import patch
from weakref import WeakSet
import torch
from torch import Tensor, nn
from npsa.kia.routing import KIAReadResult, RoutingPolicy
from npsa.kia.store import SessionStore, absolute_block_spans
from npsa.model.integrated import IntegratedNPSA, IntegratedBlockTrace, IntegratedSessionTrace
from npsa.model.observation import BlockEvidenceObserver
from npsa.model.stage import StageState
from npsa.mreh.graph import DenseMREHGraph
from npsa.mreh.reference import DenseMREHReference

_ORIGINAL_SESSION = IntegratedNPSA._forward_session
_ORIGINAL_CREATE = IntegratedNPSA.create_store

def _eligible(self, embedded, kwargs, fresh):
    graph = self.mreh.graph
    store = kwargs.get("store")
    return (type(self) is IntegratedNPSA and type(self.mreh) is DenseMREHReference
            and type(graph) is DenseMREHGraph and self.mreh.create_graph
            and torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled() and not torch.is_autocast_enabled("cpu")
            and type(embedded) is Tensor and embedded.dtype in (torch.float32, torch.float64)
            and type(store) is SessionStore and store in fresh
            and store.snapshot(expected_encoder_version=kwargs["encoder_version"]).root.store_version == 0
            and kwargs.get("block_evidence_observer") is None
            and all(type(m) is nn.Linear for m in
                    (*self.relational_initial.values(), *self.relational_cue.values(),
                     self.relational_output_projection, self.vocabulary_head,
                     *graph.observation_maps.values(), *graph.edge_predictors))
            and not any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                        or m._backward_pre_hooks for m in self.modules())
            and not any(getattr(nn.modules.module, n, {}) for n in
                        ("_global_forward_hooks","_global_forward_pre_hooks",
                         "_global_backward_hooks","_global_backward_pre_hooks")))

@contextmanager
def deferred_scope():
    fresh = WeakSet()
    def create(self, **kwargs):
        store = _ORIGINAL_CREATE(self, **kwargs)
        fresh.add(store)
        return store
    def session(self, token_ids, embedded, **kwargs):
        if not _eligible(self, embedded, kwargs, fresh):
            return _ORIGINAL_SESSION(self, token_ids, embedded, **kwargs)
        # Eligibility is one use only; preexisting/reused stores fall back.
        fresh.discard(kwargs["store"])
        return _deferred_session(self, token_ids, embedded, **kwargs)
    with patch.object(IntegratedNPSA, "create_store", create), patch.object(
            IntegratedNPSA, "_forward_session", session):
        yield

def _deferred_session(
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
    assert block_evidence_observer is None
    if store.snapshot(expected_encoder_version=encoder_version).root.session_id != session_id:
        raise ValueError("store session_id does not match the requested session")
    stage_states: list[StageState] = [
        stage.initial_state(embedded) for stage in self.stages
    ]
    h0_parts: list[Tensor] = []
    h1_parts: list[Tensor] = []
    h2_parts: list[Tensor] = []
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
        hidden = embedded[start:stop]
        h0_parts.append(hidden)
        block_initial_states = (stage_states[0], stage_states[1])
        stage_reads: list[KIAReadResult] = []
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
            hidden = result.hidden
            (h1_parts if stage_index == 0 else h2_parts).append(hidden)

        pre_fusion = hidden
        encode_input = pre_fusion
        key, summary = self.kia.encode_completed_block(encode_input)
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
    pre_fusion = torch.cat(h2_parts)
    initial = {name: self.relational_initial[name](pre_fusion)
               for name in self.mreh.graph.node_order}
    cues = {name: self.relational_cue[name](pre_fusion)
            for name in self.mreh.graph.observed_node_order}
    states = self.mreh(initial, cues)
    assert isinstance(states, dict)
    fused = pre_fusion + self.relational_output_projection(
        self.mreh.graph.concatenate(states))
    return (
        self.vocabulary_head(fused),
        self.vocabulary_head(pre_fusion),
        pre_fusion,
        fused,
        (torch.cat(h0_parts), torch.cat(h1_parts), pre_fusion),
        states,
        trace,
    )
