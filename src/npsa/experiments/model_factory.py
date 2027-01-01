"""Prospective construction and parameter-budget comparison, no training."""

from dataclasses import asdict, dataclass, replace
from copy import deepcopy
import hashlib
import json
import math

import torch
from torch import nn

from npsa.model import IntegratedConfig, IntegratedNPSA
from npsa.mreh import DenseMREHGraph, DenseMREHReference, EdgeSpec, NodeSpec
from npsa.experiments.transformer_baseline import TransformerConfig


@dataclass(frozen=True)
class ReferenceModelSpec:
    config: IntegratedConfig
    nodes: tuple[NodeSpec, ...]
    edges: tuple[EdgeSpec, ...]
    rounds: int
    step_size: float
    sparsity: float

    def __post_init__(self):
        if type(self.config) is not IntegratedConfig:
            raise ValueError("expected scoped integrated configuration")
        if (type(self.nodes) is not tuple or not self.nodes
                or any(type(n) is not NodeSpec for n in self.nodes)
                or type(self.edges) is not tuple or any(type(e) is not EdgeSpec for e in self.edges)):
            raise ValueError("immutable graph specification required")
        names = {n.name for n in self.nodes}
        if len(names) != len(self.nodes) or any(
                e.source not in names or e.target not in names for e in self.edges):
            raise ValueError("invalid graph identities")
        if type(self.rounds) is not int or self.rounds < 1:
            raise ValueError("positive refinement rounds required")
        if (type(self.step_size) not in (int, float) or not math.isfinite(self.step_size)
                or self.step_size <= 0 or type(self.sparsity) not in (int, float)
                or not math.isfinite(self.sparsity) or self.sparsity < 0):
            raise ValueError("invalid refinement coefficients")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(
            {"schema": "npsa-reference-construction-v1", **asdict(self)},
            sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")).hexdigest()


def build_reference(spec: ReferenceModelSpec, *, seed: int) -> IntegratedNPSA:
    """Construct the unchanged D=2 reference with explicit linear graph maps."""
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    factory = {"dtype": torch.float64, "device": "cpu"}
    sizes = {node.name: node.state_dim for node in spec.nodes}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        graph = DenseMREHGraph(spec.nodes, spec.edges, {
            n.name: nn.Linear(n.state_dim, n.cue_dim, bias=False, **factory)
            for n in spec.nodes if n.cue_dim is not None
        }, tuple(nn.Linear(sizes[e.source], sizes[e.target], bias=False, **factory)
                 for e in spec.edges))
        mreh = DenseMREHReference(graph, rounds=spec.rounds, step_size=spec.step_size,
                                  sparsity=spec.sparsity, create_graph=True)
        return IntegratedNPSA(spec.config, mreh, **factory)


@dataclass(frozen=True)
class ParameterBudget:
    allocated: int
    trainable: int
    frozen: int


def parameter_budget(model: nn.Module) -> ParameterBudget:
    allocated = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return ParameterBudget(allocated, trainable, allocated-trainable)


def build_paired_controls(spec: ReferenceModelSpec, *, seed: int) -> dict[str, IntegratedNPSA]:
    """Prospective interventions, not historical registered A/B/C identities.

    Same initial tensors except frozen zero graph readout. Disabled relation
    weights and top_k=0 are different behavior, not reduced-compute claims.
    """
    full = build_reference(spec, seed=seed)
    if not spec.edges or not any(e.weight > 0 for e in spec.edges):
        raise ValueError("edge control requires positive relation weights")
    if spec.config.top_k < 1:
        raise ValueError("KIA control requires a positive full-model top_k")
    graph_off = deepcopy(full)
    with torch.no_grad():
        graph_off.relational_output_projection.weight.zero_()
    graph_off.relational_output_projection.weight.requires_grad_(False)
    relation_off = deepcopy(full)
    relation_off.mreh.graph.edges = tuple(replace(e, weight=0.0) for e in spec.edges)
    kia_off = build_reference(replace(spec, config=replace(spec.config, top_k=0)), seed=seed)
    return {"full": full, "graph_readout_off": graph_off,
            "relation_weights_zero": relation_off, "kia_top_k_zero": kia_off}


@dataclass(frozen=True)
class BaselineMatch:
    config: TransformerConfig
    target_allocated_parameters: int
    relative_gap: float
    candidate_count: int


def match_transformer(target: int, *, vocab_size: int, max_sequence_length: int,
                      widths: tuple[int, ...], heads: tuple[int, ...],
                      layers: tuple[int, ...], ff_multipliers: tuple[int, ...],
                      max_relative_gap: float) -> BaselineMatch:
    """Select nearest allocated count from an explicitly declared finite grid.

    Matching capacity does not match active parameters, FLOPs, or wall time.
    No loss, perplexity, or empirical signal is used in this selection.
    """
    if (type(target) is not int or target < 1
            or type(max_relative_gap) not in (int, float)
            or not math.isfinite(max_relative_gap) or max_relative_gap < 0):
        raise ValueError("invalid parameter target/tolerance")
    for grid in (widths, heads, layers, ff_multipliers):
        if type(grid) is not tuple or not grid or any(type(v) is not int or v < 1 for v in grid):
            raise ValueError("nonempty positive integer candidate grid required")
    candidates = {
        TransformerConfig(vocab_size, max_sequence_length, d, h, depth, d*mult)
        for d in widths for h in heads if d % h == 0
        for depth in layers for mult in ff_multipliers
    }
    if not candidates:
        raise ValueError("no compatible baseline candidates")
    selected = min(candidates, key=lambda c: (abs(c.parameter_count-target),
                   c.model_dim, c.heads, c.layers, c.feedforward_dim))
    gap = abs(selected.parameter_count-target)/target
    if gap > max_relative_gap:
        raise ValueError("no parameter match within declared tolerance")
    return BaselineMatch(selected, target, gap, len(candidates))


def proposed_wikitext_reference() -> ReferenceModelSpec:
    """Small unapproved engineering pilot candidate, not a frozen experiment."""
    from npsa.experiments.byte_tokenizer import VOCAB_SIZE

    return ReferenceModelSpec(
        IntegratedConfig(vocab_size=VOCAB_SIZE, max_sequence_length=128,
                         model_dim=32, fast_dim=16, value_dim=16, state_dim=16,
                         route_dim=16, summary_dim=16, context_dim=16,
                         dendrite_branches=2, dendrite_branch_dim=8,
                         routing_block_size=8, shortlist_width=4, top_k=2,
                         execution_chunk_size=8),
        (NodeSpec("root", 12, 8, level=0),
         NodeSpec("part_a", 8, 8, level=1),
         NodeSpec("part_b", 8, 8, level=1)),
        (EdgeSpec("root", "part_a", 0.5), EdgeSpec("root", "part_b", 0.5),
         EdgeSpec("part_a", "root", 0.5), EdgeSpec("part_b", "root", 0.5)),
        rounds=2, step_size=0.05, sparsity=0.0,
    )


def proposed_wikitext_grid(target: int) -> BaselineMatch:
    """Explicit illustrative count grid; requires review before registration."""
    config = proposed_wikitext_reference().config
    return match_transformer(target, vocab_size=config.vocab_size,
                             max_sequence_length=config.max_sequence_length,
                             widths=tuple(range(12,65,4)), heads=(2,4),
                             layers=(2,), ff_multipliers=(2,3,4),
                             max_relative_gap=0.01)
