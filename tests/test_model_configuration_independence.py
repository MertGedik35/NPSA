"""Non-training reuse checks for the scoped, fixed-D=2 reference (#60/#61)."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from npsa.kia.records import RecordIntegrityError
from npsa.model import IntegratedConfig, IntegratedNPSA
from npsa.mreh import DenseMREHGraph, DenseMREHReference, EdgeSpec, NodeSpec


def _model(case: str, seed: int) -> IntegratedNPSA:
    torch.manual_seed(seed)
    dtype = torch.float64
    if case == "small":
        config = IntegratedConfig(
            vocab_size=19, max_sequence_length=12, model_dim=6, fast_dim=4,
            value_dim=5, state_dim=3, route_dim=3, summary_dim=4, context_dim=5,
            dendrite_branches=2, dendrite_branch_dim=3, routing_block_size=2,
            shortlist_width=3, top_k=2, execution_chunk_size=1,
        )
        nodes = (NodeSpec("a", 3, 2), NodeSpec("b", 2, 1))
        edges = (EdgeSpec("a", "b", 0.7), EdgeSpec("b", "a", 0.4))
        rounds = 2
    elif case == "heterogeneous":
        config = IntegratedConfig(
            vocab_size=31, max_sequence_length=20, model_dim=8, fast_dim=5,
            value_dim=3, state_dim=6, route_dim=4, summary_dim=7, context_dim=4,
            dendrite_branches=3, dendrite_branch_dim=2, routing_block_size=3,
            shortlist_width=2, top_k=1, execution_chunk_size=2,
        )
        nodes = (NodeSpec("x", 4, 3), NodeSpec("y", 3), NodeSpec("z", 2, 1))
        edges = (EdgeSpec("x", "y", 0.5), EdgeSpec("y", "z", 0.8), EdgeSpec("z", "x", 0.6))
        rounds = 3
    else:
        raise ValueError(case)
    widths = {node.name: node.state_dim for node in nodes}
    graph = DenseMREHGraph(
        nodes, edges,
        observation_maps={n.name: nn.Linear(n.state_dim, n.cue_dim, bias=False, dtype=dtype)
                          for n in nodes if n.cue_dim is not None},
        edge_predictors=tuple(nn.Linear(widths[e.source], widths[e.target], bias=False, dtype=dtype)
                              for e in edges),
    )
    return IntegratedNPSA(config, DenseMREHReference(graph, rounds=rounds, step_size=0.04,
                                                    sparsity=0.01), dtype=dtype)


def _tokens(case: str) -> torch.Tensor:
    if case == "small":
        return torch.tensor([[1, 3, 5, 7, 9]], dtype=torch.int64)
    return torch.tensor([[1, 2, 4, 8, 16, 23, 29], [30, 28, 26, 24, 22, 20, 18]], dtype=torch.int64)


def _check_case(case: str) -> None:
    model = _model(case, 2468).eval()
    tokens = _tokens(case)
    batch, length = tokens.shape
    names = tuple(f"audit-{i}" for i in range(batch))
    stores = tuple(model.create_store(session_id=name, encoder_version="audit-v1") for name in names)
    with torch.no_grad():
        output = model(tokens, encoder_version="audit-v1", session_ids=names, stores=stores)
        assert output.logits.shape == (batch, length, model.config.vocab_size)
        assert bool(torch.isfinite(output.logits).all())
        assert output.pre_fusion_hidden.shape == (batch, length, model.config.model_dim)
        assert len(model.stages) == 2  # scoped invariant, not a general depth claim
        assert len(output.stage_hidden) == 3
        assert tuple(output.graph_states) == model.mreh.graph.node_order
        for node in model.mreh.graph.nodes:
            assert output.graph_states[node.name].shape == (batch, length, node.state_dim)
        for index, store in enumerate(stores):
            snapshot = store.snapshot(expected_encoder_version="audit-v1")
            snapshot.validate()
            assert snapshot.root.store_version == math.ceil(length / model.config.routing_block_size)
            assert torch.equal(torch.cat([r.token_ids for r in snapshot.records]), tokens[index])
            for block in output.session_traces[index].blocks:
                assert block.published_version == block.snapshot_version + 1
                for read in block.stage_reads:
                    selected = read.selected_chunk_ids
                    assert bool((selected < block.chunk_id).all())
        mutated = tokens.clone()
        mutated[:, -1] = (mutated[:, -1] + 1) % model.config.vocab_size
        changed = model(mutated, encoder_version="audit-v1")
        torch.testing.assert_close(output.logits[:, :-1], changed.logits[:, :-1], atol=0, rtol=0)
        for index in range(batch):
            individual = model(tokens[index:index+1], encoder_version="audit-v1")
            torch.testing.assert_close(output.logits[index:index+1], individual.logits, atol=0, rtol=0)
        restored = _model(case, 9753).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        roundtrip = restored(tokens, encoder_version="audit-v1")
        torch.testing.assert_close(output.logits, roundtrip.logits, atol=0, rtol=0)


@pytest.mark.integration
@pytest.mark.parametrize("case", ["small", "heterogeneous"])
def test_untrained_model_configuration_cases(case: str) -> None:
    _check_case(case)


@pytest.mark.integration
def test_model_runs_with_experiment_package_imports_blocked() -> None:
    # A new interpreter is necessary: sys.modules in pytest could hide an import.
    script = """
import importlib.abc, runpy, sys
class NoExperimentImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'npsa.experiments' or fullname.startswith('npsa.experiments.'):
            raise ImportError('experiment import explicitly forbidden: ' + fullname)
        return None
sys.meta_path.insert(0, NoExperimentImports())
import torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
namespace = runpy.run_path(sys.argv[1])
for case in ('small', 'heterogeneous'):
    namespace['_check_case'](case)
assert not any(k == 'npsa.experiments' or k.startswith('npsa.experiments.') for k in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", script, str(Path(__file__).resolve())],
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.integration
def test_scoped_reference_rejects_continuation_without_modifying_store() -> None:
    # This is a fresh-session reference, not a streaming decode interface.
    model = _model("small", 2468).eval()
    store = model.create_store(session_id="continuation", encoder_version="v1")
    kwargs = dict(encoder_version="v1", session_ids=("continuation",), stores=(store,))
    with torch.no_grad():
        model(torch.tensor([[1, 2]], dtype=torch.int64), **kwargs)
        before = store.snapshot(expected_encoder_version="v1")
        with pytest.raises(RecordIntegrityError, match="next absolute block index"):
            model(torch.tensor([[3, 4]], dtype=torch.int64), **kwargs)
        after = store.snapshot(expected_encoder_version="v1")
    assert after is before
    assert after.root.store_version == 1
    after.validate()
    assert torch.equal(after.records[0].token_ids, torch.tensor([1, 2]))
