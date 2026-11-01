from __future__ import annotations

import torch

from mreh_helpers import DTYPE, make_heterogeneous_graph
from npsa.mreh import CausalPrefixEncoder, DenseMREHReference, StandaloneMREHModel


def test_prefix_encoder_is_future_token_causal() -> None:
    encoder = CausalPrefixEncoder(11, 5, dtype=DTYPE)
    original = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    changed = original.clone()
    changed[0, 3:] = torch.tensor([9, 10])
    first = encoder(original)
    second = encoder(changed)
    torch.testing.assert_close(first[:, :3], second[:, :3], rtol=0.0, atol=0.0)


def test_future_token_mutation_preserves_earlier_cues_states_and_logits() -> None:
    graph = make_heterogeneous_graph()
    model = StandaloneMREHModel(
        vocab_size=13,
        hidden_dim=6,
        reference=DenseMREHReference(
            graph, rounds=2, step_size=0.1, sparsity=0.1
        ),
        dtype=DTYPE,
    )
    original = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    changed = original.clone()
    changed[0, 4:] = torch.tensor([10, 11])
    logits_a, states_a, cues_a = model(original, return_states=True)
    logits_b, states_b, cues_b = model(changed, return_states=True)
    torch.testing.assert_close(logits_a[:, :4], logits_b[:, :4], rtol=0.0, atol=0.0)
    for name in graph.node_order:
        torch.testing.assert_close(
            states_a[name][:, :4], states_b[name][:, :4], rtol=0.0, atol=0.0
        )
    for name in graph.observed_node_order:
        torch.testing.assert_close(
            cues_a[name][:, :4], cues_b[name][:, :4], rtol=0.0, atol=0.0
        )


def test_short_single_token_sequence_is_defined() -> None:
    graph = make_heterogeneous_graph()
    model = StandaloneMREHModel(
        vocab_size=5,
        hidden_dim=4,
        reference=DenseMREHReference(graph, rounds=1, step_size=0.1, sparsity=0.0),
        dtype=DTYPE,
    )
    logits = model(torch.tensor([[2]], dtype=torch.long))
    assert logits.shape == (1, 1, 5)
    assert bool(torch.isfinite(logits).all())


def test_standalone_logits_match_under_no_grad_inference() -> None:
    graph = make_heterogeneous_graph()
    model = StandaloneMREHModel(
        vocab_size=7,
        hidden_dim=6,
        reference=DenseMREHReference(
            graph, rounds=2, step_size=0.1, sparsity=0.1
        ),
        dtype=DTYPE,
    )
    tokens = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    expected = model(tokens)
    with torch.no_grad():
        actual = model(tokens)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
