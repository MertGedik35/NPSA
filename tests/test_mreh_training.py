from __future__ import annotations

import torch

from mreh_helpers import DTYPE, make_two_node_graph
from npsa.mreh import DenseMREHReference, StandaloneMREHModel


def test_minimal_isolated_next_token_smoke_reduces_loss() -> None:
    graph = make_two_node_graph()
    model = StandaloneMREHModel(
        vocab_size=4,
        hidden_dim=5,
        reference=DenseMREHReference(
            graph, rounds=2, step_size=0.1, sparsity=0.1, create_graph=True
        ),
        dtype=DTYPE,
    )
    tokens = torch.tensor(
        [[0, 1, 2, 3, 0, 1, 2, 3], [1, 2, 3, 0, 1, 2, 3, 0]],
        dtype=torch.long,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.04)
    initial_parameters = [parameter.detach().clone() for parameter in model.parameters()]

    def loss_value() -> torch.Tensor:
        logits = model(tokens)
        return torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 4), tokens[:, 1:].reshape(-1)
        )

    initial = float(loss_value().detach())
    for _ in range(50):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_value()
        loss.backward()
        optimizer.step()
    final = float(loss_value().detach())
    max_update = max(
        float((parameter.detach() - before).abs().max())
        for parameter, before in zip(model.parameters(), initial_parameters, strict=True)
    )
    assert torch.isfinite(torch.tensor([initial, final], dtype=DTYPE)).all()
    assert final < initial
    assert max_update > 0.0
