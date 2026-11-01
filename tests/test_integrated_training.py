"""I6 deterministic tiny next-token trainability regression."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from integrated_helpers import make_integrated_model


def _loss(model, tokens: torch.Tensor, version: str) -> torch.Tensor:
    output = model(tokens, encoder_version=version)
    return F.cross_entropy(
        output.logits[:, :-1].reshape(-1, output.logits.shape[-1]),
        tokens[:, 1:].reshape(-1),
    )


def test_i6_tiny_next_token_loss_decreases_with_fresh_versioned_stores() -> None:
    torch.manual_seed(612)
    model = make_integrated_model(seed=612, block_size=2, width=2, k=2)
    tokens = torch.tensor(
        [
            [1, 2, 3, 1, 2, 3],
            [2, 3, 1, 2, 3, 1],
        ]
    )
    initial = float(_loss(model, tokens, "train-initial").detach())
    before = model.vocabulary_head.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

    for step in range(12):
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(model, tokens, f"train-step-{step}")
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()

    final = float(_loss(model, tokens, "train-final").detach())
    assert final < initial
    assert not torch.equal(before, model.vocabulary_head.weight.detach())

