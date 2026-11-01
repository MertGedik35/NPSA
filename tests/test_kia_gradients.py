from __future__ import annotations

import torch

from npsa.kia import stable_topk

from kia_helpers import ENCODER_VERSION, MODEL_DIM, make_module, populated_store


def test_selected_continuous_read_path_matches_finite_differences() -> None:
    ids = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    values = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    scores = torch.tensor([2.0, 0.5, -1.0, -2.0], dtype=torch.float64, requires_grad=True)

    def selected_read(candidate_scores: torch.Tensor, candidate_values: torch.Tensor) -> torch.Tensor:
        chosen = stable_topk(candidate_scores, ids, 2)
        weights = torch.softmax(candidate_scores[chosen], dim=-1)
        return (weights.unsqueeze(-1) * candidate_values[chosen]).sum(0)

    assert torch.autograd.gradcheck(
        selected_read,
        (scores, values),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_unselected_scores_have_zero_primary_loss_gradient() -> None:
    ids = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    scores = torch.tensor([3.0, 2.0, 1.0, 0.0], dtype=torch.float64, requires_grad=True)
    values = torch.tensor([1.0, -0.5, 2.0, 4.0], dtype=torch.float64)
    chosen = stable_topk(scores, ids, 2)
    loss = (torch.softmax(scores[chosen], dim=-1) * values[chosen]).sum()
    loss.backward()
    assert scores.grad is not None
    assert torch.count_nonzero(scores.grad[:2]) == 2
    torch.testing.assert_close(scores.grad[2:], torch.zeros(2, dtype=torch.float64), rtol=0, atol=0)


def test_read_block_hidden_gradient_matches_finite_differences_on_fixed_routes() -> None:
    module = make_module()
    store = populated_store(module, 3)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    hidden = (0.1 * torch.randn(2, MODEL_DIM, dtype=torch.float64)).requires_grad_()

    def function(current_hidden: torch.Tensor) -> torch.Tensor:
        return module.read_block(
            snapshot,
            current_hidden,
            expected_encoder_version=ENCODER_VERSION,
            width=3,
            k=2,
            execution_chunk_size=1,
        ).context_read

    assert torch.autograd.gradcheck(function, (hidden,), eps=1e-6, atol=2e-5, rtol=2e-4)
