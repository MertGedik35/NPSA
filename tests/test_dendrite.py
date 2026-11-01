from __future__ import annotations

import pytest
import torch

from npsa.core.dendrite import DendriticOperator


def test_dendritic_operator_matches_eq_23_manual_evaluation() -> None:
    torch.manual_seed(7)
    operator = DendriticOperator(
        3, 2, 4, 5, branches=3, branch_dim=6, dtype=torch.float64
    )
    x = torch.randn(2, 7, 3, dtype=torch.float64)
    read = torch.randn(2, 7, 2, dtype=torch.float64)
    context = torch.randn(2, 7, 4, dtype=torch.float64)

    actual = operator(x, read, context)
    preactivation = (
        torch.einsum("...x,rhx->...rh", x, operator.weight_input)
        + torch.einsum("...m,rhm->...rh", read, operator.weight_read)
        + torch.einsum("...c,rhc->...rh", context, operator.weight_context)
        + operator.bias
    )
    expected = torch.einsum(
        "...rh,roh->...ro", torch.tanh(preactivation), operator.weight_output
    ).sum(dim=-2)

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    assert actual.shape == (2, 7, 5)


def test_dendritic_branches_are_summed_without_hidden_averaging() -> None:
    operator = DendriticOperator(
        1, 1, 1, 1, branches=2, branch_dim=1, dtype=torch.float64
    )
    with torch.no_grad():
        operator.weight_input.fill_(1.0)
        operator.weight_read.zero_()
        operator.weight_context.zero_()
        operator.bias.zero_()
        operator.weight_output.fill_(1.0)

    result = operator(
        torch.ones(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
    )
    torch.testing.assert_close(result, 2.0 * torch.tanh(torch.ones_like(result)))


def test_dendritic_operator_rejects_mismatched_leading_axes() -> None:
    operator = DendriticOperator(3, 2, 4, 5, branches=2, branch_dim=3)
    with pytest.raises(ValueError, match="identical leading"):
        operator(torch.zeros(2, 3), torch.zeros(1, 2), torch.zeros(2, 4))
