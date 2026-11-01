from __future__ import annotations

import torch
from torch.nn import functional as F

from npsa.core.dendrite import DendriticOperator
from npsa.core.memory import delta_memory_chunkwise
from npsa.core.scan import parallel_affine_scan, structured_affine_maps


def test_future_changes_do_not_affect_earlier_structured_readouts() -> None:
    torch.manual_seed(42)
    length = 19
    split = 8
    operator = DendriticOperator(
        4, 3, 2, 5, branches=3, branch_dim=6, dtype=torch.float64
    )
    x = torch.randn(length, 4, dtype=torch.float64)
    read = torch.randn(length, 3, dtype=torch.float64)
    context = torch.randn(length, 2, dtype=torch.float64)
    initial = torch.randn(5, 2, dtype=torch.float64)

    def pipeline(tokens: torch.Tensor) -> torch.Tensor:
        dendritic = operator(tokens, read, context)
        decay = torch.full_like(dendritic, 0.9)
        interaction = torch.full_like(dendritic, 0.15)
        transition = 0.7 + 0.1 * torch.sigmoid(dendritic)
        coefficients, affine_bias = structured_affine_maps(
            decay, interaction, transition, dendritic
        )
        return parallel_affine_scan(coefficients, affine_bias, initial)

    reference = pipeline(x)
    changed = x.clone()
    changed[split + 1 :] = 100.0 * torch.randn_like(changed[split + 1 :])
    actual = pipeline(changed)
    torch.testing.assert_close(actual[: split + 1], reference[: split + 1], rtol=0, atol=0)


def test_future_changes_do_not_affect_earlier_delta_reads() -> None:
    torch.manual_seed(7)
    length = 23
    split = 10
    initial = torch.randn(3, 5, dtype=torch.float64)
    keys = F.normalize(torch.randn(length, 5, dtype=torch.float64), dim=-1)
    values = torch.randn(length, 3, dtype=torch.float64)
    beta = torch.sigmoid(torch.randn(length, dtype=torch.float64))
    queries = F.normalize(torch.randn(length, 5, dtype=torch.float64), dim=-1)
    reference, _ = delta_memory_chunkwise(
        initial, keys, values, beta, queries, chunk_size=6
    )

    changed_keys = keys.clone()
    changed_values = values.clone()
    changed_beta = beta.clone()
    changed_queries = queries.clone()
    changed_keys[split + 1 :] = F.normalize(
        torch.randn_like(changed_keys[split + 1 :]), dim=-1
    )
    changed_values[split + 1 :] = torch.randn_like(changed_values[split + 1 :])
    changed_beta[split + 1 :] = torch.rand_like(changed_beta[split + 1 :])
    changed_queries[split + 1 :] = F.normalize(
        torch.randn_like(changed_queries[split + 1 :]), dim=-1
    )
    actual, _ = delta_memory_chunkwise(
        initial,
        changed_keys,
        changed_values,
        changed_beta,
        changed_queries,
        chunk_size=6,
    )
    torch.testing.assert_close(actual[: split + 1], reference[: split + 1], rtol=0, atol=0)
