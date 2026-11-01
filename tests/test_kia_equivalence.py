from __future__ import annotations

import torch

from kia_helpers import ENCODER_VERSION, MODEL_DIM, make_module, populated_store


def _assert_same_read(left: object, right: object) -> None:
    for name in (
        "block_query",
        "block_scores",
        "route_query",
        "candidate_scores",
        "selected_chunk_ids",
        "selected_scores",
        "selected_weights",
        "context_read",
    ):
        torch.testing.assert_close(getattr(left, name), getattr(right, name), rtol=1e-12, atol=1e-12)


def test_width_n_matches_flat_token_topk() -> None:
    module = make_module()
    store = populated_store(module, 5)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    hidden = torch.randn(6, MODEL_DIM, dtype=torch.float64)
    kia = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=5,
        k=3,
        execution_chunk_size=4,
        policy="kia",
    )
    flat = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=5,
        k=3,
        execution_chunk_size=2,
        policy="flat",
    )
    _assert_same_read(kia, flat)


def test_width_n_k_n_matches_full_scan_with_identical_decoders() -> None:
    module = make_module()
    store = populated_store(module, 4)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    hidden = torch.randn(5, MODEL_DIM, dtype=torch.float64)
    kia = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=4,
        k=4,
        execution_chunk_size=5,
        policy="kia",
    )
    full = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=1,
        k=0,
        execution_chunk_size=1,
        policy="full",
    )
    _assert_same_read(kia, full)


def test_width_n_flat_equivalence_meets_registered_float32_tolerance() -> None:
    module = make_module(dtype=torch.float32)
    store = populated_store(module, 3)
    snapshot = store.snapshot(expected_encoder_version=ENCODER_VERSION)
    hidden = torch.randn(7, MODEL_DIM, dtype=torch.float32)
    kia = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=3,
        k=2,
        execution_chunk_size=5,
        policy="kia",
    )
    flat = module.read_block(
        snapshot,
        hidden,
        expected_encoder_version=ENCODER_VERSION,
        width=3,
        k=2,
        execution_chunk_size=2,
        policy="flat",
    )
    difference = (kia.context_read - flat.context_read).abs()
    tolerance = 1e-5 + 1e-4 * flat.context_read.abs()
    assert torch.all(difference <= tolerance)
