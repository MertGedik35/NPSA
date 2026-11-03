"""Causal prefix-invariance audits over the existing integrated reference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from npsa.model.integrated import IntegratedNPSA, IntegratedOutput

from .schema import ANSWER_POSITION, EPISODE_LENGTH, ROUTING_BLOCK_SIZE, TARGET_POSITION
from .validation import DatasetValidationError


@dataclass(frozen=True)
class CausalAuditReport:
    snapshot_versions: tuple[int, ...]
    published_versions: tuple[int, ...]
    block_spans: tuple[tuple[int, int], ...]
    answer_prefix_length: int


def _assert_equal(left: Tensor, right: Tensor, name: str) -> None:
    try:
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    except AssertionError as error:
        raise DatasetValidationError(f"future mutation changed {name}") from error


def _assert_output_prefix_equal(
    left: IntegratedOutput,
    right: IntegratedOutput,
    *,
    stop: int,
) -> None:
    _assert_equal(left.logits[:, :stop], right.logits[:, :stop], "fused logits")
    _assert_equal(
        left.unfused_logits[:, :stop], right.unfused_logits[:, :stop], "unfused logits"
    )
    _assert_equal(
        left.pre_fusion_hidden[:, :stop],
        right.pre_fusion_hidden[:, :stop],
        "pre-fusion hidden state",
    )
    _assert_equal(
        left.fused_hidden[:, :stop], right.fused_hidden[:, :stop], "fused hidden state"
    )
    for index, (stage_left, stage_right) in enumerate(
        zip(left.stage_hidden, right.stage_hidden, strict=True)
    ):
        _assert_equal(stage_left[:, :stop], stage_right[:, :stop], f"stage {index} hidden")
    for name in left.graph_states:
        _assert_equal(
            left.graph_states[name][:, :stop],
            right.graph_states[name][:, :stop],
            f"MREH graph state {name}",
        )


def _mutate_suffix(tokens: Tensor, start: int, vocab_size: int) -> Tensor:
    mutated = tokens.clone()
    mutated[:, start:] = (mutated[:, start:] + 1) % vocab_size
    return mutated


def audit_integrated_causality(
    model: IntegratedNPSA,
    token_ids: Tensor,
    *,
    encoder_version: str = "mreh-isolation-wp2-causal-v1",
) -> CausalAuditReport:
    """Verify block visibility and answer-logit prefix invariance fail-closed."""

    if token_ids.dtype != torch.int64 or tuple(token_ids.shape) != (1, EPISODE_LENGTH):
        raise DatasetValidationError("causal audit requires int64 tokens with shape [1, 24]")
    if model.config.routing_block_size != ROUTING_BLOCK_SIZE:
        raise DatasetValidationError("causal audit requires routing block size 8")
    if model.config.max_sequence_length < EPISODE_LENGTH:
        raise DatasetValidationError("model cannot represent the registered 24-token episode")
    if model.config.vocab_size <= int(token_ids.max()):
        raise DatasetValidationError("model vocabulary is smaller than the fixture")

    model.eval()
    with torch.no_grad():
        baseline = model(
            token_ids,
            encoder_version=encoder_version,
            session_ids=("wp2-baseline",),
        )
        target_mutation = model(
            _mutate_suffix(token_ids, TARGET_POSITION, model.config.vocab_size),
            encoder_version=encoder_version,
            session_ids=("wp2-target-mutation",),
        )
        future_block_mutation = model(
            _mutate_suffix(token_ids, ROUTING_BLOCK_SIZE, model.config.vocab_size),
            encoder_version=encoder_version,
            session_ids=("wp2-future-block-mutation",),
        )
        query_block_mutation = model(
            _mutate_suffix(
                token_ids, 2 * ROUTING_BLOCK_SIZE, model.config.vocab_size
            ),
            encoder_version=encoder_version,
            session_ids=("wp2-query-block-mutation",),
        )

    _assert_output_prefix_equal(
        baseline, target_mutation, stop=ANSWER_POSITION + 1
    )
    _assert_output_prefix_equal(
        baseline, future_block_mutation, stop=ROUTING_BLOCK_SIZE
    )
    _assert_output_prefix_equal(
        baseline, query_block_mutation, stop=2 * ROUTING_BLOCK_SIZE
    )

    baseline_blocks = baseline.session_traces[0].blocks
    target_blocks = target_mutation.session_traces[0].blocks
    query_mutation_blocks = query_block_mutation.session_traces[0].blocks
    if (
        len(baseline_blocks) != 3
        or len(target_blocks) != 3
        or len(query_mutation_blocks) != 3
    ):
        raise DatasetValidationError("registered episode must execute as three blocks")
    expected_spans = ((1, 8), (9, 16), (17, 24))
    actual_spans = tuple((block.token_start, block.token_end) for block in baseline_blocks)
    if actual_spans != expected_spans:
        raise DatasetValidationError("absolute routing-block spans are incorrect")

    for chunk_id, (baseline_block, target_block, query_block) in enumerate(
        zip(baseline_blocks, target_blocks, query_mutation_blocks, strict=True)
    ):
        if baseline_block.chunk_id != chunk_id:
            raise DatasetValidationError("chunk IDs are not append-only")
        if baseline_block.snapshot_version != chunk_id:
            raise DatasetValidationError("block-start snapshot version is incorrect")
        if baseline_block.published_version != chunk_id + 1:
            raise DatasetValidationError("publication did not occur at the block boundary")
        baseline_block.prepared.snapshot.validate()
        if baseline_block.prepared.snapshot.root.chunk_count != chunk_id:
            raise DatasetValidationError("current block became visible before publication")
        if any(
            int(candidate) >= chunk_id
            for candidate in baseline_block.prepared.shortlist_ids.tolist()
        ):
            raise DatasetValidationError("routing shortlist contains current/future chunks")
        for stage_read in baseline_block.stage_reads:
            if any(
                int(candidate) >= chunk_id
                for candidate in stage_read.selected_chunk_ids.flatten().tolist()
            ):
                raise DatasetValidationError("KIA read contains current/future chunks")
        _assert_equal(
            baseline_block.prepared.block_query,
            target_block.prepared.block_query,
            f"block {chunk_id} routing query",
        )
        if not torch.equal(
            baseline_block.prepared.shortlist_ids,
            target_block.prepared.shortlist_ids,
        ):
            raise DatasetValidationError("future target changed the routing shortlist")
        _assert_equal(
            baseline_block.prepared.block_query,
            query_block.prepared.block_query,
            f"block {chunk_id} routing query under query-block mutation",
        )
        if not torch.equal(
            baseline_block.prepared.shortlist_ids,
            query_block.prepared.shortlist_ids,
        ):
            raise DatasetValidationError("future query changed the routing shortlist")

    answer_block_offset = ANSWER_POSITION - 2 * ROUTING_BLOCK_SIZE
    for stage_index, (left_read, right_read) in enumerate(
        zip(
            baseline_blocks[2].stage_reads,
            target_blocks[2].stage_reads,
            strict=True,
        )
    ):
        _assert_equal(
            left_read.context_read[: answer_block_offset + 1],
            right_read.context_read[: answer_block_offset + 1],
            f"stage {stage_index} answer-prefix KIA context",
        )

    return CausalAuditReport(
        snapshot_versions=tuple(block.snapshot_version for block in baseline_blocks),
        published_versions=tuple(block.published_version for block in baseline_blocks),
        block_spans=actual_spans,
        answer_prefix_length=ANSWER_POSITION + 1,
    )
