"""Reviewable WikiText pilot preparation; never executes a model or optimizer."""

from dataclasses import asdict, dataclass
from pathlib import Path
import re

from npsa.experiments.causal_training import (
    _canonical, _sha, _environment, architecture_sha256, model_state_sha256,
)
from npsa.experiments.model_factory import (
    build_reference, parameter_budget, proposed_wikitext_grid, proposed_wikitext_reference,
)
from npsa.experiments.transformer_baseline import build_transformer
from npsa.experiments.wikitext import DATASET_ID, REVISION, load_wikitext


@dataclass(frozen=True)
class PilotSettings:
    """Proposed, explicitly unapproved pilot; fixed equally for both arms."""
    context_bytes: int = 32
    seed: int = 1
    order_seed: int = 123
    batch_size: int = 2
    max_steps: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    max_gradient_norm: float = 1000.0

    def __post_init__(self):
        if type(self.context_bytes) is not int or not 1 <= self.context_bytes < 128:
            raise ValueError("context must be between 1 and 127 bytes")
        for value in (self.seed, self.order_seed):
            if type(value) is not int or not 0 <= value < 2**63:
                raise ValueError("nonnegative signed 64-bit seed required")
        # Reuse the established optimizer and step validation, without authorization.
        from npsa.experiments.causal_training import TrainingPlan
        TrainingPlan("validation-only", "0"*40, *("0"*64 for _ in range(4)),
                     self.order_seed, self.batch_size, self.max_steps,
                     self.learning_rate, self.weight_decay, self.max_gradient_norm)


def _split_summary(prepared):
    split = prepared.split
    return {
        "split": split.split, "parquet_sha256": prepared.parquet_sha256,
        "manifest_sha256": split.manifest_sha256,
        "rows": prepared.row_count, "documents": prepared.document_count,
        "examples": len(split.examples), "source_bytes": prepared.source_byte_count,
        "target_bytes": prepared.supervised_byte_count,
        "input_tokens": sum(len(e.token_ids) for e in split.examples),
        "tokenizer_sha256": split.tokenizer_sha256,
        "tokenizer_version": split.tokenizer_version,
        "duplicate_title_groups": prepared.duplicate_title_groups,
        "duplicate_title_excess": prepared.duplicate_title_excess,
        "duplicate_content_excess": prepared.duplicate_content_excess,
    }


def prepare_proposal(directory: str | Path, *, code_revision: str,
                     settings: PilotSettings = PilotSettings()) -> dict:
    """Hash official data, construct CPU32 initial weights, and emit no-GO proposal.

    Test split metadata is verified for overlap and accounting only. No test
    inference, loss, training, performance measurements, or CUDA allocations.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", code_revision):
        raise ValueError("full source revision required")
    if type(settings) is not PilotSettings:
        raise ValueError("explicit pilot settings required")
    spec = proposed_wikitext_reference()
    splits = load_wikitext(directory, max_sequence_length=spec.config.max_sequence_length,
                           context_bytes=settings.context_bytes, allow_repeated_train_titles=True)
    npsa = build_reference(spec, seed=settings.seed).float()
    match = proposed_wikitext_grid(parameter_budget(npsa).allocated)
    transformer = build_transformer(match.config, seed=settings.seed).float()

    def arm(model):
        return {"architecture_sha256": architecture_sha256(model),
                "initial_state_sha256": model_state_sha256(model),
                "parameter_budget": asdict(parameter_budget(model))}
    import pyarrow
    proposal = {
        "schema": "npsa-wikitext-pilot-proposal-v1",
        "status": "PROPOSAL_ONLY_NO_GO", "code_revision": code_revision,
        "initialization_environment": {**_environment(), "pyarrow": pyarrow.__version__},
        "dataset_id": DATASET_ID, "dataset_revision": REVISION,
        "max_sequence_length": spec.config.max_sequence_length,
        "settings": asdict(settings),
        "splits": [_split_summary(p) for p in splits],
        "models": {"npsa": {**arm(npsa), "construction_sha256": spec.sha256},
                   "transformer": {**arm(transformer), "config": asdict(match.config)}},
        "allocated_parameter_relative_gap": match.relative_gap,
        "baseline_candidate_count": match.candidate_count,
        "comparison": {"precision": "float32", "device": "cuda:0",
                       "loss": "masked next-byte cross entropy, summed then divided by target count",
                       "test_policy": "metadata only; no model evaluation",
                       "repeat_policy": "retain official train occurrences, same title group; validation/test strict",
                       "batch_order": "same deterministic hash order and step budget for both arms",
                       "authorization": "not granted"},
    }
    return {**proposal, "proposal_sha256": _sha(_canonical(proposal))}
