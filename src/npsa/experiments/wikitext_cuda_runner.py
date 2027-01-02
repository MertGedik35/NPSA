"""Registered, single-GPU WikiText engineering pilot; preparation grants no GO."""
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import torch

from npsa.experiments.causal_training import (
    CausalTrainingEngine, ExecutionPermit, _canonical, _require_digest, _sha,
    architecture_sha256, model_state_sha256,
)
from npsa.experiments.cuda_training import (
    CudaCausalTrainingEngine, CudaTrainingPlan, DEVICE, cuda_model_state_sha256,
    cuda_runtime_metadata, cuda_runtime_sha256,
)
from npsa.experiments.model_factory import (
    build_reference, parameter_budget, proposed_wikitext_reference, proposed_wikitext_grid,
)
from npsa.experiments.transformer_baseline import build_transformer
from npsa.experiments.wikitext import DATASET_ID, REVISION, load_wikitext
from npsa.experiments.wikitext_pilot import PilotSettings, _split_summary

ROLES = ("npsa", "transformer")
RUN_SCHEMA = "npsa-wikitext-cuda-pilot-v1"
PAIR_SCHEMA = "npsa-wikitext-cuda-pair-v1"
GO_SCHEMA = "npsa-wikitext-pilot-go-v1"


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read_json(path, *, expected_file_sha256=None):
    raw = Path(path).read_bytes()
    if expected_file_sha256 is not None:
        _require_digest(expected_file_sha256)
        if _sha(raw) != expected_file_sha256:
            raise ValueError("registered file digest mismatch")
    value = json.loads(raw, object_pairs_hook=_unique_pairs)
    if type(value) is not dict:
        raise ValueError("JSON object required")
    return value


def check_digest(value, field, expected):
    _require_digest(expected)
    if value.get(field) != expected or _sha(_canonical(
            {k: v for k, v in value.items() if k != field})) != expected:
        raise ValueError(f"{field} mismatch")


def select_validation(split, count, seed):
    """Fixed, content-manifest-bound sample of official validation windows."""
    if split.split != "validation" or type(count) is not int or not 1 <= count <= len(split.examples):
        raise ValueError("invalid validation window budget")
    if type(seed) is not int or seed < 0:
        raise ValueError("invalid validation selection seed")
    indices = tuple(sorted(sorted(range(len(split.examples)), key=lambda i: (
        _sha(_canonical(["validation-window-v1", seed, split.manifest_sha256, i])), i))[:count]))
    return replace(split, examples=tuple(split.examples[i] for i in indices)), indices


@dataclass(frozen=True)
class RegisteredCudaPlan(CudaTrainingPlan):
    proposal_sha256: str
    arm: str

    def __post_init__(self):
        super().__post_init__()
        _require_digest(self.proposal_sha256)
        if self.arm not in ROLES:
            raise ValueError("unknown paired arm")

    @property
    def sha256(self):
        return _sha(_canonical({"schema": RUN_SCHEMA, **asdict(self)}))


@dataclass(frozen=True)
class PilotPermit(ExecutionPermit):
    pair_sha256: str
    go_file_sha256: str

    def __post_init__(self):
        super().__post_init__()
        _require_digest(self.pair_sha256)
        _require_digest(self.go_file_sha256)
        if self.scope != "recorded-go":
            raise ValueError("registered GO required")


def authorize(pair, *, expected_pair_sha256, go_file, expected_go_file_sha256, arm):
    """Verify caller-pinned GO bytes and both plan identities; not authentication."""
    check_digest(pair, "pair_sha256", expected_pair_sha256)
    if pair.get("schema") != PAIR_SCHEMA or pair.get("status") != "PREPARED_NO_GO":
        raise ValueError("unrecognized paired preparation")
    if arm not in ROLES or set(pair["plans"]) != set(ROLES):
        raise ValueError("exactly two registered arms required")
    plans = {name: RegisteredCudaPlan(**pair["plans"][name]) for name in ROLES}
    if any(p.arm != name for name, p in plans.items()):
        raise ValueError("arm identity mismatch")
    go = read_json(go_file, expected_file_sha256=expected_go_file_sha256)
    if (set(go) != {"schema", "decision", "scope", "pair_sha256", "plan_sha256", "record"}
            or go["schema"] != GO_SCHEMA or go["decision"] != "GO"
            or go["scope"] != "paired-engineering-pilot"
            or go["pair_sha256"] != expected_pair_sha256
            or go["plan_sha256"] != {name: p.sha256 for name, p in plans.items()}
            or not isinstance(go["record"], str) or not go["record"].strip()):
        raise ValueError("GO does not authorize this exact paired pilot")
    return PilotPermit(plans[arm].sha256, "recorded-go", go["record"],
                       expected_pair_sha256, expected_go_file_sha256)


class RegisteredCudaPilotEngine(CudaCausalTrainingEngine):
    """Separate schema for approved real-data pilot; fixture engine unchanged."""
    _checkpoint_schema = RUN_SCHEMA

    def __init__(self, model, train, validation, plan, permit):
        if type(plan) is not RegisteredCudaPlan or type(permit) is not PilotPermit:
            raise ValueError("registered plan and externally verified GO permit required")
        if (train.dataset_id != DATASET_ID or validation.dataset_id != DATASET_ID
                or train.revision != REVISION or validation.revision != REVISION):
            raise ValueError("only pinned WikiText pilot data permitted")
        if plan.runtime_sha256 != cuda_runtime_sha256():
            raise ValueError("runtime does not bind registered plan")
        # Reuse unchanged CPU engine control flow with inherited CUDA hooks;
        # fixture-only constructor is intentionally not altered.
        CausalTrainingEngine.__init__(self, model, train, validation, plan, permit)


def prepare_pair(directory, proposal, *, expected_proposal_sha256, code_revision,
                 validation_windows=128, validation_seed=456):
    """Reverify official data and exact model initialization, no forward or step."""
    check_digest(proposal, "proposal_sha256", expected_proposal_sha256)
    if (proposal.get("schema") != "npsa-wikitext-pilot-proposal-v1"
            or proposal.get("status") != "PROPOSAL_ONLY_NO_GO"
            or proposal.get("dataset_id") != DATASET_ID
            or proposal.get("dataset_revision") != REVISION):
        raise ValueError("unrecognized pinned proposal")
    runtime = cuda_runtime_metadata()
    runtime_sha = _sha(_canonical(runtime))
    settings = PilotSettings(**proposal["settings"])
    spec = proposed_wikitext_reference()
    if proposal["max_sequence_length"] != spec.config.max_sequence_length:
        raise ValueError("sequence length mismatch")
    prepared = load_wikitext(directory, max_sequence_length=spec.config.max_sequence_length,
                             context_bytes=settings.context_bytes, allow_repeated_train_titles=True)
    if [_split_summary(p) for p in prepared] != proposal["splits"]:
        raise ValueError("official data manifests do not bind proposal")
    train = prepared[0].split
    validation, indices = select_validation(prepared[1].split, validation_windows, validation_seed)
    # The held-out test split is never given to either training engine.
    npsa = build_reference(spec, seed=settings.seed).float()
    baseline = proposed_wikitext_grid(parameter_budget(npsa).allocated)
    transformer = build_transformer(baseline.config, seed=settings.seed).float()
    models = {"npsa": npsa, "transformer": transformer}
    plans = {}
    for arm, model in models.items():
        arch = architecture_sha256(model)
        state = model_state_sha256(model)
        proposed = proposal["models"][arm]
        if (arch != proposed["architecture_sha256"] or state != proposed["initial_state_sha256"]
                or asdict(parameter_budget(model)) != proposed["parameter_budget"]):
            raise ValueError(f"{arm}: initialization differs from reviewed proposal; new proposal required")
        # Verify actual transfer, not independent GPU initialization.
        model.to(DEVICE)
        if cuda_model_state_sha256(model) != state or architecture_sha256(model) != arch:
            raise ValueError(f"{arm}: CUDA transfer identity mismatch")
        model.cpu()
        plans[arm] = RegisteredCudaPlan(
            f"wikitext-pilot-{arm}", code_revision, arch, state, train.manifest_sha256,
            validation.manifest_sha256, settings.order_seed, settings.batch_size, settings.max_steps,
            settings.learning_rate, settings.weight_decay, settings.max_gradient_norm,
            runtime_sha, expected_proposal_sha256, arm)
    pair = {"schema": PAIR_SCHEMA, "status": "PREPARED_NO_GO",
            "code_revision": code_revision, "proposal_sha256": expected_proposal_sha256,
            "runtime": runtime, "validation_policy": "fixed-hash-window-sample-v1",
            "validation_seed": validation_seed, "validation_indices": list(indices),
            "validation_full_manifest_sha256": prepared[1].split.manifest_sha256,
            "test_manifest_sha256": prepared[2].split.manifest_sha256,
            "validation_targets": sum(sum(e.target_mask) for e in validation.examples),
            "plans": {arm: asdict(plan) for arm, plan in plans.items()},
            "plan_sha256": {arm: plan.sha256 for arm, plan in plans.items()},
            "measurement_scope": "engineering-only synchronized step time including integrity checks"}
    pair["pair_sha256"] = _sha(_canonical(pair))
    return pair, models, train, validation


def quality_metrics(loss_sum, target_count):
    if (type(target_count) is not int or target_count < 1
            or not math.isfinite(loss_sum) or loss_sum < 0):
        raise ValueError("invalid next-byte loss")
    nll = loss_sum / target_count
    # JSON cannot represent infinity; fail closed rather than silently overflow.
    perplexity = math.exp(nll)
    return {"nll_per_byte": nll, "bits_per_byte": nll / math.log(2),
            "byte_perplexity": perplexity, "target_bytes": target_count}
