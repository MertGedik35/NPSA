"""Opt-in Rank KIA paired runner; frozen engine and its checkpoint schema unchanged.

Run as a dedicated, single-threaded process from a clean frozen checkout with
the experimental modules on PYTHONPATH. No real-data step without a new GO.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

from npsa.experiments.causal_training import CausalTrainingEngine, _canonical, _sha, _require_digest
from npsa.experiments.cuda_training import CudaCausalTrainingEngine, cuda_runtime_sha256, IntegratedNPSA, CausalTransformer
from npsa.experiments.wikitext_cuda_runner import (
    ROLES, RegisteredCudaPlan, PilotPermit, check_digest, read_json, prepare_pair,
    DATASET_ID, REVISION,
)
import run_wikitext_cuda_pilot as frozen_cli
import kia_vector_read_candidate as vector
import kia_grouped_read_candidate as grouped
import kia_exact_read_candidate as exact
import kia_batched_validation as batched

REFERENCE = "14f48eb4bf30062628592c3fcc473b0936a8db8f"
PREVIOUS_PAIR = "9eebda5faef2dc961b9bfff6e0522788dbb63cae4be4e75b0ca137187cfa6f0f"
FALLBACK_EVIDENCE = "3fbbe384d54a9983f7bed3aec36dce7adcbff819fc197142174c88cdbe82af62"
RUN_SCHEMA = "npsa-wikitext-rank-cuda-pilot-v1"
PAIR_SCHEMA = "npsa-wikitext-rank-cuda-pair-v1"
GO_SCHEMA = "npsa-wikitext-rank-pilot-go-v1"
BACKENDS = {"npsa": "rank-kia", "transformer": "reference-transformer"}


@dataclass(frozen=True)
class RankPlan(RegisteredCudaPlan):
    reference_revision: str
    implementation_sha256: str
    backend: str

    def __post_init__(self):
        super().__post_init__()
        _require_digest(self.implementation_sha256)
        if self.reference_revision != REFERENCE or self.backend != BACKENDS[self.arm]:
            raise ValueError("rank plan identity mismatch")

    @property
    def sha256(self):
        return _sha(_canonical({"schema": RUN_SCHEMA, **asdict(self)}))


@dataclass(frozen=True)
class RankPermit(PilotPermit):
    pass


class RankStepMixin:
    """Scope both forward and backward, including rollback; validation is reference."""
    def step(self):
        if self.plan.backend == "rank-kia":
            with vector.vector_scope(mode="rank"):
                return super().step()
        return super().step()


class RankPilotEngine(RankStepMixin, CudaCausalTrainingEngine):
    _checkpoint_schema = RUN_SCHEMA

    def __init__(self, model, train, validation, plan, permit):
        if type(plan) is not RankPlan or type(permit) is not RankPermit:
            raise ValueError("rank plan and fresh GO required")
        if type(model) is not {"npsa": IntegratedNPSA, "transformer": CausalTransformer}[plan.arm]:
            raise ValueError("model does not match arm")
        if any(s.dataset_id != DATASET_ID or s.revision != REVISION for s in (train, validation)):
            raise ValueError("only pinned WikiText pilot data permitted")
        if plan.runtime_sha256 != cuda_runtime_sha256():
            raise ValueError("runtime does not bind registered plan")
        CausalTrainingEngine.__init__(self, model, train, validation, plan, permit)


def bind_pair(base, candidate_revision, manifest):
    check_digest(base, "pair_sha256", PREVIOUS_PAIR)
    if not re.fullmatch("[0-9a-f]{40}", candidate_revision) or candidate_revision == REFERENCE:
        raise ValueError("distinct full candidate revision required")
    implementation = _sha(_canonical(manifest))
    plans = {}
    for arm in ROLES:
        fields = dict(base["plans"][arm])
        fields.update(run_id=f"wikitext-rank-pilot-{arm}", code_revision=candidate_revision,
                      reference_revision=REFERENCE, implementation_sha256=implementation,
                      backend=BACKENDS[arm])
        plans[arm] = RankPlan(**fields)
    pair = {k: v for k, v in base.items() if k != "pair_sha256"}
    pair.update(schema=PAIR_SCHEMA, code_revision=candidate_revision,
                previous_pair_sha256=PREVIOUS_PAIR, reference_revision=REFERENCE,
                implementation_manifest=manifest, implementation_sha256=implementation,
                prior_fallback_evidence_sha256=FALLBACK_EVIDENCE,
                validation_backend="frozen-reference-both-arms",
                plans={arm: asdict(p) for arm, p in plans.items()},
                plan_sha256={arm: p.sha256 for arm, p in plans.items()})
    pair["pair_sha256"] = _sha(_canonical(pair))
    return pair


def authorize(pair, *, expected_pair_sha256, go_file, expected_go_file_sha256, arm):
    check_digest(pair, "pair_sha256", expected_pair_sha256)
    if (pair.get("schema") != PAIR_SCHEMA or pair.get("status") != "PREPARED_NO_GO"
            or arm not in ROLES or set(pair["plans"]) != set(ROLES)):
        raise ValueError("unrecognized rank preparation")
    plans = {name: RankPlan(**pair["plans"][name]) for name in ROLES}
    hashes = {name: p.sha256 for name,p in plans.items()}
    if hashes != pair["plan_sha256"] or any(p.arm != name for name,p in plans.items()):
        raise ValueError("arm identity mismatch")
    go = read_json(go_file, expected_file_sha256=expected_go_file_sha256)
    if (set(go) != {"schema", "decision", "scope", "pair_sha256", "plan_sha256", "record"}
            or go["schema"] != GO_SCHEMA or go["decision"] != "GO"
            or go["scope"] != "rank-kia-paired-engineering-pilot"
            or go["pair_sha256"] != expected_pair_sha256 or go["plan_sha256"] != hashes
            or not isinstance(go["record"], str) or not go["record"].strip()):
        raise ValueError("new GO does not authorize this exact rank pair")
    return RankPermit(plans[arm].sha256, "recorded-go", go["record"],
                      expected_pair_sha256, expected_go_file_sha256)


def verify_sources(candidate_revision):
    if not re.fullmatch("[0-9a-f]{40}", candidate_revision):
        raise ValueError("full candidate revision required")
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    if frozen_cli.checkout_revision() != REFERENCE:
        raise ValueError("frozen reference checkout required")

    def verify(path, revision, rel):
        expected = subprocess.check_output(["git", "-C", str(root), "show", f"{revision}:{rel}"])
        actual = Path(path).read_bytes()
        if actual != expected:
            raise ValueError(f"source differs from pinned revision: {rel}")
        return _sha(actual)

    manifest = {}
    for path in (Path(__file__), *(Path(m.__file__) for m in (vector, grouped, exact, batched))):
        rel = "scripts/experimental/" + path.name
        manifest[rel] = verify(path, candidate_revision, rel)
    frozen_path = Path(frozen_cli.__file__).resolve()
    rel = "scripts/run_wikitext_cuda_pilot.py"
    if frozen_path != root / rel:
        raise ValueError("frozen runner not imported from frozen checkout")
    verify(frozen_path, REFERENCE, rel)
    for name, module in list(sys.modules.items()):
        if name == "npsa" or name.startswith("npsa."):
            path = Path(module.__file__).resolve()
            rel = path.relative_to(root).as_posix()
            if not rel.startswith("src/npsa/"):
                raise ValueError("reference module not from frozen checkout")
            verify(path, REFERENCE, rel)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "proposal", "output-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--proposal-sha256", required=True)
    p.add_argument("--candidate-revision", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--arm", choices=ROLES)
    for name in ("pair", "go", "resume"):
        p.add_argument("--"+name, type=Path)
        p.add_argument("--"+name+"-sha256")
    p.add_argument("--segment-steps", type=int, default=10)
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args()
    fields = (args.arm, args.pair, args.pair_sha256, args.go, args.go_sha256)
    if args.execute != bool(all(fields)) or (not args.execute and any(fields)):
        p.error("execution requires pinned pair, arm and fresh GO")
    if bool(args.resume) != bool(args.resume_sha256) or (args.resume and not args.execute):
        p.error("resume requires independently registered digest and GO")
    if args.validate_only and not args.resume:
        p.error("validation recovery requires resume")
    if args.execute:
        registered = read_json(args.pair)
        permit = authorize(registered, expected_pair_sha256=args.pair_sha256,
                           go_file=args.go, expected_go_file_sha256=args.go_sha256, arm=args.arm)
    manifest = verify_sources(args.candidate_revision)
    frozen_cli.configure()
    base, models, train, validation = prepare_pair(
        args.directory, read_json(args.proposal), expected_proposal_sha256=args.proposal_sha256,
        code_revision=REFERENCE)
    pair = bind_pair(base, args.candidate_revision, manifest)
    if not args.execute:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        frozen_cli.write_new(args.output_dir / "rank-paired-preparation.json", pair)
        print(json.dumps(pair, indent=2, sort_keys=True))
        return
    if pair != registered:
        raise ValueError("fresh preparation differs from approved rank pair")
    # Dedicated process only; reuse unchanged segment/checkpoint/measurement logic.
    with patch.object(frozen_cli, "RegisteredCudaPlan", RankPlan), patch.object(
            frozen_cli, "RegisteredCudaPilotEngine", RankPilotEngine):
        frozen_cli.execute(args, pair, models, train, validation, permit)


if __name__ == "__main__":
    main()
