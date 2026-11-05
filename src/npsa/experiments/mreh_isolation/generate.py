"""Registered G0-MREH dataset generation entrypoint (fail-closed for science).

Modes
-----
* SYNTHETIC: small non-scientific fixtures for software tests on the developer laptop.
* DRY_RUN: inspect frozen plan, artifact names and authorization prerequisites without
  generating registered episode bodies.
* REGISTERED_SCIENTIFIC: remains prohibited under ``0.1.3-draft`` until official §7.2
  preflight PASS and an explicit dataset-generation GO are recorded in a contract-
  defined authorization format (not currently specified).

Caller-supplied ``reviewed=True``, ``machine_role``, or an arbitrary authorization
digest is not independent proof of scientific dataset-generation authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping

from .artifact_validation import (
    atomic_publish_directory,
    require_git_sha,
    require_sha256,
)
from .balance import (
    SplitCountSummary,
    validate_fixture_balance,
    validate_registered_count_plan,
    validate_registered_dataset_balance,
)
from .dataset_generation_authorization import (
    DatasetGenerationAuthorizationCandidate,
    DatasetGenerationAuthorizationCrossRefs,
    refuse_authorized_registered_dataset_generation,
    verify_dataset_generation_authorization_candidate,
)
from .generator import generate_fixture_episode
from .manifests import (
    MAX_FIXTURE_MANIFEST_EPISODES,
    REGISTERED_DATASET_SEED,
    MemorizationSelection,
    SplitSpec,
    allocate_relation_pairs,
    build_fixture_manifest,
    registered_dataset_plan,
    select_memorization_episodes,
    serialize_fixture_manifest,
)
from .overlap import validate_semantic_overlap
from .registered_dataset import (
    DATASET_MANIFEST_FILENAME,
    EPISODES_JSONL_FILENAME,
    MEMORIZATION_SELECTION_FILENAME,
    REGISTERED_PHYSICAL_EPISODE_COUNT,
    SPLIT_MANIFESTS_JSONL_FILENAME,
    RegisteredDatasetIdentity,
    assert_fixture_limit_preserved,
    verify_registered_dataset_bundle,
)
from .runner_config import (
    CONTRACT_VERSION,
    ExecutionAuthorization,
    ExecutionMode,
    require_authorization,
)
from .schema import (
    GENERATOR_VERSION,
    ContractValidationError,
    GeneratedEpisode,
    QueryFamily,
    Split,
)
from .serialization import (
    canonical_json_bytes,
    canonical_json_line,
    episode_primitive,
    sha256_hex,
)
from .shortcut_audit import apply_registered_holm, run_registered_shortcut_audit
from .validation import validate_episode_contract


MISSING_REGISTERED_DATASET_AUTHORIZATION_REQUIREMENTS = (
    "contract 0.1.3-draft does not define a dataset-generation-specific authorization "
    "schema; scientific dataset generation additionally requires recorded official "
    "Section 7.2 CPU preflight PASS on a selected experiment machine and an explicit "
    "dataset-generation GO. Caller-declared reviewed flags, machine_role labels, or "
    "arbitrary authorization digests are not independent proof of that GO."
)

REQUIRED_REGISTERED_ARTIFACT_NAMES = (
    DATASET_MANIFEST_FILENAME,
    SPLIT_MANIFESTS_JSONL_FILENAME,
    MEMORIZATION_SELECTION_FILENAME,
    EPISODES_JSONL_FILENAME,
)

REQUIRED_REGISTERED_GATES = (
    "validate_episode_contract",
    "validate_registered_count_plan",
    "validate_registered_dataset_balance",
    "validate_semantic_overlap",
    "run_registered_shortcut_audit(unseen_binding)",
    "run_registered_shortcut_audit(heldout_composition)",
    "apply_registered_holm",
    "build_registered_dataset_identity_from_episodes",
    "publish_registered_dataset_bundle",
    "verify_registered_dataset_bundle(full_physical_bodies)",
)


class DatasetGenerationMode(str, Enum):
    SYNTHETIC = "synthetic-software-correctness"
    DRY_RUN = "registered-dataset-dry-run"
    REGISTERED_SCIENTIFIC = "registered-scientific-dataset-generation"


class DatasetBundleCompleteness(str, Enum):
    IDENTITY_ONLY = "identity_only"
    FULL_PHYSICAL_BODIES = "full_physical_bodies"
    FIXTURE_SYNTHETIC = "fixture_synthetic"
    MISSING = "missing"


@dataclass(frozen=True)
class RegisteredDatasetDryRunReport:
    contract_version: str
    generator_version: str
    dataset_seed: int
    source_commit: str
    physical_episode_count: int
    split_counts: tuple[SplitCountSummary, ...]
    memorization_per_family: int
    required_artifact_names: tuple[str, ...]
    required_gates: tuple[str, ...]
    authorization_boundary: str
    registered_scientific_generation_authorized: bool
    plan_digest_sha256: str

    def __post_init__(self) -> None:
        if self.registered_scientific_generation_authorized:
            raise ContractValidationError(
                "dry-run reports cannot claim registered scientific generation is authorized"
            )
        if self.dataset_seed != REGISTERED_DATASET_SEED:
            raise ContractValidationError("dry-run dataset seed must remain 20261102")
        require_git_sha("source_commit", self.source_commit)
        require_sha256("plan_digest_sha256", self.plan_digest_sha256)


@dataclass(frozen=True)
class DatasetVerificationSummary:
    dataset_manifest_sha256: str
    completeness: DatasetBundleCompleteness
    physical_episode_count: int | None
    identity_verified: bool
    episode_bodies_verified: bool
    scientific_authorization_present: bool
    notes: tuple[str, ...]

    def __post_init__(self) -> None:
        require_sha256("dataset_manifest_sha256", self.dataset_manifest_sha256)
        if not isinstance(self.completeness, DatasetBundleCompleteness):
            raise ContractValidationError("completeness must be DatasetBundleCompleteness")
        if self.completeness is DatasetBundleCompleteness.FULL_PHYSICAL_BODIES:
            if not self.episode_bodies_verified or self.physical_episode_count is None:
                raise ContractValidationError(
                    "full-body completeness requires verified episode bodies"
                )
        if self.scientific_authorization_present:
            raise ContractValidationError(
                "verification summaries under 0.1.3-draft cannot claim scientific authorization"
            )


@dataclass(frozen=True)
class SyntheticDatasetPublicationResult:
    directory: Path
    fixture_manifest_sha256: str
    verification: DatasetVerificationSummary
    episodes: tuple[GeneratedEpisode, ...]
    memorization: MemorizationSelection


def refuse_registered_scientific_dataset_generation(
    *,
    authorization: ExecutionAuthorization | None = None,
    machine_role: str | None = None,
    reviewed: bool | None = None,
    official_preflight_pass_claimed: bool = False,
    dataset_authorization_candidate: DatasetGenerationAuthorizationCandidate | None = None,
    dataset_authorization_cross_refs: DatasetGenerationAuthorizationCrossRefs | None = None,
) -> None:
    """Fail closed: registered scientific dataset generation is not authorized."""

    del machine_role, reviewed, official_preflight_pass_claimed
    if authorization is not None:
        require_sha256("authorization_sha256", authorization.authorization_sha256)
    if dataset_authorization_candidate is not None:
        verification = verify_dataset_generation_authorization_candidate(
            dataset_authorization_candidate,
            cross_refs=dataset_authorization_cross_refs,
            execution_authorization=authorization,
        )
        refuse_authorized_registered_dataset_generation(verification)
    raise PermissionError(
        "registered scientific dataset generation is prohibited: "
        + MISSING_REGISTERED_DATASET_AUTHORIZATION_REQUIREMENTS
    )


def dry_run_registered_dataset_generation(
    *,
    source_commit: str,
    dataset_seed: int = REGISTERED_DATASET_SEED,
) -> RegisteredDatasetDryRunReport:
    """Inspect frozen plan and prerequisites without generating episode bodies."""

    require_git_sha("source_commit", source_commit)
    if dataset_seed != REGISTERED_DATASET_SEED:
        raise ContractValidationError("registered dataset seed must be exactly 20261102")
    plan = registered_dataset_plan(dataset_seed)
    if GENERATOR_VERSION != "0.1":
        raise ContractValidationError("unexpected generator_version for dry-run")
    summaries = tuple(
        SplitCountSummary(
            split=spec.split,
            episode_count=spec.episode_count,
            direct_count=spec.direct_count,
            composition_count=spec.composition_count,
        )
        for spec in plan.split_specs
    )
    placeholder_direct = tuple(f"{index:064x}" for index in range(256))
    placeholder_composition = tuple(f"{index:064x}" for index in range(256, 512))
    memorization = MemorizationSelection(
        direct_episode_hashes=placeholder_direct,
        composition_episode_hashes=placeholder_composition,
    )
    validate_registered_count_plan(
        {summary.split: summary for summary in summaries},
        memorization=memorization,
    )
    plan_digest = sha256_hex(
        canonical_json_bytes(
            {
                "authorization_boundary": MISSING_REGISTERED_DATASET_AUTHORIZATION_REQUIREMENTS,
                "contract_version": CONTRACT_VERSION,
                "dataset_seed": dataset_seed,
                "generator_version": GENERATOR_VERSION,
                "physical_episode_count": REGISTERED_PHYSICAL_EPISODE_COUNT,
                "plan": plan.primitive(),
                "required_artifact_names": list(REQUIRED_REGISTERED_ARTIFACT_NAMES),
                "required_gates": list(REQUIRED_REGISTERED_GATES),
                "source_commit": source_commit,
            }
        )
    )
    return RegisteredDatasetDryRunReport(
        contract_version=CONTRACT_VERSION,
        generator_version=GENERATOR_VERSION,
        dataset_seed=dataset_seed,
        source_commit=source_commit,
        physical_episode_count=REGISTERED_PHYSICAL_EPISODE_COUNT,
        split_counts=summaries,
        memorization_per_family=plan.memorization_per_family,
        required_artifact_names=REQUIRED_REGISTERED_ARTIFACT_NAMES,
        required_gates=REQUIRED_REGISTERED_GATES,
        authorization_boundary=MISSING_REGISTERED_DATASET_AUTHORIZATION_REQUIREMENTS,
        registered_scientific_generation_authorized=False,
        plan_digest_sha256=plan_digest,
    )


def episode_family_schedule(spec: SplitSpec) -> tuple[tuple[int, QueryFamily], ...]:
    """Deterministic episode_id × query-family schedule for one registered split."""

    if not spec.generated:
        raise ContractValidationError("memorization has no generated episode schedule")
    schedule: list[tuple[int, QueryFamily]] = []
    next_id = 0
    for _ in range(spec.direct_count):
        schedule.append((next_id, QueryFamily.DIRECT))
        next_id += 1
    for _ in range(spec.composition_count):
        schedule.append((next_id, QueryFamily.COMPOSITION))
        next_id += 1
    if len(schedule) != spec.episode_count:
        raise ContractValidationError("family schedule length disagrees with split spec")
    return tuple(schedule)


def _require_nonnegative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractValidationError(f"{name} must be a nonnegative int")
    return value


def validate_synthetic_fixture_population_request(
    *,
    dataset_seed: object,
    train_direct: object,
    train_composition: object,
    seen_composition: object,
    unseen_direct: object,
    unseen_composition: object,
    heldout_composition: object,
    memorization_per_family: object = 1,
) -> int:
    """Validate synthetic population counts before any episode generation.

    Returns the requested physical episode total. Does not generate episodes or
    publish artifacts. Rejects registered scientific seed ``20261102`` and any
    aggregate population above the fixture 64-episode envelope.
    """

    assert_fixture_limit_preserved()
    if (
        isinstance(dataset_seed, bool)
        or not isinstance(dataset_seed, int)
        or dataset_seed < 0
    ):
        raise ContractValidationError("dataset_seed must be a nonnegative int")
    if dataset_seed == REGISTERED_DATASET_SEED:
        raise ContractValidationError(
            "synthetic fixture publication must not use registered scientific seed 20261102"
        )
    train_direct_n = _require_nonnegative_int("train_direct", train_direct)
    train_composition_n = _require_nonnegative_int(
        "train_composition", train_composition
    )
    seen_composition_n = _require_nonnegative_int(
        "seen_composition", seen_composition
    )
    unseen_direct_n = _require_nonnegative_int("unseen_direct", unseen_direct)
    unseen_composition_n = _require_nonnegative_int(
        "unseen_composition", unseen_composition
    )
    heldout_composition_n = _require_nonnegative_int(
        "heldout_composition", heldout_composition
    )
    memorization_n = _require_nonnegative_int(
        "memorization_per_family", memorization_per_family
    )
    family_totals = (
        train_direct_n + train_composition_n,
        seen_composition_n,
        unseen_direct_n + unseen_composition_n,
        heldout_composition_n,
    )
    if any(total <= 0 for total in family_totals):
        raise ContractValidationError(
            "each synthetic physical split must request a positive episode count"
        )
    for name, count in (
        ("train", train_direct_n + train_composition_n),
        ("seen_composition", seen_composition_n),
        ("unseen_binding", unseen_direct_n + unseen_composition_n),
        ("heldout_composition", heldout_composition_n),
    ):
        if count > MAX_FIXTURE_MANIFEST_EPISODES:
            raise ContractValidationError(
                f"synthetic {name} population exceeds the fixture 64-episode envelope"
            )
    physical_total = sum(family_totals)
    if physical_total > MAX_FIXTURE_MANIFEST_EPISODES:
        raise ContractValidationError(
            "synthetic fixture aggregate population exceeds the fixture "
            "64-episode envelope before generation"
        )
    if memorization_n > train_direct_n or memorization_n > train_composition_n:
        raise ContractValidationError(
            "memorization_per_family exceeds available train family counts"
        )
    if memorization_n <= 0:
        raise ContractValidationError("memorization_per_family must be positive")
    return physical_total


def generate_synthetic_split_episodes(
    *,
    source_commit: str,
    split: Split,
    dataset_seed: int,
    direct_count: int,
    composition_count: int,
    episode_id_base: int = 0,
) -> tuple[GeneratedEpisode, ...]:
    """Generate a small, explicitly synthetic split population for software tests."""

    require_git_sha("source_commit", source_commit)
    assert_fixture_limit_preserved()
    if dataset_seed == REGISTERED_DATASET_SEED:
        raise ContractValidationError(
            "synthetic generation must not use registered scientific dataset seed 20261102"
        )
    if split is Split.MEMORIZATION:
        raise ContractValidationError("memorization cannot be generated")
    direct_n = _require_nonnegative_int("direct_count", direct_count)
    composition_n = _require_nonnegative_int("composition_count", composition_count)
    total = direct_n + composition_n
    if total <= 0:
        raise ContractValidationError("synthetic split must be nonempty")
    if total > MAX_FIXTURE_MANIFEST_EPISODES:
        raise ContractValidationError(
            "synthetic generation must remain within the fixture 64-episode envelope"
        )
    episodes: list[GeneratedEpisode] = []
    next_id = episode_id_base
    for family, count in (
        (QueryFamily.DIRECT, direct_n),
        (QueryFamily.COMPOSITION, composition_n),
    ):
        for _ in range(count):
            episode = generate_fixture_episode(
                source_commit=source_commit,
                split=split,
                dataset_seed=dataset_seed,
                episode_id=next_id,
                query_family=family,
            )
            validate_episode_contract(episode)
            episodes.append(episode)
            next_id += 1
    return tuple(episodes)


def publish_synthetic_fixture_dataset_bundle(
    *,
    source_commit: str,
    root: Path,
    relative_directory: str,
    authorization: ExecutionAuthorization | None,
    dataset_seed: int = 7,
    train_direct: int = 2,
    train_composition: int = 2,
    seen_composition: int = 2,
    unseen_direct: int = 1,
    unseen_composition: int = 1,
    heldout_composition: int = 2,
    memorization_per_family: int = 1,
) -> SyntheticDatasetPublicationResult:
    """Synthetic software-test workflow using the fixture (≤64) publication path."""

    require_authorization(ExecutionMode.SYNTHETIC, authorization)
    require_git_sha("source_commit", source_commit)
    validate_synthetic_fixture_population_request(
        dataset_seed=dataset_seed,
        train_direct=train_direct,
        train_composition=train_composition,
        seen_composition=seen_composition,
        unseen_direct=unseen_direct,
        unseen_composition=unseen_composition,
        heldout_composition=heldout_composition,
        memorization_per_family=memorization_per_family,
    )
    train = generate_synthetic_split_episodes(
        source_commit=source_commit,
        split=Split.TRAIN,
        dataset_seed=dataset_seed,
        direct_count=train_direct,
        composition_count=train_composition,
    )
    seen = generate_synthetic_split_episodes(
        source_commit=source_commit,
        split=Split.SEEN_COMPOSITION,
        dataset_seed=dataset_seed,
        direct_count=0,
        composition_count=seen_composition,
    )
    unseen = generate_synthetic_split_episodes(
        source_commit=source_commit,
        split=Split.UNSEEN_BINDING,
        dataset_seed=dataset_seed,
        direct_count=unseen_direct,
        composition_count=unseen_composition,
    )
    heldout = generate_synthetic_split_episodes(
        source_commit=source_commit,
        split=Split.HELDOUT_COMPOSITION,
        dataset_seed=dataset_seed,
        direct_count=0,
        composition_count=heldout_composition,
    )
    physical = train + seen + unseen + heldout
    if len(physical) > MAX_FIXTURE_MANIFEST_EPISODES:
        raise ContractValidationError("synthetic bundle exceeds fixture episode envelope")
    allocation = allocate_relation_pairs(dataset_seed)
    validate_fixture_balance(physical, allocation=allocation)
    memorization = select_memorization_episodes(train, per_family=memorization_per_family)
    ordered = tuple(
        sorted(
            physical,
            key=lambda item: (
                item.spec.split.value,
                item.spec.episode_id,
                item.hashes.episode_sha256,
            ),
        )
    )
    fixture = build_fixture_manifest(ordered)
    episode_bytes = b"".join(
        canonical_json_line(episode_primitive(episode)) for episode in ordered
    )
    published = atomic_publish_directory(
        root=root,
        relative_directory=relative_directory,
        child_artifacts={"episodes.jsonl": episode_bytes},
        final_manifest_name="fixture_manifest.jsonl",
        final_manifest_bytes=serialize_fixture_manifest(fixture),
    )
    verification = DatasetVerificationSummary(
        dataset_manifest_sha256=fixture.dataset_manifest_sha256,
        completeness=DatasetBundleCompleteness.FIXTURE_SYNTHETIC,
        physical_episode_count=len(ordered),
        identity_verified=True,
        episode_bodies_verified=True,
        scientific_authorization_present=False,
        notes=(
            "synthetic fixture bundle; not the registered 3584-episode scientific dataset",
            "fixture 64-episode envelope preserved",
            f"memorization_count={len(memorization.episode_hashes)}",
        ),
    )
    return SyntheticDatasetPublicationResult(
        directory=published.final_directory,
        fixture_manifest_sha256=fixture.dataset_manifest_sha256,
        verification=verification,
        episodes=ordered,
        memorization=memorization,
    )


def generate_and_publish_registered_dataset(
    *,
    source_commit: str,
    root: Path,
    relative_directory: str,
    authorization: ExecutionAuthorization | None = None,
    machine_role: str | None = None,
    official_preflight_pass_claimed: bool = False,
    dataset_authorization_candidate: DatasetGenerationAuthorizationCandidate | None = None,
    dataset_authorization_cross_refs: DatasetGenerationAuthorizationCrossRefs | None = None,
) -> RegisteredDatasetIdentity:
    """Registered scientific generation entrypoint — fail-closed under 0.1.3-draft."""

    destination = relative_directory
    del root, relative_directory
    require_git_sha("source_commit", source_commit)
    bound_refs = dataset_authorization_cross_refs
    if dataset_authorization_candidate is not None and bound_refs is None:
        bound_refs = DatasetGenerationAuthorizationCrossRefs(
            expected_experiment_source_commit=source_commit,
            expected_artifact_destination=destination,
        )
    refuse_registered_scientific_dataset_generation(
        authorization=authorization,
        machine_role=machine_role,
        reviewed=None if authorization is None else authorization.reviewed,
        official_preflight_pass_claimed=official_preflight_pass_claimed,
        dataset_authorization_candidate=dataset_authorization_candidate,
        dataset_authorization_cross_refs=bound_refs,
    )
    raise AssertionError("unreachable")


def classify_published_bundle_completeness(directory: Path) -> DatasetBundleCompleteness:
    """Distinguish identity-only registered bundles from full physical-body verification."""

    if not directory.is_dir():
        return DatasetBundleCompleteness.MISSING
    try:
        verify_registered_dataset_bundle(directory)
    except (ContractValidationError, OSError, ValueError):
        return DatasetBundleCompleteness.MISSING
    if not (directory / EPISODES_JSONL_FILENAME).exists():
        return DatasetBundleCompleteness.IDENTITY_ONLY
    return DatasetBundleCompleteness.FULL_PHYSICAL_BODIES


def verify_published_dataset_bundle(directory: Path) -> DatasetVerificationSummary:
    """Disk verification summary that never invents scientific authorization."""

    completeness = classify_published_bundle_completeness(directory)
    if completeness is DatasetBundleCompleteness.MISSING:
        raise ContractValidationError("published dataset bundle failed verification")
    identity = verify_registered_dataset_bundle(directory)
    bodies = completeness is DatasetBundleCompleteness.FULL_PHYSICAL_BODIES
    notes = [
        f"completeness={completeness.value}",
        "scientific_authorization_present=false",
    ]
    if not bodies:
        notes.append(
            "identity-only bundle is not a completely verified physical dataset"
        )
    return DatasetVerificationSummary(
        dataset_manifest_sha256=identity.dataset_manifest_sha256,
        completeness=completeness,
        physical_episode_count=(
            REGISTERED_PHYSICAL_EPISODE_COUNT if bodies else None
        ),
        identity_verified=True,
        episode_bodies_verified=bodies,
        scientific_authorization_present=False,
        notes=tuple(notes),
    )


def run_registered_validation_gates(
    *,
    episodes_by_split: Mapping[Split, tuple[GeneratedEpisode, ...]],
    memorization: MemorizationSelection,
    authorize_shortcut_audit: bool = False,
) -> None:
    """Apply registered balance/overlap/shortcut gates (no generation)."""

    if not authorize_shortcut_audit:
        raise PermissionError(
            "registered shortcut audit requires explicit authorization; "
            "synthetic software tests must not enable outcome-bearing audits"
        )
    allocation = allocate_relation_pairs(REGISTERED_DATASET_SEED)
    validate_registered_dataset_balance(
        episodes_by_split,
        allocation=allocation,
        memorization=memorization,
    )
    validate_semantic_overlap(episodes_by_split, memorization=memorization)
    unseen = run_registered_shortcut_audit(
        episodes_by_split[Split.UNSEEN_BINDING],
        explicitly_authorized=True,
    )
    heldout = run_registered_shortcut_audit(
        episodes_by_split[Split.HELDOUT_COMPOSITION],
        explicitly_authorized=True,
    )
    apply_registered_holm(unseen, heldout)


def build_registered_generation_pipeline_preview(
    *,
    source_commit: str,
) -> tuple[str, ...]:
    """Ordered future pipeline steps (no episode bodies produced)."""

    dry_run_registered_dataset_generation(source_commit=source_commit)
    return (
        "load_registered_dataset_plan",
        "verify_source_commit_and_generator_version",
        "verify_dataset_seed_20261102",
        "generate_train_2048",
        "generate_seen_composition_512",
        "generate_unseen_binding_512",
        "generate_heldout_composition_512",
        "derive_memorization_256_plus_256",
        "validate_episode_bodies",
        "validate_registered_dataset_balance",
        "validate_semantic_overlap",
        "run_registered_shortcut_audits",
        "build_canonical_identity",
        "atomic_publish",
        "independent_disk_verify",
        "emit_verification_summary",
    )


__all__ = [
    "MISSING_REGISTERED_DATASET_AUTHORIZATION_REQUIREMENTS",
    "REQUIRED_REGISTERED_ARTIFACT_NAMES",
    "REQUIRED_REGISTERED_GATES",
    "DatasetBundleCompleteness",
    "DatasetGenerationMode",
    "DatasetVerificationSummary",
    "RegisteredDatasetDryRunReport",
    "SyntheticDatasetPublicationResult",
    "build_registered_generation_pipeline_preview",
    "classify_published_bundle_completeness",
    "dry_run_registered_dataset_generation",
    "episode_family_schedule",
    "generate_and_publish_registered_dataset",
    "generate_synthetic_split_episodes",
    "publish_synthetic_fixture_dataset_bundle",
    "refuse_registered_scientific_dataset_generation",
    "run_registered_validation_gates",
    "validate_synthetic_fixture_population_request",
    "verify_published_dataset_bundle",
]
