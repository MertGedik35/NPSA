from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from npsa.experiments.mreh_isolation.artifact_validation import (
    PublicationInterrupted,
    atomic_publish_directory,
)
from npsa.experiments.mreh_isolation.card_a_audit_plan import (
    materialize_card_a_c3_audit_plan,
)
from npsa.experiments.mreh_isolation.card_a_coverage_policy import (
    reject_card_a_production_pass_injection,
)
from npsa.experiments.mreh_isolation.generate import (
    MISSING_REGISTERED_DATASET_AUTHORIZATION_REQUIREMENTS,
    DatasetBundleCompleteness,
    build_registered_generation_pipeline_preview,
    classify_published_bundle_completeness,
    dry_run_registered_dataset_generation,
    episode_family_schedule,
    generate_and_publish_registered_dataset,
    generate_synthetic_split_episodes,
    publish_synthetic_fixture_dataset_bundle,
    refuse_registered_scientific_dataset_generation,
    run_registered_validation_gates,
    verify_published_dataset_bundle,
)
from npsa.experiments.mreh_isolation.manifests import (
    MAX_FIXTURE_MANIFEST_EPISODES,
    REGISTERED_DATASET_SEED,
    REGISTERED_SPLIT_SPECS,
    MemorizationSelection,
    build_fixture_manifest,
    deserialize_fixture_manifest,
    select_memorization_episodes,
)
from npsa.experiments.mreh_isolation.registered_dataset import (
    build_registered_dataset_identity_from_membership,
    publish_registered_dataset_bundle,
    serialize_registered_dataset_identity,
)
from npsa.experiments.mreh_isolation.runner_config import (
    ExecutionAuthorization,
    ExecutionMode,
)
from npsa.experiments.mreh_isolation.schema import (
    GENERATOR_VERSION,
    ContractValidationError,
    QueryFamily,
    Split,
)
from mreh_isolation_helpers import SOURCE_COMMIT, sealed_episode


def test_authorization_refusal_ignores_caller_flags() -> None:
    fake = ExecutionAuthorization(
        mode=ExecutionMode.SCIENTIFIC,
        authorization_sha256="a" * 64,
        reviewed=True,
        test_only=False,
    )
    with pytest.raises(PermissionError, match="dataset-generation-specific authorization"):
        refuse_registered_scientific_dataset_generation(
            authorization=fake,
            machine_role="registered-experiment-machine",
            reviewed=True,
            official_preflight_pass_claimed=True,
        )
    with pytest.raises(PermissionError, match="prohibited"):
        generate_and_publish_registered_dataset(
            source_commit=SOURCE_COMMIT,
            root=Path("."),
            relative_directory="datasets/registered",
            authorization=fake,
            machine_role="registered-experiment-machine",
            official_preflight_pass_claimed=True,
        )
    assert "Section 7.2" in MISSING_REGISTERED_DATASET_AUTHORIZATION_REQUIREMENTS


def test_dry_run_without_generation() -> None:
    report = dry_run_registered_dataset_generation(source_commit=SOURCE_COMMIT)
    assert report.dataset_seed == 20261102
    assert report.physical_episode_count == 3584
    assert report.registered_scientific_generation_authorized is False
    assert report.split_counts[0].split is Split.TRAIN
    assert report.split_counts[0].episode_count == 2048
    preview = build_registered_generation_pipeline_preview(source_commit=SOURCE_COMMIT)
    assert "generate_train_2048" in preview
    with pytest.raises(ContractValidationError, match="20261102"):
        dry_run_registered_dataset_generation(source_commit=SOURCE_COMMIT, dataset_seed=1)


def test_episode_family_schedule_and_synthetic_generation() -> None:
    train_spec = next(spec for spec in REGISTERED_SPLIT_SPECS if spec.split is Split.TRAIN)
    schedule = episode_family_schedule(train_spec)
    assert len(schedule) == 2048
    assert sum(1 for _, family in schedule if family is QueryFamily.DIRECT) == 1024
    episodes = generate_synthetic_split_episodes(
        source_commit=SOURCE_COMMIT,
        split=Split.TRAIN,
        dataset_seed=7,
        direct_count=2,
        composition_count=2,
    )
    assert len(episodes) == 4
    assert {ep.spec.query_family for ep in episodes} == {
        QueryFamily.DIRECT,
        QueryFamily.COMPOSITION,
    }
    with pytest.raises(ContractValidationError, match="memorization cannot be generated"):
        generate_synthetic_split_episodes(
            source_commit=SOURCE_COMMIT,
            split=Split.MEMORIZATION,
            dataset_seed=7,
            direct_count=1,
            composition_count=1,
        )
    with pytest.raises(ContractValidationError, match="20261102"):
        generate_synthetic_split_episodes(
            source_commit=SOURCE_COMMIT,
            split=Split.TRAIN,
            dataset_seed=REGISTERED_DATASET_SEED,
            direct_count=1,
            composition_count=1,
        )
    with pytest.raises(ContractValidationError, match="64-episode envelope"):
        generate_synthetic_split_episodes(
            source_commit=SOURCE_COMMIT,
            split=Split.TRAIN,
            dataset_seed=7,
            direct_count=40,
            composition_count=25,
        )


def test_synthetic_publish_and_fixture_limit(tmp_path: Path) -> None:
    auth = ExecutionAuthorization.synthetic_fixture("generate-test")
    result = publish_synthetic_fixture_dataset_bundle(
        source_commit=SOURCE_COMMIT,
        root=tmp_path,
        relative_directory="synthetic/bundle-a",
        authorization=auth,
        dataset_seed=7,
    )
    assert result.verification.completeness is DatasetBundleCompleteness.FIXTURE_SYNTHETIC
    assert result.verification.scientific_authorization_present is False
    assert (result.directory / "fixture_manifest.jsonl").is_file()
    assert (result.directory / "episodes.jsonl").is_file()
    with pytest.raises(ContractValidationError, match="20261102"):
        publish_synthetic_fixture_dataset_bundle(
            source_commit=SOURCE_COMMIT,
            root=tmp_path,
            relative_directory="synthetic/bad-seed",
            authorization=auth,
            dataset_seed=REGISTERED_DATASET_SEED,
        )
    assert MAX_FIXTURE_MANIFEST_EPISODES == 64
    with pytest.raises(PermissionError, match="explicit authorization"):
        publish_synthetic_fixture_dataset_bundle(
            source_commit=SOURCE_COMMIT,
            root=tmp_path,
            relative_directory="synthetic/unauth",
            authorization=None,
        )


def test_aggregate_over_fixture_limit_rejected_before_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from npsa.experiments.mreh_isolation import generate as generate_mod
    from npsa.experiments.mreh_isolation.generate import (
        validate_synthetic_fixture_population_request,
    )

    generation_calls: list[object] = []

    def _forbid_episode_generation(**kwargs: object) -> object:
        generation_calls.append(kwargs)
        raise AssertionError("episode generation must not run for oversized aggregate")

    monkeypatch.setattr(
        generate_mod, "generate_fixture_episode", _forbid_episode_generation
    )
    auth = ExecutionAuthorization.synthetic_fixture("aggregate-cap")
    # Individually each split is ≤64; aggregate physical population is 80.
    with pytest.raises(
        ContractValidationError, match="aggregate population exceeds"
    ):
        publish_synthetic_fixture_dataset_bundle(
            source_commit=SOURCE_COMMIT,
            root=tmp_path,
            relative_directory="synthetic/too-large",
            authorization=auth,
            dataset_seed=7,
            train_direct=20,
            train_composition=20,
            seen_composition=10,
            unseen_direct=10,
            unseen_composition=10,
            heldout_composition=10,
        )
    assert generation_calls == []
    assert not (tmp_path / "synthetic" / "too-large").exists()
    assert (
        validate_synthetic_fixture_population_request(
            dataset_seed=7,
            train_direct=2,
            train_composition=2,
            seen_composition=2,
            unseen_direct=1,
            unseen_composition=1,
            heldout_composition=2,
        )
        == 10
    )
    with pytest.raises(ContractValidationError, match="nonnegative int"):
        validate_synthetic_fixture_population_request(
            dataset_seed=7,
            train_direct=True,  # type: ignore[arg-type]
            train_composition=2,
            seen_composition=2,
            unseen_direct=1,
            unseen_composition=1,
            heldout_composition=2,
        )
    with pytest.raises(ContractValidationError, match="nonnegative int"):
        validate_synthetic_fixture_population_request(
            dataset_seed=7,
            train_direct=-1,
            train_composition=2,
            seen_composition=2,
            unseen_direct=1,
            unseen_composition=1,
            heldout_composition=2,
        )


def test_invalid_counts_and_overlap_rejection() -> None:
    with pytest.raises(ContractValidationError, match="nonempty"):
        generate_synthetic_split_episodes(
            source_commit=SOURCE_COMMIT,
            split=Split.TRAIN,
            dataset_seed=7,
            direct_count=0,
            composition_count=0,
        )
    left = sealed_episode(episode_id=1, query_family=QueryFamily.DIRECT)
    right = sealed_episode(episode_id=1, query_family=QueryFamily.COMPOSITION)
    # Same episode_id in same split is a structural fixture issue for manifests.
    with pytest.raises(ContractValidationError, match="duplicate split/episode_id"):
        build_fixture_manifest((left, right))


def test_shortcut_gate_requires_authorization() -> None:
    train = generate_synthetic_split_episodes(
        source_commit=SOURCE_COMMIT,
        split=Split.TRAIN,
        dataset_seed=7,
        direct_count=2,
        composition_count=2,
    )
    # Tiny populations necessarily fail registered balance; ensure shortcut auth first.
    mem = MemorizationSelection(
        direct_episode_hashes=tuple(
            sorted(ep.hashes.episode_sha256 for ep in train if ep.spec.query_family is QueryFamily.DIRECT)
        )[:1],
        composition_episode_hashes=tuple(
            sorted(
                ep.hashes.episode_sha256
                for ep in train
                if ep.spec.query_family is QueryFamily.COMPOSITION
            )
        )[:1],
    )
    with pytest.raises(PermissionError, match="shortcut audit requires explicit"):
        run_registered_validation_gates(
            episodes_by_split={
                Split.TRAIN: train,
                Split.SEEN_COMPOSITION: train,
                Split.UNSEEN_BINDING: train,
                Split.HELDOUT_COMPOSITION: train,
            },
            memorization=mem,
            authorize_shortcut_audit=False,
        )


def test_identity_only_versus_missing_completeness(tmp_path: Path) -> None:
    def digest(label: str) -> str:
        return hashlib.sha256(label.encode("utf-8")).hexdigest()

    train = tuple(sorted(digest(f"train-{i}") for i in range(2048)))
    memorization = MemorizationSelection(
        direct_episode_hashes=train[:256],
        composition_episode_hashes=train[256:512],
    )
    membership = {
        Split.TRAIN: train,
        Split.MEMORIZATION: tuple(sorted(memorization.episode_hashes)),
        Split.SEEN_COMPOSITION: tuple(sorted(digest(f"seen-{i}") for i in range(512))),
        Split.UNSEEN_BINDING: tuple(sorted(digest(f"unseen-{i}") for i in range(512))),
        Split.HELDOUT_COMPOSITION: tuple(
            sorted(digest(f"heldout-{i}") for i in range(512))
        ),
    }
    identity = build_registered_dataset_identity_from_membership(
        generator_version=GENERATOR_VERSION,
        source_commit=SOURCE_COMMIT,
        dataset_seed=REGISTERED_DATASET_SEED,
        split_episode_hashes=membership,
        memorization_selection=memorization,
    )
    published = publish_registered_dataset_bundle(
        root=tmp_path,
        relative_directory="datasets/identity-only",
        identity=identity,
    )
    assert (
        classify_published_bundle_completeness(published)
        is DatasetBundleCompleteness.IDENTITY_ONLY
    )
    summary = verify_published_dataset_bundle(published)
    assert summary.episode_bodies_verified is False
    assert summary.scientific_authorization_present is False
    assert any("identity-only" in note for note in summary.notes)
    assert classify_published_bundle_completeness(tmp_path / "missing") is (
        DatasetBundleCompleteness.MISSING
    )


def test_unsafe_path_and_interrupted_publication(tmp_path: Path) -> None:
    with pytest.raises(ContractValidationError, match="normalized relative POSIX"):
        publish_synthetic_fixture_dataset_bundle(
            source_commit=SOURCE_COMMIT,
            root=tmp_path,
            relative_directory="../escape",
            authorization=ExecutionAuthorization.synthetic_fixture("path"),
        )
    with pytest.raises(PublicationInterrupted):
        atomic_publish_directory(
            root=tmp_path,
            relative_directory="partial/bundle",
            child_artifacts={"child.jsonl": b'{"ok":true}\n'},
            final_manifest_name="final.jsonl",
            final_manifest_bytes=b'{"final":true}\n',
            inject_interruption=True,
        )
    assert not (tmp_path / "partial" / "bundle").exists()
    assert (tmp_path / ".quarantine").exists()


def test_card_a_planner_compatibility_and_pass_firewall() -> None:
    def digest(label: str) -> str:
        return hashlib.sha256(label.encode("utf-8")).hexdigest()

    train_episodes = tuple(
        sealed_episode(
            episode_id=index,
            query_family=(
                QueryFamily.DIRECT if index < 1024 else QueryFamily.COMPOSITION
            ),
        )
        for index in range(2048)
    )
    memorization = select_memorization_episodes(train_episodes, per_family=256)
    train_hashes = tuple(
        sorted(episode.hashes.episode_sha256 for episode in train_episodes)
    )
    membership = {
        Split.TRAIN: train_hashes,
        Split.MEMORIZATION: tuple(sorted(memorization.episode_hashes)),
        Split.SEEN_COMPOSITION: tuple(sorted(digest(f"seen-{i}") for i in range(512))),
        Split.UNSEEN_BINDING: tuple(sorted(digest(f"unseen-{i}") for i in range(512))),
        Split.HELDOUT_COMPOSITION: tuple(
            sorted(digest(f"heldout-{i}") for i in range(512))
        ),
    }
    identity = build_registered_dataset_identity_from_membership(
        generator_version=GENERATOR_VERSION,
        source_commit=SOURCE_COMMIT,
        dataset_seed=REGISTERED_DATASET_SEED,
        split_episode_hashes=membership,
        memorization_selection=memorization,
    )
    plan = materialize_card_a_c3_audit_plan(
        dataset_manifest_sha256=identity.dataset_manifest_sha256,
        registered_dataset_identity_bytes=serialize_registered_dataset_identity(
            identity
        ),
        domain_episode_hashes=identity.domain_episode_hashes(),
        train_episodes=train_episodes,
        memorization_selection=memorization,
        synthetic_fixture=False,
    )
    assert plan.registered_population_complete is True
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        reject_card_a_production_pass_injection()


def test_corrupted_canonical_bytes_rejected(tmp_path: Path) -> None:
    auth = ExecutionAuthorization.synthetic_fixture("corrupt")
    result = publish_synthetic_fixture_dataset_bundle(
        source_commit=SOURCE_COMMIT,
        root=tmp_path,
        relative_directory="synthetic/ok",
        authorization=auth,
    )
    target = result.directory / "fixture_manifest.jsonl"
    target.write_bytes(target.read_bytes()[:-1] + b" \n")
    with pytest.raises(ContractValidationError):
        deserialize_fixture_manifest(target.read_bytes())
