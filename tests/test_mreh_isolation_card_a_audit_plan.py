from __future__ import annotations

import hashlib

import pytest

from npsa.experiments.mreh_isolation.card_a_audit_plan import (
    CARD_A_AUDIT_CELL_COUNT,
    CardAAuditEvidenceLedger,
    aggregate_plan_execution_state,
    classify_plan_authority,
    detect_audit_cell_coverage_gaps,
    iter_card_a_audit_cells,
    materialize_card_a_c3_audit_plan,
    model_authority_key,
    reconstruct_card_a_c3_audit_plan_from_sealed_fields,
)
from npsa.experiments.mreh_isolation.card_a_coverage_policy import (
    CARD_A_AUDITED_MODEL_STATES,
    CARD_A_DOMAIN_EPISODE_COUNTS,
    CARD_A_FORWARDS_PER_EPISODE_STATE,
    CARD_A_MUTATION_CUTS,
    CARD_A_MUTATION_OPERATOR,
    CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE,
    CARD_A_PLANNED_FORWARD_COUNT,
    CARD_A_REGISTERED_ARMS,
    CARD_A_REGISTERED_SEEDS,
    CardAEvidenceState,
    reject_card_a_production_pass_injection,
)
from npsa.experiments.mreh_isolation.manifests import (
    MemorizationSelection,
    build_fixture_manifest,
    select_memorization_episodes,
    serialize_fixture_manifest,
)
from npsa.experiments.mreh_isolation.registered_dataset import (
    REGISTERED_DATASET_SEED,
    build_registered_dataset_identity_from_membership,
    serialize_registered_dataset_identity,
)
from npsa.experiments.mreh_isolation.schema import (
    GENERATOR_VERSION,
    ContractValidationError,
    LayoutTemplate,
    QueryFamily,
    Split,
)
from mreh_isolation_helpers import SOURCE_COMMIT, sealed_episode


def _synthetic_population():
    train = (
        sealed_episode(
            episode_id=1, template=LayoutTemplate.T0, query_family=QueryFamily.DIRECT
        ),
        sealed_episode(
            episode_id=2,
            template=LayoutTemplate.T0,
            query_family=QueryFamily.COMPOSITION,
        ),
    )
    memorization = select_memorization_episodes(train, per_family=1)
    domains = {
        "memorization": tuple(sorted(memorization.episode_hashes)),
        "seen_composition": (
            sealed_episode(
                episode_id=11,
                split=Split.SEEN_COMPOSITION,
                query_family=QueryFamily.COMPOSITION,
            ).hashes.episode_sha256,
        ),
        "unseen_binding": (
            sealed_episode(
                episode_id=12,
                split=Split.UNSEEN_BINDING,
                query_family=QueryFamily.DIRECT,
            ).hashes.episode_sha256,
        ),
        "heldout_composition": (
            sealed_episode(
                episode_id=13,
                split=Split.HELDOUT_COMPOSITION,
                query_family=QueryFamily.COMPOSITION,
            ).hashes.episode_sha256,
        ),
    }
    # Fixture manifest covers train only for digest provenance tests.
    dataset = build_fixture_manifest(train)
    return train, memorization, domains, dataset


def test_registered_census_constants_locked() -> None:
    assert CARD_A_AUDIT_CELL_COUNT == 122_880
    assert CARD_A_PLANNED_FORWARD_COUNT == 491_520
    assert CARD_A_AUDIT_CELL_COUNT * CARD_A_FORWARDS_PER_EPISODE_STATE == 491_520
    assert CARD_A_NORMATIVE_PRODUCTION_PASS_ACTIVE is False


def test_synthetic_plan_ordering_digest_and_reconstruction() -> None:
    train, memorization, domains, dataset = _synthetic_population()
    plan = materialize_card_a_c3_audit_plan(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        dataset_manifest_bytes=serialize_fixture_manifest(dataset),
        domain_episode_hashes=domains,
        train_episodes=train,
        memorization_selection=memorization,
        synthetic_fixture=True,
    )
    assert plan.registered_population_complete is False
    assert plan.cell_count == 5 * 30 * 2
    assert plan.forward_count == plan.cell_count * 4
    cells = list(iter_card_a_audit_cells(plan))
    assert len(cells) == plan.cell_count
    assert [item.cell_index for item in cells] == list(range(plan.cell_count))
    # Deterministic lexicographic order: domain order then hashes/arms/seeds/states.
    assert cells[0].domain == "memorization"
    assert cells[0].arm == "A"
    assert cells[0].paired_run_seed == CARD_A_REGISTERED_SEEDS[0]
    assert cells[0].audited_step == 0
    assert cells[0].required_model_authority_sha256 is None
    rebuilt = reconstruct_card_a_c3_audit_plan_from_sealed_fields(
        plan,
        train_episodes=train,
        memorization_selection=memorization,
        dataset_manifest_bytes=serialize_fixture_manifest(dataset),
    )
    assert rebuilt.plan_sha256 == plan.plan_sha256
    again = materialize_card_a_c3_audit_plan(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        domain_episode_hashes=domains,
        train_episodes=train,
        memorization_selection=memorization,
        synthetic_fixture=True,
    )
    assert again.plan_sha256 == plan.plan_sha256


def test_rejects_duplicates_missing_domains_and_wrong_digest() -> None:
    train, memorization, domains, dataset = _synthetic_population()
    broken = dict(domains)
    broken["seen_composition"] = domains["seen_composition"] + domains["seen_composition"]
    with pytest.raises(ContractValidationError, match="duplicate"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            domain_episode_hashes=broken,
            train_episodes=train,
            memorization_selection=memorization,
            synthetic_fixture=True,
        )
    missing = {key: value for key, value in domains.items() if key != "unseen_binding"}
    with pytest.raises(ContractValidationError, match="incomplete"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            domain_episode_hashes=missing,
            train_episodes=train,
            memorization_selection=memorization,
            synthetic_fixture=True,
        )
    with pytest.raises(ContractValidationError, match="dataset_manifest_bytes digest"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256="f" * 64,
            dataset_manifest_bytes=serialize_fixture_manifest(dataset),
            domain_episode_hashes=domains,
            train_episodes=train,
            memorization_selection=memorization,
            synthetic_fixture=True,
        )


def test_rejects_wrong_arm_seed_mutation_and_c2_sampling() -> None:
    train, memorization, domains, dataset = _synthetic_population()
    with pytest.raises(ContractValidationError, match="arms A, B, C"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            domain_episode_hashes=domains,
            train_episodes=train,
            memorization_selection=memorization,
            arms=("A", "B"),
            synthetic_fixture=True,
        )
    with pytest.raises(ContractValidationError, match="ten registered"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            domain_episode_hashes=domains,
            train_episodes=train,
            memorization_selection=memorization,
            paired_run_seeds=CARD_A_REGISTERED_SEEDS[:2],
            synthetic_fixture=True,
        )
    with pytest.raises(ContractValidationError, match="mutation"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            domain_episode_hashes=domains,
            train_episodes=train,
            memorization_selection=memorization,
            mutation_cuts=(21,),
            synthetic_fixture=True,
        )
    with pytest.raises(ContractValidationError, match="mutation operator"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            domain_episode_hashes=domains,
            train_episodes=train,
            memorization_selection=memorization,
            mutation_operator="token ^ 1",
            synthetic_fixture=True,
        )
    # Attempted C2-style sampling of registered census is rejected by completeness.
    with pytest.raises(ContractValidationError, match="exactly 512"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            domain_episode_hashes=domains,
            train_episodes=train,
            memorization_selection=memorization,
            synthetic_fixture=False,
        )


def test_authority_missing_and_ledger_separation() -> None:
    train, memorization, domains, dataset = _synthetic_population()
    plan = materialize_card_a_c3_audit_plan(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        domain_episode_hashes=domains,
        train_episodes=train,
        memorization_selection=memorization,
        synthetic_fixture=True,
    )
    assert classify_plan_authority(plan) is CardAEvidenceState.MISSING
    one_run = {
        model_authority_key("A", CARD_A_REGISTERED_SEEDS[0], 0): "a" * 64,
        model_authority_key("A", CARD_A_REGISTERED_SEEDS[0], 600): "b" * 64,
    }
    with_auth = materialize_card_a_c3_audit_plan(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        domain_episode_hashes=domains,
        train_episodes=train,
        memorization_selection=memorization,
        model_authority_by_run_step=one_run,
        synthetic_fixture=True,
    )
    assert classify_plan_authority(with_auth) is CardAEvidenceState.MISSING
    cells = list(iter_card_a_audit_cells(with_auth))
    matched = [
        cell
        for cell in cells
        if cell.arm == "A" and cell.paired_run_seed == CARD_A_REGISTERED_SEEDS[0]
    ]
    assert matched[0].required_model_authority_sha256 == "a" * 64
    assert matched[1].required_model_authority_sha256 == "b" * 64
    assert any(
        cell.arm == "B" and cell.required_model_authority_sha256 is None for cell in cells
    )

    empty = CardAAuditEvidenceLedger(
        plan_sha256=plan.plan_sha256,
        observed_cell_indexes=frozenset(),
        verified_cell_indexes=frozenset(),
        failed_cell_indexes=frozenset(),
    )
    assert aggregate_plan_execution_state(plan, empty) is CardAEvidenceState.MISSING
    failed = CardAAuditEvidenceLedger(
        plan_sha256=plan.plan_sha256,
        observed_cell_indexes=frozenset({0}),
        verified_cell_indexes=frozenset(),
        failed_cell_indexes=frozenset({0}),
    )
    assert aggregate_plan_execution_state(plan, failed) is CardAEvidenceState.FAIL
    complete = CardAAuditEvidenceLedger(
        plan_sha256=plan.plan_sha256,
        observed_cell_indexes=frozenset(range(plan.cell_count)),
        verified_cell_indexes=frozenset(range(plan.cell_count)),
        failed_cell_indexes=frozenset(),
    )
    # Complete planned+observed+verified evidence is still not production PASS.
    assert aggregate_plan_execution_state(plan, complete) is CardAEvidenceState.MISSING
    with pytest.raises(ContractValidationError, match="cannot inject production"):
        reject_card_a_production_pass_injection()


def test_tampered_plan_reconstruction_rejected() -> None:
    train, memorization, domains, dataset = _synthetic_population()
    plan = materialize_card_a_c3_audit_plan(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        domain_episode_hashes=domains,
        train_episodes=train,
        memorization_selection=memorization,
        synthetic_fixture=True,
    )
    flipped = MemorizationSelection(
        direct_episode_hashes=memorization.composition_episode_hashes,
        composition_episode_hashes=memorization.direct_episode_hashes,
    )
    with pytest.raises(ContractValidationError, match="train projection|tampered|non-reconstructible"):
        reconstruct_card_a_c3_audit_plan_from_sealed_fields(
            plan,
            train_episodes=train,
            memorization_selection=flipped,
        )


def test_mutation_contract_constants_match_policy() -> None:
    assert CARD_A_MUTATION_CUTS == (21, 8, 16)
    assert CARD_A_MUTATION_OPERATOR == "(token + 1) % vocab_size"
    assert CARD_A_AUDITED_MODEL_STATES == (0, 600)
    assert CARD_A_REGISTERED_ARMS == ("A", "B", "C")
    assert len(CARD_A_REGISTERED_SEEDS) == 10


def test_rejects_sealed_census_tamper_and_unbound_train_bytes() -> None:
    train, memorization, domains, dataset = _synthetic_population()
    plan = materialize_card_a_c3_audit_plan(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        dataset_manifest_bytes=serialize_fixture_manifest(dataset),
        domain_episode_hashes=domains,
        train_episodes=train,
        memorization_selection=memorization,
        synthetic_fixture=True,
    )
    with pytest.raises(ContractValidationError, match="cell_count must equal"):
        plan.__class__(
            **{
                **{key: value for key, value in plan.__dict__.items()},
                "cell_count": 1,
                "forward_count": 4,
                "plan_sha256": plan.plan_sha256,
            }
        )
    other_train = (
        sealed_episode(
            episode_id=91, template=LayoutTemplate.T0, query_family=QueryFamily.DIRECT
        ),
        sealed_episode(
            episode_id=92,
            template=LayoutTemplate.T0,
            query_family=QueryFamily.COMPOSITION,
        ),
    )
    with pytest.raises(ContractValidationError, match="sealed dataset manifest projection"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            dataset_manifest_bytes=serialize_fixture_manifest(dataset),
            domain_episode_hashes=domains,
            train_episodes=other_train,
            memorization_selection=select_memorization_episodes(other_train, per_family=1),
            synthetic_fixture=True,
        )


def _registered_c3_train_and_identity():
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
        Split.SEEN_COMPOSITION: tuple(
            sorted(digest(f"seen-{index}") for index in range(512))
        ),
        Split.UNSEEN_BINDING: tuple(
            sorted(digest(f"unseen-{index}") for index in range(512))
        ),
        Split.HELDOUT_COMPOSITION: tuple(
            sorted(digest(f"heldout-{index}") for index in range(512))
        ),
    }
    identity = build_registered_dataset_identity_from_membership(
        generator_version=GENERATOR_VERSION,
        source_commit=SOURCE_COMMIT,
        dataset_seed=REGISTERED_DATASET_SEED,
        split_episode_hashes=membership,
        memorization_selection=memorization,
    )
    return train_episodes, identity, memorization, identity.domain_episode_hashes()


def test_sha_only_full_shape_remains_non_authoritative() -> None:
    train_episodes, identity, memorization, domains = _registered_c3_train_and_identity()
    plan = materialize_card_a_c3_audit_plan(
        dataset_manifest_sha256=identity.dataset_manifest_sha256,
        domain_episode_hashes=domains,
        train_episodes=train_episodes,
        memorization_selection=memorization,
        synthetic_fixture=False,
    )
    assert plan.authoritative_registered_source is False
    assert plan.registered_population_complete is False
    assert plan.cell_count == CARD_A_AUDIT_CELL_COUNT
    assert plan.forward_count == CARD_A_PLANNED_FORWARD_COUNT


def test_authoritative_registered_identity_binds_c3_plan() -> None:
    train_episodes, identity, memorization, domains = _registered_c3_train_and_identity()
    sealed = serialize_registered_dataset_identity(identity)
    plan = materialize_card_a_c3_audit_plan(
        dataset_manifest_sha256=identity.dataset_manifest_sha256,
        registered_dataset_identity_bytes=sealed,
        domain_episode_hashes=domains,
        train_episodes=train_episodes,
        memorization_selection=memorization,
        synthetic_fixture=False,
    )
    assert plan.authoritative_registered_source is True
    assert plan.registered_population_complete is True
    assert plan.cell_count == 122_880
    assert all(
        len(plan.domain_episode_hashes[domain]) == count
        for domain, count in CARD_A_DOMAIN_EPISODE_COUNTS.items()
    )
    rebuilt = reconstruct_card_a_c3_audit_plan_from_sealed_fields(
        plan,
        train_episodes=train_episodes,
        memorization_selection=memorization,
        registered_dataset_identity_bytes=sealed,
    )
    assert rebuilt.plan_sha256 == plan.plan_sha256
    with pytest.raises(ContractValidationError, match="full sealed train episode set"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=identity.dataset_manifest_sha256,
            registered_dataset_identity_bytes=sealed,
            domain_episode_hashes=domains,
            train_episodes=(),
            memorization_selection=memorization,
            synthetic_fixture=False,
        )
    forged = list(train_episodes)
    victim = forged[0]
    forged[0] = victim.__class__(
        spec=victim.spec,
        hashes=victim.hashes.__class__(
            token_sha256=victim.hashes.token_sha256,
            metadata_sha256=victim.hashes.metadata_sha256,
            semantic_signature_sha256=victim.hashes.semantic_signature_sha256,
            episode_sha256="a" * 64,
        ),
    )
    with pytest.raises(
        ContractValidationError, match="recomputed token/metadata digests"
    ):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=identity.dataset_manifest_sha256,
            registered_dataset_identity_bytes=sealed,
            domain_episode_hashes=domains,
            train_episodes=tuple(forged),
            memorization_selection=memorization,
            synthetic_fixture=False,
        )
    with pytest.raises(ContractValidationError, match="fixture manifests cannot authorize"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=identity.dataset_manifest_sha256,
            dataset_manifest_bytes=serialize_fixture_manifest(
                build_fixture_manifest(
                    (
                        sealed_episode(episode_id=1, query_family=QueryFamily.DIRECT),
                        sealed_episode(
                            episode_id=2, query_family=QueryFamily.COMPOSITION
                        ),
                    )
                )
            ),
            domain_episode_hashes=domains,
            train_episodes=train_episodes,
            memorization_selection=memorization,
            synthetic_fixture=False,
        )


def test_rejects_incorrect_state_coverage_and_detects_cell_gaps() -> None:
    train, memorization, domains, dataset = _synthetic_population()
    with pytest.raises(ContractValidationError, match="model states"):
        materialize_card_a_c3_audit_plan(
            dataset_manifest_sha256=dataset.dataset_manifest_sha256,
            domain_episode_hashes=domains,
            train_episodes=train,
            memorization_selection=memorization,
            audited_model_states=(0,),
            synthetic_fixture=True,
        )
    plan = materialize_card_a_c3_audit_plan(
        dataset_manifest_sha256=dataset.dataset_manifest_sha256,
        domain_episode_hashes=domains,
        train_episodes=train,
        memorization_selection=memorization,
        model_authority_by_run_step={
            model_authority_key("A", CARD_A_REGISTERED_SEEDS[0], 0): "a" * 64,
        },
        synthetic_fixture=True,
    )
    assert model_authority_key("A", CARD_A_REGISTERED_SEEDS[0], 600) not in (
        plan.model_authority_by_run_step
    )
    cells = list(iter_card_a_audit_cells(plan))
    assert all(
        (
            cell.required_model_authority_sha256 == "a" * 64
            if (
                cell.arm == "A"
                and cell.paired_run_seed == CARD_A_REGISTERED_SEEDS[0]
                and cell.audited_step == 0
            )
            else cell.required_model_authority_sha256 is None
        )
        for cell in cells
    )
    missing, duplicated = detect_audit_cell_coverage_gaps(
        plan, [0, 0, 1, plan.cell_count - 1]
    )
    assert 0 in duplicated
    assert missing
    with pytest.raises(ContractValidationError, match="outside the plan"):
        detect_audit_cell_coverage_gaps(plan, [plan.cell_count])
