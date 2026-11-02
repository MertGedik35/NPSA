from __future__ import annotations

from dataclasses import replace

import pytest

from npsa.experiments.mreh_isolation import (
    DatasetValidationError,
    LayoutTemplate,
    MemorizationSelection,
    QueryFamily,
    Split,
    generate_fixture_episode,
    seal_episode,
    select_memorization_episodes,
    validate_semantic_overlap,
)

from mreh_isolation_helpers import SOURCE_COMMIT, episode_spec


def _matrix(overrides=None):
    result = {
        Split.TRAIN: (),
        Split.SEEN_COMPOSITION: (),
        Split.UNSEEN_BINDING: (),
        Split.HELDOUT_COMPOSITION: (),
    }
    if overrides is not None:
        result.update(overrides)
    return result


def _generated(split: Split, episode_id: int, family: QueryFamily):
    return generate_fixture_episode(
        source_commit=SOURCE_COMMIT,
        split=split,
        dataset_seed=20261102,
        episode_id=episode_id,
        query_family=family,
    )


def test_semantic_overlap_accepts_disjoint_fixture_and_exact_memorization() -> None:
    train = (
        _generated(Split.TRAIN, 0, QueryFamily.DIRECT),
        _generated(Split.TRAIN, 1, QueryFamily.COMPOSITION),
    )
    memorization = select_memorization_episodes(train, per_family=1)
    report = validate_semantic_overlap(
        _matrix({Split.TRAIN: train}),
        memorization=memorization,
    )
    assert report.pairwise_comparisons == 6
    assert report.memorization_count == 2


def test_semantic_overlap_accepts_all_disjoint_domains() -> None:
    train = (
        _generated(Split.TRAIN, 0, QueryFamily.DIRECT),
        _generated(Split.TRAIN, 1, QueryFamily.COMPOSITION),
    )
    report = validate_semantic_overlap(
        {
            Split.TRAIN: train,
            Split.SEEN_COMPOSITION: (
                _generated(Split.SEEN_COMPOSITION, 101, QueryFamily.COMPOSITION),
            ),
            Split.UNSEEN_BINDING: (
                _generated(Split.UNSEEN_BINDING, 202, QueryFamily.DIRECT),
            ),
            Split.HELDOUT_COMPOSITION: (
                _generated(Split.HELDOUT_COMPOSITION, 303, QueryFamily.COMPOSITION),
            ),
        },
        memorization=select_memorization_episodes(train, per_family=1),
    )
    assert report.pairwise_comparisons == 6
    assert report.memorization_count == 2


def test_semantic_overlap_rejects_fact_binding_and_signature_duplicates() -> None:
    train_composition = seal_episode(
        episode_spec(query_family=QueryFamily.COMPOSITION)
    )
    duplicate = seal_episode(
        replace(
            train_composition.spec,
            split=Split.SEEN_COMPOSITION,
            episode_id=99,
            template=LayoutTemplate.T1,
        )
    )
    train_direct = _generated(Split.TRAIN, 1, QueryFamily.DIRECT)
    train = (train_composition, train_direct)
    with pytest.raises(DatasetValidationError, match="directed fact triple overlap"):
        validate_semantic_overlap(
            _matrix(
                {
                    Split.TRAIN: train,
                    Split.SEEN_COMPOSITION: (duplicate,),
                }
            ),
            memorization=select_memorization_episodes(train, per_family=1),
        )


def test_memorization_labels_and_deterministic_selection_fail_closed() -> None:
    direct = _generated(Split.TRAIN, 0, QueryFamily.DIRECT)
    composition = _generated(Split.TRAIN, 1, QueryFamily.COMPOSITION)
    swapped = MemorizationSelection(
        direct_episode_hashes=(composition.hashes.episode_sha256,),
        composition_episode_hashes=(direct.hashes.episode_sha256,),
    )
    with pytest.raises(DatasetValidationError, match="direct label"):
        validate_semantic_overlap(
            _matrix({Split.TRAIN: (direct, composition)}),
            memorization=swapped,
        )


def test_semantic_overlap_rejects_missing_matrix_and_within_split_duplicate() -> None:
    direct = _generated(Split.TRAIN, 0, QueryFamily.DIRECT)
    composition = _generated(Split.TRAIN, 1, QueryFamily.COMPOSITION)
    memorization = select_memorization_episodes((direct, composition), per_family=1)
    with pytest.raises(DatasetValidationError, match="complete non-memorization matrix"):
        validate_semantic_overlap(
            {Split.TRAIN: (direct, composition)}, memorization=memorization
        )

    duplicate = seal_episode(replace(direct.spec, episode_id=2))
    with pytest.raises(DatasetValidationError, match="duplicate answer binding"):
        validate_semantic_overlap(
            _matrix({Split.TRAIN: (direct, composition, duplicate)}),
            memorization=memorization,
        )


def test_semantic_identity_ignores_provenance_and_source_order() -> None:
    first = episode_spec(template=LayoutTemplate.T0, episode_id=1, dataset_seed=1)
    second = replace(
        first,
        template=LayoutTemplate.T1,
        episode_id=999,
        dataset_seed=20261102,
    )
    assert first.fact_triple_keys == second.fact_triple_keys
    assert first.answer_binding_key == second.answer_binding_key
    assert first.canonical_episode_signature == second.canonical_episode_signature
    assert first.metadata_primitive != second.metadata_primitive
