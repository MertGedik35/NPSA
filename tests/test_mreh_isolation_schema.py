from __future__ import annotations

from dataclasses import replace

import pytest

from npsa.experiments.mreh_isolation import (
    ANSWER_POSITION,
    EPISODE_LENGTH,
    TARGET_POSITION,
    ContractValidationError,
    FactTriple,
    GENERATOR_VERSION,
    LayoutTemplate,
    QueryFamily,
    Split,
    Token,
    seal_episode,
)

from mreh_isolation_helpers import episode_spec


def test_fact_record_is_exactly_four_tokens() -> None:
    fact = FactTriple(subject=18, relation=10, object=19)
    assert fact.tokens == (int(Token.FACT), 18, 10, 19)
    assert fact.key == (18, 10, 19)


def test_t0_direct_layout_is_exact() -> None:
    episode = seal_episode(episode_spec())
    assert episode.token_ids == (
        1,
        18,
        10,
        19,
        1,
        21,
        12,
        22,
        1,
        19,
        11,
        20,
        1,
        23,
        13,
        24,
        2,
        18,
        10,
        7,
        4,
        19,
        6,
        7,
    )
    assert len(episode.token_ids) == EPISODE_LENGTH
    assert episode.token_ids[ANSWER_POSITION] == int(Token.ANSWER)
    assert episode.token_ids[TARGET_POSITION] == 19
    assert episode.token_ids[19] == int(Token.FILL0)


def test_t1_composition_layout_is_exact() -> None:
    episode = seal_episode(
        episode_spec(
            template=LayoutTemplate.T1,
            query_family=QueryFamily.COMPOSITION,
        )
    )
    assert episode.token_ids[:8] == (1, 23, 13, 24, 1, 19, 11, 20)
    assert episode.token_ids[8:16] == (1, 21, 12, 22, 1, 18, 10, 19)
    assert episode.token_ids[16:] == (3, 18, 10, 11, 4, 20, 6, 8)
    assert episode.token_ids[ANSWER_POSITION] == int(Token.ANSWER)
    assert episode.token_ids[TARGET_POSITION] == 20


def test_semantic_keys_ignore_template_and_provenance() -> None:
    first = episode_spec(template=LayoutTemplate.T0, episode_id=0, dataset_seed=20261102)
    second = replace(
        first,
        template=LayoutTemplate.T1,
        episode_id=99,
        dataset_seed=20261103,
    )
    assert first.fact_triple_keys == second.fact_triple_keys
    assert first.answer_binding_key == second.answer_binding_key
    assert first.canonical_episode_signature == second.canonical_episode_signature
    assert first.source_block_ids != second.source_block_ids


def test_source_ids_follow_registered_shape() -> None:
    spec = episode_spec(episode_id=7, split=Split.UNSEEN_BINDING)
    assert spec.source_block_ids == (
        "g0-mreh-iso/0.1/unseen_binding/7/0",
        "g0-mreh-iso/0.1/unseen_binding/7/1",
        "g0-mreh-iso/0.1/unseen_binding/7/2",
    )


@pytest.mark.parametrize("field", ["s", "m", "t", "d0", "d1", "d2", "d3"])
def test_duplicate_entity_roles_are_rejected(field: str) -> None:
    spec = episode_spec()
    with pytest.raises(ContractValidationError, match="must be distinct"):
        replace(spec, **{field: 18 if field != "s" else 19})


def test_out_of_range_tokens_and_self_relation_pair_are_rejected() -> None:
    spec = episode_spec()
    with pytest.raises(ContractValidationError, match="entity token"):
        replace(spec, s=17)
    with pytest.raises(ContractValidationError, match="relation token"):
        replace(spec, r1=9)
    with pytest.raises(ContractValidationError, match="ordered relation pair"):
        replace(spec, r2=spec.r1)


def test_contract_incompatible_split_query_and_memorization_are_rejected() -> None:
    with pytest.raises(ContractValidationError, match="composition queries only"):
        episode_spec(split=Split.HELDOUT_COMPOSITION, query_family=QueryFamily.DIRECT)
    with pytest.raises(ContractValidationError, match="selected from train"):
        episode_spec(split=Split.MEMORIZATION)


def test_invalid_source_commit_is_rejected() -> None:
    with pytest.raises(ContractValidationError, match="40-character Git SHA"):
        replace(episode_spec(), source_commit="not-a-commit")


def test_unregistered_generator_version_is_rejected() -> None:
    with pytest.raises(ContractValidationError, match="generator_version must be"):
        replace(episode_spec(), generator_version=f"{GENERATOR_VERSION}-changed")
