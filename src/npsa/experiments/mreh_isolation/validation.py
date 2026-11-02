"""Shared fail-closed WP2 dataset validation primitives."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .manifests import MAX_FIXTURE_MANIFEST_EPISODES
from .schema import (
    ANSWER_POSITION,
    EPISODE_LENGTH,
    TARGET_POSITION,
    GeneratedEpisode,
    QueryFamily,
    Split,
    Token,
)
from .serialization import compute_episode_hashes


class DatasetValidationError(ValueError):
    """Raised when a WP2 scientific-integrity gate fails."""


@dataclass(frozen=True)
class FixtureValidationReport:
    episode_count: int
    split_counts: tuple[tuple[Split, int], ...]
    scope: str = "fixture-only"


def validate_episode_contract(episode: GeneratedEpisode) -> None:
    """Recheck one sealed episode without trusting provenance hashes alone."""

    try:
        episode.validate_structure()
    except (TypeError, ValueError) as error:
        raise DatasetValidationError("episode structure is invalid") from error
    if episode.hashes != compute_episode_hashes(episode.spec):
        raise DatasetValidationError("episode hashes do not match canonical payloads")

    spec = episode.spec
    tokens = episode.token_ids
    if len(tokens) != EPISODE_LENGTH:
        raise DatasetValidationError("episode length is not 24")
    for start in (0, 4, 8, 12):
        if tokens[start] != int(Token.FACT):
            raise DatasetValidationError("source record does not start with FACT")
    expected_sources = spec.source_blocks[0] + spec.source_blocks[1]
    if tokens[:16] != expected_sources:
        raise DatasetValidationError("source records do not match the registered template")
    if tokens[16:] != spec.query_block:
        raise DatasetValidationError("query block does not match the registered family")
    if tokens[ANSWER_POSITION] != int(Token.ANSWER):
        raise DatasetValidationError("ANSWER is not at absolute position 20")
    if tokens[TARGET_POSITION] != spec.target:
        raise DatasetValidationError("target is not at absolute position 21")
    if spec.query_family is QueryFamily.DIRECT and tokens[19] != int(Token.FILL0):
        raise DatasetValidationError("direct query FILL0 placeholder is missing")

    facts = spec.source_facts
    if len(facts) != 4 or len({fact.key for fact in facts}) != 4:
        raise DatasetValidationError("episode must contain four distinct complete facts")
    if facts[0] != spec.chain_one or facts[1] != spec.chain_two:
        raise DatasetValidationError("chain facts are inconsistent")
    if facts[2] != spec.distractor_zero or facts[3] != spec.distractor_one:
        raise DatasetValidationError("distractor facts are inconsistent")
    chain_nodes = {spec.s, spec.m, spec.t}
    distractor_nodes = {spec.d0, spec.d1, spec.d2, spec.d3}
    if chain_nodes & distractor_nodes:
        raise DatasetValidationError("distractors create an ambiguous chain binding")

    forbidden_metadata = {
        "paired_run_seed",
        "arm_id",
        "execution_environment",
        "training_configuration",
        "run_id",
        "result_id",
    }
    if forbidden_metadata & set(episode.metadata_primitive):
        raise DatasetValidationError("run provenance leaked into dataset metadata")


def validate_fixture_dataset(
    episodes: tuple[GeneratedEpisode, ...],
) -> FixtureValidationReport:
    """Validate small fixtures without claiming registered-dataset acceptance."""

    if not episodes:
        raise DatasetValidationError("fixture requires at least one episode")
    if len(episodes) > MAX_FIXTURE_MANIFEST_EPISODES:
        raise DatasetValidationError("fixture exceeds the WP1 64-episode guard")

    identities: set[tuple[Split, int]] = set()
    hashes: set[str] = set()
    counts: Counter[Split] = Counter()
    for episode in episodes:
        validate_episode_contract(episode)
        identity = (episode.spec.split, episode.spec.episode_id)
        if identity in identities:
            raise DatasetValidationError("fixture repeats a split/episode identity")
        if episode.hashes.episode_sha256 in hashes:
            raise DatasetValidationError("fixture repeats a canonical episode hash")
        identities.add(identity)
        hashes.add(episode.hashes.episode_sha256)
        counts[episode.spec.split] += 1

    return FixtureValidationReport(
        episode_count=len(episodes),
        split_counts=tuple(sorted(counts.items(), key=lambda item: item[0].value)),
    )
