"""Frozen WP1 schemas for the G0-MREH mechanism-isolation data contract."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
import re
from typing import Any


SCHEMA_VERSION = "npsa-g0-mreh-isolation-wp1-v1"
GENERATOR_VERSION = "0.1"
REGISTERED_PAIRED_RUN_SEEDS = (101, 211, 307, 401, 503, 601, 701, 809, 907, 1009)
VOCAB_SIZE = 66
ROUTING_BLOCK_SIZE = 8
EPISODE_LENGTH = 24
ANSWER_POSITION = 20
TARGET_POSITION = 21
SOURCE_BLOCK_COUNT = 3

RELATION_MIN = 10
RELATION_MAX = 17
ENTITY_MIN = 18
ENTITY_MAX = 65

_COMMIT_RE = re.compile(r"[0-9a-f]{40}")


class ContractValidationError(ValueError):
    """Raised when a WP1 object violates the merged research contract."""


class Token(IntEnum):
    """Registered structural token IDs; IDs are not renumbered in WP1."""

    BOS = 0
    FACT = 1
    QUERY1 = 2
    QUERY2 = 3
    ANSWER = 4
    SEP = 5
    EOS = 6
    FILL0 = 7
    FILL1 = 8
    FILL2 = 9


class Split(str, Enum):
    TRAIN = "train"
    MEMORIZATION = "memorization"
    SEEN_COMPOSITION = "seen_composition"
    UNSEEN_BINDING = "unseen_binding"
    HELDOUT_COMPOSITION = "heldout_composition"


class QueryFamily(str, Enum):
    DIRECT = "direct"
    COMPOSITION = "composition"


class LayoutTemplate(str, Enum):
    T0 = "T0"
    T1 = "T1"

    @property
    def filler(self) -> int:
        return int(Token.FILL0 if self is LayoutTemplate.T0 else Token.FILL1)


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(f"{name} must be an integer")
    if value < minimum:
        raise ContractValidationError(f"{name} must be >= {minimum}")
    return value


def _require_relation(name: str, value: object) -> int:
    value = _require_int(name, value)
    if not RELATION_MIN <= value <= RELATION_MAX:
        raise ContractValidationError(
            f"{name} must be a relation token in [{RELATION_MIN}, {RELATION_MAX}]"
        )
    return value


def _require_entity(name: str, value: object) -> int:
    value = _require_int(name, value)
    if not ENTITY_MIN <= value <= ENTITY_MAX:
        raise ContractValidationError(
            f"{name} must be an entity token in [{ENTITY_MIN}, {ENTITY_MAX}]"
        )
    return value


@dataclass(frozen=True, order=True)
class FactTriple:
    """One complete directed ``[FACT, subject, relation, object]`` record."""

    subject: int
    relation: int
    object: int

    def __post_init__(self) -> None:
        _require_entity("fact subject", self.subject)
        _require_relation("fact relation", self.relation)
        _require_entity("fact object", self.object)

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.subject, self.relation, self.object)

    @property
    def tokens(self) -> tuple[int, int, int, int]:
        return (int(Token.FACT), self.subject, self.relation, self.object)


@dataclass(frozen=True)
class EpisodeSpec:
    """All semantic and provenance inputs required to render one episode."""

    source_commit: str
    split: Split
    dataset_seed: int
    episode_id: int
    template: LayoutTemplate
    query_family: QueryFamily
    s: int
    m: int
    t: int
    d0: int
    d1: int
    d2: int
    d3: int
    r1: int
    r2: int
    rd0: int
    rd2: int
    generator_version: str = GENERATOR_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.split, Split):
            raise ContractValidationError("split must be a Split")
        if not isinstance(self.template, LayoutTemplate):
            raise ContractValidationError("template must be a LayoutTemplate")
        if not isinstance(self.query_family, QueryFamily):
            raise ContractValidationError("query_family must be a QueryFamily")
        if self.split is Split.MEMORIZATION:
            raise ContractValidationError(
                "memorization episodes must be selected from train, not generated"
            )
        if self.split in (Split.SEEN_COMPOSITION, Split.HELDOUT_COMPOSITION):
            if self.query_family is not QueryFamily.COMPOSITION:
                raise ContractValidationError(
                    f"{self.split.value} permits composition queries only"
                )
        if not _COMMIT_RE.fullmatch(self.source_commit):
            raise ContractValidationError(
                "source_commit must be a lowercase 40-character Git SHA"
            )
        if self.generator_version != GENERATOR_VERSION:
            raise ContractValidationError(
                f"generator_version must be {GENERATOR_VERSION!r}"
            )
        _require_int("dataset_seed", self.dataset_seed)
        _require_int("episode_id", self.episode_id)

        entities = {
            name: _require_entity(name, getattr(self, name))
            for name in ("s", "m", "t", "d0", "d1", "d2", "d3")
        }
        if len(set(entities.values())) != len(entities):
            raise ContractValidationError(
                "s, m, t, d0, d1, d2, and d3 must be distinct"
            )
        for name in ("r1", "r2", "rd0", "rd2"):
            _require_relation(name, getattr(self, name))
        if self.r1 == self.r2:
            raise ContractValidationError("the registered ordered relation pair must differ")

    @property
    def chain_one(self) -> FactTriple:
        return FactTriple(self.s, self.r1, self.m)

    @property
    def chain_two(self) -> FactTriple:
        return FactTriple(self.m, self.r2, self.t)

    @property
    def distractor_zero(self) -> FactTriple:
        return FactTriple(self.d0, self.rd0, self.d1)

    @property
    def distractor_one(self) -> FactTriple:
        return FactTriple(self.d2, self.rd2, self.d3)

    @property
    def source_facts(self) -> tuple[FactTriple, FactTriple, FactTriple, FactTriple]:
        return (
            self.chain_one,
            self.chain_two,
            self.distractor_zero,
            self.distractor_one,
        )

    @property
    def source_blocks(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        c1 = self.chain_one.tokens
        c2 = self.chain_two.tokens
        d0 = self.distractor_zero.tokens
        d1 = self.distractor_one.tokens
        if self.template is LayoutTemplate.T0:
            return (c1 + d0, c2 + d1)
        return (d1 + c2, d0 + c1)

    @property
    def query_block(self) -> tuple[int, ...]:
        if self.query_family is QueryFamily.DIRECT:
            return (
                int(Token.QUERY1),
                self.s,
                self.r1,
                int(Token.FILL0),
                int(Token.ANSWER),
                self.m,
                int(Token.EOS),
                self.template.filler,
            )
        return (
            int(Token.QUERY2),
            self.s,
            self.r1,
            self.r2,
            int(Token.ANSWER),
            self.t,
            int(Token.EOS),
            self.template.filler,
        )

    @property
    def token_ids(self) -> tuple[int, ...]:
        source_zero, source_one = self.source_blocks
        result = source_zero + source_one + self.query_block
        if len(result) != EPISODE_LENGTH:
            raise ContractValidationError("rendered episode must contain exactly 24 tokens")
        return result

    @property
    def relation_pair(self) -> tuple[int, int]:
        return (self.r1, self.r2)

    @property
    def target(self) -> int:
        return self.m if self.query_family is QueryFamily.DIRECT else self.t

    @property
    def fact_triple_keys(self) -> tuple[tuple[int, int, int], ...]:
        return tuple(sorted(fact.key for fact in self.source_facts))

    @property
    def answer_binding_key(self) -> tuple[str | int, ...]:
        if self.query_family is QueryFamily.DIRECT:
            return (self.query_family.value, self.s, self.r1, self.m)
        return (self.query_family.value, self.s, self.r1, self.r2, self.t)

    @property
    def canonical_episode_signature(self) -> tuple[Any, ...]:
        query_relations = (
            (self.r1,)
            if self.query_family is QueryFamily.DIRECT
            else (self.r1, self.r2)
        )
        return (
            self.query_family.value,
            self.s,
            query_relations,
            self.target,
            self.fact_triple_keys,
        )

    @property
    def source_block_ids(self) -> tuple[str, str, str]:
        prefix = (
            f"g0-mreh-iso/{self.generator_version}/{self.split.value}/"
            f"{self.episode_id}"
        )
        return (f"{prefix}/0", f"{prefix}/1", f"{prefix}/2")

    @property
    def metadata_primitive(self) -> dict[str, Any]:
        return {
            "answer_binding_key": list(self.answer_binding_key),
            "answer_position": ANSWER_POSITION,
            "canonical_episode_signature": _nested_lists(
                self.canonical_episode_signature
            ),
            "dataset_seed": self.dataset_seed,
            "episode_id": self.episode_id,
            "fact_triple_keys": [list(key) for key in self.fact_triple_keys],
            "generator_version": self.generator_version,
            "query_family": self.query_family.value,
            "relation_pair": list(self.relation_pair),
            "roles": {
                "d0": self.d0,
                "d1": self.d1,
                "d2": self.d2,
                "d3": self.d3,
                "m": self.m,
                "r1": self.r1,
                "r2": self.r2,
                "rd0": self.rd0,
                "rd2": self.rd2,
                "s": self.s,
                "t": self.t,
            },
            "schema_version": SCHEMA_VERSION,
            "source_block_ids": list(self.source_block_ids),
            "source_commit": self.source_commit,
            "split": self.split.value,
            "target_position": TARGET_POSITION,
            "template_id": self.template.value,
        }


def _nested_lists(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_nested_lists(item) for item in value]
    return value


@dataclass(frozen=True)
class EpisodeHashes:
    token_sha256: str
    metadata_sha256: str
    semantic_signature_sha256: str
    episode_sha256: str

    def __post_init__(self) -> None:
        for name, value in (
            ("token_sha256", self.token_sha256),
            ("metadata_sha256", self.metadata_sha256),
            ("semantic_signature_sha256", self.semantic_signature_sha256),
            ("episode_sha256", self.episode_sha256),
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ContractValidationError(f"{name} must be a lowercase SHA-256 hex")


@dataclass(frozen=True)
class GeneratedEpisode:
    """One sealed contract episode with explicit semantic and provenance hashes."""

    spec: EpisodeSpec
    hashes: EpisodeHashes

    @property
    def token_ids(self) -> tuple[int, ...]:
        return self.spec.token_ids

    @property
    def metadata_primitive(self) -> dict[str, Any]:
        return self.spec.metadata_primitive

    def validate_structure(self) -> None:
        tokens = self.token_ids
        if len(tokens) != EPISODE_LENGTH:
            raise ContractValidationError("episode must contain exactly 24 tokens")
        if any(isinstance(token, bool) or not isinstance(token, int) for token in tokens):
            raise ContractValidationError("token IDs must be integers")
        if any(token < 0 or token >= VOCAB_SIZE for token in tokens):
            raise ContractValidationError("token ID is outside the registered vocabulary")
        if tuple(tokens[position] for position in (0, 4, 8, 12)) != (
            int(Token.FACT),
            int(Token.FACT),
            int(Token.FACT),
            int(Token.FACT),
        ):
            raise ContractValidationError("source blocks must contain four complete facts")
        for start in (0, 4, 8, 12):
            FactTriple(tokens[start + 1], tokens[start + 2], tokens[start + 3])
        if tokens[ANSWER_POSITION] != int(Token.ANSWER):
            raise ContractValidationError("ANSWER must be at absolute position 20")
        if tokens[TARGET_POSITION] != self.spec.target:
            raise ContractValidationError("target must be at absolute position 21")
        if tokens[16] != int(
            Token.QUERY1
            if self.spec.query_family is QueryFamily.DIRECT
            else Token.QUERY2
        ):
            raise ContractValidationError("query token does not match query family")
        if self.spec.query_family is QueryFamily.DIRECT and tokens[19] != int(Token.FILL0):
            raise ContractValidationError("direct query requires FILL0 at position 19")
        if tokens[23] != self.spec.template.filler:
            raise ContractValidationError("template filler does not match template ID")
        if any(token in (int(Token.BOS), int(Token.SEP), int(Token.FILL2)) for token in tokens):
            raise ContractValidationError("reserved structural token was emitted")
