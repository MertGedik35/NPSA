"""Synthetic contract counterexamples only; no registered datasets or model runs."""

from collections import Counter, defaultdict
from itertools import permutations, product

import pytest

from npsa.experiments.mreh_isolation.schema import (
    EpisodeSpec, LayoutTemplate, QueryFamily, Split, Token,
)

FIRST = (10, 11)
SECOND = (14, 15)
# Relation-free topology: two intermediate entities, two leaves per intermediate.
EDGES = ((18, 19), (18, 20), (19, 21), (19, 22), (20, 23), (20, 24))
QUERIES = tuple((r,) for r in FIRST) + tuple(product(FIRST, SECOND))


def old_positional_rule(prefix):
    subject = prefix[17]
    a = prefix.index(subject, 0, 16)
    assert a in (1, 13)
    return prefix[a + 2] if prefix[16] == Token.QUERY1 else prefix[11 if a == 1 else 7]


def test_historical_layout_allows_relation_blind_position_lookup():
    count = 0
    for entities, layout, family in product(
        permutations(range(18, 25)), LayoutTemplate, QueryFamily
    ):
        episode = EpisodeSpec(
            "a" * 40, Split.TRAIN, 0, 0, layout, family,
            *entities, 10, 11, 12, 13,
        )
        prefix = sum(episode.source_blocks, ()) + episode.query_block[:5]
        assert old_positional_rule(prefix) == episode.query_block[5]
        count += 1
    assert count == 20_160


def fixture_facts(swaps):
    """Enumerate label assignments independently at all three branching nodes."""
    labels = (
        FIRST[::(-1 if swaps[0] else 1)]
        + SECOND[::(-1 if swaps[1] else 1)]
        + SECOND[::(-1 if swaps[2] else 1)]
    )
    return tuple((s, r, t) for (s, t), r in zip(EDGES, labels, strict=True))


def expected_target(swaps, query):
    """Independent branch arithmetic for the fixed synthetic topology."""
    branch = FIRST.index(query[0]) ^ swaps[0]
    if len(query) == 1:
        return 19 + branch
    leaf = SECOND.index(query[1]) ^ swaps[branch + 1]
    return 21 + 2 * branch + leaf


def fixture_prefix(facts, query):
    source = tuple(token for s, r, t in facts for token in (Token.FACT, s, r, t))
    r2 = query[1] if len(query) == 2 else Token.FILL0
    kind = Token.QUERY2 if len(query) == 2 else Token.QUERY1
    return source + (kind, 18, query[0], r2, Token.ANSWER)


def prefix_oracle(prefix):
    """Resolve directed labeled edges using only the visible token prefix."""
    assert len(prefix) == 29 and prefix[-1] == Token.ANSWER
    edges = defaultdict(list)
    for start in range(0, 24, 4):
        marker, source, relation, target = prefix[start:start + 4]
        assert marker == Token.FACT
        edges[source, relation].append(target)
    kind, current, r1, r2, _ = prefix[-5:]
    for label in ((r1,) if kind == Token.QUERY1 else (r1, r2)):
        targets = edges[current, label]
        assert len(targets) == 1
        current = targets[0]
    return current


def mask(prefix, *, source, query):
    # Sentinel outside vocabulary, for audit grouping only (never model input).
    result = list(prefix)
    if source:
        for i in range(2, 24, 4):
            result[i] = -1
    if query:
        result[26] = -1
        if result[24] == Token.QUERY2:
            result[27] = -1
    return tuple(result)


@pytest.mark.parametrize("family,limit", [(1, 2), (2, 4)])
def test_query_blind_and_entity_only_bounds_for_every_fact_order(family, limit):
    facts = fixture_facts((0, 0, 0))
    queries = [q for q in QUERIES if len(q) == family]
    count = 0
    for ordering in permutations(facts):
        # A fixed visible source and family, with all possible queries.
        prefixes = [fixture_prefix(ordering, q) for q in queries]
        answers = [prefix_oracle(p) for p in prefixes]
        assert answers == [expected_target((0, 0, 0), q) for q in queries]
        assert len(set(answers)) == limit
        # Even seeing full source labels offers no advantage if query labels
        # are removed. Masking all labels also leaves identical prefixes.
        for source_mask in (False, True):
            assert len({mask(p, source=source_mask, query=True) for p in prefixes}) == 1
        assert max(Counter(answers).values()) == 1
        count += 1
    assert count == 720


@pytest.mark.parametrize("family,limit", [(1, 2), (2, 4)])
def test_source_label_blind_bound_for_fixed_query_and_every_fact_order(family, limit):
    queries = [q for q in QUERIES if len(q) == family]
    assignments = tuple(product((0, 1), repeat=3))
    for order in permutations(range(6)):
        for q in queries:
            prefixes = [
                fixture_prefix(tuple(fixture_facts(swaps)[i] for i in order), q)
                for swaps in assignments
            ]
            assert len({mask(p, source=True, query=False) for p in prefixes}) == 1
            answers = [prefix_oracle(p) for p in prefixes]
            assert answers == [expected_target(swaps, q) for swaps in assignments]
            counts = Counter(answers)
            assert len(counts) == limit
            assert set(counts.values()) == {8 // limit}


def test_relation_alphabet_partition_supports_disjoint_query_pairs():
    first = ((10, 11), (12, 13))
    second = ((14, 15), (16, 17))
    seen = set().union(*(set(product(first[i], second[i])) for i in range(2)))
    heldout = set().union(*(set(product(first[i], second[1-i])) for i in range(2)))
    assert len(seen) == len(heldout) == 8
    assert not seen & heldout
    assert {a for a, _ in seen} == {a for a, _ in heldout} == set(range(10, 14))
    assert {b for _, b in seen} == {b for _, b in heldout} == set(range(14, 18))


def test_new_prefix_is_causal_and_has_unique_relation_dependent_answers():
    facts = fixture_facts((0, 0, 0))
    for query in QUERIES:
        prefix = fixture_prefix(facts, query)
        answer = prefix_oracle(prefix)
        sequence = prefix + (answer, Token.EOS, Token.FILL0)
        assert len(sequence) == 32
        assert sequence[28] == Token.ANSWER
        assert sequence[29] == answer
        assert all(sequence[i] == Token.FACT for i in range(0, 24, 4))
        # The first-hop label flip changes answer for both query families.
        assert prefix_oracle(fixture_prefix(fixture_facts((1, 0, 0)), query)) != answer
        # For composition, flipping the second-hop labels at both branches
        # changes the answer while leaving the query and topology unchanged.
        if len(query) == 2:
            assert prefix_oracle(fixture_prefix(fixture_facts((0, 1, 1)), query)) != answer


def test_oracle_rejects_ambiguous_or_missing_requested_edge():
    facts = fixture_facts((0, 0, 0))
    ambiguous = ((18, 10, 19), (18, 10, 20)) + facts[2:]
    with pytest.raises(AssertionError):
        prefix_oracle(fixture_prefix(ambiguous, (10,)))
    with pytest.raises(AssertionError):
        prefix_oracle(fixture_prefix(ambiguous, (11,)))
