"""Symbolic allocation certificate and tiny audit fixtures, not a generator."""
from collections import Counter, defaultdict
from itertools import combinations, product

import pytest

from test_mreh_isolation_relation_shortcut_proposal import (
    QUERIES, fixture_facts, fixture_prefix, mask, prefix_oracle,
)

# Elements of Z/48Z, NOT allocated entity IDs or official split manifests.
# Each row specifies two first-hop offsets followed by two second-hop
# offsets per intermediate. Rows represent translation orbits of abstract
# topologies; candidate counts are a feasibility witness, not frozen sizes.
ORBITS = {
    "train": ((1, 44, 17, 38, 15, 16),
              (1, 38, 17, 44, 15, 16),
              (1, 16, 17, 44, 15, 38)),
    "seen": ((34, 47, 2, 29, 8, 33), (29, 34, 8, 33, 2, 47)),
    "unseen": ((4, 23, 26, 45, 3, 18), (3, 4, 23, 26, 18, 45)),
    "heldout": ((13, 40, 11, 14, 25, 36), (13, 36, 14, 25, 11, 40)),
}
N = 48


def _leaves(row):
    a, b, c, d, e, f = row
    return ((a+c) % N, (a+d) % N, (b+e) % N, (b+f) % N)


def test_symbolic_split_capacity_and_disjointness_certificate():
    edge_offsets, root_leaf_offsets = {}, {}
    for domain, rows in ORBITS.items():
        edge_offsets[domain] = set()
        root_leaf_offsets[domain] = set()
        first_hop_sets = set()
        for row in rows:
            a, b, *_ = row
            leaves = _leaves(row)
            assert all(0 < x < N for x in row)
            assert len({0, a, b, *leaves}) == 7
            assert frozenset((a, b)) not in first_hop_sets
            first_hop_sets.add(frozenset((a, b)))
            edge_offsets[domain].update(row)
            root_leaf_offsets[domain].update(leaves)
            assert (a-b) % 2 == 1
            assert sum(x % 2 for x in leaves) == 2
        # Unique root (indegree zero), then distinct first-hop offset sets:
        # different translations/rows cannot have the same topology.
    for left, right in combinations(ORBITS, 2):
        assert not edge_offsets[left] & edge_offsets[right]
        assert not root_leaf_offsets[left] & root_leaf_offsets[right]
    assert {s: N * len(rows) for s, rows in ORBITS.items()} == {
        "train": 144, "seen": 96, "unseen": 96, "heldout": 96,
    }


def test_original_candidate_sizes_cannot_be_uniform_to_one_per_family():
    # Each intermediate has 8 targets per complete direct bundle.
    # Each leaf has 8 targets per complete composition bundle.
    for groups in (128, 64, 16):
        for family_queries in (2, 4):
            assert (groups * family_queries * 8) % N != 0
    # For every candidate split, target counts are multiples of 8;
    # uniform up-to-one would force exact uniformity and divisibility by 48.
    # This is not a failure of relation dependence, only of that strict
    # historical balance criterion if carried forward unchanged.


@pytest.mark.parametrize("domain", tuple(ORBITS))
def test_orbit_balance_per_role_and_label_pair_by_residue_count(domain):
    # Abstract target-residue counts, no fact tokenization/episode allocation.
    for row in ORBITS[domain]:
        for root_parity in (0, 1):
            for offsets, multiplicity in ((row[:2], 4), (_leaves(row), 2)):
                counts = Counter(
                    (r + d) % N
                    for r in range(root_parity, N, 2)
                    for d in offsets
                    for _ in range(multiplicity)
                )
                # Given one particular query label or ordered label pair,
                # all targets appear four times across roots of that parity.
                assert set(counts) == set(range(N))
                assert set(counts.values()) == {4}


def _toy_bundle():
    # One hand-sized fixture with 48 rows, never persisted as experiment data.
    return tuple(
        (fixture_prefix(fixture_facts(swaps), query),
         prefix_oracle(fixture_prefix(fixture_facts(swaps), query)))
        for swaps, query in product(product((0, 1), repeat=3), QUERIES)
    )


def _audit_toy_bundle(rows):
    """Independent exact masks and support counts; strict fixture gate only."""
    if len(rows) != 48 or len({p for p, _ in rows}) != 48:
        raise ValueError("incomplete or duplicate bundle")
    for p, answer in rows:
        if len(p) != 29:
            raise ValueError("invalid causal prefix")
        # Reject duplicate keys even if the queried path does not touch them.
        keys = [(p[i+1], p[i+2]) for i in range(0, 24, 4)]
        if len(set(keys)) != 6:
            raise ValueError("nonfunctional source graph")
        try:
            actual = prefix_oracle(p)
        except (AssertionError, IndexError, KeyError) as error:
            raise ValueError("invalid oracle") from error
        if actual != answer:
            raise ValueError("incorrect target")
    result = {}
    for source, query in ((True, False), (False, True), (True, True)):
        for family, ceiling_denominator in ((1, 2), (2, 4)):
            groups = defaultdict(Counter)
            for p, y in rows:
                if int(p[24]) == family + 1:  # QUERY1=2, QUERY2=3
                    groups[mask(p, source=source, query=query)][y] += 1
            expected_rows = 8 * ceiling_denominator
            total = sum(sum(c.values()) for c in groups.values())
            if total != expected_rows:
                raise ValueError("incorrect family size")
            if any(len(c) != ceiling_denominator or len(set(c.values())) != 1
                   for c in groups.values()):
                raise ValueError("unbalanced masked support")
            correct = sum(max(c.values()) for c in groups.values())
            if correct * ceiling_denominator != total:
                raise ValueError("wrong exact ceiling")
            result[source, query, family] = (correct, total)
    return result


def test_complete_fixture_has_exact_masked_ceiling_counts():
    result = _audit_toy_bundle(_toy_bundle())
    for (source, query, family), counts in result.items():
        assert counts == ((8, 16) if family == 1 else (8, 32))
    assert len(result) == 6


@pytest.mark.parametrize("fault", ["dropped", "duplicate", "answer", "unused_edge"])
def test_fixture_gate_rejects_shortcut_audit_corruption(fault):
    rows = list(_toy_bundle())
    if fault == "dropped":
        rows.pop()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "answer":
        p, y = rows[0]
        rows[0] = (p, y + 1)
    else:
        p, y = rows[0]
        p = list(p)
        # Last branch's two facts get identical (subject, relation).
        p[22] = p[18]
        rows[0] = (tuple(p), y)
    with pytest.raises(ValueError):
        _audit_toy_bundle(rows)


def test_equal_family_weighted_metric_keeps_exact_integer_numerator():
    from fractions import Fraction

    groups = 96
    direct_n, composition_n = 16 * groups, 32 * groups
    # Hypothetical counts only; not model outcomes.
    direct_correct, composition_correct = 3 * direct_n // 4, composition_n // 4
    weighted = (Fraction(direct_correct, direct_n) +
                Fraction(composition_correct, composition_n)) / 2
    numerator = 2 * direct_correct + composition_correct
    denominator = 64 * groups
    assert weighted == Fraction(numerator, denominator) == Fraction(1, 2)
    assert Fraction(direct_correct + composition_correct, direct_n + composition_n) == Fraction(5, 12)
    assert denominator == 6144 and composition_n == 3072


def test_ten_seed_exact_sign_flip_resolution_supports_four_contrasts():
    from fractions import Fraction
    from npsa.experiments.mreh_isolation.paired_statistics import (
        exact_sign_flip, holm_adjust_exact,
    )
    # A mathematical resolution check only; equal positive hypothetical
    # count differences, not experimental data or a power estimate.
    p = exact_sign_flip((1,) * 10).p_value
    assert p == Fraction(2, 1024)
    assert holm_adjust_exact((p,) * 4) == (Fraction(8, 1024),) * 4
