# Relation-dependent protocol review — 2027-01-01

Scope: issue #35, prospective task design and synthetic construction/unit
checks only. Base HEAD `ab715bfb4cb3b84d6c463dcf4fb05c019a7670e4`, plus the
proposal and test changes in this review branch. No registered dataset
generation, model training, model evaluation, or performance benchmarking.

## Environment and commands

Linux CPU, Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.6.0, pytest 9.2.0.
One PyTorch thread and deterministic algorithms via the existing test fixture.
From the repository root in the selected Python environment:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -m pytest -q tests/test_mreh_isolation_relation_shortcut_proposal.py
PYTHONPATH=src OMP_NUM_THREADS=1 python -m pytest -q
```

| Check | Result |
| --- | --- |
| New synthetic checks | 8 passed in 3.32 s |
| Entire suite (500 collected) | 498 passed, 2 failed in 118.80 s |

The two failures are precisely the pre-existing historical sealed
fingerprint tests (#43) reproduced at the unmodified base commit:

- `tests/test_mreh_isolation_arms.py::test_historical_sealed_fingerprint[initial-state]`
- `tests/test_mreh_isolation_arms.py::test_historical_sealed_fingerprint[graph-off-state]`

The base independent full run recorded in #34 was 490 passed, 2 failed
(492 collected). Neither historical expected hashes nor tolerances were
changed. No additional test failure appeared in this candidate run.

## Findings

- Original fixed-layout shortcut: 20,160/20,160 correct for the tested
  permutations, templates and query families without reading relation labels.
- New proposal: 720 source fact orders; direct and composition query groups
  checked with query labels masked and with all relation labels masked.
  Source-only masking checked across eight independent label assignments,
  six queries and every fact order. For each family and each tested group,
  masked inputs were identical and target counts strictly balanced. An
  independent arithmetic target was checked against the visible-prefix
  symbolic oracle.
- Exact deterministic accuracy ceilings on the tested complete masked groups:
  direct 1/2, composition 1/4. These are construction-level bounds, not
  measured model accuracy.
- Source relation swaps at fixed query changed the answer; token clock
  positions and invalid ambiguous/missing requested edges were checked.
- Proposed seen/held-out query pair sets are disjoint, and each role-specific
  label occurs in both.

## Decision and limits

The proposed branching task addresses the original positional counterexample
at the fixture/construction level. No production generator, feasibility proof
for the full split allocation, complete metadata audit, new statistical
preregistration, model architecture change, or official experiment has been
completed. See the [prospective draft](../docs/proposals/RELATION_DEPENDENT_MECHANISM_ISOLATION_PROTOCOL_0_2_DRAFT.md)
for remaining review and implementation gates. Keep #35 open and preserve
the existing experimental authorization boundary. The v0.1.3 contract and
historical artifacts remain unchanged.
