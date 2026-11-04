# G0-MREH Mechanism Isolation — WP5 Statistical Support Implementation

Date: 2026-11-04  
Repository: `MertGedik35/NPSA`  
Branch: `codex/g0-mreh-isolation-wp5`  
Authoritative baseline: `fc605132b297403c39849f5b8401e2d6b51bbee7`  
Implementation commit: `a0ad918ce1a87f74529be58e93dc01a624572a93`  
Normative contract: `0.1.3-draft`

This milestone implements statistical support code and synthetic correctness
tests only. No registered dataset, preflight, model training, scientific
evaluation, actual-result analysis, or scientific outcome was produced.

## Implemented modules

- `analysis_schema.py`: registered seed/arm/contrast schemas, exact count
  tables, Section 9 evidence states, synthetic-provenance marking and output
  classifications.
- `analysis_validation.py`: read-only completed-study byte validation reusing
  WP4 manifest, schedule, metrics, prediction and checkpoint parsers; exact
  checksum, identity, episode-binding, loss/count reconstruction and
  checkpoint tensor/model-state validation.
- `paired_statistics.py`: the four registered paired contrasts, `ddof=1`
  descriptive standard deviation, one sequential PCG64 bootstrap stream,
  exact 1,024-assignment sign-flip test and exact-Fraction Holm correction.
- `classification.py`: integer-exact fit gates, correctness blocking, the
  conjunctive positive rule, inconclusive classifications and scoped
  evidence-against/harm labels.
- `analysis_serialization.py`: deterministic versioned paired-effects CSV and
  canonical JSON summary with acyclic child-to-parent SHA-256, finite float64
  hex strings, exact fractions and full recomputation on parse.

There is deliberately no analysis CLI and no path that generates data, trains
models, runs preflight, or evaluates registered episodes.

## Contract-to-code compliance matrix

| Contract requirement | Implementation | Synthetic evidence |
|---|---|---|
| Sections 6.4/7.7 acyclic identities and exact bytes | `analysis_validation.py`, `analysis_serialization.py` | corrupted, reordered, unknown-field, unsafe-path and digest tests |
| Section 8.1 paired seed is the inferential unit | `FinalCountTable`, `analyze_paired_counts` | exact ten-seed order; reordered seed/arm rows rejected |
| Section 8.2 integer count reconstruction | WP4 prediction/metric parsers plus completed-study loader | wrong denominator/range/count and dataset-binding rejection |
| Section 8.2 `ddof=1` float64 SD | `descriptive_sample_standard_deviation` | normative vector gives `0x1.3360b2acd9f15p-7`; `ddof=0` differs |
| Section 8.2 one sequential PCG64 stream | `registered_bootstrap_references` | all four first rows, byte counts and digests verified |
| Section 8.2 percentile interval | `analyze_paired_counts`, NumPy `method="linear"` | deterministic synthetic contrasts and summary reconstruction |
| Section 8.2 exact sign flip | `exact_sign_flip` | all-zero, all-positive, missing and duplicate assignment cases |
| Section 8.2 Holm correction | `holm_adjust_exact` with `Fraction` | exact ties, monotone maximum, four-test and 0.05 boundary cases |
| Sections 8.3/8.4 scientific classification | `classify_registered_study` | positive, below-practical, zero-lower-bound, p=0.05 and inconclusive cases |
| Section 8.4 evidence against/harm | per-contrast boolean labels | strict 0.10/zero/p-value boundaries tested |
| Section 9 correctness gates | ordered digest-bound `CorrectnessEvidence` | missing proof blocks; failed proof is failed correctness, never ordinary inconclusive |
| Section 9 interpretability | integer thresholds 461/512 and 25/512 | 460/461 and 25/26 boundaries tested |
| Section 10 stop/fail-closed behavior | completed-only loader and strict artifact parsers | failed study, mixed provenance, corruption and absent evidence rejected |

## Exact statistical references

The descriptive standard deviation is exactly:

```python
np.std(
    np.asarray(paired_differences, dtype=np.float64),
    ddof=1,
    dtype=np.float64,
)
```

The normative vector `[-5,-3,-1,0,1,2,4,6,8,10] / 512` produces
`0x1.3360b2acd9f15p-7`. The prohibited population-SD substitution produces
`0x1.239aa74b276b2p-7`.

The bootstrap generator is instantiated once as
`Generator(PCG64(314159))`. Each contrast uses
`integers(0, 10, size=(10000, 10), dtype=np.int64, endpoint=False)` in the
registered order without reseeding.

| Contrast | First row | SHA-256 of exact 800,000 `<i8` C-order bytes |
|---|---|---|
| A-B / unseen binding | `8,9,9,3,2,6,6,8,4,1` | `dae4b3852d2ee6a7c39fe9f1b59596f9f3be84af1c6b42cbcef2fb3d175539d5` |
| A-C / unseen binding | `4,4,9,7,4,9,0,8,1,0` | `5f763bb5acfe8655d8e1281f1ba53ef9d1c5d758f4af06f254328aa0bda2aabf` |
| A-B / held-out composition | `5,1,6,8,8,1,7,0,0,0` | `376197661cbca4a4ecc29a58f5727f64a7893ece05b060926bafac4c2bf306a2` |
| A-C / held-out composition | `0,1,0,7,9,1,7,2,5,7` | `86905cb76fe3dee74c42ee62a1da2fd677bef48d91e37c5fd90632c44e9e5b7a` |

For ten identical positive integer differences, exact sign-flip enumeration
has numerator 2 and denominator 1,024 (`p=1/512`). Ten zero differences retain
both signs and give numerator 1,024. Holm correction is performed on exact
fractions and significance remains strictly adjusted `p < 0.05`.

## Classification reference cases

- Memorization `460/512` fails and `461/512` passes.
- A within-seed maximum arm difference of `25/512` passes; `26/512` fails.
- An exact mean effect of `0.10` satisfies the practical-effect threshold;
  `511/(10*512)` does not.
- Bootstrap lower bound `0` and adjusted `p=0.05` both fail the strict positive
  rule.
- Missing correctness proof yields
  `blocked_missing_correctness_evidence`, not `inconclusive`.
- Failed correctness proof yields `failed_correctness`.
- Fit failure with otherwise valid correctness yields
  `inconclusive_due_to_unequal_or_insufficient_fit`.
- Evidence-against and harm remain additional per-contrast labels and never
  replace the overall classification.

## Input, provenance and immutable-output validation

The loader requires a canonical completed top-level result manifest, all ten
normative schedules, all 30 unique seed/arm runs, one consistent study,
authorization, environment, dataset, arm manifest and contract version. It
reuses WP4 canonical parsers and validates every checksum child byte.

Every run must contain the complete 629-record metric stream, four complete
prediction files with seven checkpoints of 512 episodes, step-600 terminal
state, exact prediction-to-count/loss reconstruction and a digest-valid safe
checkpoint. Prediction episode IDs, hashes and targets must match an external
dataset episode binding. The final model-state fingerprint is reconstructed
from exact model tensor children and must match the checkpoint encoder version.

Analysis serialization stores exact integer counts, all seed differences,
float64-hex descriptive/bootstrap values, exact sign-flip and Holm fractions,
evidence states, classifications and source identities. Parsing recomputes all
statistics and classifications from the integer table. Rehashing a modified
derived field therefore does not make it valid. The paired-effects child digest
enters the summary payload; the summary self-digest stays outside its own
payload, so the dependency graph is acyclic.

Synthetic evidence and count tables carry an immutable `synthetic_fixture`
flag. Synthetic and production provenance cannot be mixed.

## Verification

Environment:

- Windows 11 `10.0.26200`
- Python `3.13.5`
- PyTorch `2.15.0+cpu`
- NumPy `2.5.4`
- pytest `9.2.0`

Commands:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m compileall -q src tests
git diff --check
git status --short
```

Current result on the implementation tree:

- `355 passed, 0 failed, 0 skipped` in `32.31s`;
- 328 historical tests preserved;
- 27 new WP5 tests passed;
- `compileall` passed;
- `git diff --check` passed.

One sandbox-local `PytestCacheWarning` was emitted because `.pytest_cache`
could not be created. Test collection and outcomes were unaffected. GitHub
Actions/status checks were not available at this stage and are not reported as
passed.

## Explicit remaining integration gap

The normative contract lists mandatory Section 9 audits but does not yet define
one production audit-evidence artifact schema or a complete registered-dataset
episode-binding file schema. WP5 therefore does not invent either scientific
PASS convention. Production evidence defaults to `missing`; classification is
blocked until independently validated, digest-bound evidence is supplied.
Dataset and artifact PASS evidence, when supplied, must bind respectively to
the exact episode-binding artifact and top-level result-manifest digests.

This gap does not alter the inferential method and does not prevent review of
the fail-closed WP5 support code. It remains a mandatory blocker for actual
scientific classification or execution.

## Scoped decision

- WP4: **MERGED AND VERIFIED**.
- WP5 statistical contract: **MERGED AND VERIFIED**.
- WP5 support code: implementation complete; independent review pending.
- WP5 implementation PR merge: **NOT AUTHORIZED**.
- WP6 and Section 7.2 CPU preflight: **NOT AUTHORIZED**.
- Outcome-bearing generation, training and evaluation: **NO-GO**.
- G1 and performance optimization: **NO-GO**.

Statistical software correctness is not evidence of an MREH mechanism benefit.
