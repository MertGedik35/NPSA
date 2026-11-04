# G0-MREH Mechanism Isolation — WP4 Post-Merge Verification

Date: 2026-11-04  
Repository: `MertGedik35/NPSA`  
PR: <https://github.com/MertGedik35/NPSA/pull/10>  
Normative contract: `0.1.2-draft`

## Milestone identity

- Baseline `main`: `ea43b18210929f791db62b0e4dc020b7d7d461cb`
- Reviewed PR HEAD: `54566323894d0d1b6fe2f4138fe9b60f97a57477`
- Squash merge commit: `a911eea979594c73cb8fb5a544630c7d11707c25`
- GitHub state after merge: `MERGED`
- Changed scope: exactly 18 WP4 support-code, test, export and report files
- Review state: 19 of 19 review threads resolved; final independent Codex
  review completed on the exact reviewed HEAD with no findings

This report is a post-merge evidence commit and is intentionally distinct from
the squash merge commit above.

## Authorized scope and exclusions

The merged change provides WP4 deterministic experiment-support infrastructure.
It did not execute the Section 7.2 feasibility preflight, generate the registered
outcome-bearing dataset, run the 600-update study, train a scientific model or
perform scientific evaluation. It added no unrestricted production runner,
resume interface, G1 mechanism or performance optimization.

No frozen G0-Core, G0-KIA, G0-MREH, G0-Integrated or normative contract file was
changed by PR #10. No scientific hypothesis, threshold or statistical procedure
was changed.

## Verification environment

- Windows 11 `10.0.26200`
- Python `3.13.5`
- PyTorch `2.15.0+cpu`
- NumPy `2.5.4`
- pytest `9.2.0`
- Device/dtype reference: CPU / `torch.float64`

GitHub Actions was not configured for this repository. An empty GitHub status
rollup is recorded as missing CI, not as a passing CI check.

## Test evidence

Pre-merge command on reviewed HEAD:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result: **326 passed, 0 failed, 0 skipped, 1 warning in 51.75s**.

Post-merge command on squash commit:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result: **326 passed, 0 failed, 0 skipped, 1 warning in 35.46s**.

Both runs emitted only a sandbox-local `PytestCacheWarning` because Windows
denied creation of `.pytest_cache`. `compileall`, `git diff --check` and working
tree cleanliness checks passed. Local `main` and `origin/main` both resolved to
the squash commit before this evidence report was added.

## Contract-fidelity verification

### Batch schedule

The implementation uses the frozen SHA-256-derived PCG64 raw-draw stream,
unbiased rejection sampling and explicit Fisher–Yates procedure. Each schedule
contains 600 batches of eight: 4,800 indices comprising two complete 2,048-item
epochs and 704 unique indices from the third epoch. Deserialization regenerates
the seed-derived normative schedule and rejects substituted self-consistent
streams. A/B/C consume byte-identical schedules within a paired seed; all ten
registered seeds have distinct schedule digests.

Seed-101 reference vectors were independently reproduced:

- Batch seed: `6548317713194260765`
- Schedule payload SHA-256:
  `9229d9c8553befb20d32c5f35b381b6a3111341257830bf520400490c2316298`
- Serialized schedule SHA-256:
  `f2424e5497ff5cb93358d6298d70b30f556e4008e93bba8b9785490b0c8cc51c`
- First batch: `(627, 899, 931, 490, 2035, 1144, 199, 1333)`

### Encoder, causality and evaluation

- Encoder identities bind paired seed, arm, completed-update count and exact
  model-state digest.
- The clock advances only after a complete successful optimizer update.
- Stale stores, snapshots, metadata and evaluation versions fail closed.
- Each episode receives fresh session-local KIA stores and isolated routing,
  delta-memory and scan state; parameter mutation inside an episode is rejected.
- The registered loss is the mean next-token cross-entropy over exactly 23
  transitions. Answer evaluation uses position-20 logits and position-21 target.
- Model tensors and logits are enforced as CPU float64 before registered loss or
  evaluation calculations.
- Evaluation preserves model, optimizer and Python/NumPy/Torch RNG state.
- Ordered finite loss reductions use canonical lowercase float64 hexadecimal
  serialization. Metrics and predictions are bound to run, result, seed, arm,
  episode, target and encoder identity.

### Artifacts, failure safety and checkpoints

- Versioned schemas reject unknown, missing, duplicate and non-canonical data.
- SHA-256 coverage is over exact canonical payload or artifact bytes with an
  acyclic child-before-parent hierarchy.
- Publication is no-clobber, final-manifest-last and atomically renamed.
- Publication identities remain reserved after failures; same-identity retries
  are rejected.
- Quarantine inventories bind the publication identity to sorted relative paths,
  byte counts and exact SHA-256 values without editing the quarantined evidence.
- Pre-arm failures use `study_id`; post-arm failures bind complete run identity.
- Checkpoint metadata binds step 600, run/result identity, encoder version and
  exact model-state/configuration fingerprints.
- Diagnostic tensors use allowlisted raw little-endian payloads; pickle,
  `torch.load`, restore and resume behavior are absent.

### WP3 compatibility

Every complete arm manifest must exactly match the registered WP3 definitions:
A/B/C intervention identity, root/part node schema, A/B edge weights `0.5`, C
edge weights zero, model configuration, Adam configuration and the registered
stored/trainable/optimizer/forward-exercised capacity counts. Per-seed pre/post
state and configuration fingerprints are mandatory. Graph substitution,
outcome-bearing nested metadata and configuration drift fail closed.

## Final review corrections

The independent review series found four P1 and fifteen P2 acceptance defects.
All 19 have negative regression coverage and all review threads are resolved:

1. metric encoder-version identity and continuity;
2. mixed metric run identities;
3. non-finite logits outside the loss slice;
4. substituted self-consistent batch schedules;
5. checkpoint encoder/state mismatch;
6. study-ID mismatch with its normative inputs;
7. stale prediction encoder versions and metric mismatch;
8. changed episode identity or target across checkpoints;
9. wrong or repeated top-level schedule digests;
10. retry of a quarantined publication identity;
11. train-step row digests not bound to normative schedule rows;
12. empty but valid terminal exception messages;
13. process-control exceptions bypassing quarantine;
14. reused run/result identities across descriptors;
15. arbitrary nested model/optimizer arm configuration;
16. terminal manifests dropping completed-run dependencies;
17. quarantine evidence lacking an identity-bound exact-byte inventory;
18. non-float64 model/logit execution;
19. arbitrary or outcome-bearing arm graph descriptors.

## Scientific and operational limitations

- Evidence is limited to deterministic synthetic correctness fixtures.
- No MREH-specific relational advantage, model quality, convergence or
  statistical result has been measured.
- The Section 7.2 CPU feasibility gate remains unexecuted.
- One-thread CPU float64 is the frozen profile, but bitwise portability across
  hardware, OS, BLAS, Python, NumPy and PyTorch builds is not established.
- The fixed graph and active-capacity asymmetry retain the narrow claim limits
  recorded by the contract.
- The diagnostic checkpoint is deliberately non-resumable.

## WP5 implementation handoff — plan only

WP5 is a future, separately authorized support-code milestone. It must implement
Section 8 exactly and must not optimize, reinterpret or tune the procedure after
outcomes are visible.

### Proposed interfaces

1. A strict loader consumes only completed, hash-valid top-level result, run,
   metric and prediction artifacts from the WP4 schemas.
2. A validation layer requires exactly the registered seeds
   `101,211,307,401,503,601,701,809,907,1009`, exactly arms A/B/C, complete
   domains/checkpoints and one immutable result per planned run.
3. Prediction records independently reconstruct integer correct counts out of
   512 and must reproduce the associated metric records exactly.
4. Analysis operates on immutable integer-count tables. The paired seed—not an
   episode—is the inferential unit.

Suggested modules are `analysis_schema.py`, `paired_statistics.py`,
`classification.py` and `analysis_serialization.py`, plus focused synthetic
tests. These names are planning labels, not an implementation commitment.

### Frozen estimands and statistics

The fixed contrast order is A–B/unseen binding, A–C/unseen binding,
A–B/held-out composition, A–C/held-out composition. For each contrast WP5 will
report all seed counts/accuracies/differences plus mean, median and standard
deviation of proportional paired differences.

- Bootstrap: initialize one NumPy `Generator(PCG64(314159))`, generate exactly
  a `(10000, 10)` replacement-index matrix for each contrast in fixed order and
  compute the percentile interval at 2.5/97.5 using `method="linear"`.
- Sign flip: enumerate all `2^10 = 1024` assignments over integer paired count
  differences; use absolute signed sum, include equality and divide by 1024.
- Holm: sort four raw p-values with fixed-order tie breaking, apply the running
  maximum of `(4-rank+1)*p`, cap at one and require strict adjusted `p < 0.05`.

No episode-level resampling may replace paired-seed inference.

### Classification and interpretation

Positive evidence requires all four contrasts to have mean difference at least
`0.10`, bootstrap lower bound above zero, Holm-adjusted exact p-value below
`0.05`, and every correctness/interpretability gate passing. Per contrast,
evidence against a ten-point benefit requires interval upper bound below `0.10`;
evidence of harm additionally requires negative mean, interval upper bound below
zero and adjusted p-value below `0.05`.

Otherwise a correctness-valid study is classified inconclusive. Separately,
each seed/arm must reach memorization accuracy at least `0.90` and the maximum
within-seed pairwise arm difference must not exceed `0.05`; failure yields
`inconclusive due to unequal/insufficient fit` and cannot trigger extra training.

### Immutable outputs and negative tests

Analysis artifacts should contain validated input manifest digests, exact integer
count tables, fixed-order resample/sign-flip identifiers, statistics,
classification gates and a sibling self-digest. Child inputs must not reference
the parent analysis digest.

Synthetic hand-computed fixtures must reject missing seeds, duplicate arms,
altered counts, corrupt/mixed manifests, selective reruns, wrong statistical
units, wrong bootstrap seed/count/order, incomplete sign enumeration, incorrect
Holm ties, changed practical threshold and classifications inconsistent with
their registered gates. No outcome-bearing artifact is generated in WP5 tests.

## Minimal future CI improvement

A separate engineering change may add one Windows CPU workflow that checks out
the repository, installs the locked test dependencies, runs `python -m
compileall -q src tests`, `git diff --check` and `python -m pytest -ra`, and
uploads only ordinary test logs on failure. It must not generate registered
datasets, run the Section 7.2 preflight, invoke scientific training/evaluation or
publish scientific artifacts. Required-check policy should be reviewed before
enforcement; no CI configuration is changed by this milestone.

## Milestone decisions

- **WP4 support code: MERGED AND VERIFIED**
- **WP5 support implementation: PENDING SEPARATE GO**
- **WP6: NOT AUTHORIZED**
- **Section 7.2 shape-only preflight: NOT AUTHORIZED**
- **Outcome-bearing dataset generation: NO-GO**
- **Scientific training/evaluation: NO-GO**
- **G1 and performance optimization: NO-GO**

Passing these software tests is not evidence that MREH improves relational
learning.
