# G0-MREH Mechanism Isolation WP1 — Post-Merge Verification

Date: 2026-11-02
Repository: `MertGedik35/NPSA`
Normative contract: `NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md`, version `0.1.1-draft`

## Milestone state

**WP1: MERGED AND VERIFIED.** This statement covers deterministic episode,
canonical serialization, manifest, hash-integrity and separately hashed
run/result-provenance infrastructure only. It is not evidence of MREH-specific
learning, model quality or experimental benefit.

- Documentation correction PR: `#5`
- Normative correction squash SHA: `d9864d648c2fe32a51c93e19ae452ce8385924ed`
- WP1 implementation PR: `#6`
- Reviewed WP1 HEAD: `3b2b892d1b9659f9ac646358516225da68d74d6a`
- WP1 squash merge SHA: `457b8cf6df3bd20b6d781415b5be57e0fc53cb43`

The WP1 squash SHA above is the verified implementation milestone. Any commit
containing this report is a later documentation-only commit and must not be
reported as the WP1 squash merge SHA.

## Verification evidence

Pre-merge command:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result on reviewed PR HEAD: `217 passed in 8.08s`, zero failures and zero
skips. `git diff --check origin/main...HEAD` passed and the worktree was clean.

Post-merge command on `main`:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result: `217 passed in 8.74s`, zero failures and zero skips. The 217 tests
comprise 171 pre-WP1 G0 regressions and 46 WP1 tests. Local `main` and
`origin/main` both resolved to the WP1 squash SHA before this report was added.

Environment:

- Windows, CPU
- Python `3.13.5`
- PyTorch `2.15.0+cpu`
- pytest `9.2.0`

GitHub reported PR `#6` as `OPEN`, `CLEAN` and mergeable before merge. Codex
review completed on the exact reviewed HEAD with no findings and no review
threads existed. GitHub reported no Actions/status checks for the PR; no CI
result is claimed.

## Implemented WP1 interfaces

- `src/npsa/experiments/mreh_isolation/schema.py`: strict 24-token episode,
  four-token FACT grammar, T0/T1 layouts, fixed answer/target positions and
  semantic identities.
- `generator.py`: deterministic single-fixture generation only; no bulk or
  registered outcome-dataset entry point.
- `serialization.py`: canonical compact sorted UTF-8 JSON/JSONL and episode
  integrity digests.
- `manifests.py`: registered split definitions, deterministic balanced 40/16
  relation-pair allocation, deterministic 256/256 memorization selection,
  split descriptors and fixture-only dataset manifests.
- `run_provenance.py`: dataset-independent run manifests and exact-byte result
  checksum manifests.

Fixture manifests are limited to 64 episodes. Memorization cannot be generated
as an independent split and must be selected from training episode hashes.

## Contract v0.1.1 compliance

The implemented hash dependency graph is acyclic:

```text
tokens + dataset metadata -> episode digest
ordered episode digests   -> split-manifest digest
ordered split descriptors -> dataset-manifest digest
dataset-manifest digest   -> run-manifest digest
run digest + exact bytes  -> result checksum-manifest digest
```

Self-digests are excluded from their own hash payloads. Children never contain
parent-manifest digests. Dataset metadata excludes paired-run seed, arm,
environment, training configuration and run/result identifiers. Tests confirm
that all ten registered seeds and A/B/C arms reference byte-identical dataset
serialization and one dataset digest while producing distinct run digests.

Registered fixture evidence:

- token SHA-256: `bce4850f8b932640f598ca128c5eaef02c686d844e1033d47b177efa0be575b7`
- semantic-signature SHA-256: `0eff11b43db25255ee44f3eb64388622546256c43d33ce8580a0e62b1828be7d`
- metadata SHA-256: `a662efe5453216692f37bdbaa53b883657c66f383c0cb3f31743ca0cbc1c8280`
- episode SHA-256: `1e83d815264cd29cc613e5fea72bb41f2a4beb6a47b2ecf7421fc93d72881109`
- split-manifest SHA-256: `0a6ce72e297cdccc4c0a7da3905a0110b8025fdd5d628fa8a887dac76e26fdd8`
- fixture dataset-manifest SHA-256: `8d9564a19e5ca4f65e13436c2bf71e372f5530782c71437169a74e7b3c2118ae`

The token and semantic hashes remained unchanged from the initial WP1 fixture.
Metadata, episode, split and dataset hashes changed because run seed provenance
was removed from canonical dataset metadata and the dataset digest now covers
the contract-defined acyclic split descriptors.

## Scientific limitations and authorization gates

No outcome-bearing dataset or manifest was generated. No model was trained or
evaluated. WP1 numerical correctness does not demonstrate MREH-specific
relational benefit, semantic generalization, efficiency or G1 readiness.

- WP2: pending separate GO
- WP3–WP6: not authorized
- outcome-bearing dataset generation: NO-GO
- model training and scientific evaluation: NO-GO
- G1 and performance optimization: NO-GO

## Proposed WP2 handoff — plan only

WP2 should consume `EpisodeSpec`, `GeneratedEpisode`, semantic keys,
`SplitManifest`, `FixtureManifest`, canonical serialization and the existing
KIA store/snapshot validation interfaces. It should add validators, not alter
episode generation or model mathematics:

1. Enforce the overlap matrix: memorization is an exact training subset; all
   other evaluation splits are mutually disjoint from training and each other
   on canonical signatures, answer bindings and directed fact triples.
2. Verify registered split sizes, query-family counts, target balance,
   relation-pair allocation, template balance, fact ordering and chain slots.
3. Implement the frozen metadata-shortcut audit exactly as preregistered,
   including deterministic folds, feature sets, thresholds, permutations,
   mutual-information checks and multiplicity correction.
4. Add causal prefix-invariance checks at absolute routing-block boundaries;
   future query/target mutations must not affect earlier states or records.
5. Validate exact KIA records, content hashes, session/chunk identities,
   publication timing, root/index/payload coherence and encoder versions.
6. Use only small, deterministic non-outcome fixtures with known hashes and
   hand-checkable failures.

WP2 acceptance requires deterministic regeneration, all overlap/balance and
shortcut gates passing, prefix invariance, exact-record/version integrity and
the complete repository regression suite remaining green. Any future-token
leakage, forbidden overlap, malformed record acceptance, hash mismatch, stale
encoder metadata or shortcut threshold failure is a mandatory stop condition.
