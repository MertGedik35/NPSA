# G0-MREH WP4 Contract Post-Merge Verification

Date: 2026-11-03  
Milestone: WP4 runner-execution contract integration only  
Contract version: `0.1.2-draft`

## Repository state

- Repository: `MertGedik35/NPSA`
- Pull request: <https://github.com/MertGedik35/NPSA/pull/9>
- Reviewed PR HEAD: `4c725942348b8edaba3387f22bf3986a6cbac18f`
- Reviewed base: `b6dcb89fef93299107fd390dd3de5829bca43a91`
- Squash merge commit: `0ab2e680084ea90420c30ca6379d1dd981385708`
- Merge state verified on GitHub: `MERGED`
- Local `main` and `origin/main` were equal at the squash commit before this
  report was added.

This report was created after the squash merge and is not part of the squash
commit. Its documentation-only commit must therefore be distinguished from
`0ab2e680084ea90420c30ca6379d1dd981385708`.

## Scientific review evidence

The independently recorded AI-assisted methodology review is:

<https://github.com/MertGedik35/NPSA/pull/9#issuecomment-6609743408>

The review identifies exact commit
`4c725942348b8edaba3387f22bf3986a6cbac18f`, is dated 2026-11-03 and records
the standalone decision `SCIENTIFIC DESIGN ACCEPTED`. It explicitly identifies
OpenAI Codex as an AI-assisted methodology reviewer and does not present the
review as human peer review.

The acceptance is scoped to the prospective `0.1.2-draft` execution design.
It does not authorize or establish a scientific result. In particular:

- shuffled without-replacement epochs are accepted for the paired A/B/C
  ablation because every arm receives identical schedule bytes and exposures;
- the first two epochs expose every training episode exactly twice and the
  third epoch exposes a seed-specific uniform-permutation prefix of 704 unique
  episodes;
- this differs materially from with-replacement sampling and can change
  optimization variance, convergence and measured effects;
- conclusions cannot be generalized to a with-replacement training regime;
- the third-epoch subset remains a source of between-seed variation but not an
  arm-level confound;
- ten paired seeds may yield broad intervals, and the registered response is
  an inconclusive result rather than post-hoc seed expansion;
- active-capacity and fixed-graph limitations continue to restrict claims to
  interventions on the implemented G0 reference.

No outcome-bearing dataset was generated and no scientific experiment,
training run, evaluation or preflight was executed for this milestone.

## Pre-merge verification

Command:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

Result on PR HEAD `4c725942348b8edaba3387f22bf3986a6cbac18f`:

```text
271 passed, 0 failed, 0 skipped, 1 warning in 19.66s
```

`git diff --check` passed and the working tree was clean. The warning was a
`PytestCacheWarning` caused by sandbox denial when pytest attempted to create
`.pytest_cache`; it did not affect test collection or results.

Recorded environment:

- Windows `10.0.26200`, AMD64
- Python `3.13.5`
- PyTorch `2.15.0+cpu`
- NumPy `2.5.4`
- pytest `9.2.0`

No `.github/workflows` directory or GitHub status checks were present. GitHub
Actions CI is therefore unavailable, not passed.

## Post-merge verification

After GitHub reported PR #9 as merged, local `main` was advanced with
`git merge --ff-only origin/main`. Local and remote `main` both resolved to:

```text
0ab2e680084ea90420c30ca6379d1dd981385708
```

The complete suite was rerun on that merged commit:

```text
271 passed, 0 failed, 0 skipped, 1 warning in 16.30s
```

The same sandbox-only pytest cache warning occurred. `git diff --check`
passed and the working tree was clean before this report was created.

## Frozen WP4 execution rules

The merged contract freezes six runner-level rules:

1. **Paired batch stream.** Each paired seed uses one domain-separated raw
   PCG64 stream, unbiased rejection sampling and exact Fisher-Yates epochs.
   Exactly 4,800 indices form 600 batches of eight. A/B/C reference identical
   schedule bytes and digest within a seed.
2. **Encoder-version clock.** Version identity binds arm, seed, completed
   update count and model-state digest. It advances only after a complete
   successful batch update; stores are episode-local and stale versions fail.
3. **Interruption policy.** Same-run resume and selective reruns are
   prohibited. Step 600 is the only diagnostic checkpoint. Any authorized
   infrastructure restart restarts the complete 30-run study with new IDs.
4. **Evaluation isolation.** Evaluation order, batch size, episode order,
   transition shift, float64 reductions and lowest-token tie handling are
   fixed. Evaluation cannot mutate model, optimizer, training stream or RNGs.
5. **Artifacts and hashes.** Exact versioned schemas, finite float64 hex,
   safe raw tensor children, fail-closed parsing and atomic child-to-parent
   publication are mandatory.
6. **CPU determinism profile.** Execution is CPU float64 with one intra-op and
   one inter-op thread and deterministic-error mode. Exact reproducibility is
   scoped to the environment later frozen by a separately authorized
   preflight.

## Resolved review findings

All three PR review threads were resolved before merge:

1. Prediction records now contain `full_transition_loss_total_hex`.
2. An independent parser can reconstruct every evaluation full-transition
   mean from the 512 persisted episode totals, and can reconstruct answer loss
   and integer accuracy counts without logits or intermediate checkpoints.
3. An arm-independent `study_id` identifies pre-arm failures; nullable
   run/result/seed/arm fields prevent invented arm identities, and the terminal
   result manifest accounts for available and missing planned runs.

The final Codex code review on the exact reviewed HEAD completed with no
remaining findings, and every review thread was resolved.

## Hash hierarchy verification

The artifact graph is acyclic:

```text
dataset digest
  -> environment / arm / schedule payload digests
  -> run-manifest digest
  -> exact metrics / predictions / checkpoint / failure bytes
  -> per-run checksum-manifest digest
  -> top-level result-manifest digest
```

A child never contains a parent digest. Every self-digest is outside its own
hashed payload in a sibling envelope or detached sidecar. The top-level result
manifest is published last and does not list its own envelope. Exact stored
bytes, including line terminators where specified, are hashed.

## Readiness and remaining gates

The merged contract is sufficiently specified for a separately authorized WP4
support-code implementation covering batch generation, runner state,
evaluation isolation, result serialization, safe diagnostic checkpoints,
atomic publication and synthetic fault injection.

This milestone does not authorize that implementation. The following remain
separate gates:

- WP4 support-code implementation: pending separate GO;
- WP4 implementation PR merge: not authorized;
- WP5-WP6: not authorized;
- Section 7.2 shape-only CPU preflight: not authorized;
- outcome-bearing dataset generation: NO-GO;
- model training and scientific evaluation: NO-GO;
- G1 and performance optimization: NO-GO.

No mechanism benefit or other scientific outcome is inferred from contract
integration or regression-test success.
