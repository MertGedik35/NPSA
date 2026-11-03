# G0-MREH Mechanism Isolation WP2 — Post-Merge Verification

Verification date: 2026-11-03
Repository: `MertGedik35/NPSA`
Normative contract: `NPSA_G0_MREH_MECHANISM_ISOLATION_CONTRACT.md`, version `0.1.1-draft`

## Milestone state

**WP2: MERGED AND VERIFIED.** This decision covers dataset-integrity,
semantic-overlap, balance, frozen metadata-shortcut, causal-prefix and KIA
exact-record validators only. It is not evidence that an outcome-bearing
dataset passes these gates or that MREH provides a relational benefit.

- Pull request: `#7`, <https://github.com/MertGedik35/NPSA/pull/7>
- Reviewed PR HEAD: `a434d2bcd3151cc412d585679df778bffac5fd95`
- Expected and verified base: `7e7ebfbcd00e2a47455213ae9b80d3701882acb5`
- WP2 squash merge SHA: `705398f3f84f1560d11517df3909e93d03183a33`

The squash SHA above is the WP2 implementation milestone. The commit that
adds this report is a later documentation-only commit and must not be reported
as the WP2 squash merge SHA.

## Merge and review gates

Before merge, GitHub reported PR `#7` as open, non-draft, `CLEAN` and
mergeable, targeting `main`. Its HEAD and base matched the registered SHAs.
The diff contained only the WP2 experiment-support modules, package exports
and focused tests; no normative document, frozen equation, model operator,
historical evidence or bulk dataset/experiment runner changed.

The first independent Codex review found one P1 audit-coverage issue: a
mutation beginning at absolute position 16 was not compared directly against
the complete position `0..15` prefix. Commit
`a434d2bcd3151cc412d585679df778bffac5fd95` corrected the audit and added a
test double that leaks token 16 into the position-8 logits. The old audit would
miss that leak; the corrected audit rejects it. The review thread was answered
and resolved. A fresh independent review completed on the exact corrected HEAD
and reported no further findings.

GitHub reported PR `#7` as merged at squash commit `705398f3...`. Local `main`
was then fast-forwarded, and local and remote `main` both resolved to the same
squash SHA before this report was created.

## Test and environment evidence

Exact command before and after merge:

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
```

- Pre-merge, reviewed HEAD: `243 passed in 31.44s`; zero failures, zero skips.
- Post-merge, squash SHA: `243 passed in 15.92s`; zero failures, zero skips.
- Test composition: 217 pre-WP2 regressions plus 26 WP2 tests.
- `git diff --check`: passed before and after merge.
- Worktree: clean before merge and after post-merge verification.

Environment:

- Windows, CPU-only verification
- Python `3.13.5`
- PyTorch `2.15.0+cpu`
- NumPy `2.5.4`
- pytest `9.2.0`

The GitHub repository reported zero Actions workflows and PR `#7` had no
status-check rollup entries. No GitHub Actions success is claimed; the evidence
above is the executed local verification.

## Implemented WP2 interfaces and checks

- `validation.py`: fail-closed episode and fixture structure, canonical hash,
  fixed-position and dataset/run provenance separation checks.
- `overlap.py`: complete non-memorization overlap matrix, independently keyed
  directed facts, answer bindings and canonical signatures, plus exact and
  correctly labelled deterministic memorization membership.
- `balance.py`: fixture-only summaries separated from full registered-dataset
  acceptance; split/query allocations, target, T0/T1, relation-pair and
  relation-label balance gates, with the registered memorization exemption.
- `shortcut_audit.py`: the seven frozen metadata feature sets, SHA-256
  five-fold assignment, conditional-mode prediction, lowest-ID tie handling,
  global fallback, `20/512` pass and `21/512` failure, exactly 10,000 PCG64
  permutations when explicitly authorized, higher percentile, plug-in
  natural-log MI, plus-one p-values and 14-test Holm adjustment.
- `causal_audit.py`: exact routing spans, append-only publication versions,
  current-block invisibility and suffix mutations at boundaries 8, 16 and 21.
  Prefix logits, hidden states, both D=2 stages, MREH states, routing queries,
  shortlists and answer-prefix KIA context are checked without altering model
  equations.
- `store_audit.py`: authoritative `StoreSnapshot.validate()` reuse followed by
  session, encoder, store-version, chunk-ID and exact absolute-span checks.

The corrected P1 regression constructs an explicitly identified leaking test
double. It confirms that a query-block token affecting a second-source-block
logit is rejected. Historical immutable snapshots remain readable, while
corrupt hashes, root/index/payload mismatch, cross-session records, stale
encoder versions and an incorrect visibility clock fail closed.

## Contract v0.1.1 compliance and limitations

WP2 reuses the WP1 schemas, semantic identities and hash contracts. It adds no
architecture, mathematical method, training objective, statistical
alternative or outcome-bearing execution path. The 64-episode fixture guard
was not bypassed.

The full 10,000-permutation audit is implemented exactly but was not run on a
registered scientific manifest. The full-dataset acceptance gates were not
claimed from small fixtures. No outcome-bearing dataset was generated, no
model was trained and no scientific evaluation was executed. Passing WP2 tests
therefore establishes validator behavior for deterministic fixtures, not MREH
benefit, dataset acceptance, G1 readiness, speed or efficiency.

## Remaining authorization gates

- WP3: pending separate GO
- WP4–WP6: not authorized
- outcome-bearing dataset generation: NO-GO
- model training and scientific evaluation: NO-GO
- G1 and performance optimization: NO-GO

## Proposed WP3 handoff — plan only

WP3 should add exact A/B/C arm constructors and capacity accounting without
changing the frozen G0-Integrated reference:

1. Load one common initialization state per paired seed and construct all
   three arms from byte-identical copies before applying an intervention.
2. Arm A remains the unchanged full MREH relation computation and late-fusion
   path.
3. Arm B fixes `P_rel` to exact zero so graph output cannot influence logits;
   all other allowed state and parameters remain paired with A.
4. Arm C sets only registered relation-edge weights to exact zero while
   preserving cue-driven node computation and the late-fusion path.
5. Compare state dictionaries with explicit intervention allowlists and fail
   if any unregistered tensor, optimizer membership or configuration differs.
6. Report total, trainable, optimizer-member and forward-active parameter
   counts, plus component-wise non-zero gradient counts under deterministic
   non-outcome fixtures.
7. Test that B logits are independent of graph-output perturbations and that
   C removes relation-edge energy/gradients without suppressing valid cue and
   observation paths.
8. Preserve the existing full-arm output as a regression oracle and rerun the
   complete suite on CPU float64. Open a separate WP3 PR, request independent
   review and stop before merge or any scientific execution.

This plan is not WP3 authorization and contains no WP3 implementation.
