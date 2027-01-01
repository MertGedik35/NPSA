# Selective memory measurement and real-data protocol review — 2027-01-02

Related to #36, #50, #56, #44, #60/#61. **Design and software-correctness review only; no selective-memory evaluation, training, runtime benchmarking, official data generation or new mechanism authorized.** Base source `ab715bfb4cb3b84d6c463dcf4fb05c019a7670e4` (previously retrieved and blob-verified; extracted source rather than a Git clone). Preserve v1.4, frozen v1.4.1 addendum, v0.2 first integrated reference and original tests. No new issue or changed reference behavior.

## 1. Registered hypothesis and comparison boundary

The governing [v1.4.1 addendum](../docs/spec/NPSA_v1.4.1_ADDENDUM.md) §§7/10/11 defines three policies on identical exact records, keys, summaries, root, query networks, chunk transform, model parameters, data order and seeds. Registered exploratory G1 joint condition (A14) retained unchanged:

- KIA accuracy >= full-scan accuracy − 2 percentage points.
- KIA accuracy >= flat Top-K accuracy − 2 percentage points.
- KIA access bytes <= 0.90 × flat Top-K access bytes.

At least three paired seeds and paired confidence intervals, matched task difficulty and K. Report all conditions, including negative outcomes. Full scan is a quality/access reference, not a compute-matched baseline. Storeless models are not assigned zero store bytes. See also original [implementation report](G0_KIA_IMPLEMENTATION_REPORT_2026-11-01.md).

**Additional protocol conflict found:** an ordinary independent end-to-end IntegratedNPSA forward does not ensure identical keys/summaries across policies. Block outputs depend on selected records, and the completed pre-fusion hidden state generates the next block record metadata. In the new deterministic test fixture (10 tokens, D=2, block size 2, W=K=1, same seeded model), snapshots before blocks 0,1,2 have identical keys. At block 2 the policies select different records on some rows; before block 3 the source token payloads are identical but root keys and the last record hash differ. The code uses metadata-bound content hashes, so this is expected causal evolution, not corruption. This is a correctness counterexample, not an accuracy estimate or a trained model result.

Consequently calling the full model twice with different policies is **not sufficient to establish the identical-store condition**. Proposed two explicitly separated tracks:

1. **Controlled same-store policy comparison (for A14):** create one causal snapshot trajectory and query inputs per session from a preregistered *policy-independent or designated common reference producer*, using only past completed tokens. Pin its weights, producer policy, tokenizer version, source order, exact records/keys/summaries, pre-block state, per-stage token queries and hashes; no future tokens, target labels or gold evidence in the produced inputs. Replay all three policies on those same snapshots/query inputs with identical decoder weights and paired examples. The common producer and replay/evaluation head must be fixed and independently reviewed; replayed predictions must be genuinely comparable (e.g. a common token answer/readout head with identical non-retrieval features). If freezing hidden/query features changes the scientific question, explicitly report the scope as controlled access quality, not whole-model superiority. For answer accuracy, finalize the causal downstream prediction protocol and training or fixed head provenance before authorization. Do not use a gold-conditioned query or a free oracle as a trained result.
2. **End-to-end model comparison:** allow each policy's actual causal state and future metadata to evolve. Same token payloads and matched model/training budgets are required, but identical derived keys need not hold. Report source payload equality, key/summary divergence, performance/quality separately, and label the result as a policy-specific trajectory comparison. This is not a substitute for the registered same-store test. Any new training/evaluation phase requires separate review/GO. Neither track is implemented or executed here.

No access-quality or efficiency claim follows merely from the synthetic fixtures below.

## 2. Exact routing-only accounting and break-even

Notation for a valid block: N visible records, w=min(W,N), actual selected counts k=min(K,w) for KIA and k_f=min(K,N) for flat; full opens N. T tokens in the current routing block (short final blocks retain their actual T); D stage reads share one block prepare, Q=D*T token-stage reads. The frozen integrated reference uses D=2. Let a=8+e*d_r bytes per candidate index row (int64 chunk ID and route key with e-byte scalar, d_r dimensions), h=e*d_s root-summary bytes (use actual dtype), m=16+(8+utf8(session_id))+(8+utf8(encoder_version)) root metadata. Let R_i=record_nbytes_i, the serialized record excluding its own size field, with the existing index/summary/payload partition.

For non-root-only policies the existing counted logical bytes are exactly:

```
B_KIA  = m + N*a + (1+Q)*h + Q*w*a + sum_selected_KIA R_i
B_flat = m + N*a + (1+Q)*h + Q*N*a + sum_selected_flat R_i
B_full = m + N*a + (1+Q)*h + Q*N*a + Q*sum_all R_i
```

Every selected record occurrence is counted, not unique records; no cache credit. Shared block prepare cost is counted once across the D stages. Root-only K=0 (except full) skips the block key scan/token candidates and counts m+(1+Q)h, with no record reads; the full policy ignores K. K=0 is a control, not a positive matched retrieval comparison. N=0 yields no selections. W=0 with K>0 can open no records. Require W>=K for N>=K (more generally min(W,N)>=min(K,N)) for matched opened-record budgets; do not gain byte savings by silently opening fewer than the flat budget.

W=N gives equal candidate index costs and, for the same fixed snapshot/query, equal selected IDs/weights/readout within the registered tolerance; W=N,K=N gives full scan. This does not imply all rows of a divergent integrated trajectory share stores. Model dimensions, actual record bytes including UTF-8 metadata/optional source bytes, stage count and actual token count must be logged, not approximated by fixed average bytes.

For matched KIA/flat budgets, define delta_R=sum_selected_flat R_i−sum_selected_KIA R_i. Saving in the existing counter is Q*(N−w)*a+delta_R. The exact 10% condition is 10*(Q*(N−w)*a+delta_R)>=B_flat. Even when both select the same number of records, lengths or metadata sizes may differ, so delta_R need not be zero. If every selected record has the same size r, matched k, and c=m+(1+Q)h, then

```
10 Q (N-w) a >= c + (1+Q) N a + Q k r
(9Q-1) N a >= 10 Q w a + c + Q k r
```

For fixed positive Q, the second line is a conditional break-even with w<=N, not a recommendation to tune W after seeing evaluation outcomes. Ignoring common fixed terms and record work overestimates savings; the index-only upper fraction under equal record volume is Q/(1+Q)*(1−w/N). No advantage at w=N or small N may be hidden. If additional equal audit/maintenance cost V is included, the same absolute saving is divided by B_flat+V, which can change the pass/fail decision. New mathematical fixture uses hypothetical 1,000 vs 850 bytes with common 1,000-byte audit work (15% routing savings, 7.5% inclusive savings); not observed performance.

## 3. Cost of actual reference implementation beyond the counter

Implemented A10 counters in routing.py faithfully cover the routing-only fields checked by the original byte tests. They do **not** include all operations that the reference actually performs. The normative addendum says every inspected key/metadata and opened payload must be counted; the present counter alone is therefore insufficient as complete A10 evidence. Do not silently reinterpret it as the complete cost or loosen A14.

| Operation | Fields/work | Current routing ledger |
|---|---|---|
| Shared prepare | root metadata, all prior keys/IDs, root summary | counted |
| Per token candidate scan | candidate key and ID, root summary | counted |
| Selected record | full serialized metadata/key/summary/exact payload including optional source bytes, per occurrence | counted once per open |
| Derived scores/indices, query and decoder intermediates | block scores, candidate block scores, sort permutations, token scores, weights, embedding pool and context | separate generated workspace/arithmetic, not persistent store read bytes |
| Coherence validation | root IDs, spans, versions, record sizes; repeated record IDs/session/encoder/version, key/summary comparisons; root mean reconstruction | not counted separately |
| Selected-record validation | full field checks, finiteness/norm; full serialized preimage materialized twice, once hashed and once measured; additional root/record comparisons and searchsorted | not counted separately |
| Staging/publication | clone exact fields, record construction/hash, rebuild index tensors and root summary, revalidate all records on publication | not counted |
| Storage | index tensors, per-record key/summary/token/source data, metadata; retained versions, traces/autograd/temporary allocations | not represented by access counter |
| Actual DRAM/HBM traffic and latency | depends on software/hardware/cache/device | not measured; later #44 |

Inspection of store.py shows prepare_block calls validate_coherence once; each read_prepared calls it once; each get_record calls it again before exact record validation. For P=total selected record occurrences across all Q stage-token reads, a valid shared-block read has **1+D+P coherence calls** and N*(1+D+P) historical record-row visits. Each selected record validation materializes two complete hash preimages, each R_i−32 bytes (one SHA-256 calculation; the other checks serialized length). It also validates finite key/summary and compares selected root rows again. The new test uses transparent wrappers that call the original functions, incrementing deterministic software call/row/preimage counts, never collecting timing or hardware metrics. Small fixed fixture N=3, T=2, D=2:

| Policy | P opens | Coherence calls | Historical row visits | Full preimage materializations |
|---|---:|---:|---:|---:|
| KIA W=2,K=1 | 4 | 7 | 21 | 8 |
| Flat K=1 | 4 | 7 | 21 | 8 |
| Full | 12 | 15 | 45 | 24 |
| KIA/flat root-only K=0 | 0 | 3 | 9 | 0 |

These are verified **unit-fixture call counts**, not an outcome-bearing scaling experiment. The root-only one-stage fixture with N=1 versus N=3 verifies equal registered access count despite 2 vs 6 coherence row visits. No exact payload is opened by coherence itself; unselected payload hashes are not revalidated by a read unless later selected or otherwise validated. Do not claim the row visits themselves are physical memory reads.

One conservative *logical tensor operand volume* for a full coherence call on a valid nonempty snapshot (not a physical traffic measurement): 8N for reading root chunk IDs in vector comparison, 2N*e*(d_r+d_s) for both sides of N key and summary comparisons, N*e*d_s for record summary reconstruction, and e*d_s for root summary comparison. This leaves out scalar/index metadata row reads, expected-ID temporaries, stack/mean intermediates, Python objects, sorting IDs and operator-level internal work, and therefore is deliberately not a complete A10 byte ledger. The observed 1+D+P multiplier matters; equal P does not eliminate this work.

Publication: for append from N to N+1 records, stage creation materializes four preimages of the new record (two constructing, two validating), then publish validates all N+1 records and materializes two preimages for each. In the N=3→4 fixture: one coherence call, 4 record-row visits, 5 record validations, 12 preimage materializations in append. Root key tensor reallocated; old/new snapshots share pre-existing record objects but not rebuilt root tensors. For B complete block publications, total revalidation visits sum 1..B= B(B+1)/2. Key/summary reconstruction and serialized preimages scale with all preceding records as well. No wall-clock claim.

## 4. Complexity and storage boundary

The score algebra of A9 is valid: O(N*d_r) shared block scoring and O(Q*w*d_r) per-token candidate scoring for KIA, versus O(Q*N*d_r) for flat/full after shared block scan. Each dense dot consumes d_r multiplies and d_r−1 adds; register whether multiply/add are counted as two FLOPs (plus scalar scaling and final-score addition) and distinguish projection/normalization costs. Both block and token stable_topk actually perform two sorts (IDs and stable descending scores), hence comparison-sort work approximately O(N log N + Q*w log w) or O((1+Q)*N log N) for flat/full, implementation-dependent; not an asymptotic guarantee of Torch sorting internals. Full opens N and performs selected-score weighting/chunk decoder per token. Per opened L-token chunk embedding pool has L*d_s components plus reduction, projection and tanh, and weighted sum. Count indexing/sort/hash/rebuild separately, not as fabricated FLOPs. Shared queries, root projection, stage state, graph and head arithmetic must be counted for integrated comparisons.

Coherence validation on well-formed data has O(N*(d_r+d_s+1)) tensor/scalar work plus ordered-ID checks/sort, repeated 1+D+P times. With fixed D,T,K,W and B growing, at least quadratic aggregate historical row visits/rebuild work across publications. Even K=0 has linear in N validation per block. With full policy P=Q*N, coherence row visits are N*(1+D+Q*N), quadratic in N per nonempty block for fixed Q. This implementation is a correctness reference, **not** an optimized index or efficient runtime design. The addendum's score work alone is not total reference cost. Do not claim constant-time KIA or O(log N) retrieval.

A single live root's logical serialized/tensor field volume under the current sizes = m+h+N*(40+e*(d_r+d_s)): chunk IDs 8, spans 16, record store versions 8, record sizes 8 per row, plus key and summary tensors. Chunk record serialized volume is sum R_i (excludes each record's size field by definition). Report the two separately and sum with that convention as a logical representation size, not actual heap usage; do not hide duplicated key/summary data in the root/record representations. Source bytes optional, exact token IDs compulsory. For retained snapshots (e.g. IntegratedBlockTrace.prepared holds snapshots) root index versions are separate allocations; summing visible rows across B retained versions can be quadratic, while records themselves can be shared. Actual device memory, Python object overhead, allocator, autograd, intermediate and optimizer storage require later declared measurement (no estimate of peak memory here). A prospective immutable incremental index under #56 must preserve exact root mean arithmetic/defined tolerances, version integrity, fail-closed edge cases, and exact selected IDs, including ties; never remove existing checks merely to improve performance.

## 5. Retrieval correctness and false negatives

Two independent correctness counterexamples (not accuracy measurements):

- Unit keys k0=(1,0,0), k1=(0.6,0.8,0), block query (1,0,0), token query (0,1,0), fixed normalized queries. At W=K=1, block score ranks k0 first, but combined score ranks k1 first (1.4/sqrt(3) versus 1/sqrt(3)). Current KIA returns chunk 0; flat returns chunk 1. W=N=2 restores exact context and byte-counter equality. Thus selected set cannot be guaranteed to contain flat winner by a fixed block shortlist alone; same K does not imply same quality. This is a constructed score case, not the frequency of misses in actual data.
- Distinct ordered exact token sequences [10,11,12,13] and reversal have different content hashes and exact source records; with held-fixed query/summary and a dyadic token embedding fixture, direct payload context is bitwise identical because mean pooling is permutation-invariant. This does not establish end-to-end order invariance; pre-fusion summaries and state paths may distinguish the sequences. Any prospective order-aware payload transform must be assessed under matched capacity and compute, with order-sensitive tests and separately approved mechanism changes. None implemented here.

For future real-data tasks, define gold support sets at token/source span level mapped deterministically to absolute chunks. Report per-query coverage after tokenization/cropping, empty/ambiguous/no-answer and unreachable evidence separately, not as router errors. Freeze mapping before model outcomes. For multiple annotated valid evidence groups, report any-complete-group recall and fractional recall with a prespecified aggregation (retain multiple annotations; never choose post hoc the one that improves one policy). Required metrics:

- answer task accuracy with official task metric, normalized exact match where appropriate, and F1 as supplemental if supported;
- candidate shortlist support recall, selected support recall, complete evidence coverage, and false-negative rate conditional on visible eligible supports, with explicit numerator/denominator and handling of empty support;
- shortlist retention of flat Top-K IDs (and exact set/rank agreement), independent of gold supports; distinguish gold-record misses from flat-winner disagreement;
- exact source fidelity: selected ID resolves to registered payload/span/hash and encoder/store version; invalid mixed/stale/corrupt evidence is a hard correctness failure, never scored as a plausible answer;
- record-position and distance strata, evidence split across routing boundaries, duplicate words/near ties, reversed facts, and hard selection cardinality distributions (K=0/1/≥2, #50), without adjusting the official thresholds.

## 6. Proposed real-data and scaling protocol (not frozen)

**Data shortlist:** QASPER (scientific-paper QA with marked answer evidence, [official dataset card](https://huggingface.co/datasets/allenai/qasper), [paper](https://arxiv.org/abs/2105.03011)) is a promising document-context pilot for evidence recall; HotpotQA (multi-hop QA and supporting sentence labels, [official dataset](https://hotpotqa.github.io/), [evaluation code](https://github.com/hotpotqa/hotpot)) is a second candidate for multi-record evidence composition. QASPER includes varied answer types and possibly unanswerable questions; HotpotQA has distractor/fullwiki variants and its CC BY-SA 4.0 data license. Confirm source/version/license, actual access, dataset revision hashes, official split and official metric before final selection. No download or transformation performed. Neither is claimed to measure MREH specifically merely by using supporting facts.

For a bounded pilot choose one reviewed task/dataset and subset by a reproducible, non-outcome-dependent rule preserving document/question groups and official splits; avoid overlapping document groups between any new derived splits. Record excluded examples and coverage. Construct causal context-first inputs from official source materials, then query and answer target; never feed gold answer/support markers as model input. Maintain token/source offsets and chunk-span mappings even when support crosses block boundaries. Use one fixed tokenizer/config and identical truncation or window policy; consider context lengths only within explicitly supported positional range and published capacity. Prefer full labeled contexts initially, then stratify by evidence recency/length; report unreachable cases separately. A natural task does not eliminate shortcut risk: compare question-only and position/frequency baselines and other permitted controls before claims. Do not mix #35 historical synthetic protocol with this new task.

**Candidate access grid:** preregister N and T strata or a data-derived quantile rule using **training/validation-only length distributions**, W/N fractions (e.g. 1/8,1/4,1/2,1), actual W integer rounding and W>=K for matched budget, K values chosen beforehand (e.g. 1,2,4 where valid), short final block and W=N/K=N diagnostic cases, controlled B_route versus B_exec fixed semantics, query/evidence-distance strata. This is a design template not approved budget or claim. Select one primary configuration on training/validation using locked criteria; do not search held-out variants then report only the winner. Report the full prespecified grid including failures, and mark any secondary exploration. Include oracle routing only as explicitly labeled diagnostic with unavailable information charged/disclosed.

Use at least three distinct paired seeds as frozen minimum, same approved initialization/data ordering across policies; prospectively assess number of seeds based on variability/power and compute. Randomness unit is seed for trained comparisons; document/session groups are correlated and must be treated as clusters for within-seed diagnostics. Report per-seed accuracy and byte totals over the same examples, paired confidence intervals for both differences in percentage points and byte ratio; aggregate micro/macro denominators explicitly, not mean of per-example savings when total bytes is registered. Preregister whether primary condition applies to pooled paired estimate or seed-aggregate; retain original threshold, report uncertainty and do not claim significant benefit when intervals are inconclusive. CIs, confidence method, aggregation and sample size must be locked before data/metrics, with negative results retained. Do not use full scan as equal-compute control, and do not compare total-store bytes with zero for storeless baselines. Later fair architecture-level comparison can use task metrics, parameter counts, active arithmetic and matched-hardware latency/throughput/peak memory under #44 and separate authorization.

**Mandatory accounting before A14:** produce multiple disjoint ledgers: existing routing counter (unchanged), implementation auxiliary coherence/record validation and open/hash operand sizes, construction/publication reads/writes, generated temporary workspace and arithmetic/ops, logical storage footprint. For a primary A10 decision, review exact field-level coverage and a declared convention for logically repeated reads; include every inspected store field, including validation. Do not double-count the same operation merely because it appears in two ledgers; do not silently use routing-only counter as complete A10. A future implementation-level instrumentation audit should independently reconcile serialized byte counts with field reads/writes and version/record identity, then freeze primary access definition before any outcome. Report all ledgers separately regardless of pass/fail result. Physical traffic and speed only after #44 authorization. This draft gives exact formulas for existing counters/call counts and a partial lower operand-volume calculation, **not a completed all-field counter or revised normative A10 definition**.

## 7. Validation and status

New deterministic file `tests/test_kia_measurement_boundaries.py`, branch commit `813fa3020ea614319ae1e12704cea54984adf3eb`, local Git blob `37e9d66ff5a857299191dd90f5fc4fdb5faca836`. Local Linux CPU, Python 3.12.16, torch 2.15.0+cpu, NumPy 2.3.5, pytest 9.2.0; single thread, existing deterministic test fixture. From extracted root:
```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  ../.audit-venv/bin/python -m pytest -q tests/test_kia_*.py tests/test_{causality,dendrite,gradients,memory,scan,stability,integrated_causality,integrated_contract,integrated_controls,integrated_gradients}.py
```
**137 passed in 3.93s**, includes 11 new tests, six historical KIA test files, 75 historical core tests and selected integrated regression tests. An earlier run passed the initial 10 new checks; final run includes additional integrated policy-state counterexample. Full suite not rerun in this turn (prior #43 candidate 498 passed/2 historical fingerprint failures; unchanged). No time comparisons or dataset/model outcomes.

Keep #36 open: independent review of same-store vs end-to-end distinction; complete field-level accounting with exact provenance; agree dataset/metric/grid/seed and budget plan; address #50 selected learning and #43 reproducibility; explicit GO before official execution. The current review narrows claims and delivers verification/protocol evidence. It is not approval, a new KIA implementation or a result of G1.
