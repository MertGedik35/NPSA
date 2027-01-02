# T4 KIA bulk integrity replay — 2027-01-02

Diagnostic only. Frozen reference 14f48eb4bf30062628592c3fcc473b0936a8db8f; candidate 4c331e9ce14a6b55d0b5c9314a035a85523ba013. Registered pair, initial state and runtime hashes verified; prior vector-read result hash checked. Tesla T4, FP32; two registered WikiText-2 training batches (22423,82824 and 93114,78843). No optimizer, weight updates, training rerun, held-out test or architecture change.

## Integrity

38 CPU-scope tests passed, 3 CUDA cases skipped locally. Colab candidate suite passed all 6 cases (CPU and CUDA). All candidates matched reference loss, logits, gradients and routing under rtol=1e-5, atol=1e-6; max absolute error 2.2351741790771484e-08. New modes bit-exact to context baseline, including every publication hash and byte count. No failed variants. Initial weights unchanged. Raw result [JSON](WIKITEXT_T4_KIA_BULK_INTEGRITY_2027-01-02.json), SHA-256 ab8e105a892a12652b6553110939533ac4e855b07ec0801f89ccc31493e9e443, reconstructed byte-exact from Colab output.

## Timing

Three interleaved repeats on first registered batch, seconds, synchronized forward+backward (no optimizer).

| Mode | Median | Range |
| --- | ---: | ---: |
| Frozen reference | 6.153071 | 5.682891–6.381236 |
| Context (previous preferred path) | 3.058673 | 3.031667–3.688177 |
| Snapshot-only packing | 2.979881 | 2.956502–3.015177 |
| Single-record packing | 3.193507 | 3.145998–3.245058 |
| Full packing | 3.079134 | 3.072242–3.848299 |

Snapshot-only reduced measured total time by 2.58% from context and 51.57% from frozen reference. The original-to-candidate speedup includes previous optimizations and is not attributable to this patch alone. Snapshot-only packed 304 records into 34 groups per detailed batch, while preserving independent SHA-256 checks. Single-record and full packing did not improve on context. Host counters are inclusive and overlap; do not add them as a disjoint decomposition.

## Decision

Keep snapshot-only as an experimental candidate, not a promoted baseline: small incremental gain, three repeats, one timed batch, no multi-step training equivalence. Retain context as established diagnostic baseline. Do not promote single/full packing. No main modification, issue creation or merge. Next: profile remaining recurrent/MREH and KIA scheduling/host overhead independently, then assess a wider paired measurement with optimizer-state/trajectory parity before any promotion. Do not interpret forward/backward diagnostic as an end-to-end training benchmark or a Transformer superiority claim.
