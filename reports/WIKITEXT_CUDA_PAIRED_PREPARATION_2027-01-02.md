# WikiText-2 registered CUDA pilot preparation — 2027-01-02

Refs #44, #50, #61, #74. **PREPARED_NO_GO**. No corpus model forward, optimizer step, test evaluation or benchmark was performed for this real-data preparation.

## Actual GPU evidence

Google Colab connected to Tesla T4 (15,637,086,208 bytes device memory), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 92400, deterministic FP32, TF32 disabled. Checked out exact execution code revision `14f48eb4bf30062628592c3fcc473b0936a8db8f` and ran:

```sh
python scripts/run_wikitext_cuda_pilot.py --directory /content/wikitext2-pinned --proposal reports/WIKITEXT_PILOT_PROPOSAL_2027-01-02.json --proposal-sha256 c4edf62c6f08cf905128bd196cc0f9180df835f186c5b5b24a17b33afa2b003d --output-dir /content/npsa-pair-preparation
```

The pinned official files were re-downloaded and reverified. Both model architecture and CPU-initialized state digests matched the prior CPU proposal exactly, and the actual CUDA transfers preserved both state digests. Paired manifest returned `PREPARED_NO_GO`; the recorded JSON was reconstructed from visible output and pinned proposal, independently recomputing the runtime digest, both plan digests, the deterministic 128 validation indices and canonical pair SHA-256, matching the GPU output exactly:

- Pair: `9eebda5faef2dc961b9bfff6e0522788dbb63cae4be4e75b0ca137187cfa6f0f`
- NPSA: `fefb0dd945dc601959ac53b1cb6c1b6c7aa1e6b56033c90f676078a1bff564c2`
- Transformer: `8c2145f648a6bc0741d62aaa92f97b4bfe627e08f56bcc50e956bfb76e7d147d`

Exactly 128 fixed validation windows, 12,215 scored bytes, selected before any training. One seed, 100 steps per arm, batch size 2, 200 ordered windows per arm, 42,563 vs 42,145 allocated/trainable parameters. No held-out test model evaluation. The sample is for pilot validation only.

## Verification and limits

Scoped local regression: 79 passed, zero skipped; full local regression: 622 passed, two pre-existing strict historical Linux state fingerprint failures (#43), zero skipped. No historical assertions, frozen architecture or existing fixture runner changed. Hosted CI for the final PR head remains to be verified. PR #73 was merged after required CI success; #74 remains draft. Timing includes safety snapshots, integrity hashes and synchronization; cannot claim optimized model speed. Checkpoints are per successful step, with separately pinned digests for resume. GO is an externally authorized, caller-pinned record, not identity authentication. No GO file has been created. Before execution, require explicit registered GO naming this exact pair digest and both plan hashes; pin the GO-file bytes. Use the exact execution code revision above even after this evidence-only commit; preparation must reproduce the registered pair exactly. If a subsequent runtime changes, re-register rather than bypass the gate.

This is a single-seed engineering pilot, not a full WikiText-2 benchmark or evidence of model superiority.
