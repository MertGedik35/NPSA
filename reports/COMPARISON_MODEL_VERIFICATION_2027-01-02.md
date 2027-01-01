# Prospective comparison model construction — 2027-01-02

## Scope

Engineering infrastructure for #51, #61 and #50; stacked on draft PR #69 at `c15e53e58b4964c19b393be5a86d097ba75da6e5`, which depends on #68/#67. Reference main `ab715bfb4cb3b84d6c463dcf4fb05c019a7670e4`. Tested source/test commit `5b982ef44068373b2155de640b379a050582c147`. Local tree is the blob-verified reference extraction plus draft source; scoped tests exclude unrelated draft tests. No frozen architecture, historical A/B/C, experiment configuration or prior evidence changed. No real corpus acquisition, training, outcome measurement, performance benchmark or experimental GO. Tiny fabricated optimizer steps were software tests.

## Construction

`model_factory.py` builds the unchanged integrated D=2 scoped reference from an immutable explicit configuration and linear observation/predictor graph specifications. Seeded CPU float64 construction preserves outside Torch RNG state. Specification SHA-256 and existing separate architecture/state digests bind construction and initialized tensors. The four prospective labels below are not the historical registered A/B/C arms. They are a reduced engineering control set, not a complete factorial design.

`transformer_baseline.py` implements a separate, randomly initialized causal decoder-only attention baseline using independent PyTorch encoder blocks with explicit strictly upper-triangular causal masks, learned one-based positions, pre-norm, GELU, zero dropout, final norm and untied vocabulary output. It does not depend on or modify NPSA mechanisms; no attention substituted into NPSA. It shares the causal split/target-mask contract, exact-length independent examples and token-weighted objective. It has no KIA store and does not fabricate record evidence. The training engine explicitly dispatches to the corresponding adapter, keeps existing NPSA identity encoding, and supports baseline optimizer/validation/checkpoint under the same plan rules.

## Illustrative first byte-level WikiText engineering pilot (not registered)

The proposed factory spec uses vocab 257, maximum sequence length 128, D=2, model width 32, fast/value/state/route/summary/context widths 16, two dendrite branches of width 8, routing block size 8, shortlist width 4, K=2, execution chunk 8. Graph: root state width 12, part states 8 each, cue width 8; four directed root-part edges weight 0.5; 2 refinement rounds, step 0.05, sparsity 0.0. Spec SHA-256 `cad4ca87261866854010c83bbfa82fd6360e9e62ba2073e3031c2d18802a956c`. This deliberately tiny configuration is a readiness pilot, not the proposal's language-scale regime.

Measured allocated/trainable parameter counts (static construction only, seed 1):

| Proposed arm | Allocated | Trainable | Interpretation |
|---|---:|---:|---|
| Full NPSA | 42,563 | 42,563 | unchanged reference |
| Graph readout off | 42,563 | 41,667 | 896 frozen zeros; graph still executes |
| Relation weights zero | 42,563 | 42,563 | zero edge coefficients, not removed graph |
| KIA top-K zero | 42,563 | 42,563 | root-only access; exact retrieval disabled, store still publishes |
| Independent Transformer | 42,145 | 42,145 | 2 layers, d=32, heads=2, FF width=96 |

Comparator grid: fixed two layers (nominal block count only, not equivalent depth or compute), widths 12 to 64 in steps of 4, heads 2/4, FF multipliers 2/3/4, 84 compatible unique candidates. Choose smallest absolute allocated-parameter gap, deterministic lexicographic tie-break; reject gap above 1%. Formula validated against instantiated parameter count. Selected Transformer 418 fewer parameters = 0.982073632% relative to full NPSA. No model outcomes are used in selection. Allocated/trainable counts do not imply active count, FLOPs, effective capacity or matched wall-clock. Graph-output-off trainable counts differ; relation weights zero can leave parameters behaviorally inactive even when marked trainable. K=0 is NOT removal of all KIA behavior.

## Evidence

Python 3.12.16, Torch 2.15.0+cpu, NumPy 2.3.5, PyArrow 25.0.1, pytest 9.2.0. Deterministic CPU float64 reference fixtures.

```sh
PYTHONPATH=src ../.audit-venv/bin/python -m pytest -q tests/test_comparison_models.py tests/test_causal_training.py tests/test_wikitext_adapter.py tests/test_causal_data_adapter.py tests/test_integrated_*.py tests/test_kia_bytes.py tests/test_kia_causality.py tests/test_kia_equivalence.py tests/test_kia_gradients.py tests/test_kia_routing.py tests/test_kia_store.py tests/test_mreh_causality.py tests/test_mreh_energy.py tests/test_mreh_gradients.py tests/test_mreh_reference.py tests/test_mreh_training.py tests/test_causality.py tests/test_dendrite.py tests/test_gradients.py tests/test_memory.py tests/test_scan.py tests/test_stability.py
```

251 passed, 1 third-party pytest deprecation warning, 7.18s. Includes 14 new comparison tests, 21 training-engine, 20 provider/tokenizer, 25 causal data tests. Not entire registered experiment suite; timing is not a speed benchmark.

Tests: factory seed identity and preserved external RNG; byte-exact equivalence to existing reference construction; paired intervention state differences and nominal counts; prefix invariance for controls and baseline (grad and no-grad eval), baseline independent batch context, analytic parameter counts and deterministic matching; root-only K=0 trace with zero selected exact IDs; graph-off logits equal unfused logits; manually indexed target-token CE; baseline/NPSA same batch-index/target/input counts, baseline exact checkpoint continuation and cross-model checkpoint rejection; proposed byte-vocabulary shape and finite forward; all control interventions survive one fixture optimizer step with identical row/target counts.

## Before actual outcome-bearing execution

Acquire and verify pinned WikiText files, validate parser/overlap and source attribution/license, bind actual split manifests and approved window/reset policy, independently approve the configuration, seeds, optimizer/step budgets and logging. Preregister fixed data and supervised-byte budgets, paired seed-level analysis, validation selection/repeated exposure policy and held-out test procedure. Propose BPB as quality metric plus explicit parameter, active operation/compute, memory/bytes and wall-clock measurements under the same hardware/runtime. Parameter matching is only one design; separately plan compute-matched runs and distinguish mechanism isolation from overall benchmark comparisons. Review #45/#50 diagnostics, document stop/negative/inconclusive outcomes, and record maintainer GO. This reduced set omits other #51 mechanisms and does not authorize dynamic graphs/new depth/architectural variants.
