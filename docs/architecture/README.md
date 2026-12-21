# Software architecture

This guide describes the implemented reference, not the full research hypothesis.

![Integrated reference](../../assets/npsa-g0-architecture.svg)

| Component | Responsibility | Source |
| --- | --- | --- |
| Core | Dendritic features, associative memory and structured recurrence | [core](../../src/npsa/core/) |
| Selective memory | Routing, immutable records and session storage | [kia](../../src/npsa/kia/) |
| Relational refinement | Dense graph energy updates | [mreh](../../src/npsa/mreh/) |
| Integration | Configuration, stage state, block execution and observation | [model](../../src/npsa/model/) |
| Experiments | Registered controls, manifests, audit and analysis | [experiments](../../src/npsa/experiments/) |

The two reference stages maintain separate local state and read the same immutable block-start memory snapshot. The second stage supplies the ephemeral relational refinement; fusion occurs late. Exact records derived from pre-fusion stage-two state become visible only after the block completes. See the [integration contract](../spec/NPSA_G0_INTEGRATION_CONTRACT.md) for authoritative timing and [mathematical map](../G0_INTEGRATED_MATH.md) for equations.

The [conceptual figure](../../assets/npsa-architecture.png) describes the broader hypothesis. Reference depth and memory levels are not architectural limits. Future functional regions are not implemented.

## Engineering boundaries

Keep experiment policy and evidence handling separate from model mechanisms. Preserve existing imports, registered configuration identities and historical report paths. Changes to causal contracts require explicit review. See the [API entry points](../reference/README.md), [test map](../../tests/README.md) and [reproduction guide](../REPRODUCIBILITY.md).

See [naming and compatibility](NAMING.md) for conventions and migration boundaries.
