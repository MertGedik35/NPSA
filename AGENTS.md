# Repository instructions

## Scope

- Treat `docs/spec/NPSA_Nested_Predictive_State_Architecture_v1_4_EN.tex` and
  its PDF rendering as the frozen v1.4 scientific source of truth.
- Keep the implementation independent. Do not turn NPSA into a Transformer
  module or silently import Transformer assumptions.
- The active milestone is G0-Core only: dendritic computation, structured 2x2
  affine state transport, associative scan, and causal delta memory.
- Do not implement KIA/PRE routing until the v1.4.1 access contract is frozen.
- Do not start G1, model training, GPU optimization, prefetching, persistent
  global memory, NAR, or parallel token generation.

## Mathematical integrity

- Preserve read-before-write causality: a read at token `t` uses `M[t-1]` and
  the write produces `M[t]`.
- Preserve the general lower-triangular composed 2x2 form. Never project a
  composed bottom-left coefficient back to the one-step `b * lambda` form.
- Keep associative-memory `value` and state `affine_bias` as distinct names.
- Record every unresolved or implementation-specific choice in
  `docs/G0_CORE_MATH.md` and the G0 report.

## Verification

- Use deterministic seeds.
- Establish mathematical correctness on CPU with float64 first; retain the
  preregistered float32 tolerance check.
- Run `python -m pytest` before reporting G0-Core status.
- Never mark a test as passed unless it was executed successfully.
