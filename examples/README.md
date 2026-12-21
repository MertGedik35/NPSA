# Examples

[reference.py](reference.py) constructs a small integrated CPU model and runs five tokens through it. Install the package from the repository root with `python -m pip install -e .`, then run `python examples/reference.py`. Expected logits shape: (1, 5, 17). The script also prints the final published store version.

This is an untrained usage demonstration, not a benchmark. See [API entry points](../docs/reference/README.md) for component-level navigation.

## Component demonstrations

Run from the repository root after installation:

- `python examples/associative_memory.py`: causal read-before-write and sequential/chunkwise agreement.
- `python examples/structured_recurrence.py`: sequential/parallel affine scan agreement.

Both use small fixed CPU inputs and assertions, without training or timing claims.
