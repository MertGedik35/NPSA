"""Demonstrate causal read-before-write and chunkwise equivalence on CPU."""
import torch
from npsa import delta_memory_chunkwise, delta_memory_sequential


def main():
    keys = torch.eye(2, dtype=torch.float64)
    values = torch.tensor([[2.0], [3.0]], dtype=torch.float64)
    initial = torch.zeros((1, 2), dtype=torch.float64)
    beta = torch.ones(2, dtype=torch.float64)
    queries = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    reads, final = delta_memory_sequential(initial, keys, values, beta, queries)
    chunk_reads, chunk_final = delta_memory_chunkwise(
        initial, keys, values, beta, queries, chunk_size=2
    )
    torch.testing.assert_close(reads, torch.tensor([[0.0], [2.0]], dtype=torch.float64))
    torch.testing.assert_close(reads, chunk_reads)
    torch.testing.assert_close(final, chunk_final)
    print("Causal reads:", reads.tolist())
    print("Final memory:", final.tolist())


if __name__ == "__main__":
    main()
