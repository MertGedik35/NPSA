"""Independent causal attention baseline, not part of the NPSA model."""

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from npsa.experiments.causal_data import CausalSplit


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int
    max_sequence_length: int
    model_dim: int
    heads: int
    layers: int
    feedforward_dim: int

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (
                self.vocab_size, self.max_sequence_length, self.model_dim,
                self.heads, self.layers, self.feedforward_dim)):
            raise ValueError("positive integer dimensions required")
        if self.vocab_size < 2 or self.model_dim % self.heads:
            raise ValueError("invalid vocabulary or head dimension")

    @property
    def parameter_count(self) -> int:
        """Exact allocated count for this concrete untied-bias pre-norm model."""
        d, f, v = self.model_dim, self.feedforward_dim, self.vocab_size
        # Attention 4d²+4d, FFN 2df+f+d, two norms 4d.
        return (v*d + (self.max_sequence_length+1)*d
                + self.layers*(4*d*d + 2*d*f + f + 9*d)
                + 2*d + v*d + v)


class CausalTransformer(nn.Module):
    """Small decoder-only causal baseline built using PyTorch encoder blocks.

    No dropout, no KV cache, no external weights, same one-based positions as
    the NPSA reference. Each example has independent attention context.
    """
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        kwargs = {"dtype": torch.float64, "device": "cpu"}
        self.token_embedding = nn.Embedding(config.vocab_size, config.model_dim, **kwargs)
        self.position_embedding = nn.Embedding(config.max_sequence_length+1,
                                               config.model_dim, **kwargs)
        # Construct each layer independently (no cloned initial weights).
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(config.model_dim, config.heads,
                                       dim_feedforward=config.feedforward_dim,
                                       dropout=0.0, activation="gelu", batch_first=True,
                                       norm_first=True, **kwargs)
            for _ in range(config.layers)
        ])
        self.final_norm = nn.LayerNorm(config.model_dim, **kwargs)
        self.vocabulary_head = nn.Linear(config.model_dim, config.vocab_size, **kwargs)

    def forward(self, tokens: Tensor) -> Tensor:
        if (tokens.dtype != torch.int64 or tokens.ndim != 2
                or not 1 <= tokens.shape[1] <= self.config.max_sequence_length
                or tokens.shape[0] < 1 or tokens.device != self.token_embedding.weight.device
                or (tokens < 0).any() or (tokens >= self.config.vocab_size).any()):
            raise ValueError("invalid baseline token input")
        length = tokens.shape[1]
        x = self.token_embedding(tokens) + self.position_embedding(
            torch.arange(1, length+1, device=tokens.device))
        mask = torch.ones(length, length, dtype=torch.bool, device=tokens.device).triu(1)
        for layer in self.layers:
            x = layer(x, src_mask=mask, is_causal=True)
        return self.vocabulary_head(self.final_norm(x))


def build_transformer(config: TransformerConfig, *, seed: int) -> CausalTransformer:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = CausalTransformer(config)
    if sum(p.numel() for p in model.parameters()) != config.parameter_count:
        raise RuntimeError("analytic baseline parameter count mismatch")
    return model


@dataclass(frozen=True)
class BaselineRow:
    example_id: str
    logits: Tensor
    target_count: int


@dataclass(frozen=True)
class BaselineBatch:
    rows: tuple[BaselineRow, ...]
    loss_sum: Tensor
    target_count: int
    input_token_count: int
    manifest_sha256: str
    encoder_version: str

    @property
    def mean_loss(self) -> Tensor:
        return self.loss_sum / self.target_count


def run_transformer_batch(model: CausalTransformer, split: CausalSplit,
                          indices: Iterable[int], *, expected_manifest_sha256: str,
                          encoder_version: str) -> BaselineBatch:
    """Same target-mask semantics as NPSA; no fabricated KIA records."""
    return _run_transformer_batch(model, split, indices,
                         expected_manifest_sha256=expected_manifest_sha256,
                         encoder_version=encoder_version,
                         device=torch.device("cpu"), dtype=torch.float64)


def _run_transformer_batch(model, split, indices, *, expected_manifest_sha256,
                         encoder_version, device, dtype) -> BaselineBatch:
    if split.manifest_sha256 != expected_manifest_sha256:
        raise ValueError("split manifest digest mismatch")
    if not isinstance(encoder_version, str) or not encoder_version.strip():
        raise ValueError("encoder identity required")
    indices = tuple(indices)
    if (not indices or any(type(i) is not int or not 0 <= i < len(split.examples)
                           for i in indices) or len(set(indices)) != len(indices)):
        raise ValueError("unique and valid batch indices required")
    for t in (*model.parameters(), *model.buffers()):
        if t.device != device or (t.is_floating_point() and t.dtype != dtype):
            raise ValueError("baseline reference requires CPU float64" if device.type == "cpu"
                             else f"baseline requires {device} {dtype}")
    examples = tuple(split.examples[i] for i in indices)
    for example in examples:
        if (len(example.token_ids) > model.config.max_sequence_length
                or max(example.token_ids) >= model.config.vocab_size):
            raise ValueError("sequence exceeds baseline position/vocabulary bounds")
    rows, losses = [], []
    for example in examples:
        ids = torch.tensor(example.token_ids, dtype=torch.int64, device=device)
        logits = model(ids[None])[0]
        mask = torch.tensor(example.target_mask[1:], dtype=torch.bool, device=device)
        loss = F.cross_entropy(logits[:-1][mask], ids[1:][mask], reduction="sum")
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise FloatingPointError("nonfinite baseline logits/loss")
        rows.append(BaselineRow(example.example_id, logits, sum(example.target_mask)))
        losses.append(loss)
    return BaselineBatch(tuple(rows), torch.stack(losses).sum(),
                         sum(r.target_count for r in rows),
                         sum(len(e.token_ids) for e in examples), split.manifest_sha256,
                         encoder_version)
