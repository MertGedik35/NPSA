"""Prospective pretokenized causal-data boundary; no training or dataset download."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable

import torch
from torch import Tensor
from torch.nn import functional as F

from npsa.kia.store import absolute_block_spans
from npsa.model import IntegratedNPSA


def _name(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("identity must be a nonempty string")


def _digest(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected lowercase SHA-256 hex digest")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class CausalExample:
    """Mask indexes target tokens, not logits; token zero is ordinary data."""

    example_id: str
    group_id: str
    source_sha256: str
    token_ids: tuple[int, ...]
    target_mask: tuple[bool, ...]

    def __post_init__(self) -> None:
        _name(self.example_id)
        _name(self.group_id)
        _digest(self.source_sha256)
        if type(self.token_ids) is not tuple or len(self.token_ids) < 2:
            raise ValueError("at least two immutable tokens required")
        if any(type(t) is not int or t < 0 for t in self.token_ids):
            raise ValueError("tokens must be nonnegative integers")
        if (type(self.target_mask) is not tuple
                or len(self.target_mask) != len(self.token_ids)
                or any(type(m) is not bool for m in self.target_mask)
                or self.target_mask[0] or not any(self.target_mask)):
            raise ValueError("explicit nonempty target mask; first token cannot be a target")


@dataclass(frozen=True)
class CausalSplit:
    """Ordered content manifest; source hashes are declared, not raw-byte proof."""

    dataset_id: str
    revision: str
    split: str
    tokenizer_version: str
    tokenizer_sha256: str
    examples: tuple[CausalExample, ...]

    def __post_init__(self) -> None:
        for value in (self.dataset_id, self.revision, self.split, self.tokenizer_version):
            _name(value)
        _digest(self.tokenizer_sha256)
        if (type(self.examples) is not tuple or not self.examples
                or any(type(e) is not CausalExample for e in self.examples)):
            raise ValueError("nonempty immutable example collection required")
        if len({e.example_id for e in self.examples}) != len(self.examples):
            raise ValueError("duplicate example ID within split")

    @cached_property
    def manifest_sha256(self) -> str:
        # Same canonical JSON as v1, without copying/serializing the entire split
        # at every batch. All participating dataclass fields are immutable.
        def encode(value) -> bytes:
            return json.dumps(value, sort_keys=True, separators=(",", ":"),
                              ensure_ascii=True).encode("utf-8")

        digest = hashlib.sha256()
        digest.update(b'{"dataset_id":' + encode(self.dataset_id) + b',"examples":[')
        for index, example in enumerate(self.examples):
            if index:
                digest.update(b",")
            digest.update(encode(asdict(example)))
        digest.update(b'],"revision":' + encode(self.revision))
        digest.update(b',"split":' + encode(self.split))
        digest.update(b',"tokenizer_sha256":' + encode(self.tokenizer_sha256))
        digest.update(b',"tokenizer_version":' + encode(self.tokenizer_version) + b"}")
        return digest.hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def load_tokenized_split(path: str | Path, *, dataset_id: str, revision: str,
                         split: str, tokenizer_version: str, tokenizer_sha256: str,
                         expected_file_sha256: str) -> CausalSplit:
    """Load strict UTF-8 JSONL after verifying its exact file digest."""
    _digest(expected_file_sha256)
    raw = Path(path).read_bytes()
    if _sha(raw) != expected_file_sha256:
        raise ValueError("tokenized file digest mismatch")
    examples = []
    fields = {"example_id", "group_id", "source_sha256", "token_ids", "target_mask"}
    for row, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        try:
            data = json.loads(line, object_pairs_hook=_unique_object)
            if type(data) is not dict or set(data) != fields:
                raise ValueError("unexpected example fields")
            for key in ("token_ids", "target_mask"):
                if type(data[key]) is not list:
                    raise ValueError("expected JSON array")
                data[key] = tuple(data[key])
            examples.append(CausalExample(**data))
        except (ValueError, TypeError) as error:
            raise ValueError(f"invalid JSONL row {row}: {error}") from error
    return CausalSplit(dataset_id, revision, split, tokenizer_version,
                       tokenizer_sha256, tuple(examples))


def validate_disjoint_splits(splits: Iterable[CausalSplit]) -> None:
    """Conservative document-group policy, not a semantic leakage detector."""
    splits = tuple(splits)
    if len(splits) < 2 or len({s.split for s in splits}) != len(splits):
        raise ValueError("at least two distinctly named splits required")
    first = splits[0]
    identity = lambda s: (s.dataset_id, s.revision, s.tokenizer_version, s.tokenizer_sha256)
    seen = {key: set() for key in ("example_id", "group_id", "source_sha256")}
    for split in splits:
        if identity(split) != identity(first):
            raise ValueError("dataset/tokenizer identity mismatch")
        for key, previous in seen.items():
            values = {getattr(e, key) for e in split.examples}
            if previous & values:
                raise ValueError(f"cross-split overlap: {key}")
            previous.update(values)


@dataclass(frozen=True)
class CausalRowResult:
    example_id: str
    session_id: str
    logits: Tensor
    target_count: int
    record_spans: tuple[tuple[int, int], ...]
    record_token_ids: tuple[int, ...]


@dataclass(frozen=True)
class CausalBatchResult:
    rows: tuple[CausalRowResult, ...]
    loss_sum: Tensor
    target_count: int
    input_token_count: int
    manifest_sha256: str
    encoder_version: str

    @property
    def mean_loss(self) -> Tensor:
        return self.loss_sum / self.target_count


def run_causal_batch(model: IntegratedNPSA, split: CausalSplit, indices: Iterable[int],
                     *, expected_manifest_sha256: str,
                     encoder_version: str) -> CausalBatchResult:
    """Evaluate/differentiate independent, unpadded rows in caller order.

    CPU float64 reference only. No optimizer, persistent store, truncation,
    tokenizer implementation, checkpoint identity verification or performance claim.
    The caller must bind encoder_version to actual weights in a future runner.
    """
    return _run_causal_batch(model, split, indices,
                         expected_manifest_sha256=expected_manifest_sha256,
                         encoder_version=encoder_version,
                         device=torch.device("cpu"), dtype=torch.float64)


def _run_causal_batch(model, split, indices, *, expected_manifest_sha256,
                         encoder_version, device, dtype) -> CausalBatchResult:
    _name(encoder_version)
    _digest(expected_manifest_sha256)
    manifest = split.manifest_sha256
    if manifest != expected_manifest_sha256:
        raise ValueError("split manifest digest mismatch")
    indices = tuple(indices)
    if (not indices or any(type(i) is not int or not 0 <= i < len(split.examples)
                           for i in indices) or len(set(indices)) != len(indices)):
        raise ValueError("unique and valid batch indices required")
    examples = tuple(split.examples[i] for i in indices)
    if torch.is_inference_mode_enabled():
        raise ValueError("inference_mode is incompatible with MREH")
    if torch.is_grad_enabled() and not model.mreh.create_graph:
        raise ValueError("differentiation requires MREH create_graph=True")
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.device != device or (tensor.is_floating_point()
                                          and tensor.dtype != dtype):
            raise ValueError("adapter reference requires CPU float64" if device.type == "cpu"
                             else f"adapter requires {device} {dtype}")
    for example in examples:
        if len(example.token_ids) > model.config.max_sequence_length:
            raise ValueError("sequence exceeds configured position range; no truncation")
        if max(example.token_ids) >= model.config.vocab_size:
            raise ValueError("out-of-vocabulary token")
    rows, losses = [], []
    for index, example in zip(indices, examples):
        session_id = f"causal:{manifest}:{index}"
        store = model.create_store(session_id=session_id, encoder_version=encoder_version)
        tokens = torch.tensor(example.token_ids, dtype=torch.int64, device=device)
        output = model(tokens.unsqueeze(0), encoder_version=encoder_version,
                       session_ids=(session_id,), stores=(store,),
                       tokenizer_version=split.tokenizer_version, source_id=session_id)
        logits = output.logits[0]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite causal logits")
        mask = torch.tensor(example.target_mask[1:], dtype=torch.bool, device=device)
        loss = F.cross_entropy(logits[:-1][mask], tokens[1:][mask], reduction="sum")
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite causal loss")
        snapshot = store.snapshot(expected_encoder_version=encoder_version)
        snapshot.validate()
        spans = tuple((r.token_start, r.token_end) for r in snapshot.records)
        exact = tuple(t for r in snapshot.records for t in r.token_ids.tolist())
        if (spans != absolute_block_spans(len(example.token_ids), model.config.routing_block_size)
                or exact != example.token_ids
                or any(r.session_id != session_id or r.encoder_version != encoder_version
                       or r.tokenizer_version != split.tokenizer_version for r in snapshot.records)):
            raise RuntimeError("causal adapter exact-record contract violated")
        count = sum(example.target_mask)
        rows.append(CausalRowResult(example.example_id, session_id, logits, count, spans, exact))
        losses.append(loss)
    return CausalBatchResult(tuple(rows), torch.stack(losses).sum(),
                             sum(r.target_count for r in rows),
                             sum(len(e.token_ids) for e in examples),
                             manifest, encoder_version)
