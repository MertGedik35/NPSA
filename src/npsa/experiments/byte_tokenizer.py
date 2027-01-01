"""Deterministic UTF-8 byte tokenizer for prospective language-model pilots."""

import hashlib
import json

TOKENIZER_VERSION = "utf8-byte-bos-v1"
BOS_ID = 256
VOCAB_SIZE = 257

# Complete mapping contract, not a learned vocabulary or a provider checksum.
_SPEC = {"version": TOKENIZER_VERSION, "byte_ids": [0, 255], "bos_id": BOS_ID,
         "vocab_size": VOCAB_SIZE, "encoding": "utf-8", "errors": "strict",
         "normalization": "none", "automatic_special_tokens": False}
TOKENIZER_SHA256 = hashlib.sha256(
    json.dumps(_SPEC, sort_keys=True, separators=(",", ":")).encode("ascii")
).hexdigest()


def encode(text: str) -> tuple[int, ...]:
    """No normalization, unknown token, padding or automatic BOS."""
    if type(text) is not str:
        raise TypeError("text must be a string")
    return tuple(text.encode("utf-8", errors="strict"))


def decode(tokens) -> str:
    """Strictly decode complete UTF-8 sequences, excluding special tokens."""
    tokens = tuple(tokens)
    if any(type(t) is not int or not 0 <= t < BOS_ID for t in tokens):
        raise ValueError("expected byte IDs only")
    return bytes(tokens).decode("utf-8", errors="strict")
