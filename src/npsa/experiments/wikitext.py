"""Offline adapter for the pinned WikiText-2 raw Parquet release.

The public loader never downloads files and never executes a model.
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Iterable

from npsa.experiments.byte_tokenizer import BOS_ID, TOKENIZER_SHA256, TOKENIZER_VERSION
from npsa.experiments.causal_data import CausalExample, CausalSplit, validate_disjoint_splits

DATASET_ID = "Salesforce/wikitext:wikitext-2-raw-v1"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
# Provider-published SHA-256 (NOT Xet hashes) at the exact revision.
SPLIT_FILES = (
    ("train", "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"),
    ("validation", "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"),
    ("test", "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"),
)
_HEADING = re.compile(r"= ([^=\r\n].*?) =")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_text_rows(path: Path, expected_sha256: str) -> tuple[str, ...]:
    # Read once and verify the exact same bytes subsequently passed to Parquet.
    raw = path.read_bytes()
    if _sha(raw) != expected_sha256:
        raise ValueError(f"parquet SHA-256 mismatch: {path.name}")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("WikiText Parquet ingestion requires the data extra (pip install -e '.[data]')") from error
    table = pq.read_table(pa.BufferReader(raw))
    if table.column_names != ["text"]:
        raise ValueError("expected exactly the provider text column")
    rows = tuple(table["text"].to_pylist())
    if not rows or any(type(row) is not str for row in rows):
        raise ValueError("expected nonempty string rows, without nulls")
    return rows


def _articles(rows: Iterable[str], *, allow_repeated_titles: bool = False) -> tuple[tuple[str, bytes], ...]:
    """Group top-level title rows; preserve all UTF-8 bytes of provider strings.

    This is a format-specific parser, not proof of Wikipedia article identity.
    Leading whitespace is attached to the first document. Nested headings remain
    content; no separators are synthesized and no whitespace is stripped from data.
    """
    articles = []
    title = None
    parts = []
    seen = set()
    for row in rows:
        if type(row) is not str:
            raise ValueError("expected text row")
        match = _HEADING.fullmatch(row.strip())
        if match and not match[1].endswith(" =") and not match[1].startswith("= "):
            if title is not None:
                articles.append((title, "".join(parts).encode("utf-8")))
                parts = []
            title = match[1].strip()
            if not title or (title in seen and not allow_repeated_titles):
                raise ValueError("empty or duplicate top-level title")
            seen.add(title)
        elif title is None and row.strip():
            raise ValueError("nonblank content before first top-level title")
        parts.append(row)
    if title is None:
        raise ValueError("no top-level title found")
    articles.append((title, "".join(parts).encode("utf-8")))
    return tuple(articles)


@dataclass(frozen=True)
class PreparedWikiText:
    split: CausalSplit
    parquet_sha256: str
    row_count: int
    document_count: int
    source_byte_count: int
    max_sequence_length: int
    context_bytes: int
    duplicate_title_groups: int = 0
    duplicate_title_excess: int = 0
    duplicate_content_excess: int = 0

    @property
    def supervised_byte_count(self) -> int:
        return sum(sum(example.target_mask) for example in self.split.examples)


def _prepare_rows(rows: tuple[str, ...], *, split: str, parquet_sha256: str,
                  max_sequence_length: int, context_bytes: int,
                  allow_repeated_train_titles: bool = False) -> PreparedWikiText:
    if (type(max_sequence_length) is not int or max_sequence_length < 2
            or type(context_bytes) is not int
            or not 1 <= context_bytes < max_sequence_length):
        raise ValueError("require 1 <= context_bytes < max_sequence_length")
    if split not in {name for name, _ in SPLIT_FILES}:
        raise ValueError("unknown provider split")
    if type(allow_repeated_train_titles) is not bool:
        raise ValueError("explicit boolean repeated-title policy required")
    articles = _articles(rows, allow_repeated_titles=allow_repeated_train_titles and split == "train")
    title_counts = Counter(title for title, _ in articles)
    content_counts = Counter()
    examples = []
    total = 0
    for title, content in articles:
        total += len(content)
        digest = _sha(content)
        occurrence = content_counts[digest]
        content_counts[digest] += 1
        # Retain legacy identities for first occurrence; distinguish repeated bytes.
        document_id = digest if occurrence == 0 else f"{digest}:repeat-{occurrence}"
        group_id = "wikitext-title:" + title
        start = 0
        while start < len(content):
            prefix = (BOS_ID,) if start == 0 else tuple(
                content[max(0, start - context_bytes):start])
            end = min(len(content), start + max_sequence_length - len(prefix))
            payload = tuple(content[start:end])
            examples.append(CausalExample(
                f"{split}:{document_id}:{start}", group_id, digest, prefix + payload,
                (False,) * len(prefix) + (True,) * len(payload)))
            start = end
    result = PreparedWikiText(
        CausalSplit(DATASET_ID, REVISION, split, TOKENIZER_VERSION,
                    TOKENIZER_SHA256, tuple(examples)),
        parquet_sha256, len(rows), len(articles), total, max_sequence_length,
        context_bytes, sum(n > 1 for n in title_counts.values()),
        sum(n - 1 for n in title_counts.values()),
        sum(n - 1 for n in content_counts.values()),
    )
    if result.supervised_byte_count != total:
        raise RuntimeError("source-byte accounting mismatch")
    return result


def load_wikitext_split(directory: str | Path, *, split: str,
                        max_sequence_length: int, context_bytes: int,
                        allow_repeated_train_titles: bool = False) -> PreparedWikiText:
    """Accept only the exact provider-published file for the requested split."""
    checksums = dict(SPLIT_FILES)
    if split not in checksums:
        raise ValueError("unknown provider split")
    digest = checksums[split]
    rows = _read_text_rows(Path(directory) / f"{split}-00000-of-00001.parquet", digest)
    return _prepare_rows(rows, split=split, parquet_sha256=digest,
                         max_sequence_length=max_sequence_length, context_bytes=context_bytes,
                         allow_repeated_train_titles=allow_repeated_train_titles)


def load_wikitext(directory: str | Path, *, max_sequence_length: int,
                  context_bytes: int, allow_repeated_train_titles: bool = False) -> tuple[PreparedWikiText, ...]:
    """Load official train/validation/test in order and check exact group overlap."""
    prepared = tuple(load_wikitext_split(
        directory, split=name, max_sequence_length=max_sequence_length,
        context_bytes=context_bytes, allow_repeated_train_titles=allow_repeated_train_titles)
        for name, _ in SPLIT_FILES)
    validate_disjoint_splits(p.split for p in prepared)
    return prepared
