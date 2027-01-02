"""Provider-shaped fixtures only; no official data or training."""

from dataclasses import asdict
import hashlib
import json

import pytest
import torch

from npsa.experiments import wikitext
from npsa.experiments.byte_tokenizer import (
    BOS_ID, VOCAB_SIZE, TOKENIZER_SHA256, encode, decode,
)
from npsa.experiments.causal_data import run_causal_batch, validate_disjoint_splits
from npsa.model import IntegratedNPSA
from integrated_helpers import make_integrated_model
from dataclasses import replace

ROWS = ("\n", " = Alpha = \n", "\n", "Türkçe 🌱\n",
        " = = Subsection = = \n", "zero\x00\n", " = Beta = \n", "tail\n")


def prepare(rows=ROWS, split="train", length=8, context=3):
    return wikitext._prepare_rows(rows, split=split, parquet_sha256="a"*64,
                                 max_sequence_length=length, context_bytes=context)


def test_byte_mapping_and_strict_unicode():
    value = "\x00İzmir 🌍 e\u0301"
    assert encode(value) == tuple(value.encode("utf-8"))
    assert decode(encode(value)) == value
    assert encode("é") != encode("e\u0301")
    assert BOS_ID == 256 and VOCAB_SIZE == 257 and len(TOKENIZER_SHA256) == 64
    with pytest.raises(ValueError):
        decode((BOS_ID,))
    with pytest.raises(UnicodeDecodeError):
        decode((255,))


@pytest.mark.parametrize("length,context", [(2,1), (8,1), (8,3), (8,7), (200,5)])
def test_every_source_byte_scored_once_no_cross_document_context(length, context):
    result = prepare(length=length, context=context)
    docs = wikitext._articles(ROWS)
    assert len(docs) == result.document_count == 2
    assert b"".join(content for _, content in docs) == "".join(ROWS).encode("utf-8")
    assert result.source_byte_count == result.supervised_byte_count
    for title, content in docs:
        matched = [e for e in result.split.examples if e.group_id == "wikitext-title:" + title]
        offset = 0
        for example in matched:
            prefix = tuple(t for t,m in zip(example.token_ids,example.target_mask) if not m)
            payload = tuple(t for t,m in zip(example.token_ids,example.target_mask) if m)
            assert prefix == ((BOS_ID,) if offset == 0 else tuple(content[max(0,offset-context):offset]))
            assert payload == tuple(content[offset:offset+len(payload)])
            assert 2 <= len(example.token_ids) <= length
            assert example.source_sha256 == hashlib.sha256(content).hexdigest()
            offset += len(payload)
        assert offset == len(content)


@pytest.mark.parametrize("rows", [
    ("plain text",), ("bad", " = A = "),
    (" = A = ", " = A = "), (" = = Sub = = ",), (None,),
])
def test_fail_closed_on_bad_document_structure(rows):
    with pytest.raises(ValueError):
        prepare(rows)


@pytest.mark.parametrize("length,context", [(1,1), (8,0), (8,8), (8,True)])
def test_invalid_window_policy(length, context):
    with pytest.raises(ValueError):
        prepare(length=length,context=context)


def test_manifest_compatible_and_sensitive():
    result = prepare()
    legacy = hashlib.sha256(json.dumps(asdict(result.split),sort_keys=True,
                           separators=(",",":"),ensure_ascii=True).encode("utf-8")).hexdigest()
    assert result.split.manifest_sha256 == legacy
    assert result.split.manifest_sha256 == legacy
    assert prepare(context=2).split.manifest_sha256 != legacy
    assert prepare(rows=ROWS+("extra",)).split.manifest_sha256 != legacy


def test_parquet_exact_bytes_and_schema(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = tmp_path / "train-00000-of-00001.parquet"
    pq.write_table(pa.table({"text": ROWS}),path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert wikitext._read_text_rows(path,digest) == ROWS
    with pytest.raises(ValueError,match="SHA-256"):
        wikitext.load_wikitext_split(tmp_path,split="train",max_sequence_length=8,context_bytes=3)
    pq.write_table(pa.table({"text": [" = A = ",None]}),path)
    with pytest.raises(ValueError,match="nulls"):
        wikitext._read_text_rows(path,hashlib.sha256(path.read_bytes()).hexdigest())
    pq.write_table(pa.table({"other": [" = A = "]}),path)
    with pytest.raises(ValueError,match="column"):
        wikitext._read_text_rows(path,hashlib.sha256(path.read_bytes()).hexdigest())


def test_split_group_overlap():
    with pytest.raises(ValueError,match="group_id"):
        validate_disjoint_splits([prepare().split,prepare(split="validation").split])
    validate_disjoint_splits([prepare().split,prepare((" = Gamma = ", "xyz"),split="validation").split])


def test_end_to_end_fixture_model_forward():
    data = prepare(length=8,context=3)
    reference = make_integrated_model()
    config = replace(reference.config,vocab_size=VOCAB_SIZE)
    model = IntegratedNPSA(config, reference.mreh, dtype=torch.float64)
    with torch.no_grad():
        result = run_causal_batch(model,data.split,(0,1),
                                  expected_manifest_sha256=data.split.manifest_sha256,
                                  encoder_version="untrained-fixture")
    assert result.target_count == sum(sum(e.target_mask) for e in data.split.examples[:2])
    assert torch.isfinite(result.mean_loss)
    assert result.rows[0].record_token_ids == data.split.examples[0].token_ids


def test_three_split_public_loader_on_fixture(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pinned = []
    for split, _ in wikitext.SPLIT_FILES:
        path = tmp_path / f"{split}-00000-of-00001.parquet"
        pq.write_table(pa.table({"text": [f" = {split} = \n", "content\n"]}),path)
        pinned.append((split,hashlib.sha256(path.read_bytes()).hexdigest()))
    monkeypatch.setattr(wikitext,"SPLIT_FILES",tuple(pinned))
    prepared = wikitext.load_wikitext(tmp_path,max_sequence_length=8,context_bytes=3)
    assert tuple(p.split.split for p in prepared) == ("train","validation","test")
    assert tuple(p.parquet_sha256 for p in prepared) == tuple(h for _,h in pinned)
    assert all(p.source_byte_count == p.supervised_byte_count for p in prepared)


def test_explicit_train_repeat_policy_preserves_bytes_and_group_identity():
    rows = (" = Alpha = \n", "same\n", " = Alpha = \n", "same\n",
            " = Alpha = \n", "different\n")
    with pytest.raises(ValueError, match="duplicate"):
        prepare(rows)
    result = wikitext._prepare_rows(rows, split="train", parquet_sha256="a"*64,
                                    max_sequence_length=8, context_bytes=3,
                                    allow_repeated_train_titles=True)
    assert result.document_count == 3
    assert result.duplicate_title_groups == 1
    assert result.duplicate_title_excess == 2
    assert result.duplicate_content_excess == 1
    assert result.source_byte_count == result.supervised_byte_count == len("".join(rows).encode())
    assert len({e.example_id for e in result.split.examples}) == len(result.split.examples)
    assert len({e.group_id for e in result.split.examples}) == 1
    assert len({e.source_sha256 for e in result.split.examples}) == 2
    assert any(":repeat-1:" in e.example_id for e in result.split.examples)
    validation = prepare((" = Alpha = \n", "new\n"), split="validation")
    with pytest.raises(ValueError, match="group_id"):
        validate_disjoint_splits((result.split, validation.split))
    with pytest.raises(ValueError, match="duplicate"):
        wikitext._prepare_rows(rows, split="validation", parquet_sha256="a"*64,
                               max_sequence_length=8, context_bytes=3,
                               allow_repeated_train_titles=True)
