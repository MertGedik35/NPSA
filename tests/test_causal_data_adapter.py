import hashlib
import json
from dataclasses import asdict, replace

import pytest
import torch
from torch.nn import functional as F

from integrated_helpers import make_integrated_model
from npsa.experiments.causal_data import (
    CausalExample, CausalSplit, load_tokenized_split,
    run_causal_batch, validate_disjoint_splits,
)


def fixture_split():
    return CausalSplit("fixture", "rev1", "train", "tok1", "a" * 64, (
        CausalExample("a", "doc-a", "b" * 64, (1, 0, 3), (False, True, True)),
        CausalExample("b", "doc-b", "c" * 64, (4, 5, 6, 7, 8),
                      (False, False, False, False, True)),
    ))


def run(model, split=None, indices=(0, 1), **kwargs):
    split = fixture_split() if split is None else split
    return run_causal_batch(model, split, indices,
                            expected_manifest_sha256=kwargs.pop(
                                "expected_manifest_sha256", split.manifest_sha256),
                            encoder_version="fixture-encoder", **kwargs)


def test_loader_exact_digest_and_manifest(tmp_path):
    split = fixture_split()
    raw = ("\n".join(json.dumps(asdict(e)) for e in split.examples) + "\n").encode()
    path = tmp_path / "split.jsonl"
    path.write_bytes(raw)
    args = dict(dataset_id=split.dataset_id, revision=split.revision, split=split.split,
                tokenizer_version=split.tokenizer_version, tokenizer_sha256=split.tokenizer_sha256,
                expected_file_sha256=hashlib.sha256(raw).hexdigest())
    assert load_tokenized_split(path, **args) == split
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        load_tokenized_split(path, **args)


@pytest.mark.parametrize("raw", [b'{"example_id":"a","example_id":"b"}\n',
                                  b'{}\n', b'\n', b'[]\n', b''])
def test_bad_jsonl(tmp_path, raw):
    path = tmp_path / "split.jsonl"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        load_tokenized_split(path, dataset_id="fixture", revision="1", split="train",
                             tokenizer_version="tok", tokenizer_sha256="a" * 64,
                             expected_file_sha256=hashlib.sha256(raw).hexdigest())


@pytest.mark.parametrize("updates", [
    {"token_ids": (1,)}, {"token_ids": (True, 0, 3)}, {"token_ids": (1, -1, 3)},
    {"target_mask": (True, True, False)}, {"target_mask": (False, False, False)},
    {"target_mask": (False, 1, True)}, {"target_mask": (False, True)},
])
def test_invalid_examples(updates):
    with pytest.raises(ValueError):
        replace(fixture_split().examples[0], **updates)


def test_manifest_binds_order_mask_tokenizer_and_tokens():
    split = fixture_split()
    a, b = split.examples
    for changed in (
        replace(split, examples=(b, a)),
        replace(split, examples=(replace(a, token_ids=(1, 2, 3)), b)),
        replace(split, examples=(replace(a, target_mask=(False, False, True)), b)),
        replace(split, tokenizer_sha256="f" * 64),
        replace(split, revision="other"),
    ):
        assert split.manifest_sha256 != changed.manifest_sha256


@pytest.mark.parametrize("field", ["example_id", "group_id", "source_sha256"])
def test_split_overlap(field):
    train = fixture_split()
    new = CausalExample("c", "doc-c", "d" * 64, (1, 5), (False, True))
    test = replace(train, split="test", examples=(new,))
    validate_disjoint_splits([train, test])
    with pytest.raises(ValueError, match=field):
        validate_disjoint_splits([train, replace(test, examples=(
            replace(new, **{field: getattr(train.examples[0], field)}),))])


def test_mixed_length_loss_exact_records_and_gradients():
    split = fixture_split()
    model = make_integrated_model()
    ref = make_integrated_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = run(model)
    assert result.target_count == 3 and result.input_token_count == 8
    assert result.rows[0].record_spans == ((1, 2), (3, 3))
    assert result.rows[1].record_spans == ((1, 2), (3, 4), (5, 5))
    assert len({row.session_id for row in result.rows}) == 2
    manual_losses = []
    for row, example in zip(result.rows, split.examples):
        tokens = torch.tensor(example.token_ids)
        logits = ref(tokens[None], encoder_version="fixture-encoder").logits[0]
        assert torch.equal(logits, row.logits)
        assert row.record_token_ids == example.token_ids
        for t, mask in enumerate(example.target_mask):
            if mask:
                manual_losses.append(-F.log_softmax(logits[t-1], dim=-1)[tokens[t]])
    manual = torch.stack(manual_losses).mean()
    torch.testing.assert_close(result.mean_loss, manual, rtol=1e-12, atol=1e-12)
    result.mean_loss.backward()
    manual.backward()
    nonzero = 0
    for (name, p), (ref_name, q) in zip(model.named_parameters(), ref.named_parameters()):
        assert name == ref_name
        if p.grad is None or q.grad is None:
            assert p.grad is q.grad is None
        else:
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-11, atol=1e-12)
            assert torch.isfinite(p.grad).all()
            nonzero += int(torch.count_nonzero(p.grad) > 0)
    assert nonzero > 0
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_fresh_sessions_and_order():
    model = make_integrated_model()
    first = run(model)
    reverse = run(model, indices=(1, 0))
    for a, b in zip(first.rows, reversed(reverse.rows)):
        assert a.session_id == b.session_id
        assert torch.equal(a.logits, b.logits)


@pytest.mark.parametrize("indices", [(0, 0), (2,), (), (True,)])
def test_reject_invalid_indices(indices):
    with pytest.raises(ValueError, match="indices"):
        run(make_integrated_model(), indices=indices)


def test_preflight_before_any_model_forward(monkeypatch):
    split = fixture_split()
    model = make_integrated_model()
    def fail(*args, **kwargs):
        pytest.fail("forward called before full-batch validation")
    monkeypatch.setattr(model, "forward", fail)
    for example in (replace(split.examples[1], token_ids=(4, 5, 6, 7, 17)),
                    replace(split.examples[1], token_ids=(1,) * 17,
                            target_mask=(False,) + (True,) * 16)):
        with pytest.raises(ValueError):
            run(model, replace(split, examples=(split.examples[0], example)))
    with pytest.raises(ValueError, match="manifest"):
        run(model, expected_manifest_sha256="0" * 64)


def test_grad_mode_and_precision_guards():
    model = make_integrated_model(create_graph=False)
    with pytest.raises(ValueError, match="create_graph"):
        run(model)
    with torch.no_grad():
        assert not run(model).mean_loss.requires_grad
    with torch.inference_mode(), pytest.raises(ValueError, match="inference_mode"):
        run(model)
    with pytest.raises(ValueError, match="float64"):
        run(make_integrated_model().float())
