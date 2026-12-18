"""The ONNX encoders must work with both the pre-1.0 and the 1.0 ``tokenizers`` API (1.0 removed
``enable_truncation``/``enable_padding`` and ``Tokenizer.encode_batch``)."""

import pytest

pytest.importorskip("tokenizers")

from thaki_memory.encoders import _configure_tokenizer  # noqa: E402


def _toy():
    from tokenizers import Tokenizer, models, pre_tokenizers

    t = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    return t


def test_truncates_pads_and_exposes_encoding_fields():
    tok = _configure_tokenizer(_toy(), max_length=3)
    enc = tok.encode_batch(["a b a b a", "a"])
    assert [e.ids for e in enc] == [[2, 3, 2], [2, 0, 0]]
    assert [e.attention_mask for e in enc] == [[1, 1, 1], [1, 0, 0]]
    assert [len(e.type_ids) for e in enc] == [3, 3]


def test_pair_input_for_cross_encoders():
    tok = _configure_tokenizer(_toy(), max_length=4)
    enc = tok.encode_batch([("a b", "b a"), ("a", "b")])
    assert [e.ids for e in enc] == [[2, 3, 3, 2], [2, 3, 0, 0]]
    assert [e.type_ids for e in enc] == [[0, 0, 1, 1], [0, 1, 0, 0]]


def test_long_input_never_exceeds_max_length():
    tok = _configure_tokenizer(_toy(), max_length=256)
    enc = tok.encode_batch([" ".join(["a"] * 1000)])
    assert len(enc[0].ids) == 256
