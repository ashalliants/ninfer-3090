# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
"""tools/convert/tekken.py: a Tekken tokenizer as a Hugging Face tokenizer.json.

The toy tokenizer of tests/convert/nemochonk_fixture.py checks the structure and, through the tokenizers library,
tiktoken's rules (whole-word lookup, merges by rank, digits in threes from the right). With
``NINFER_TEKKEN_JSON`` naming a real tekken.json and mistral_common installed, the converted tokenizer also encodes
tests/fixtures/nemochonk/tokenizer_encode_golden.json exactly.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import pytest

from tools.convert import tekken

from . import nemochonk_fixture as fixture

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "nemochonk" / "tokenizer_encode_golden.json"


def _hf(value: dict):
    tokenizers = pytest.importorskip("tokenizers")
    return tokenizers.Tokenizer.from_str(json.dumps(value))


def test_structure():
    toy = fixture.tekken_json()
    out = tekken.tokenizer_json(toy)
    assert out["pre_tokenizer"] == tekken.PIPELINE and out["model"]["ignore_merges"] is True
    assert len(out["added_tokens"]) == 1000 and out["added_tokens"][3]["content"] == "[INST]"
    assert out["added_tokens"][3]["special"] and not out["added_tokens"][34]["special"]  # [THINK] is shown
    vocab = out["model"]["vocab"]
    assert len(vocab) == fixture.VOCAB and sorted(vocab.values()) == list(range(fixture.VOCAB))
    assert vocab["[INST]"] == 3 and vocab["a"] == 1000 + ord("a") and vocab["abc"] == 1000 + 257
    # "abc" (rank 257) is reached by ab + c only (a + bc has no "bc"); its merge follows "ab"'s.
    merges = [tuple(m) for m in out["model"]["merges"]]
    assert merges.index(("a", "b")) < merges.index(("ab", "c"))
    assert tekken.special_ids(toy) == {"bos": 1, "eos": 2, "unk": 0, "pad": 5}
    assert tekken.generation_config(toy)["eos_token_id"] == [2]


def test_tiktoken_rules_through_tokenizers():
    t = _hf(tekken.tokenizer_json(fixture.tekken_json()))
    ids = lambda text: t.encode(text, add_special_tokens=False).ids  # noqa: E731
    assert ids("abc") == [1000 + 257]  # a whole word that is a token
    assert ids("12345") == [1000 + 258, 1000 + 259]  # 12 | 345
    assert ids(" the") == [1000 + 261]
    assert ids("[INST]x") == [3, 1000 + ord("x")]
    assert t.decode(ids("héllo 12345 [THINK]"), skip_special_tokens=False) == "héllo 12345 [THINK]"


@pytest.mark.parametrize("change, message", [
    (lambda t: t["config"].update(pattern="\\s+"), "pattern"),
    (lambda t: t["special_tokens"].pop(), "special tokens"),
    (lambda t: t["vocab"].pop(), "default_vocab_size"),
    (lambda t: t["vocab"][270].update(token_bytes=base64.b64encode(b"ab").decode()), "duplicate"),
    (lambda t: t["special_tokens"][5].update(token_str="<nopad>"), "missing special"),
])
def test_bad_files_are_refused(change, message):
    toy = fixture.tekken_json()
    change(toy)
    with pytest.raises(tekken.TekkenError, match=message):
        tekken.tokenizer_json(toy)
        tekken.special_ids(toy)


def test_write(tmp_path):
    path = tmp_path / "tekken.json"
    path.write_text(json.dumps(fixture.tekken_json()))
    tekken.write(path, tmp_path / "out")
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "tokenizer.json", "tokenizer_config.json", "generation_config.json"}
    assert json.loads((tmp_path / "out" / "tokenizer_config.json").read_text())["bos_token"] == "<s>"


@pytest.mark.skipif(not os.environ.get("NINFER_TEKKEN_JSON"), reason="NINFER_TEKKEN_JSON names no real tekken.json")
def test_the_real_tokenizer_matches_mistral_common():
    with open(os.environ["NINFER_TEKKEN_JSON"], encoding="utf-8") as f:
        t = _hf(tekken.tokenizer_json(json.load(f)))
    golden = json.loads(GOLDEN.read_text())
    for text, want in golden["cases"]:
        assert t.encode(text, add_special_tokens=False).ids == want, text[:60]
