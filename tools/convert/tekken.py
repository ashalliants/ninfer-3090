# Written for NInfer-3090 from Mistral's tekken.json (mistralai/NemoChonk-Nano-95B-A7B-Preview@001e8a39, version v15).
"""Mistral Tekken tokenizers as a Hugging Face tokenizer.json the runtime loads (its Tekken pipeline).

tekken.json is tiktoken BPE: ``special_tokens`` own ids 0..S-1 (S = ``default_num_special_tokens``, 1000), then the
vocabulary's tokens by rank, id = S + rank. A word (one match of ``config.pattern``) that is itself a vocabulary token
is that token; otherwise its bytes merge pair by pair, the pair whose merged token has the lowest rank first.

The tokenizer.json written here says exactly that in Hugging Face terms, as ``convert_tekken_tokenizer`` in
transformers does: one Split (Isolated) with the Tekken pattern, then ByteLevel without its own regex; BPE with
``ignore_merges`` (the whole-word rule) and the merges tiktoken implies: for every token of two or more bytes, each
split into two vocabulary tokens, ordered by the merged token's rank (then by the halves' ranks). The specials are
added tokens, special when Mistral marks them control ([THINK] and [/THINK] are not: they appear in the text).

The runtime (src/models/qwen3_5/frontend/tokenizer.cpp, Pipeline::Tekken) matches the pattern by hand, so
:func:`tokenizer_json` refuses any other pattern; tests/convert/test_tekken.py checks the result token for token
against mistral_common.
"""

from __future__ import annotations

import base64
import json
from typing import Mapping

# The v15 pattern, which the runtime implements (kTekkenSplitPattern).
PATTERN = (
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)
PIPELINE = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": PATTERN}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ],
}
BOS, EOS, UNK, PAD = "<s>", "</s>", "<unk>", "<pad>"


class TekkenError(ValueError):
    pass


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte-level alphabet: printable bytes stand for themselves, the rest map above U+0100."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), 256))
    chars = list(printable)
    extra = 0
    for b in range(256):
        if b not in printable:
            printable.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(printable, chars)}


_BYTE_CHARS = _bytes_to_unicode()


def _byte_level(token: bytes) -> str:
    return "".join(_BYTE_CHARS[b] for b in token)


def read(tekken: Mapping) -> tuple[list[dict], list[bytes]]:
    """(the special tokens in id order, the vocabulary's token bytes in rank order), checked."""
    config = tekken.get("config")
    if not isinstance(config, Mapping):
        raise TekkenError("tekken.json: config is missing")
    if config.get("pattern") != PATTERN:
        raise TekkenError("tekken.json: the word pattern is not the one the runtime implements (v15's)")
    specials = list(tekken.get("special_tokens") or [])
    count = config.get("default_num_special_tokens")
    if count != len(specials) or any(s.get("rank") != i for i, s in enumerate(specials)):
        raise TekkenError("tekken.json: special tokens must hold ids 0..default_num_special_tokens-1 in order")
    vocab = tekken.get("vocab") or []
    total = config.get("default_vocab_size")
    if total != config.get("num_vocab_tokens") or len(vocab) != total - count:
        raise TekkenError("tekken.json: the vocabulary does not fill default_vocab_size after the specials")
    tokens = []
    for rank, entry in enumerate(vocab):
        if entry.get("rank") != rank:
            raise TekkenError(f"tekken.json: vocab entry {rank} has rank {entry.get('rank')!r}")
        tokens.append(base64.b64decode(entry["token_bytes"], validate=True))
    if len(set(tokens)) != len(tokens):
        raise TekkenError("tekken.json: duplicate vocabulary tokens")
    if any(len(t) == 0 for t in tokens) or not all(bytes([b]) in set(tokens[:256]) for b in range(256)):
        raise TekkenError("tekken.json: the first 256 ranks must be the 256 single bytes")
    return specials, tokens


def merges(tokens: list[bytes]) -> list[tuple[bytes, bytes]]:
    """The BPE merges tiktoken's ranks imply (transformers' TikTokenConverter order)."""
    rank = {t: r for r, t in enumerate(tokens)}
    result: list[tuple[int, int, int]] = []
    for r, token in enumerate(tokens):
        if len(token) < 2:
            continue
        local = [(rank[token[:i]], rank[token[i:]]) for i in range(1, len(token))
                 if token[:i] in rank and token[i:] in rank]
        result.extend((r, left, right) for left, right in sorted(local))
    return [(tokens[left], tokens[right]) for _, left, right in result]


def tokenizer_json(tekken: Mapping) -> dict:
    """The tokenizer.json of a Tekken tokenizer (see the module docstring)."""
    specials, tokens = read(tekken)
    offset = len(specials)
    vocab = {_byte_level(t): offset + r for r, t in enumerate(tokens)}
    added = [
        {"id": i, "content": s["token_str"], "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": bool(s.get("is_control", True))}
        for i, s in enumerate(specials)
    ]
    for i, s in enumerate(specials):
        if s["token_str"] in vocab:
            raise TekkenError(f"tekken.json: special {s['token_str']!r} is also a vocabulary token")
        vocab[s["token_str"]] = i  # an added token's id must be a vocabulary id
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": PIPELINE,
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
            "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
            "vocab": vocab,
            "merges": [[_byte_level(a), _byte_level(b)] for a, b in merges(tokens)],
        },
    }


def special_ids(tekken: Mapping) -> dict[str, int]:
    """The ids of BOS, EOS, UNK and padding, by their strings."""
    specials, _ = read(tekken)
    ids = {s["token_str"]: i for i, s in enumerate(specials)}
    missing = [t for t in (BOS, EOS, UNK, PAD) if t not in ids]
    if missing:
        raise TekkenError(f"tekken.json: missing special tokens {missing}")
    return {"bos": ids[BOS], "eos": ids[EOS], "unk": ids[UNK], "pad": ids[PAD]}


def tokenizer_config(tekken: Mapping) -> dict:
    """tokenizer_config.json: the named specials (the added tokens themselves are in tokenizer.json)."""
    special_ids(tekken)
    return {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": BOS, "eos_token": EOS, "unk_token": UNK,
            "pad_token": PAD, "add_bos_token": False, "add_eos_token": False,
            "model_max_length": 1048576, "clean_up_tokenization_spaces": False}


def generation_config(tekken: Mapping) -> dict:
    """generation_config.json: a turn ends at EOS (</s>), which Mistral's assistant turns close with."""
    ids = special_ids(tekken)
    return {"bos_token_id": ids["bos"], "eos_token_id": [ids["eos"]], "pad_token_id": ids["pad"]}


def write(tekken_path, out_dir) -> None:
    """Write tokenizer.json, tokenizer_config.json and generation_config.json for ``tekken_path`` to ``out_dir``."""
    from pathlib import Path

    with open(tekken_path, encoding="utf-8") as f:
        tekken = json.load(f)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (("tokenizer.json", tokenizer_json(tekken)), ("tokenizer_config.json", tokenizer_config(tekken)),
                        ("generation_config.json", generation_config(tekken))):
        with open(out / name, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=None if name == "tokenizer.json" else 2)
