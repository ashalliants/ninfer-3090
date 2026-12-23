#!/usr/bin/env python3
# Written for NInfer-3090.
"""The tiny Nanbeige artifact the forward test loads, and the reference logits it checks.

    CUDA_VISIBLE_DEVICES= python -m tools.nanbeige.make_runtime_fixture --out DIR

writes DIR/ckpt (a safetensors checkpoint with random BF16 weights and a toy Metaspace tokenizer), DIR/tiny.ninfer
(converted with the nanbeige recipe) and DIR/golden.json: a prompt, forced decode tokens, and the FP32 logits of every
position from the reference below.

The reference is written from the published modelling code's order of operations (NanbeigeModel.forward): the layers
run num_loops times with the same positions, and the final norm closes every pass. It shares no code with the runtime.
The attention kernels are built for 48 query and 8 KV heads of 128, so those stay; everything else is tiny (D = 64, two
layers run twice). CPU only: it refuses to run with a GPU visible.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):  # Windows cannot set an empty variable
    sys.exit("make_runtime_fixture: run with CUDA_VISIBLE_DEVICES=-1 (CPU only)")

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from tools.convert.__main__ import main as convert  # noqa: E402

HIDDEN, INTERMEDIATE, LAYERS, LOOPS = 64, 96, 2, 2
HEADS, KV_HEADS, HEAD_DIM = 48, 8, 128
THETA, EPS = 1.2e8, 1e-5
TOKENS = 269  # the toy tokenizer's; the embedding is padded past it, as the real one is
VOCAB = 288

PROMPT = [267, 262, 13, 263, 259, 265, 100, 7, 266, 261, 200, 264]
DECODE = [260, 31, 263, 150]


def tokenizer_files() -> dict[str, dict]:
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    vocab.update({f"<0x{b:02X}>": 3 + b for b in range(256)})
    for token in ("▁", "a", "b", "▁a", "▁b", "▁▁", "▁ab", "ab"):
        vocab[token] = len(vocab)
    flags = {"single_word": False, "lstrip": False, "rstrip": False}
    added = [{"id": i, "content": c, **flags, "normalized": n, "special": True}
             for i, c, n in ((0, "<unk>", True), (1, "<s>", True), (2, "</s>", True), (267, "<|im_start|>", False),
                             (268, "<|im_end|>", False))]
    decoders = [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"},
                {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]
    tokenizer = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": False},
        "post_processor": {"type": "TemplateProcessing", "single": [], "pair": [], "special_tokens": {}},
        "decoder": {"type": "Sequence", "decoders": decoders},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
                  "vocab": vocab, "merges": [["a", "b"], ["▁", "a"], ["▁", "b"], ["▁", "ab"], ["▁", "▁"]]},
    }
    table = {str(t["id"]): {k: v for k, v in t.items() if k != "id"} for t in added}
    template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    return {
        "tokenizer.json": tokenizer,
        "tokenizer_config.json": {"added_tokens_decoder": table, "pad_token": "<unk>", "eos_token": "<|im_end|>",
                                  "chat_template": template},
        "generation_config.json": {"eos_token_id": 268},
        "config.json": {
            "architectures": ["NanbeigeForCausalLM"], "model_type": "nanbeige", "hidden_act": "silu",
            "attention_bias": False, "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": LAYERS, "num_loops": LOOPS, "skip_loop_final_norm": False,
            "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
            "rms_norm_eps": EPS, "rope_theta": THETA, "vocab_size": VOCAB, "max_position_embeddings": 4096,
            "tie_word_embeddings": False,
        },
    }


def random_weights() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(20261221)
    q, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM

    def matrix(rows: int, cols: int, gain: float = 1.0) -> torch.Tensor:
        return (torch.randn(rows, cols, generator=g) * gain / cols**0.5).to(torch.bfloat16)

    def norm() -> torch.Tensor:
        return (1 + 0.2 * torch.randn(HIDDEN, generator=g)).to(torch.bfloat16)

    out = {"model.embed_tokens.weight": matrix(VOCAB, HIDDEN, HIDDEN**0.5), "lm_head.weight": matrix(VOCAB, HIDDEN),
           "model.norm.weight": norm()}
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        out[p + "input_layernorm.weight"] = norm()
        out[p + "post_attention_layernorm.weight"] = norm()
        for name, rows, cols in (("self_attn.q_proj", q, HIDDEN), ("self_attn.k_proj", kv, HIDDEN),
                                 ("self_attn.v_proj", kv, HIDDEN), ("self_attn.o_proj", HIDDEN, q),
                                 ("mlp.gate_proj", INTERMEDIATE, HIDDEN), ("mlp.up_proj", INTERMEDIATE, HIDDEN),
                                 ("mlp.down_proj", HIDDEN, INTERMEDIATE)):
            out[p + name + ".weight"] = matrix(rows, cols)
    return out


def reference_logits(weights: dict[str, torch.Tensor], tokens: list[int]) -> torch.Tensor:
    """[T, vocab] FP32 logits of the whole sequence in one pass."""
    w = {name: value.float() for name, value in weights.items()}
    n = len(tokens)

    def rms(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return scale * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + EPS)

    angles = torch.outer(torch.arange(n).float(), THETA ** -(torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
    cos, sin = torch.cat((angles, angles), -1).cos(), torch.cat((angles, angles), -1).sin()

    def rotate(x: torch.Tensor) -> torch.Tensor:  # [heads, T, head_dim]
        a, b = x.chunk(2, -1)
        return x * cos + torch.cat((-b, a), -1) * sin

    def split(x: torch.Tensor, heads: int) -> torch.Tensor:
        return x.view(n, heads, HEAD_DIM).transpose(0, 1)

    hidden_future = torch.ones(n, n, dtype=torch.bool).triu(1)
    h = w["model.embed_tokens.weight"][tokens]
    for _ in range(LOOPS):
        for i in range(LAYERS):
            p = f"model.layers.{i}."
            x = rms(h, w[p + "input_layernorm.weight"])
            q = rotate(split(x @ w[p + "self_attn.q_proj.weight"].T, HEADS))
            k = rotate(split(x @ w[p + "self_attn.k_proj.weight"].T, KV_HEADS))
            v = split(x @ w[p + "self_attn.v_proj.weight"].T, KV_HEADS)
            k, v = (t.repeat_interleave(HEADS // KV_HEADS, 0) for t in (k, v))
            scores = (q @ k.transpose(1, 2) / HEAD_DIM**0.5).masked_fill(hidden_future, float("-inf"))
            mixed = (scores.softmax(-1) @ v).transpose(0, 1).reshape(n, -1)
            h = h + mixed @ w[p + "self_attn.o_proj.weight"].T
            x = rms(h, w[p + "post_attention_layernorm.weight"])
            gated = torch.nn.functional.silu(x @ w[p + "mlp.gate_proj.weight"].T) * (x @ w[p + "mlp.up_proj.weight"].T)
            h = h + gated @ w[p + "mlp.down_proj.weight"].T
        h = rms(h, w["model.norm.weight"])
    return h @ w["lm_head.weight"].T


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    out: Path = parser.parse_args(argv).out
    ckpt = out / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    files = tokenizer_files()
    for name, value in files.items():
        (ckpt / name).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    (ckpt / "chat_template.jinja").write_text(files["tokenizer_config.json"]["chat_template"], encoding="utf-8")
    weights = random_weights()
    save_file(weights, ckpt / "model.safetensors")

    artifact = out / "tiny.ninfer"
    # The converter refuses to replace an earlier run's output: the artifact and its .conversion.json report.
    for stale in out.glob("tiny.ninfer*"):
        stale.unlink()
    rc = convert(["--model", str(ckpt), "--recipe", "nanbeige", "--device", "cpu", "--out", str(artifact)])
    if rc not in (0, None):
        return int(rc)
    with torch.no_grad():
        logits = reference_logits(weights, PROMPT + DECODE)
    golden = {"note": "tools/nanbeige/make_runtime_fixture.py: FP32 logits of tiny.ninfer, one row per position",
              "prompt": PROMPT, "decode": DECODE, "logits": [[float(v) for v in row] for row in logits]}
    (out / "golden.json").write_text(json.dumps(golden))
    print(f"wrote {artifact} and golden.json: logits spread {float(logits.std()):.3f}, "
          f"argmax {[int(v) for v in logits.argmax(-1)]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
