"""Random-weight qwen4exp GGUFs at the Qwen4 geometries, for end-to-end checks of the converter, the
engine and the FP64 reference (tools/flash_next/reference.py) on shapes no published checkpoint has yet.

    python -m tests.convert.qwen4_exp_synthetic --geometry 27b --layers 4 --out tmp/q4-27b
    python -m tests.convert.qwen4_exp_synthetic --geometry 35b-a3b --layers 4 --out tmp/q4-35b

writes ``<out>.gguf`` and ``<out>-mtp.gguf`` (the drafter, Strata's MTP layout). Every dimension is the
geometry's own (hidden size, heads, the vocabulary, the SwiGLU or the 256 experts, the hyper-connection
rank); only the layer count is cut, to whole groups of three GDN layers and one QSA layer.

The geometries are pre-release assumptions (docs/maintainer/qwen4-exp-model.md), each value a
``GEOMETRIES`` entry rather than a constant elsewhere, so a corrected value is one edit here.

Weights are random but well scaled, so a forward stays finite and its activations stay in range: every
GGML block's FP16 scales get a random sign and size, calibrated so the matrix maps a unit-RMS input
to a unit-RMS output; BF16 matrices are normal with RMS ``1 / sqrt(K)``; norms are near one. The file is written as it
is generated, so a multi-gigabyte GGUF never sits in memory.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from math import prod, sqrt
from pathlib import Path
import struct
from typing import Iterator

import numpy as np

from tools.artifact.codecs.ggml_blocks import decode_blocks
from tools.convert.qwen4_exp import BF16_PARAMETERS, NARROWED, head_tables, layer_multipliers
from tools.convert.sources.gguf import GGML_TYPES

from .gguf_writer import _string, encode_value

F32, F16, Q8_0, IQ2_XXS, IQ4_NL, IQ2_S, BF16, Q2_0 = 0, 1, 8, 16, 20, 22, 30, 42
IQ2_XS, IQ3_XXS, IQ3_S, IQ4_XS = 17, 18, 21, 23
Q4_K, Q5_K, Q6_K = 12, 13, 14

# Byte offsets of each block format's FP16 scale words (d, and dmin for the affine K-quants). Scaling
# them scales every decoded value of the block by the same factor.
_SCALE_WORDS = {
    Q8_0: (0,), IQ4_NL: (0,), Q2_0: (0,), IQ4_XS: (0,), IQ3_S: (0,), IQ3_XXS: (0,),
    IQ2_XXS: (0,), IQ2_XS: (0,), IQ2_S: (0,), Q4_K: (0, 2), Q5_K: (0, 2), Q6_K: (208,),
}


@dataclass(frozen=True)
class Geometry:
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    rotary: int
    gdn_key_heads: int
    gdn_value_heads: int
    gdn_head_dim: int
    hc: int
    hc_rank: int
    vocab: int
    # Routed: (experts, used, expert intermediate, shared intermediate); dense: the SwiGLU width.
    experts: tuple[int, int, int, int] | None = None
    intermediate: int | None = None
    # PLE: the 1-indexed layer id (a GDN layer), the embedding width, n-gram order, heads per order.
    ple: tuple[int, int, int, int] | None = None
    index_heads: int = 4
    index_dim: int = 128
    budget: int = 2048
    ratio: int = 4
    conv: int = 4
    theta: float = 1e7
    # Per-family block formats: a cycle over layers, so the formats the packs mix are all exercised.
    formats: dict = field(default_factory=dict)


_DENSE_FORMATS = {
    "qkv": (IQ4_XS, IQ3_S, Q5_K, Q8_0),
    "gate": (IQ4_XS, Q6_K, Q4_K, IQ3_S),
    "q": (IQ4_XS, Q5_K, Q4_K, IQ3_S),
    "kv": (Q6_K, IQ4_XS, Q5_K, Q8_0),
    "out": (Q6_K, IQ4_XS, Q4_K, Q5_K),
    "ffn_gate_up": (IQ4_XS, IQ3_S, Q4_K, Q5_K),
    "ffn_down": (Q6_K, IQ4_XS, Q5_K, Q8_0),
    "shexp_gate_up": (IQ4_XS, Q4_K, Q6_K, Q8_0),
    "shexp_down": (IQ4_NL, Q8_0, Q2_0, Q6_K),
    "experts": ((IQ2_S, Q2_0), (IQ2_XXS, Q2_0), (IQ2_S, Q2_0), (IQ2_XXS, Q2_0)),
}

GEOMETRIES = {
    # Qwen4-27B dense: 3 GDN + 1 QSA per 4 layers, no PLE.
    "27b": Geometry(hidden=5120, heads=24, kv_heads=4, head_dim=256, rotary=64, gdn_key_heads=16,
                    gdn_value_heads=48, gdn_head_dim=128, hc=4, hc_rank=640, vocab=248320,
                    intermediate=14336, formats=_DENSE_FORMATS),
    # Qwen4-35B-A3B: 256 experts top 8 + a shared expert of 512, one PLE layer. GDN heads are
    # Qwen3.6-35B-A3B's (16 key / 32 value of 128): the leaked config does not state them.
    "35b-a3b": Geometry(hidden=2048, heads=16, kv_heads=2, head_dim=256, rotary=64, gdn_key_heads=16,
                        gdn_value_heads=32, gdn_head_dim=128, hc=4, hc_rank=256, vocab=248320,
                        experts=(256, 8, 512, 512), ple=(2, 2048, 3, 8), formats=_DENSE_FORMATS),
}

# Control tokens after the normal ones; the rest of the vocabulary is unused fillers.
_SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>"]
PLE_BASE = 4099  # first PLE head modulus: a small table (the hash only needs consecutive primes)


def byte_symbols() -> list[str]:
    """GPT-2's byte-level alphabet in byte order: every byte has a symbol, so any text tokenizes."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    symbols, extra = {}, 0
    for b in range(256):
        if b in printable:
            symbols[b] = chr(b)
        else:
            symbols[b] = chr(256 + extra)
            extra += 1
    return [symbols[b] for b in range(256)]


def vocabulary(size: int) -> tuple[list[str], list[int]]:
    """The 256 byte symbols, the two merge products, the control tokens, then fillers."""
    normal = byte_symbols() + ["ab", "abc"]  # "ab" and "abc" are the products of the two merges
    fillers = size - len(normal) - len(_SPECIALS)
    tokens = normal + _SPECIALS + [f"[PAD{i}]" for i in range(fillers)]
    types = [1] * len(normal) + [3, 3, 3, 4] + [5] * fillers
    return tokens, types


def metadata(g: Geometry, layers: int) -> list[tuple[str, int, object]]:
    a = "qwen4exp."
    tokens, types = vocabulary(g.vocab)
    eos = tokens.index("<|endoftext|>")
    items = {
        "general.architecture": (8, "qwen4exp"),
        a + "block_count": (4, layers),
        a + "context_length": (4, 262144),
        a + "embedding_length": (4, g.hidden),
        a + "attention.head_count": (4, g.heads),
        a + "attention.head_count_kv": (4, g.kv_heads),
        a + "rope.freq_base": (6, g.theta),
        a + "attention.layer_norm_rms_epsilon": (6, 1e-6),
        a + "attention.key_length": (4, g.head_dim),
        a + "attention.value_length": (4, g.head_dim),
        a + "ssm.conv_kernel": (4, g.conv),
        a + "ssm.state_size": (4, g.gdn_head_dim),
        a + "ssm.group_count": (4, g.gdn_key_heads),
        a + "ssm.time_step_rank": (4, g.gdn_value_heads),
        a + "ssm.inner_size": (4, g.gdn_value_heads * g.gdn_head_dim),
        a + "full_attention_interval": (4, 4),
        a + "rope.dimension_count": (4, g.rotary),
        a + "hyper_connection.count": (4, g.hc),
        a + "hyper_connection.low_rank": (4, g.hc_rank),
        a + "attention.indexer.head_count": (4, g.index_heads),
        a + "attention.indexer.key_length": (4, g.index_dim),
        a + "attention.indexer.top_k": (4, g.budget),
        a + "attention.compress_ratios": (9, (5, [g.ratio if (i + 1) % 4 == 0 else 0 for i in range(layers)])),
        "tokenizer.ggml.model": (8, "gpt2"),
        "tokenizer.ggml.pre": (8, "qwen35"),
        "tokenizer.ggml.tokens": (9, (8, tokens)),
        "tokenizer.ggml.token_type": (9, (5, types)),
        "tokenizer.ggml.merges": (9, (8, ["a b", "ab c"])),
        "tokenizer.ggml.eos_token_id": (4, eos + 2),
        "tokenizer.ggml.padding_token_id": (4, eos),
        "tokenizer.ggml.bos_token_id": (4, eos),
        "tokenizer.ggml.add_bos_token": (7, False),
        "tokenizer.chat_template": (8, "{{ messages }}"),
    }
    if g.experts is not None:
        e, used, i, shared = g.experts
        items |= {
            a + "expert_count": (4, e),
            a + "expert_used_count": (4, used),
            a + "expert_feed_forward_length": (4, i),
            a + "expert_shared_feed_forward_length": (4, shared),
        }
    else:
        items[a + "feed_forward_length"] = (4, g.intermediate)
    if g.ple is not None:
        layer_id, dim, ngram, per = g.ple
        heads = (ngram - 1) * per
        sizes, offsets, _ = head_tables(PLE_BASE, heads, 128, 0)
        items |= {
            a + "ple.layers": (9, (5, [layer_id - 1])),  # zero-based in the GGUF
            a + "ple.ngram_size": (4, ngram),
            a + "ple.heads_per_ngram": (4, per),
            a + "ple.conv_kernel": (4, 4),
            a + "ple.eos_token_id": (4, eos),
            a + "ple.image_token_id": (4, eos + 1),
            a + "embedding_length_per_layer_input": (4, dim // heads),  # one head's width
            a + "ple.layer_multipliers": (9, (11, layer_multipliers(len(tokens), ngram, 1234, 0))),
            a + "ple.head_offsets": (9, (11, offsets)),
            a + "ple.head_vocab_sizes": (9, (11, sizes)),
        }
    return [(key, kind, value) for key, (kind, value) in items.items()]


def _pick(g: Geometry, family: str, layer: int):
    options = g.formats[family]
    return options[layer % len(options)]


def specs(g: Geometry, layers: int) -> list[tuple[str, int, tuple[int, ...]]]:
    """(name, type, ne) of every text tensor; ne is GGUF order (K first)."""
    h, w, low = g.hidden, g.hc * g.hidden, g.hc_rank
    nk, nv, dv = g.gdn_key_heads, g.gdn_value_heads, g.gdn_head_dim
    qkv, vg = 2 * nk * dv + nv * dv, nv * dv
    out = [
        ("token_embd.weight", IQ4_XS, (h, g.vocab)),
        ("output.weight", Q6_K, (h, g.vocab)),
        ("output_hc_down.weight", BF16, (w, low)),
        ("output_hc_up.weight", BF16, (low, w)),
        ("output_hc_norm.weight", F32, (w,)),
    ]
    if g.ple is not None:
        _, dim, ngram, per = g.ple
        heads = (ngram - 1) * per
        rows = head_tables(PLE_BASE, heads, 128, 0)[2]
        out.append(("per_layer_token_embd.weight", IQ4_NL, (dim // heads, rows)))
    for layer in range(layers):
        p = f"blk.{layer}."
        for part in ("attn", "ffn"):
            out += [
                (p + f"hc_{part}_down.weight", BF16, (w, low)),
                (p + f"hc_{part}_up.weight", BF16, (low, w)),
                (p + f"hc_{part}_inject.weight", BF16, (w, g.hc)),
                (p + f"hc_{part}_norm.weight", F32, (w,)),
            ]
        if g.experts is not None:
            e, _, i, shared = g.experts
            gate_up, down = _pick(g, "experts", layer)
            sg = _pick(g, "shexp_gate_up", layer)
            out += [
                (p + "ffn_gate_inp.weight", BF16, (h, e)),
                (p + "ffn_gate_inp_shexp.weight", BF16, (h,)),
                (p + "ffn_gate_shexp.weight", sg, (h, shared)),
                (p + "ffn_up_shexp.weight", sg, (h, shared)),
                (p + "ffn_down_shexp.weight", _pick(g, "shexp_down", layer), (shared, h)),
                (p + "ffn_gate_exps.weight", gate_up, (h, i, e)),
                (p + "ffn_up_exps.weight", gate_up, (h, i, e)),
                (p + "ffn_down_exps.weight", down, (i, h, e)),
            ]
        else:
            gu = _pick(g, "ffn_gate_up", layer)
            out += [
                (p + "ffn_gate.weight", gu, (h, g.intermediate)),
                (p + "ffn_up.weight", gu, (h, g.intermediate)),
                (p + "ffn_down.weight", _pick(g, "ffn_down", layer), (g.intermediate, h)),
            ]
        if (layer + 1) % 4 == 0:
            d, kv = g.head_dim, g.kv_heads * g.head_dim
            out += [
                (p + "attn_q.weight", _pick(g, "q", layer), (h, 2 * g.heads * d)),
                (p + "attn_k.weight", _pick(g, "kv", layer), (h, kv)),
                (p + "attn_v.weight", _pick(g, "kv", layer + 1), (h, kv)),
                (p + "attn_output.weight", _pick(g, "out", layer), (g.heads * d, h)),
                (p + "attn_q_norm.weight", F32, (d,)),
                (p + "attn_k_norm.weight", F32, (d,)),
                (p + "indexer.q_proj.weight", BF16, (h, g.index_heads * g.index_dim)),
                (p + "indexer.k_proj.weight", BF16, (h, g.index_dim)),
                (p + "indexer.q_norm.weight", F32, (g.index_dim,)),
                (p + "indexer.k_norm.weight", F32, (g.index_dim,)),
            ]
        else:
            out += [
                (p + "attn_qkv.weight", _pick(g, "qkv", layer), (h, qkv)),
                (p + "attn_gate.weight", _pick(g, "gate", layer), (h, vg)),
                (p + "ssm_alpha.weight", BF16, (h, nv)),
                (p + "ssm_beta.weight", BF16, (h, nv)),
                (p + "ssm_a", F32, (nv,)),
                (p + "ssm_dt.bias", F32, (nv,)),
                (p + "ssm_conv1d.weight", F32, (g.conv, qkv)),
                (p + "ssm_norm.weight", F32, (dv,)),
                (p + "ssm_out.weight", _pick(g, "out", layer + 1), (vg, h)),
            ]
        if g.ple is not None and layer + 1 == g.ple[0]:
            _, dim, _, _ = g.ple
            out += [
                (p + "ple_key.weight", BF16, (dim, w)),
                (p + "ple_value.weight", BF16, (dim, h)),
                (p + "ple_norm_key.weight", F32, (w,)),
                (p + "ple_norm_query.weight", F32, (w,)),
                (p + "ple_norm_conv.weight", F32, (w,)),
                (p + "ple_conv1d.weight", F16, (4, w)),
            ]
    return out


def mtp_specs(g: Geometry) -> list[tuple[str, int, tuple[int, ...]]]:
    """The drafter's tensors (Strata's MTP GGUF): BF16 matrices, F32 raw-gamma norms, Q2_0 experts."""
    h, w, low = g.hidden, g.hc * g.hidden, g.hc_rank
    d, p = g.head_dim, "mtp.layers.0."
    out = [
        ("mtp.fc_embedding.weight", BF16, (h, h)),
        ("mtp.fc_hidden.weight", BF16, (h, h)),
        ("mtp.pre_fc_norm_embedding.weight", F32, (h,)),
        ("mtp.pre_fc_norm_hidden.weight", F32, (w,)),
        ("mtp.hyper_connection_mixer.hc_norm.weight", F32, (w,)),
        ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", BF16, (w, low)),
        ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", BF16, (low, w)),
        (p + "self_attn.q_proj.weight", BF16, (h, 2 * g.heads * d)),
        (p + "self_attn.k_proj.weight", BF16, (h, g.kv_heads * d)),
        (p + "self_attn.v_proj.weight", BF16, (h, g.kv_heads * d)),
        (p + "self_attn.o_proj.weight", BF16, (g.heads * d, h)),
        (p + "self_attn.q_norm.weight", F32, (d,)),
        (p + "self_attn.k_norm.weight", F32, (d,)),
        (p + "self_attn.indexer.index_qk_proj.weight", BF16, (h, (g.index_heads + 1) * g.index_dim)),
        (p + "self_attn.indexer.q_layernorm.weight", F32, (g.index_dim,)),
        (p + "self_attn.indexer.k_layernorm.weight", F32, (g.index_dim,)),
    ]
    if g.experts is not None:
        e, _, i, shared = g.experts
        out += [
            (p + "mlp.gate.weight", BF16, (h, e)),
            (p + "mlp.shared_expert_gate.weight", BF16, (h, 1)),
            (p + "mlp.shared_expert.gate_proj.weight", BF16, (h, shared)),
            (p + "mlp.shared_expert.up_proj.weight", BF16, (h, shared)),
            (p + "mlp.shared_expert.down_proj.weight", BF16, (shared, h)),
            (p + "mlp.experts.gate_up_proj", Q2_0, (h, 2 * i, e)),
            (p + "mlp.experts.down_proj", Q2_0, (i, h, e)),
        ]
    else:
        out += [
            (p + "mlp.gate_proj.weight", BF16, (h, g.intermediate)),
            (p + "mlp.up_proj.weight", BF16, (h, g.intermediate)),
            (p + "mlp.down_proj.weight", BF16, (g.intermediate, h)),
        ]
    for mixer in ("attn_hyper_connection", "mlp_hyper_connection"):
        q = p + mixer + "."
        out += [
            (q + "hc_norm.weight", F32, (w,)),
            (q + "input_mix_weight_down.weight", BF16, (w, low)),
            (q + "input_mix_weight_up.weight", BF16, (low, w)),
            (q + "block_inject_weight.weight", BF16, (w, g.hc)),
        ]
    return out


# ---------------------------------------------------------------------------- tensor data


def _bf16_words(values: np.ndarray) -> np.ndarray:
    """FP32 values rounded down to BF16 words (the low half cleared), still FP32."""
    return ((values.astype(np.float32).view(np.uint32) >> 16) << 16).view(np.float32)


def _blocks(kind: int, ne: tuple[int, ...], rng: np.random.Generator, gain: float) -> bytes:
    """Random blocks scaled so the matrix maps a unit-RMS input to an output of RMS about *gain*.

    Each block's scale words get a random sign as well as a random size: the affine K-quants and
    Q2_0 decode to blocks with a nonzero mean, which a wide projection would otherwise add up
    coherently. The scale is calibrated on a product, so what remains of that coherence counts.
    """
    t = GGML_TYPES[kind]
    k = ne[0]
    rows = prod(ne) // k
    row_bytes = k // t.block_elems * t.block_bytes
    raw = rng.integers(0, 256, size=rows * row_bytes, dtype=np.uint8).reshape(-1, t.block_bytes)
    words = _SCALE_WORDS[kind]
    factor = rng.uniform(0.5, 1.5, len(raw)) * rng.choice((-1.0, 1.0), len(raw))
    for at in words:
        raw[:, at : at + 2] = factor.astype("<f2").view(np.uint8).reshape(-1, 2)
    sample_rows = min(rows, 64)
    sample = decode_blocks(t.format, raw[: sample_rows * (k // t.block_elems)].tobytes()).astype(np.float64)
    x = np.random.default_rng(0).standard_normal((k, 8))
    measured = float(np.sqrt(np.mean((sample.reshape(sample_rows, k) @ x) ** 2)))
    scale = gain / measured if measured > 0 else 1.0
    for at in words:
        raw[:, at : at + 2] = (factor * scale).astype("<f2").view(np.uint8).reshape(-1, 2)
    return raw.tobytes()


def tensor_data(name: str, kind: int, ne: tuple[int, ...], seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    suffix = name.split(".", 2)[-1] if name.startswith("blk.") else name
    k = ne[0]
    if kind in _SCALE_WORDS:
        # Embedding rows (token and PLE tables) of RMS about 0.05; projections of unit gain.
        if name == "token_embd.weight" or name.startswith("per_layer_token_embd"):
            return _blocks(kind, ne, rng, 0.05 * sqrt(k))
        return _blocks(kind, ne, rng, 1.0)
    if kind == BF16:
        values = rng.standard_normal(prod(ne)).astype(np.float32) / np.float32(sqrt(k))
        if suffix in ("ffn_gate_inp_shexp.weight",) or name.endswith("shared_expert_gate.weight"):
            values = rng.standard_normal(prod(ne)).astype(np.float32) * np.float32(0.02)
        return (values.view(np.uint32) >> 16).astype("<u2").tobytes()
    if kind == F16:  # the PLE convolution taps
        return (rng.standard_normal(prod(ne)) * 0.3).astype("<f2").tobytes()
    # F32: norms, GDN decay and bias, convolution taps; every value a BF16 word so any narrowing is exact.
    n = prod(ne)
    if suffix == "ssm_a":
        values = -np.exp(rng.uniform(-2.0, 1.0, n))
    elif suffix == "ssm_dt.bias":
        values = rng.uniform(-1.0, 1.0, n)
    elif suffix == "ssm_conv1d.weight":
        values = rng.standard_normal(n) * 0.3
    elif NARROWED.get(suffix) == "gamma":
        values = 1.0 + _bf16_words(rng.uniform(-0.1, 0.1, n))
        return values.astype("<f4").tobytes()
    elif name.startswith("mtp.") and name.endswith("norm.weight"):
        values = rng.uniform(-0.1, 0.1, n)  # Strata's drafter norms hold raw gamma
    else:
        values = rng.uniform(0.9, 1.1, n)  # norm multipliers
    assert suffix not in BF16_PARAMETERS or kind == BF16
    return _bf16_words(values).astype("<f4").tobytes()


# ---------------------------------------------------------------------------- streaming writer


def _size(kind: int, ne: tuple[int, ...]) -> int:
    t = GGML_TYPES[kind]
    return prod(ne) // t.block_elems * t.block_bytes


def write_streaming(path: Path, items, tensors: list[tuple[str, int, tuple[int, ...]]], seed: int,
                    alignment: int = 32, log=print) -> Path:
    """A GGUF v3 written tensor by tensor (the layout of tests/convert/gguf_writer.gguf_bytes)."""
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(items))
    for key, kind, value in items:
        header += _string(key) + struct.pack("<I", kind) + encode_value(kind, value)
    cursor, placed = 0, []
    for _, kind, ne in tensors:
        placed.append(cursor)
        cursor = -(-(cursor + _size(kind, ne)) // alignment) * alignment
    for (name, kind, ne), offset in zip(tensors, placed):
        header += _string(name) + struct.pack(f"<I{len(ne)}Q", len(ne), *ne) + struct.pack("<IQ", kind, offset)
    start = -(-len(header) // alignment) * alignment
    with path.open("wb") as out:
        out.write(header + bytes(start - len(header)))
        at = 0
        for index, ((name, kind, ne), offset) in enumerate(zip(tensors, placed)):
            out.write(bytes(offset - at))
            data = tensor_data(name, kind, ne, seed + index)
            assert len(data) == _size(kind, ne), name
            out.write(data)
            at = offset + len(data)
            if log and len(data) > 64 << 20:
                log(f"  {name} {len(data) >> 20} MiB")
    return path


def write(out: Path, geometry: str, layers: int, *, seed: int = 0, mtp: bool = True, log=print) -> tuple[Path, Path | None]:
    if layers <= 0 or layers % 4:
        raise ValueError("layers must be a positive multiple of 4 (three GDN layers and one QSA layer)")
    g = GEOMETRIES[geometry]
    if g.ple is not None and (g.ple[0] > layers or g.ple[0] % 4 == 0):
        raise ValueError("the PLE layer must be one of the written GDN layers")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = write_streaming(Path(str(out) + ".gguf"), metadata(g, layers), specs(g, layers), seed, log=log)
    drafter = None
    if mtp:
        items = [("general.architecture", 8, "qwen4exp-mtp"), ("strata.mtp.expert_format", 8, "q2_0")]
        drafter = write_streaming(Path(str(out) + "-mtp.gguf"), items, mtp_specs(g), seed + 100000, log=log)
    return text, drafter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--geometry", choices=sorted(GEOMETRIES), required=True)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-mtp", action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="output stem: writes STEM.gguf and STEM-mtp.gguf")
    args = parser.parse_args()
    text, drafter = write(args.out, args.geometry, args.layers, seed=args.seed, mtp=not args.no_mtp)
    print(text, drafter or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
