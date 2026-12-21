# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
"""A tiny NemoChonk checkpoint in Mistral's consolidated layout: params.json, two safetensors shards and their
index, and a toy tekken.json (v15 pattern, 1,000 specials, the 256 bytes and a few merged tokens).

Pattern ``M-*EMEM``: blocks GDP + dense FFN, DSA + MoE, GDP + MoE, GDP alone. Every tensor has the real one's role,
dtype and rank, at small sizes; MXFP8 linears ship a BF16 master weight with power-of-two F32 scales whose MXFP8
coding changes most elements, as the real checkpoint's do.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from tools.convert import tekken

PATTERN = "M-*EMEM"
SHARING = "off,off,full,off,off,off,off"
DIM, VOCAB = 64, 1272
HEADS, HEAD_DIM = 2, 32
GDP_HEADS, DK, DV, HH, CONV = 2, 16, 8, 3, 4
IX_HEADS, IX_DIM = 2, 16
FFN = 96
EXPERTS, TOP_K, EXPERT_HIDDEN, LATENT, SHARED = 4, 2, 64, 32, 64
STREAMS = 3
# (block, mixer, ffn, sublayers) as blocks_of reads PATTERN.
BLOCKS = [(0, "gdp", "dense", [0, 1]), (1, "dsa", "moe", [2, 3]), (2, "gdp", "moe", [4, 5]), (3, "gdp", "none", [6])]


def params() -> dict:
    dsa = {"topk": 8, "n_heads": IX_HEADS, "head_dim": IX_DIM, "rope_head_dim": 0, "match_nope": True,
           "ssmax_scaling": False, "norm_eps": 1e-6, "fp8_indexer": True}
    return {
        "dim": DIM, "n_layers": len(PATTERN), "head_dim": HEAD_DIM, "hidden_dim": FFN, "n_heads": HEADS,
        "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5, "vocab_size": VOCAB, "tied_embeddings": False,
        "max_position_embeddings": 4096, "nope": "nope", "ssmax_scaling": False, "yarn": None, "kv_sharing": None,
        "dsa": {**dsa, "sharing": SHARING, "fp8_kv_cache": True},
        "moe": {"num_experts": EXPERTS, "num_experts_per_tok": TOP_K, "num_expert_groups": 1, "routed_scale": 3.16,
                "expert_hidden_dim": EXPERT_HIDDEN, "num_shared_experts": 1, "expert_latent_dim": LATENT,
                "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True,
                "router_bias_space": "score"},
        "mtp": {"n_layers": 1, "depth": 3, "target_activation_layers": "-1", "norm_strategy": "megatron",
                "is_moe": True, "nope": "nope", "shortcut_moe": True,
                "dsa": {**dsa, "sharing": None, "fp8_kv_cache": False}},
        "hybrid_layer_pattern": PATTERN, "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": GDP_HEADS, "n_v_heads": GDP_HEADS, "qk_head_dim": DK, "v_head_dim": DV,
                "conv_kernel_size": CONV, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": HH},
        "residual": {"residual_discount": None,
                     "wide_residual": {"num_residuals": STREAMS, "wide_embedding": False, "write_init_scale": 0.01,
                                       "retention": {"init": 0.999, "max_forget": 0.1}}},
    }


def tekken_json() -> dict:
    names = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "<pad>"]
    specials = [{"rank": i, "token_str": names[i] if i < len(names) else f"<SPECIAL_{i}>", "is_control": True}
                for i in range(1000)]
    specials[34] = {"rank": 34, "token_str": "[THINK]", "is_control": False}
    specials[35] = {"rank": 35, "token_str": "[/THINK]", "is_control": False}
    tokens = [bytes([b]) for b in range(256)] + [b"ab", b"abc", b"12", b"345", b" t", b" the"]
    tokens += [f"w{i}".encode() for i in range(VOCAB - 1000 - len(tokens))]
    vocab = [{"rank": r, "token_bytes": base64.b64encode(t).decode()} for r, t in enumerate(tokens)]
    return {"config": {"pattern": tekken.PATTERN, "num_vocab_tokens": VOCAB, "default_vocab_size": VOCAB,
                       "default_num_special_tokens": 1000, "version": "v15"},
            "vocab": vocab, "special_tokens": specials}


class _Tensors:
    def __init__(self, seed: int) -> None:
        self.g = torch.Generator().manual_seed(seed)
        self.out: dict[str, torch.Tensor] = {}

    def bf16(self, name: str, *shape: int, scale: float = 0.05) -> None:
        self.out[name] = (torch.randn(*shape, generator=self.g) * scale).to(torch.bfloat16)

    def f32(self, name: str, *shape: int) -> None:
        self.out[name] = torch.randn(*shape, generator=self.g) * 0.1

    def mxfp8(self, name: str, n: int, k: int) -> None:
        """A master weight and the power-of-two scale that puts each group's largest value at 448."""
        w = (torch.randn(n, k, generator=self.g) * 0.05).to(torch.bfloat16)
        amax = w.float().view(n, k // 32, 32).abs().amax(-1)
        self.out[name + ".weight"] = w
        self.out[name + ".qscale_weight"] = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))

    def experts(self, prefix: str) -> None:
        for e in range(EXPERTS):
            p = f"{prefix}experts.{e}."
            self.out[p + "w1.weight"] = torch.randint(0, 256, (EXPERT_HIDDEN, LATENT // 2), generator=self.g,
                                                      dtype=torch.uint8)
            self.out[p + "w1.weight_scale"] = torch.randint(110, 125, (EXPERT_HIDDEN, LATENT // 32),
                                                            generator=self.g, dtype=torch.uint8)
            self.out[p + "w2.weight"] = torch.randint(0, 256, (LATENT, EXPERT_HIDDEN // 2), generator=self.g,
                                                      dtype=torch.uint8)
            self.out[p + "w2.weight_scale"] = torch.randint(110, 125, (LATENT, EXPERT_HIDDEN // 32),
                                                            generator=self.g, dtype=torch.uint8)

    def dsa(self, a: str) -> None:
        self.mxfp8(a + "wq", HEADS * HEAD_DIM, DIM)
        self.mxfp8(a + "wk", HEAD_DIM, DIM)
        self.mxfp8(a + "wv", HEAD_DIM, DIM)
        self.mxfp8(a + "wo", DIM, HEADS * HEAD_DIM)
        i = a + "indexer."
        self.mxfp8(i + "wq_b", IX_HEADS * IX_DIM, DIM)
        self.bf16(i + "wk.weight", IX_DIM, DIM)
        self.bf16(i + "weights_proj.weight", IX_HEADS, DIM)
        for norm, width in (("q_input_norm", DIM), ("k_norm", IX_DIM)):
            self.bf16(i + norm + ".weight", width, scale=1.0)
            self.bf16(i + norm + ".bias", width)

    def moe(self, m: str) -> None:
        self.bf16(m + "shortcut_moe_pre_norm.weight", DIM, scale=1.0)
        self.bf16(m + "gate.weight", EXPERTS, DIM)
        self.f32(m + "router_biases", EXPERTS)
        self.bf16(m + "routed_expert_down_proj.weight", LATENT, DIM)
        self.bf16(m + "routed_expert_norm.weight", LATENT, scale=1.0)
        self.bf16(m + "routed_expert_up_proj.weight", DIM, LATENT)
        self.mxfp8(m + "shared_experts.w1", SHARED, DIM)
        self.mxfp8(m + "shared_experts.w2", DIM, SHARED)
        self.experts(m)


def tensors(seed: int = 7) -> dict[str, torch.Tensor]:
    t = _Tensors(seed)
    t.bf16("tok_embeddings.weight", VOCAB, DIM)
    t.bf16("output.weight", VOCAB, DIM)
    t.bf16("norm.weight", DIM, scale=1.0)
    t.bf16("wide_residual_readout.read_logit", STREAMS, scale=1.0)
    for _, mixer, ffn, subs in BLOCKS:
        p = f"layers.{subs[0]}."
        t.bf16(p + "attention_norm.weight", DIM, scale=1.0)
        for field in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            t.bf16(p + "attention_connection." + field, STREAMS, scale=1.0)
        a = p + "attention."
        if mixer == "gdp":
            t.bf16(a + "wq.weight", GDP_HEADS * DK, DIM)
            t.bf16(a + "wk.weight", GDP_HEADS * HH * DK, DIM)
            t.bf16(a + "wv.weight", GDP_HEADS * HH * DV, DIM)
            t.bf16(a + "wo.weight", DIM, GDP_HEADS * DV)
            t.bf16(a + "wo_gate.weight", GDP_HEADS * DV, DIM)
            t.bf16(a + "w_decay.weight", GDP_HEADS, DIM)
            t.bf16(a + "w_beta.weight", GDP_HEADS * HH, DIM)
            for role, rows in (("q", GDP_HEADS * DK), ("k", GDP_HEADS * HH * DK), ("v", GDP_HEADS * HH * DV)):
                t.bf16(a + f"{role}_conv1d.weight", rows, CONV, scale=0.5)
            t.bf16(a + "decay.A_log", GDP_HEADS, scale=1.0)
            t.bf16(a + "decay.dt_bias", GDP_HEADS, scale=1.0)
            t.bf16(a + "o_norm.weight", GDP_HEADS * DV, scale=1.0)
        else:
            t.dsa(a)
        if ffn == "none":
            continue
        # A dense FFN's weights sit with its own sublayer, a MoE's with the mixer's (as in the real checkpoint).
        f = f"layers.{subs[1]}." if ffn == "dense" else p
        t.bf16(f + "ffn_norm.weight", DIM, scale=1.0)
        for field in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            t.bf16(f + "ffn_connection." + field, STREAMS, scale=1.0)
        if ffn == "dense":
            t.mxfp8(f + "ffn.ffn.w1", FFN, DIM)
            t.mxfp8(f + "ffn.ffn.w2", DIM, FFN)
        else:
            t.bf16(p + "shortcut_moe_reader.read_logit", STREAMS, scale=1.0)
            t.moe(p)
    m = "mtp_layers.0."
    for name in ("mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight", m + "attention_norm.weight",
                 m + "ffn_norm.weight"):
        t.bf16(name, DIM, scale=1.0)
    t.mxfp8("mtp_linear", DIM, 2 * DIM)
    t.dsa(m + "attention.")
    t.moe(m)
    return t.out


def write(root: Path, seed: int = 7) -> Path:
    """Write the checkpoint to ``root`` (created) and return it."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "params.json").write_text(json.dumps(params()))
    (root / "tekken.json").write_text(json.dumps(tekken_json()))
    everything = tensors(seed)
    names = sorted(everything)
    shards = [names[: len(names) // 2], names[len(names) // 2 :]]
    weight_map = {}
    for i, shard in enumerate(shards, start=1):
        file = f"consolidated-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file({n: everything[n].contiguous() for n in shard}, str(root / file))
        weight_map.update({n: file for n in shard})
    (root / "consolidated.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return root


def mxfp8_reference(weight: torch.Tensor, scale: torch.Tensor) -> np.ndarray:
    """The MXFP8 values, computed independently of the converter (numpy rounding of the E4M3 grid)."""
    w = weight.float().numpy().astype(np.float64)
    s = np.repeat(scale.numpy().astype(np.float64), 32, axis=1)
    x = np.clip(w / s, -448.0, 448.0)
    # E4M3: 3 mantissa bits; normals from 2^-6, subnormals step 2^-9.
    exponent = np.floor(np.log2(np.maximum(np.abs(x), 2.0**-6)))
    step = 2.0 ** (exponent - 3)
    return (np.round(x / step) * step * s).astype(np.float32)
