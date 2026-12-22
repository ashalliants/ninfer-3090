#!/usr/bin/env python3
# Written for NInfer-3090 (NemoChonk-Nano-95B-A7B-Preview, "Mistral 5 Nano", bring-up). The mathematics restates
# vLLM's Mistral Large 5 implementation at merge commit ca8a384c (PR #75326): vllm/models/mistral/mistral_large5/
# nvidia/{model,wide_residual,gdp,sparse_mqa,indexer,moe,mlp,mtp}.py, vllm/transformers_utils/configs/mistral.py
# (params.json -> config) and the MXFP8 / MXFP4 helpers under vllm/model_executor/layers/quantization/utils/.
# Nothing here is copied from them; every kernel is rewritten as plain, slow PyTorch.
"""A CPU-only PyTorch reference for NemoChonk Nano (ML5 / ``mistral_large5``): the compact spec the CUDA kernels
are written and qualified against.

Shapes (params.json): D=3072, 72 sublayers -> 40 blocks, vocab 262144.

  * ``Config``            params.json, the hybrid layer pattern, which sublayer weights belong to which block
  * ``Checkpoint``        zero-copy mmap views of the consolidated safetensors (experts read on demand)
  * ``mxfp8_fake_quant``  the trained MXFP8 coding (E4M3 values, one UE8M0 power-of-two scale per 32)
  * ``dequant_mxfp4``     routed-expert weights (E2M1 codes, UE8M0 scale per 32)
  * ``wide_read/_write``  the 3-stream wide residual
  * ``GDP``               Gated DeltaProduct linear attention, an explicit per-token recurrence
  * ``DSA``               sparse MQA (NoPE, 1 KV head of 256) with its lightning indexer (top-2048)
  * ``dense_ffn``, ``MoE`` clamped ReLU^2 FFN; shortcut latent MoE (512 MXFP4 experts, top-10, 1 shared)
  * ``Model``             embedding -> 40 blocks -> readout -> norm -> lm_head, with per-sequence ``State`` so a
                          prompt may be fed whole or token by token (decode is O(1) per token apart from DSA)
  * ``MTP``               the one-layer MTP draft head (one draft step)
  * ``Tekken``            a minimal tekken.json BPE tokenizer and the v15 chat format

    CUDA_VISIBLE_DEVICES= python -I tools/nemochonk/reference.py --model <source dir> \\
        --prompt "What is the capital of France?" --max-new 30 [--dump DIR]
    ... --prompt "..." --check-incremental 8      # whole-prompt feed vs token-by-token feed must agree

--dump DIR writes meta.json (prompt / generated ids and text, MTP drafts, numerics, timings, routed experts of the
first prompt positions), logits_top20.npz (top-20 ids and logits at every generated position, from the last prompt
position on) and block_checksums.npz (per-block stream sums / L2 / max and first values at the first prompt
positions).

Everything runs on the CPU in FP32 (``--fp64`` for FP64). Only non-expert weights are touched every token; routed
experts are dequantized one at a time from the mmap, so RAM use stays near the BF16 dense weights (~11 GB).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DT = torch.float32  # compute dtype; set_precision() switches to float64


def set_precision(fp64: bool) -> None:
    global DT
    DT = torch.float64 if fp64 else torch.float32


# =========================================================================== config


MIXERS = {"M": "gdp", "*": "dsa"}
FFNS = {"-": "dense", "E": "moe"}


@dataclass
class Block:
    """One decoder block: a mixer sublayer and at most one FFN sublayer (pattern "M", "M-", "ME", "*E", ...)."""

    index: int
    mixer: str  # "gdp" | "dsa"
    ffn: str  # "none" | "dense" | "moe"
    sublayers: list[int]  # checkpoint `layers.N` indices that belong to this block
    dsa_mode: str = "off"  # dsa.sharing of the mixer sublayer: "full" = own indexer + top-k


@dataclass
class Config:
    dim: int
    vocab: int
    eps: float  # RMSNorm eps (norm_eps)
    n_heads: int  # DSA query heads
    head_dim: int  # DSA head dim (K = V = 256, one KV head: MQA)
    hidden_dim: int  # dense FFN width
    clamp: float  # squared_relu_tanh_clamp_scale
    # wide residual
    n_streams: int
    max_forget: float
    # GDP
    gdp_heads: int
    gdp_dk: int
    gdp_dv: int
    gdp_conv: int
    gdp_hh: int  # Householder updates per token
    gdp_decay_lower_bound: float | None
    # MoE
    n_experts: int
    top_k: int
    routed_scale: float
    expert_hidden: int
    latent: int
    # DSA / indexer
    index_topk: int
    index_heads: int
    index_dim: int
    index_eps: float
    kv_fp8: bool
    indexer_fp8: bool
    mtp_kv_fp8: bool
    mtp_indexer_fp8: bool
    blocks: list[Block] = field(default_factory=list)

    @staticmethod
    def load(path: Path) -> "Config":
        p = json.loads(path.read_text())
        pattern = p["hybrid_layer_pattern"]
        assert len(pattern) == p["n_layers"], "one pattern character per sublayer"
        dsa = p["dsa"]
        sharing = dsa["sharing"].split(",")
        assert len(sharing) == len(pattern)
        blocks: list[Block] = []
        for i, ch in enumerate(pattern):
            if ch in MIXERS:
                blocks.append(Block(len(blocks), MIXERS[ch], "none", [i], sharing[i]))
            else:
                assert ch in FFNS and blocks and blocks[-1].ffn == "none", f"bad pattern at {i}"
                blocks[-1].ffn = FFNS[ch]
                blocks[-1].sublayers.append(i)
        for b in blocks:
            # "full" = this attention block runs its own indexer and top-k ("shared" would reuse the previous
            # block's top-k; "off" on an attention block would mean dense attention). Every '*' of this
            # checkpoint is "full", every other sublayer "off".
            assert (b.mixer == "dsa") == (b.dsa_mode == "full"), (b.index, b.mixer, b.dsa_mode)
        g, wr, moe, mtp = p["gdp"], p["residual"]["wide_residual"], p["moe"], p["mtp"]
        assert g["n_qk_heads"] == g["n_v_heads"] and g["output_gate"] == "mamba2"
        assert g["decay"]["activation"] == "softplus"
        assert moe["renorm_strategy"] == "NORMALIZED_SIGMOID" and moe["router_bias_space"] == "score"
        assert moe["shortcut_moe_pos1"] and moe["expert_latent_rms_norm"] and moe["num_shared_experts"] == 1
        assert p["nope"] == "nope" and dsa["rope_head_dim"] == 0 and p["ffn_type"] == "squared_relu"
        assert mtp["norm_strategy"] == "megatron" and mtp["target_activation_layers"] == "-1"
        # The trunk and the MTP layer run the same NoPE DSA math (tools/convert/nemochonk.py refuses the same).
        for d in (dsa, mtp["dsa"]):
            assert d["match_nope"] is True and d["ssmax_scaling"] is False and d["rope_head_dim"] == 0, d
        return Config(
            dim=p["dim"], vocab=p["vocab_size"], eps=p["norm_eps"], n_heads=p["n_heads"],
            head_dim=p["head_dim"], hidden_dim=p["hidden_dim"], clamp=float(p["squared_relu_tanh_clamp_scale"]),
            n_streams=wr["num_residuals"], max_forget=float(wr["retention"]["max_forget"]),
            gdp_heads=g["n_qk_heads"], gdp_dk=g["qk_head_dim"], gdp_dv=g["v_head_dim"],
            gdp_conv=g["conv_kernel_size"], gdp_hh=g["num_householder"],
            gdp_decay_lower_bound=g["decay"]["lower_bound"],
            n_experts=moe["num_experts"], top_k=moe["num_experts_per_tok"], routed_scale=float(moe["routed_scale"]),
            expert_hidden=moe["expert_hidden_dim"], latent=moe["expert_latent_dim"],
            index_topk=dsa["topk"], index_heads=dsa["n_heads"], index_dim=dsa["head_dim"],
            index_eps=float(dsa["norm_eps"]), kv_fp8=bool(dsa["fp8_kv_cache"]),
            indexer_fp8=bool(dsa["fp8_indexer"]), mtp_kv_fp8=bool(mtp["dsa"]["fp8_kv_cache"]),
            mtp_indexer_fp8=bool(mtp["dsa"]["fp8_indexer"]), blocks=blocks,
        )


@dataclass
class Numerics:
    """Which fake-quantizations run. The defaults are the trained numerics as vLLM computes them on SM100.

    act_mxfp8         Activations into every MXFP8 linear (the BF16 weights that ship a `qscale_weight`) are coded
                      MXFP8 per 32 inputs. Part of the trained model: params.json `quantization` has
                      qformat_act=fp8_e4m3, qscheme_act=BLOCK, block_size_in=32, qdynamic_act, ue8m0 scales.
    expert_act_mxfp8  Activations into the MXFP4 routed experts' two GEMMs are coded MXFP8 too. vLLM's SM100
                      backend (FLASHINFER_CUTEDSL_MXFP4_MXFP8) does this; Hopper (HUMMING) runs them in BF16.
                      params.json only says experts_fake_quant=mxfp4 (weights), so this one is a serving choice.
    kv_fp8            DSA K and V are stored FP8 with a power-of-two scale per 128 (dsa.fp8_kv_cache: the trunk was
                      trained with it; the MTP layer's mtp.dsa.fp8_kv_cache is false).
    indexer_fp8       Indexer q and k are FP8 with a power-of-two scale per 128 (dsa.fp8_indexer).
    """

    act_mxfp8: bool = True
    expert_act_mxfp8: bool = True
    kv_fp8: bool = True
    indexer_fp8: bool = True


# =========================================================================== checkpoint


_ST_DTYPES = {"BF16": (np.uint16, torch.bfloat16), "F32": (np.float32, None), "U8": (np.uint8, None)}


class Checkpoint:
    """The consolidated safetensors as zero-copy views of a copy-on-write mmap: nothing is read until used, and
    the OS page cache, not this process, holds what was read."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.where: dict[str, tuple[np.memmap, int, int, str, list[int]]] = {}
        index = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
        for fname in sorted(set(index.values())):
            path = root / fname
            with open(path, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(n))
            mm = np.memmap(path, dtype=np.uint8, mode="c")
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                begin, end = meta["data_offsets"]
                self.where[name] = (mm, 8 + n + begin, 8 + n + end, meta["dtype"], meta["shape"])

    def has(self, name: str) -> bool:
        return name in self.where

    def get(self, name: str) -> torch.Tensor:
        mm, begin, end, dtype, shape = self.where[name]
        np_dtype, view = _ST_DTYPES[dtype]
        t = torch.from_numpy(mm[begin:end].view(np_dtype).reshape(shape))
        return t.view(view) if view is not None else t

    def names(self, prefix: str) -> list[str]:
        return [n for n in self.where if n.startswith(prefix)]


# =========================================================================== quantization


E4M3_MAX = 448.0


def pow2_scale_ceil(amax: torch.Tensor) -> torch.Tensor:
    """The smallest power of two s with amax / s <= 448 (UE8M0, rounded up), computed exactly with frexp.
    amax = 0 gives 2^-127 (any scale codes zeros)."""
    m, e = torch.frexp(amax.double() / E4M3_MAX)  # amax/448 = m * 2^e, m in [0.5, 1)
    e = torch.where(m == 0.5, e - 1, e)  # an exact power of two keeps its exponent
    e = torch.where(amax > 0, e, torch.full_like(e, -127)).clamp(-127, 127)
    return torch.ldexp(torch.ones_like(m), e).to(DT)


def to_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round to float8_e4m3fn (round-to-nearest-even, saturating at +-448), returned in DT."""
    return x.float().clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(DT)


def block_fake_quant(x: torch.Tensor, block: int, amax_floor: float = 0.0) -> torch.Tensor:
    """FP8 E4M3 values with one power-of-two scale per `block` along the last dim: x ~ e4m3(x / s) * s,
    s = 2^ceil(log2(max(amax, floor) / 448)). MXFP8 is block = 32; DSA KV and the indexer use 128."""
    shape = x.shape
    xb = x.reshape(*shape[:-1], shape[-1] // block, block)
    s = pow2_scale_ceil(xb.abs().amax(-1, keepdim=True).clamp_min(amax_floor))
    return (to_e4m3(xb / s) * s).reshape(shape)


def mxfp8_fake_quant(x: torch.Tensor) -> torch.Tensor:
    """The trained MXFP8 activation coding (OCP MX block 32, UE8M0 scale rounded up so nothing saturates)."""
    return block_fake_quant(x, 32)


def quantize_weight_mxfp8(w: torch.Tensor, qscale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 master weight [N, K] + trained FP32 power-of-two scale [N, K/32] -> (E4M3 codes, scale), as vLLM's
    `quantize_weight_to_mxfp8` does at load: q = e4m3(clamp(w / s, +-448)). The scale is given, not recomputed."""
    n, k = w.shape
    s = qscale.float()
    assert s.shape == (n, k // 32) and torch.all(torch.frexp(s)[0] == 0.5), "scales must be powers of two"
    q = (w.float().view(n, k // 32, 32) / s[..., None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q.view(n, k), s


# The artifact contract's highest UE8M0 scale word (tools/artifact/formats.py MXFP4_MAX_SCALE_WORD, src/core/weight.h).
# Restated rather than imported so this file still runs as a plain script; a test keeps the two equal.
MXFP4_MAX_SCALE_WORD = 252

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64)


def dequant_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """MXFP4 [N, K/2] uint8 (column 2j = low nibble of byte j, 2j+1 = high nibble) with UE8M0 scales [N, K/32]
    -> [N, K]: w = e2m1(code) * 2^(scale - 127). Exact in FP32."""
    n = codes.shape[0]
    c = codes.long()
    vals = torch.stack((E2M1[c & 0xF], E2M1[c >> 4]), dim=-1).view(n, scales.shape[1], 32)
    if scales.numel() and int(scales.max()) > MXFP4_MAX_SCALE_WORD:
        raise ValueError(f"MXFP4 scale word {int(scales.max())} is not admitted (0..{MXFP4_MAX_SCALE_WORD}: 255 is NaN "
                         "and 253..254 overflow FP32 for the largest E2M1 codes)")
    return (vals * torch.exp2(scales.double() - 127.0)[..., None]).view(n, -1).to(DT)


# =========================================================================== primitives


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """y = x / sqrt(mean(x^2) + eps) * w."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    """y = (x - mean) / sqrt(var + eps) * w + b (biased variance)."""
    mu = x.mean(-1, keepdim=True)
    var = (x - mu).pow(2).mean(-1, keepdim=True)
    return (x - mu) * torch.rsqrt(var + eps) * w + b


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """FLA's in-kernel q/k normalisation: x / sqrt(sum(x^2) + eps)."""
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def clamped_relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """relu(c * tanh(x / c))^2, c = 16: ReLU^2 whose input is soft-clamped to (-c, c), so outputs stay < 256."""
    return F.relu(clamp * torch.tanh(x / clamp)).square()


class Linear:
    """y = x W^T, W [out, in] from the checkpoint.

    A weight that ships `qscale_weight` is an MXFP8 linear: W is coded E4M3 with the trained scale (once, cached
    as 1-byte codes), and its input x is coded MXFP8 when `num.act_mxfp8`. Any other weight is used as stored
    (BF16), upcast to DT for the product."""

    def __init__(self, ckpt: Checkpoint, name: str, num: Numerics) -> None:
        self.name = name
        self.w = ckpt.get(name + ".weight")
        self.mxfp8 = ckpt.has(name + ".qscale_weight")
        self._qscale = ckpt.get(name + ".qscale_weight") if self.mxfp8 else None
        self._codes: tuple[torch.Tensor, torch.Tensor] | None = None
        self.num = num

    def weight(self, rows: slice = slice(None)) -> torch.Tensor:
        if not self.mxfp8:
            return self.w[rows].to(DT)
        if self._codes is None:
            self._codes = quantize_weight_mxfp8(self.w, self._qscale)
        q, s = self._codes
        q, s = q[rows], s[rows]
        return (q.to(DT).view(q.shape[0], -1, 32) * s.to(DT)[..., None]).view(q.shape[0], -1)

    def __call__(self, x: torch.Tensor, chunk: int = 0) -> torch.Tensor:
        if self.mxfp8 and self.num.act_mxfp8:
            x = mxfp8_fake_quant(x)
        n = self.w.shape[0]
        if not chunk or n <= chunk:
            return x @ self.weight().T
        return torch.cat([x @ self.weight(slice(i, i + chunk)).T for i in range(0, n, chunk)], dim=-1)


def vec(ckpt: Checkpoint, name: str) -> torch.Tensor:
    return ckpt.get(name).to(DT)


# =========================================================================== wide residual


@dataclass
class Reader:
    """A read of the streams: mix_s sigmoid(read_logit_s) * stream_s, then the reader's RMSNorm."""

    logit: torch.Tensor  # [S]
    norm: torch.Tensor  # [D]


@dataclass
class Writer:
    """A write: stream_s <- retention_s * stream_s + write_s * update, with
    write_s = 2 sigmoid(write_logit_s) and retention_s = 1 - max_forget * sigmoid(-retention_logit_s)."""

    write_logit: torch.Tensor  # [S]
    retention_logit: torch.Tensor  # [S]


def wide_read(streams: torch.Tensor, r: Reader, eps: float) -> torch.Tensor:
    """streams [T, S, D] -> normed sublayer input [T, D]."""
    mix = torch.einsum("s,tsd->td", torch.sigmoid(r.logit), streams)
    return rms_norm(mix, r.norm, eps)


def wide_write(streams: torch.Tensor, update: torch.Tensor, w: Writer, max_forget: float) -> torch.Tensor:
    write = 2 * torch.sigmoid(w.write_logit)  # in (0, 2)
    retention = 1 - max_forget * torch.sigmoid(-w.retention_logit)  # in (1 - max_forget, 1)
    return streams * retention[None, :, None] + update[:, None, :] * write[None, :, None]


# =========================================================================== GDP (Gated DeltaProduct)


@dataclass
class GDPState:
    conv: torch.Tensor  # [C, K-1]: the last K-1 conv inputs (q | k | v channels), oldest first
    S: torch.Tensor  # [H, dv, dk] recurrent state (FP32 in vLLM, as trained)


class GDP:
    """Gated DeltaProduct linear attention (24 heads, dk = 128, dv = 64, 3 Householder updates per token).

    Per token t, from the block input x (normed, unquantized: every GDP weight is plain BF16):
        c_t   = [Wq x ; Wk x ; Wv x]                          C = 3072 + 3*3072 + 3*1536 channels
        u_t   = silu( sum_{j<4} w_conv[:, j] * c_{t-3+j} )    causal depthwise conv, no bias (zeros before t=0)
        q = l2norm(u_q[h])                                    [H, dk]
        k_i = l2norm(u_k[h, i]), v_i = u_v[h, i]              i = 0..2   ([H, 3, dk] / [H, 3, dv], head-major)
        g     = -exp(A_log) * softplus(W_decay x + dt_bias)   [H]  (log decay; no lower bound in this checkpoint)
        b_i   = sigmoid(W_beta x)[h, i]                       [H, 3]
        S    <- exp(g) * S                                    decay once per token (sub-steps 1, 2 get g = 0)
        S    <- S + b_i (v_i - S k_i) k_i^T  for i = 0, 1, 2  Householder / delta-rule updates, S [dv, dk]
        o_t   = S q / sqrt(dk)                                read once, after the last update
        y_t   = Wo( RMSNorm_64( o_t * silu(Wo_gate x) ) * w_onorm )   norm per head of 64, eps = norm_eps
    """

    def __init__(self, ckpt: Checkpoint, prefix: str, cfg: Config, num: Numerics) -> None:
        a = prefix + "attention."
        self.cfg = cfg
        self.wq, self.wk, self.wv = (Linear(ckpt, a + n, num) for n in ("wq", "wk", "wv"))
        self.wo, self.wo_gate = Linear(ckpt, a + "wo", num), Linear(ckpt, a + "wo_gate", num)
        self.w_decay, self.w_beta = Linear(ckpt, a + "w_decay", num), Linear(ckpt, a + "w_beta", num)
        self.conv_w = torch.cat([vec(ckpt, a + f"{n}_conv1d.weight") for n in ("q", "k", "v")])  # [C, 4]
        self.A_log, self.dt_bias = vec(ckpt, a + "decay.A_log"), vec(ckpt, a + "decay.dt_bias")
        self.o_norm = vec(ckpt, a + "o_norm.weight")
        for lin in (self.wq, self.wk, self.wv, self.wo, self.wo_gate, self.w_decay, self.w_beta):
            assert not lin.mxfp8, f"{lin.name}: GDP linears are unquantized"

    def new_state(self) -> GDPState:
        c = self.cfg
        channels = self.conv_w.shape[0]
        return GDPState(torch.zeros(channels, c.gdp_conv - 1, dtype=DT),
                        torch.zeros(c.gdp_heads, c.gdp_dv, c.gdp_dk, dtype=DT))

    def __call__(self, x: torch.Tensor, st: GDPState) -> torch.Tensor:
        c = self.cfg
        H, dk, dv, n = c.gdp_heads, c.gdp_dk, c.gdp_dv, c.gdp_hh
        T = x.shape[0]
        mixed = torch.cat([self.wq(x), self.wk(x), self.wv(x)], dim=-1)  # [T, C]
        gate = self.wo_gate(x).view(T, H, dv)
        log_decay = -torch.exp(self.A_log) * F.softplus(self.w_decay(x) + self.dt_bias)  # [T, H]
        if c.gdp_decay_lower_bound is not None:
            log_decay = log_decay.clamp_min(c.gdp_decay_lower_bound)
        beta = torch.sigmoid(self.w_beta(x)).view(T, H, n)
        out = torch.empty(T, H, dv, dtype=DT)
        for t in range(T):
            window = torch.cat([st.conv, mixed[t, :, None]], dim=1)  # [C, K]
            st.conv = window[:, 1:]
            u = F.silu((window * self.conv_w).sum(-1))
            uq, uk, uv = u.split([H * dk, H * n * dk, H * n * dv])
            q = l2_norm(uq.view(H, dk))
            k = l2_norm(uk.view(H, n, dk))
            v = uv.view(H, n, dv)
            st.S = st.S * torch.exp(log_decay[t])[:, None, None]
            for i in range(n):
                ki, vi, bi = k[:, i], v[:, i], beta[t, :, i]
                err = vi - torch.einsum("hvk,hk->hv", st.S, ki)  # v - S k
                st.S = st.S + bi[:, None, None] * err[:, :, None] * ki[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", st.S, q) / math.sqrt(dk)
        y = rms_norm(out * F.silu(gate), self.o_norm.view(H, dv), c.eps)
        return self.wo(y.reshape(T, H * dv))


# =========================================================================== DSA (sparse MQA + lightning indexer)


@dataclass
class DSAState:
    k: torch.Tensor  # [n, 256] keys as attention reads them (FP8-coded when kv_fp8)
    v: torch.Tensor  # [n, 256]
    index_k: torch.Tensor  # [n, 128] indexer keys (FP8-coded when indexer_fp8)


class DSA:
    """DeepSeek-style sparse attention, MQA with NoPE (no positional encoding at all).

        q = Wq x [16, 256], k = Wk x [256], v = Wv x [256]           MXFP8 linears (x coded MXFP8)
        k, v  <- fp8(k), fp8(v), power-of-two scale per 128          (dsa.fp8_kv_cache)
        Indexer, per query t and visible key s <= t:
            qi = Wq_b( LayerNorm(x; q_input_norm) ) [4, 128]          Wq_b is MXFP8, LayerNorm eps 1e-6
            ki = LayerNorm(Wk_idx x; k_norm) [128], wi = W_weights x [4]   (BF16 linears)
            qi, ki <- fp8 with a power-of-two scale per 128 (per head for qi)
            I[t, s] = sum_h wi[t, h] / sqrt(128 * 4) * relu(qi[t, h] . ki[s])
            sel(t) = top-2048 of I[t, :t]   (every visible key while t < 2048)
        o_h = softmax_s(q_h . k_s / 16) over s in sel(t), then sum_s p_s v_s;   y = Wo [o_0..o_15]  (MXFP8)
    The indexer input is the same normed x the projections read, not its MXFP8 coding."""

    def __init__(self, ckpt: Checkpoint, prefix: str, cfg: Config, num: Numerics, kv_fp8: bool,
                 indexer_fp8: bool) -> None:
        a = prefix + "attention."
        self.cfg = cfg
        self.kv_fp8, self.indexer_fp8 = kv_fp8, indexer_fp8
        self.wq, self.wk, self.wv, self.wo = (Linear(ckpt, a + n, num) for n in ("wq", "wk", "wv", "wo"))
        i = a + "indexer."
        self.iq = Linear(ckpt, i + "wq_b", num)
        self.ik = Linear(ckpt, i + "wk", num)
        self.iw = Linear(ckpt, i + "weights_proj", num)
        self.q_norm = (vec(ckpt, i + "q_input_norm.weight"), vec(ckpt, i + "q_input_norm.bias"))
        self.k_norm = (vec(ckpt, i + "k_norm.weight"), vec(ckpt, i + "k_norm.bias"))

    def new_state(self) -> DSAState:
        c = self.cfg
        return DSAState(torch.zeros(0, c.head_dim, dtype=DT), torch.zeros(0, c.head_dim, dtype=DT),
                        torch.zeros(0, c.index_dim, dtype=DT))

    def index_scores(self, x: torch.Tensor, st: DSAState) -> tuple[torch.Tensor, torch.Tensor]:
        """Indexer queries/weights for x, appending its keys. Returns per-token head weights [T, 4] and q [T, 4, 128]."""
        c = self.cfg
        T = x.shape[0]
        qi = self.iq(layer_norm(x, *self.q_norm, c.index_eps)).view(T, c.index_heads, c.index_dim)
        ki = layer_norm(self.ik(x), *self.k_norm, c.index_eps)
        wi = self.iw(x) / math.sqrt(c.index_dim * c.index_heads)
        if self.indexer_fp8:
            qi = block_fake_quant(qi, c.index_dim, amax_floor=1e-10)
            ki = block_fake_quant(ki, c.index_dim, amax_floor=1e-10)
        st.index_k = torch.cat([st.index_k, ki])
        return wi, qi

    def __call__(self, x: torch.Tensor, st: DSAState, trace: dict | None = None) -> torch.Tensor:
        c = self.cfg
        T = x.shape[0]
        q = self.wq(x).view(T, c.n_heads, c.head_dim)
        k, v = self.wk(x), self.wv(x)
        if self.kv_fp8:
            k, v = block_fake_quant(k, 128), block_fake_quant(v, 128)
        start = st.k.shape[0]
        st.k, st.v = torch.cat([st.k, k]), torch.cat([st.v, v])
        wi, qi = self.index_scores(x, st)
        out = torch.empty(T, c.n_heads, c.head_dim, dtype=DT)
        for t in range(T):
            n = start + t + 1  # visible keys: 0 .. start + t
            scores = (wi[t, :, None] * F.relu(qi[t] @ st.index_k[:n].T)).sum(0)  # [n]
            sel = torch.topk(scores, min(c.index_topk, n)).indices
            if trace is not None and t == T - 1:
                trace["selected"] = int(sel.numel())
            logits = q[t] @ st.k[sel].T / math.sqrt(c.head_dim)  # [16, |sel|]
            out[t] = torch.softmax(logits, dim=-1) @ st.v[sel]
        return self.wo(out.reshape(T, -1))


# =========================================================================== FFNs


class DenseFFN:
    """y = W2 relu(c tanh(W1 x / c))^2, both MXFP8 (the W2 input, after the activation, is coded MXFP8 too)."""

    def __init__(self, ckpt: Checkpoint, prefix: str, cfg: Config, num: Numerics) -> None:
        self.w1, self.w2 = Linear(ckpt, prefix + "w1", num), Linear(ckpt, prefix + "w2", num)
        self.clamp = cfg.clamp

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(clamped_relu2(self.w1(x), self.clamp))


class MoE:
    """Shortcut latent MoE.

    Two inputs: `xs`, the shortcut read of the streams *before* the block's mixer (shortcut_moe_pre_norm), feeds the
    router and the routed experts; `xf`, the usual FFN read after the mixer (ffn_norm), feeds the shared expert.
        s = sigmoid(W_gate xs) [512]                     FP32 router, BF16 weight
        E = top-10 of (s + router_bias)                  bias only picks experts
        p_e = 3.16 * s_e / sum_{E} s                     normalized sigmoid, routed_scale = 3.16
        z = W_down xs [768]                              latent, unquantized
        r = sum_e p_e W2_e relu(16 tanh(W1_e z / 16))^2  MXFP4 experts, 768 -> 4096 -> 768 (inputs MXFP8 on SM100)
        y = W_up RMSNorm_768(r) + shared(xf)             up 768 -> 3072 (unquantized); shared = DenseFFN 4096 wide
    """

    def __init__(self, ckpt: Checkpoint, prefix: str, cfg: Config, num: Numerics) -> None:
        self.ckpt, self.prefix, self.cfg, self.num = ckpt, prefix, cfg, num
        self.gate = Linear(ckpt, prefix + "gate", num)
        self.bias = vec(ckpt, prefix + "router_biases")
        self.down = Linear(ckpt, prefix + "routed_expert_down_proj", num)
        self.up = Linear(ckpt, prefix + "routed_expert_up_proj", num)
        self.latent_norm = vec(ckpt, prefix + "routed_expert_norm.weight")
        self.shared = DenseFFN(ckpt, prefix + "shared_experts.", cfg, num)
        for lin in (self.gate, self.down, self.up):
            assert not lin.mxfp8, f"{lin.name}: router and latent projections are unquantized"

    def route(self, xs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = torch.sigmoid(self.gate(xs))  # [T, 512]
        ids = torch.topk(s + self.bias, self.cfg.top_k, dim=-1).indices  # [T, 10]
        w = s.gather(1, ids)
        return ids, w / w.sum(-1, keepdim=True) * self.cfg.routed_scale

    def expert(self, e: int, z: torch.Tensor) -> torch.Tensor:
        p = f"{self.prefix}experts.{e}."
        w1 = dequant_mxfp4(self.ckpt.get(p + "w1.weight"), self.ckpt.get(p + "w1.weight_scale"))  # [4096, 768]
        w2 = dequant_mxfp4(self.ckpt.get(p + "w2.weight"), self.ckpt.get(p + "w2.weight_scale"))  # [768, 4096]
        q = mxfp8_fake_quant if self.num.expert_act_mxfp8 else (lambda a: a)
        h = clamped_relu2(q(z) @ w1.T, self.cfg.clamp)
        return q(h) @ w2.T

    def __call__(self, xf: torch.Tensor, xs: torch.Tensor, trace: dict | None = None) -> torch.Tensor:
        ids, w = self.route(xs)
        if trace is not None:
            trace["experts"] = ids.tolist()
        z = self.down(xs)
        r = torch.zeros_like(z)
        for e in torch.unique(ids).tolist():
            tok, slot = (ids == e).nonzero(as_tuple=True)
            r[tok] += w[tok, slot, None] * self.expert(e, z[tok])
        routed = self.up(rms_norm(r, self.latent_norm, self.cfg.eps))
        return routed + self.shared(xf)


# =========================================================================== blocks and model


class DecoderBlock:
    """    xm = read_attn(streams)                 (and xs = read_shortcut(streams) for MoE blocks, same streams)
           streams <- write_attn(streams, mixer(xm))
           xf = read_ffn(streams)                  (blocks with an FFN)
           streams <- write_ffn(streams, ffn(xf) | moe(xf, xs))"""

    def __init__(self, ckpt: Checkpoint, cfg: Config, num: Numerics, b: Block) -> None:
        self.b, self.cfg = b, cfg
        # The block's weights are spread over its sublayers' `layers.N.` prefixes (a MoE's weights sit with the
        # mixer sublayer, a dense FFN's with its own). Map every name to the one prefix that holds it.
        owner: dict[str, str] = {}
        for i in b.sublayers:
            for name in ckpt.names(f"layers.{i}."):
                rest = name[len(f"layers.{i}."):]
                assert rest not in owner, f"{rest} in two sublayers of block {b.index}"
                owner[rest] = f"layers.{i}."
        self._owner = owner

        def P(rest: str) -> str:  # full checkpoint name of a block-relative weight
            return owner[rest] + rest

        def reader(kind: str, norm: str) -> Reader:
            return Reader(vec(ckpt, P(f"{kind}_connection.reader.read_logit")), vec(ckpt, P(norm)))

        def writer(kind: str) -> Writer:
            return Writer(vec(ckpt, P(f"{kind}_connection.writer.write_logit")),
                          vec(ckpt, P(f"{kind}_connection.writer.discount.retention_logit")))

        self.read_attn, self.write_attn = reader("attention", "attention_norm.weight"), writer("attention")
        mixer_prefix = owner["attention_norm.weight"]
        if b.mixer == "gdp":
            self.mixer: GDP | DSA = GDP(ckpt, mixer_prefix, cfg, num)
        else:
            self.mixer = DSA(ckpt, mixer_prefix, cfg, num, kv_fp8=num.kv_fp8 and cfg.kv_fp8,
                             indexer_fp8=num.indexer_fp8 and cfg.indexer_fp8)
        self.ffn: DenseFFN | MoE | None = None
        if b.ffn != "none":
            self.read_ffn, self.write_ffn = reader("ffn", "ffn_norm.weight"), writer("ffn")
        if b.ffn == "dense":
            self.ffn = DenseFFN(ckpt, owner["ffn.ffn.w1.weight"] + "ffn.ffn.", cfg, num)
        elif b.ffn == "moe":
            self.ffn = MoE(ckpt, owner["gate.weight"], cfg, num)
            self.read_shortcut = Reader(vec(ckpt, P("shortcut_moe_reader.read_logit")),
                                        vec(ckpt, P("shortcut_moe_pre_norm.weight")))

    def new_state(self) -> GDPState | DSAState:
        return self.mixer.new_state()

    def __call__(self, streams: torch.Tensor, st, trace: dict | None = None) -> torch.Tensor:
        c = self.cfg
        xm = wide_read(streams, self.read_attn, c.eps)
        xs = wide_read(streams, self.read_shortcut, c.eps) if isinstance(self.ffn, MoE) else None
        mix = self.mixer(xm, st, trace) if isinstance(self.mixer, DSA) else self.mixer(xm, st)
        streams = wide_write(streams, mix, self.write_attn, c.max_forget)
        if trace is not None:
            trace["mixer_out"] = mix
        if self.ffn is None:
            return streams
        xf = wide_read(streams, self.read_ffn, c.eps)
        out = self.ffn(xf, xs, trace) if isinstance(self.ffn, MoE) else self.ffn(xf)
        if trace is not None:
            trace["ffn_out"] = out
        return wide_write(streams, out, self.write_ffn, c.max_forget)


@dataclass
class State:
    """Everything one sequence carries between calls: per-block GDP / DSA state and the MTP layer's DSA state."""

    blocks: list
    mtp: DSAState | None
    pos: int = 0


class Model:
    """    streams_0 = [e, e, e],  e = tok_embeddings[id]          (wide_embedding = false)
           streams   = block_39( ... block_0(streams_0) )
           h = RMSNorm( sum_s sigmoid(readout_logit_s) streams_s ; norm )   (the hidden the MTP head reads)
           logits = output h   (FP32, BF16 weight, untied)"""

    def __init__(self, root: Path, num: Numerics, with_mtp: bool = True) -> None:
        self.cfg = cfg = Config.load(root / "params.json")
        self.ckpt = ckpt = Checkpoint(root)
        self.num = num
        self.embed = ckpt.get("tok_embeddings.weight")
        self.output = Linear(ckpt, "output", num)
        self.norm = vec(ckpt, "norm.weight")
        self.readout = vec(ckpt, "wide_residual_readout.read_logit")
        self.blocks = [DecoderBlock(ckpt, cfg, num, b) for b in cfg.blocks]
        self.mtp = MTP(self) if with_mtp else None

    def new_state(self) -> State:
        return State([blk.new_state() for blk in self.blocks], self.mtp.new_state() if self.mtp else None)

    def hidden(self, ids: list[int], st: State, trace: list | None = None) -> torch.Tensor:
        """Feed `ids` (continuing `st`); returns the final normed hidden [T, D]."""
        e = self.embed[torch.tensor(ids)].to(DT)
        streams = e[:, None, :].repeat(1, self.cfg.n_streams, 1)  # [T, S, D]
        if trace is not None:
            trace.append({"block": -1, "streams": streams.clone()})
        for blk, bst in zip(self.blocks, st.blocks):
            info: dict | None = {} if trace is not None else None
            streams = blk(streams, bst, info)
            if trace is not None:
                trace.append({"block": blk.b.index, "streams": streams.clone(), **info})
        st.pos += len(ids)
        mix = torch.einsum("s,tsd->td", torch.sigmoid(self.readout), streams)
        return rms_norm(mix, self.norm, self.cfg.eps)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.output(h, chunk=16384)


class MTP:
    """The one MTP layer (params.json mtp: n_layers 1, depth 3 = applied up to 3 times, megatron norms). Draft for
    position t + 2, given the target's final hidden h_t and the token at t + 1:
        x  = W_mtp [ RMSNorm(embed(tok_{t+1}); norm_e) ; RMSNorm(h_t; norm_h) ]     6144 -> 3072, MXFP8
        a  = DSA(RMSNorm(x; attention_norm))                        own KV (BF16: mtp.dsa.fp8_kv_cache = false)
        r  = x + a
        f  = MoE(xf = RMSNorm(r; ffn_norm), xs = RMSNorm(x; shortcut_moe_pre_norm))   no wide residual here
        h' = RMSNorm(f + r; mtp_norm),  draft logits = output h'    (h' is the hidden of a further draft step)
    The layer attends over its own past positions, so it runs at every position (prompt included)."""

    def __init__(self, model: Model) -> None:
        ckpt, cfg, num = model.ckpt, model.cfg, model.num
        self.model, self.cfg = model, cfg
        p = "mtp_layers.0."
        self.norm_e, self.norm_h = vec(ckpt, "mtp_norm_e.weight"), vec(ckpt, "mtp_norm_h.weight")
        self.norm = vec(ckpt, "mtp_norm.weight")
        self.proj = Linear(ckpt, "mtp_linear", num)
        self.attn_norm, self.ffn_norm = vec(ckpt, p + "attention_norm.weight"), vec(ckpt, p + "ffn_norm.weight")
        self.short_norm = vec(ckpt, p + "shortcut_moe_pre_norm.weight")
        self.attn = DSA(ckpt, p, cfg, num, kv_fp8=num.kv_fp8 and cfg.mtp_kv_fp8,
                        indexer_fp8=num.indexer_fp8 and cfg.mtp_indexer_fp8)
        self.moe = MoE(ckpt, p, cfg, num)

    def new_state(self) -> DSAState:
        return self.attn.new_state()

    def __call__(self, next_ids: list[int], h: torch.Tensor, st: DSAState) -> torch.Tensor:
        """Returns the MTP hidden h' [T, D] for (tok_{t+1}, h_t) pairs; logits via model.logits(h')."""
        c = self.cfg
        e = self.model.embed[torch.tensor(next_ids)].to(DT)
        x = self.proj(torch.cat([rms_norm(e, self.norm_e, c.eps), rms_norm(h, self.norm_h, c.eps)], dim=-1))
        r = x + self.attn(rms_norm(x, self.attn_norm, c.eps), st)
        f = self.moe(rms_norm(r, self.ffn_norm, c.eps), rms_norm(x, self.short_norm, c.eps))
        return rms_norm(f + r, self.norm, c.eps)


# =========================================================================== tokenizer


class Tekken:
    """tekken.json: ids 0..999 are special tokens; id 1000 + r is the BPE vocab entry of rank r (tiktoken-style
    byte-pair merges by rank after a regex pre-split)."""

    def __init__(self, path: Path) -> None:
        import regex  # \p{..} classes

        t = json.loads(path.read_text())
        self.n_special = t["config"]["default_num_special_tokens"]
        n_vocab = t["config"]["default_vocab_size"] - self.n_special
        import base64

        self.bytes_of = [base64.b64decode(v["token_bytes"]) for v in t["vocab"][:n_vocab]]
        self.rank = {b: i for i, b in enumerate(self.bytes_of)}
        self.special = {s["rank"]: s["token_str"] for s in t["special_tokens"]}
        self.special_id = {v: k for k, v in self.special.items()}
        self.pattern = regex.compile(t["config"]["pattern"])

    def _bpe(self, piece: bytes) -> list[int]:
        if piece in self.rank:
            return [self.rank[piece]]
        parts = [bytes([b]) for b in piece]
        while len(parts) > 1:
            best = None
            for i in range(len(parts) - 1):
                r = self.rank.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            i = best[1]
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return [self.rank[p] for p in parts]

    def encode(self, text: str) -> list[int]:
        return [self.n_special + r for piece in self.pattern.findall(text) for r in self._bpe(piece.encode())]

    def decode(self, ids: list[int], show_special: bool = True) -> str:
        out = b""
        for i in ids:
            if i < self.n_special:
                out += self.special[i].encode() if show_special else b""
            else:
                out += self.bytes_of[i - self.n_special]
        return out.decode("utf-8", errors="replace")

    def chat(self, prompt: str, effort: str = "low") -> list[int]:
        """v15 instruct format, as mistral_common 1.13.1 renders one user turn:
        <s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]prompt[/INST]"""
        sid = self.special_id
        settings = json.dumps({"reasoning_effort": effort})
        return ([sid["<s>"], sid["[MODEL_SETTINGS]"]] + self.encode(settings) + [sid["[/MODEL_SETTINGS]"]]
                + [sid["[INST]"]] + self.encode(prompt) + [sid["[/INST]"]])


# =========================================================================== CLI


def stream_summary(streams: torch.Tensor, positions: int) -> np.ndarray:
    """[P, S, 4]: sum, sum |x|, L2 norm and max |x| of each stream at the first `positions` tokens."""
    s = streams[:positions].double()
    return torch.stack([s.sum(-1), s.abs().sum(-1), s.norm(dim=-1), s.abs().amax(-1)], dim=-1).numpy()


def require_cpu_only() -> None:
    """Exits unless the GPU is hidden. Command lines call it (the card is shared); importing the helpers needs no
    such setup."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        sys.exit("run with CUDA_VISIBLE_DEVICES=-1 (CPU only)")


def main() -> None:
    require_cpu_only()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path("/home/ash/ninfer-models/nemochonk/source"))
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new", type=int, default=30)
    ap.add_argument("--effort", default="low", help="reasoning_effort: low | high | max")
    ap.add_argument("--dump", type=Path, help="write golden fixtures here")
    ap.add_argument("--trace-positions", type=int, default=4, help="prompt positions in the per-block checksums")
    ap.add_argument("--fp64", action="store_true")
    ap.add_argument("--no-act-quant", action="store_true", help="BF16-style activations into MXFP8 linears")
    ap.add_argument("--no-expert-act-quant", action="store_true", help="unquantized expert activations (Hopper)")
    ap.add_argument("--no-kv-fp8", action="store_true")
    ap.add_argument("--no-indexer-fp8", action="store_true")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--check-incremental", type=int, default=0, metavar="K",
                    help="only compare feeding the first K prompt tokens whole against one at a time")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    set_precision(args.fp64)
    num = Numerics(act_mxfp8=not args.no_act_quant, expert_act_mxfp8=not args.no_expert_act_quant,
                   kv_fp8=not args.no_kv_fp8, indexer_fp8=not args.no_indexer_fp8)
    tok = Tekken(args.model / "tekken.json")
    t0 = time.time()
    model = Model(args.model, num, with_mtp=not args.no_mtp)
    print(f"loaded in {time.time() - t0:.1f}s; {len(model.blocks)} blocks", file=sys.stderr)

    prompt = tok.chat(args.prompt, args.effort)
    print(f"prompt ({len(prompt)} tokens): {tok.decode(prompt)!r}", file=sys.stderr)
    if args.check_incremental:
        # The state must make a whole-prompt feed and a token-by-token feed agree (up to summation order).
        k = min(args.check_incremental, len(prompt))
        with torch.no_grad():
            st_a, st_b = model.new_state(), model.new_state()
            ha = model.hidden(prompt[:k], st_a)
            hb = torch.cat([model.hidden([i], st_b) for i in prompt[:k]])
            la, lb = model.logits(ha[-1:]), model.logits(hb[-1:])
        print(f"incremental check over {k} tokens: max |dh| = {(ha - hb).abs().max().item():.3e}, "
              f"max |dlogit| = {(la - lb).abs().max().item():.3e}, argmax {int(la.argmax())} vs {int(lb.argmax())}",
              file=sys.stderr)
        return
    st = model.new_state()
    eos = tok.special_id["</s>"]

    trace: list | None = [] if args.dump else None
    timings: list[float] = []
    top_ids, top_vals, logit_stats, mtp_drafts = [], [], [], []

    with torch.no_grad():
        t0 = time.time()
        h = model.hidden(prompt, st, trace)
        prefill_s = time.time() - t0
        ids = list(prompt)
        generated: list[int] = []
        for step in range(args.max_new + 1):
            t1 = time.time()
            logits = model.logits(h[-1:])[0]
            top = torch.topk(logits, 20)
            top_ids.append(top.indices.numpy())
            top_vals.append(top.values.float().numpy())
            logit_stats.append([float(logits.double().sum()), float(logits.double().norm())])
            nxt = int(top.indices[0])
            if model.mtp is not None:
                # MTP at the positions h covers: tokens ids[1:] + [nxt] are the "t + 1" tokens of those positions.
                nxt_tokens = (ids[len(ids) - h.shape[0] + 1:] + [nxt])
                hm = model.mtp(nxt_tokens, h, st.mtp)
                mtp_drafts.append(int(model.logits(hm[-1:])[0].argmax()))
            if step == args.max_new or nxt == eos:
                if step > 0:
                    timings.append(time.time() - t1)
                break
            generated.append(nxt)
            ids.append(nxt)
            print(tok.decode([nxt]), end="", flush=True)
            h = model.hidden([nxt], st)
            timings.append(time.time() - t1)
        print()

    text = tok.decode(generated)
    accepted = sum(d == g for d, g in zip(mtp_drafts, generated[1:]))
    per_tok = float(np.median(timings)) if timings else 0.0
    print(f"prefill {len(prompt)} tok in {prefill_s:.1f}s; decode median {per_tok:.2f} s/token "
          f"(incl. lm_head{' and MTP' if model.mtp else ''}); MTP draft accepted {accepted}/"
          f"{max(0, len(generated) - 1)}", file=sys.stderr)

    if args.dump:
        d = args.dump
        d.mkdir(parents=True, exist_ok=True)
        P = min(args.trace_positions, len(prompt))
        np.savez_compressed(
            d / "logits_top20.npz", ids=np.stack(top_ids).astype(np.int32), values=np.stack(top_vals),
            logit_sum_l2=np.array(logit_stats), positions=np.arange(len(prompt) - 1, len(prompt) - 1 + len(top_ids)))
        blocks = [t["block"] for t in trace]
        np.savez_compressed(
            d / "block_checksums.npz",
            block=np.array(blocks),
            streams=np.stack([stream_summary(t["streams"], P) for t in trace]),  # [41, P, 3, 4]
            streams_head=np.stack([t["streams"][:P, :, :8].float().numpy() for t in trace]),  # [41, P, 3, 8]
            mixer_out_l2=np.stack([t["mixer_out"][:P].double().norm(dim=-1).numpy() for t in trace[1:]]),
            final_hidden_head=h[-1, :16].float().numpy())
        experts = {str(t["block"]): t["experts"][:P] for t in trace if "experts" in t}
        meta = {
            "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview@001e8a39",
            "prompt_text": args.prompt, "reasoning_effort": args.effort, "prompt_ids": prompt,
            "generated_ids": generated, "generated_text": text, "mtp_drafts": mtp_drafts,
            "mtp_draft_note": "mtp_drafts[i] predicts generated[i + 1] (draft from the step that chose generated[i])",
            "numerics": {**vars(num), "dtype": str(DT)},
            "block_checksums": "streams[b+1, p, s] = (sum, sum|x|, l2, max|x|) of stream s at prompt position p after "
                               "block b (index 0 = embedding); streams_head = first 8 values",
            "experts_first_positions": experts,
            "seconds": {"prefill": prefill_s, "decode_median_per_token": per_tok, "decode_all": timings},
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"fixtures in {d}", file=sys.stderr)


if __name__ == "__main__":
    main()
