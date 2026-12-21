#!/usr/bin/env python3
# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
"""Golden vectors for NemoChonk's latent-MoE oracles (tests/ops/nemochonk_moe_ref.h), from the CPU reference.

    CUDA_VISIBLE_DEVICES= python -I tools/nemochonk/emit_moe_golden.py [--out tests/fixtures/nemochonk/moe_golden.json]

Everything is computed by tools/nemochonk/reference.py in FP64 (set_precision(True)): the router and the experts
through `MoE.route` / `MoE.expert` on a stand-in checkpoint, `mxfp8_fake_quant`, `block_fake_quant`,
`clamped_relu2` and `dequant_mxfp4`. The synthetic MXFP4 experts are not stored: their bytes come from a
splitmix64 stream that tests/ops/nemochonk_moe_ref.h (`synthetic_expert`) reproduces, and the file carries a
checksum of them so a drifting generator fails loudly rather than comparing different weights.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as ref  # noqa: E402

MASK = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed: int) -> None:
        self.state = seed & MASK

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)


def synthetic_expert(rng: SplitMix64, latent: int, inter: int, scale_lo: int = 119, scale_span: int = 11):
    """Up codes [I, L/2], up scales [I, L/32], down codes [L, I/2], down scales [L, I/32], in this order."""

    def draw(n: int, scale: bool) -> list[int]:
        return [(scale_lo + rng.next() % scale_span) if scale else rng.next() & 0xFF for _ in range(n)]

    up_c = torch.tensor(draw(inter * latent // 2, False), dtype=torch.uint8).view(inter, latent // 2)
    up_s = torch.tensor(draw(inter * latent // 32, True), dtype=torch.uint8).view(inter, latent // 32)
    dn_c = torch.tensor(draw(latent * inter // 2, False), dtype=torch.uint8).view(latent, inter // 2)
    dn_s = torch.tensor(draw(latent * inter // 32, True), dtype=torch.uint8).view(latent, inter // 32)
    return up_c, up_s, dn_c, dn_s


class FakeCheckpoint:
    def __init__(self) -> None:
        self.t: dict[str, torch.Tensor] = {}

    def get(self, name: str) -> torch.Tensor:
        return self.t[name]


def flat(x: torch.Tensor) -> list[float]:
    return [float(v) for v in x.double().reshape(-1).tolist()]


def f32(values: list[float]) -> torch.Tensor:
    """FP64 tensor of FP32-representable values (the Op's FP32 inputs)."""
    return torch.tensor(values, dtype=torch.float32).double()


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).double()


def golden() -> dict:
    ref.set_precision(True)
    g: dict = {"note": "tools/nemochonk/emit_moe_golden.py; FP64 reference; layouts are token-major (ne[0] fastest)"}
    gen = torch.Generator().manual_seed(20261221)

    # ---- mxfp8 edge cases: rows of 32 (one group each), FP32-representable inputs.
    tiny = struct.unpack("<f", struct.pack("<I", 1))[0]  # 2^-149, the smallest FP32 subnormal
    rows = [
        [0.0] * 16 + [-0.0] * 16,                                       # amax 0 -> 2^-127, signed zeros kept
        [448.0, -448.0, 447.0, 1.0, 0.5, -3.0] + [0.0] * 26,            # amax exactly 448 -> scale 1
        [449.0, 1.0, 2.0, 3.0, 5.0, -7.0] + [0.25] * 26,                # amax just over 448 -> scale 2
        [448.0, 1.0625, 1.1875, -1.0625, 1.3125, 0.0009765625, 0.0029296875, 0.00146484375] + [0.0] * 24,  # ties
        [3.0e38, -1.0e38, 1.0, 2.0e37] + [1.0e30] * 28,                 # near the FP32 top: scale 2^120
        [tiny, 3 * tiny, 1.0e-40, -2.0e-39, 1.17549435e-38] + [0.0] * 27,  # subnormal block
        [1.0e-30 * (i + 1) * (-1) ** i for i in range(32)],             # small normal block
    ]
    rand = (torch.randn(4 * 32, generator=gen, dtype=torch.float64) * 3.0).float().double().tolist()
    rows += [rand[i : i + 32] for i in range(0, len(rand), 32)]
    x = f32([v for r in rows for v in r])
    g["mxfp8"] = {"x": flat(x), "y": flat(ref.mxfp8_fake_quant(x.view(-1, 32)))}
    xb = bf16(torch.randn(2 * 32, generator=gen, dtype=torch.float64) * 10.0)
    g["mxfp8_bf16"] = {"x": flat(xb), "y": flat(ref.mxfp8_fake_quant(xb.view(-1, 32)))}
    xk = f32((torch.randn(2 * 128, generator=gen, dtype=torch.float64) * 1e-4).tolist()[:128] + [1e-12] * 128)
    g["block128"] = {"block": 128, "amax_floor": 1e-10, "x": flat(xk),
                     "y": flat(ref.block_fake_quant(xk.view(-1, 128), 128, amax_floor=1e-10))}

    # ---- clamped ReLU^2 (c = 16).
    xr = f32([-1e4, -100.0, -16.0, -1.0, -0.0, 0.0, 1e-20, 0.5, 1.0, 4.0, 15.0, 16.0, 17.0, 40.0, 100.0, 1e4])
    g["relu2"] = {"clamp": 16.0, "x": flat(xr), "y": flat(ref.clamped_relu2(xr, 16.0))}

    # ---- router: E = 64, top 6, scale 3.16; token 3 has exact ties across the top-k boundary.
    E, T, K = 64, 4, 6
    logits = (torch.randn(T, E, generator=gen, dtype=torch.float64) * 2.0).float().double()
    bias = (torch.randn(E, generator=gen, dtype=torch.float64) * 0.05).float().double()
    tie_token = 3
    logits[tie_token] = -3.0
    logits[tie_token, [5, 9, 40]] = 1.0       # three clear winners
    logits[tie_token, [2, 17, 33, 50, 63]] = 0.5  # five tied for the last three places
    bias_t = bias.clone()
    moe = object.__new__(ref.MoE)
    moe.gate = lambda v: v  # route() takes the router logits directly
    moe.cfg = SimpleNamespace(top_k=K, routed_scale=3.16, clamp=16.0)
    moe.bias = bias_t
    ids, w = ref.MoE.route(moe, logits)
    # The tie token: the reference's own bias would break the tie, so route it with a zero bias over the ties.
    moe.bias = torch.where(torch.isin(torch.arange(E), torch.tensor([2, 17, 33, 50, 63, 5, 9, 40])),
                           torch.zeros(E, dtype=torch.float64), bias_t)
    tie_ids, tie_w = ref.MoE.route(moe, logits[tie_token : tie_token + 1])
    g["route"] = {"experts": E, "tokens": T, "top_k": K, "routed_scale": 3.16, "logits": flat(logits),
                  "bias": flat(bias_t), "ids": [int(v) for v in ids.reshape(-1).tolist()], "weights": flat(w),
                  "tie_token": tie_token, "tie_bias": flat(moe.bias), "tie_ids_torch": tie_ids.reshape(-1).tolist(),
                  "tie_weights_torch": flat(tie_w)}

    # ---- experts: E = 8, L = 64, I = 128, top 3, T = 4 (12 slots over 8 experts, so tokens share experts).
    E, L, I, K, T, seed = 8, 64, 128, 3, 4, 0x5EED_0E4F
    rng = SplitMix64(seed)
    ckpt = FakeCheckpoint()
    checksum = 0
    for e in range(E):
        up_c, up_s, dn_c, dn_s = synthetic_expert(rng, L, I)
        for name, t in (("w1.weight", up_c), ("w1.weight_scale", up_s), ("w2.weight", dn_c), ("w2.weight_scale", dn_s)):
            ckpt.t[f"m.experts.{e}.{name}"] = t
            checksum = (checksum * 1000003 + int(t.long().sum()) + 7 * int(t.long().reshape(-1)[::3].sum())) % (1 << 61)
    w1_0 = ref.dequant_mxfp4(ckpt.t["m.experts.0.w1.weight"], ckpt.t["m.experts.0.w1.weight_scale"])
    w2_5 = ref.dequant_mxfp4(ckpt.t["m.experts.5.w2.weight"], ckpt.t["m.experts.5.w2.weight_scale"])
    logits = (torch.randn(T, E, generator=gen, dtype=torch.float64) * 1.5).float().double()
    bias = (torch.randn(E, generator=gen, dtype=torch.float64) * 0.1).float().double()
    z = bf16(torch.randn(T, L, generator=gen, dtype=torch.float64) * 2.0)
    moe = object.__new__(ref.MoE)
    moe.gate = lambda v: v
    moe.bias = bias
    moe.cfg = SimpleNamespace(top_k=K, routed_scale=3.16, clamp=16.0)
    moe.ckpt, moe.prefix = ckpt, "m."
    ids, w = ref.MoE.route(moe, logits)
    out = {}
    for name, act in (("out_mxfp8", True), ("out_identity", False)):
        moe.num = ref.Numerics(expert_act_mxfp8=act)
        r = torch.zeros(T, L, dtype=torch.float64)
        for e in torch.unique(ids).tolist():  # MoE.__call__'s routed sum
            tok, slot = (ids == e).nonzero(as_tuple=True)
            r[tok] += w[tok, slot, None] * ref.MoE.expert(moe, e, z[tok])
        out[name] = flat(r)
    g["experts"] = {"experts": E, "latent": L, "inter": I, "top_k": K, "tokens": T, "clamp": 16.0, "seed": seed,
                    "scale_lo": 119, "scale_span": 11, "byte_checksum": checksum, "routed_scale": 3.16,
                    "logits": flat(logits), "bias": flat(bias), "ids": [int(v) for v in ids.reshape(-1).tolist()],
                    "weights": flat(w), "z": flat(z),
                    "w1_e0_head": flat(w1_0[:2]), "w1_e0_sum": float(w1_0.sum()), "w1_e0_abs_sum": float(w1_0.abs().sum()),
                    "w2_e5_sum": float(w2_5.sum()), "w2_e5_abs_sum": float(w2_5.abs().sum()), **out}
    for k, v in g["experts"].items():
        if isinstance(v, float):
            assert math.isfinite(v), k
    return g


def main(argv: list[str] | None = None) -> int:
    ref.require_cpu_only()
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=root / "tests/fixtures/nemochonk/moe_golden.json")
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(golden(), separators=(",", ":")) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
