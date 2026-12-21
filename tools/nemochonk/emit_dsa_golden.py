#!/usr/bin/env python3
# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
"""Golden vectors for NemoChonk's DSA oracles (tests/ops/nemochonk_dsa_ref.h), produced by the CPU reference
(tools/nemochonk/reference.py) itself: pow2_scale_ceil, to_e4m3 and block_fake_quant on edge values, layer_norm, and
DSA.__call__ (a prefill chunk, then decode steps) at reduced shapes with stand-in projections.

    CUDA_VISIBLE_DEVICES= python -I tools/nemochonk/emit_dsa_golden.py [out.json]

Default output: tests/fixtures/nemochonk/dsa_golden.json. Arrays are hex strings: BF16 values as 4 hex digits and
FP32 values as 8 (the IEEE bit patterns, big-endian digits), so every value is exact.

The DSA cases drive the reference's own class: DSA.__new__ with a small Config stand-in and projections that
return BF16-rounded products (as the CUDA linears do), and the reference's layer_norm wrapped to round its output to
BF16 (as ops::layer_norm does), so the recorded q, k, v, qi, wi and index_k are exactly the GPU ops' inputs.
torch.topk is wrapped to record each query's selection. Wo is the identity, so the output is the attention output.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as ref  # noqa: E402  (asserts CUDA_VISIBLE_DEVICES is empty)

REPO = Path(__file__).resolve().parents[2]


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def hex_bf16(x: torch.Tensor) -> str:
    bits = x.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy().astype(np.uint16).ravel()
    return "".join(f"{int(b):04x}" for b in bits)


def hex_f32(x: torch.Tensor) -> str:
    bits = x.detach().to(torch.float32).contiguous().numpy().view(np.uint32).ravel()
    return "".join(f"{int(b):08x}" for b in bits)


def fp8_section(g: torch.Generator) -> dict:
    f32 = torch.float32
    tiny = float(np.float32(np.finfo(np.float32).smallest_subnormal))
    amax = torch.tensor([0.0, tiny, 1e-40, 1e-10, 2.0**-140, 0.5, 1.0, 3.5, 7.0, 447.99997, 448.0,
                         float(np.nextafter(np.float32(448), np.float32(1e9))), 449.0, 896.0, 1e6, 3.0e38], dtype=f32)
    scales = ref.pow2_scale_ceil(amax)

    q = 2.0**-10
    edge = [0.0, -0.0, q, -q, 0.75 * q, 1.5 * q, 3 * q, 5 * q, 7 * q, -3 * q, 2.0**-11, 2.0**-9, 15 * q, 17 * q,
            2.0**-6, 2.0**-6 * (1 + 1 / 16), 2.0**-6 * (1 + 3 / 16), 1.0, 1.0624, 1.0625, 1.0626, 1.1875, 1.3125,
            240.0, 248.0, 256.0, 272.0, 288.0, 416.0, 432.0, 440.0, 447.0, 448.0, 449.0, 463.0, 464.0, 465.0, 500.0,
            1e6, -1e6, -448.0, -464.0]
    rand = torch.exp2(torch.rand(200, generator=g, dtype=torch.float64) * 24 - 14)
    rand = rand * torch.where(torch.rand(200, generator=g) < 0.5, -1.0, 1.0).double()
    x = torch.cat([torch.tensor(edge, dtype=torch.float64), rand]).to(f32)
    e4m3 = ref.to_e4m3(x)

    rows = []
    def row(values: torch.Tensor) -> None:
        rows.append(bf16(values.to(f32)))

    for k in range(4):  # random magnitudes per block
        mag = 10.0 ** (torch.rand(2, generator=g) * 6 - 3)
        row((torch.randn(2, 128, generator=g) * mag[:, None]).reshape(256))
    row(torch.zeros(256))
    row(torch.cat([torch.zeros(128), torch.randn(128, generator=g)]))
    row(torch.randn(256, generator=g) * 1e-39)  # BF16 subnormals: the scale goes to 2^-127 .. 2^-120
    row(torch.randn(256, generator=g) * 1e-12)  # below the indexer floor's reach
    row(torch.randn(256, generator=g) * 1e30)
    ties = torch.tensor([448.0, -1.0625, 1.1875, 3 * q, q, -q, 5 * q, 248.0, 1.3125, 0.0])
    row(torch.cat([ties, torch.randn(118, generator=g), ties * 2.0, torch.randn(118, generator=g) * 2.0]))
    row(torch.cat([torch.full((128,), 450.0), torch.full((128,), -896.0)]))  # amax 450 -> s = 2; exactly 896 -> s = 2
    blocks = torch.stack(rows)
    return {
        "scale": {"amax": hex_f32(amax), "scale": hex_f32(scales)},
        "e4m3": {"x": hex_f32(x), "y": hex_f32(e4m3)},
        "blocks": {
            "rows": len(rows), "width": 256, "block": 128, "x": hex_bf16(blocks),
            "y_floor0": hex_f32(ref.block_fake_quant(blocks, 128)),
            "y_floor1e-10": hex_f32(ref.block_fake_quant(blocks, 128, amax_floor=1e-10)),
        },
    }


class Rec:
    """A stand-in linear y = BF16(x @ W^T) that records its outputs."""

    def __init__(self, w: torch.Tensor) -> None:
        self.w, self.out = w, []

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = bf16(bf16(x) @ self.w.T)
        self.out.append(y)
        return y


def dsa_case(g: torch.Generator, kv_fp8: bool, indexer_fp8: bool, chunks: list[int]) -> dict:
    n_heads, head_dim, index_heads, index_dim, top_k, dx = 2, 128, 2, 32, 5, 24
    cfg = SimpleNamespace(n_heads=n_heads, head_dim=head_dim, index_topk=top_k, index_heads=index_heads,
                          index_dim=index_dim, index_eps=1e-6)

    def w(rows: int, scale: float = 1.0) -> torch.Tensor:
        return bf16(torch.randn(rows, dx, generator=g) * scale / math.sqrt(dx))

    dsa = ref.DSA.__new__(ref.DSA)
    dsa.cfg, dsa.kv_fp8, dsa.indexer_fp8 = cfg, kv_fp8, indexer_fp8
    dsa.wq, dsa.wk, dsa.wv = Rec(w(n_heads * head_dim)), Rec(w(head_dim)), Rec(w(head_dim))
    dsa.wo = lambda o: o
    dsa.iq, dsa.ik, dsa.iw = Rec(w(index_heads * index_dim, 2.0)), Rec(w(index_dim, 3.0)), Rec(w(index_heads, 4.0))
    dsa.q_norm = (bf16(1 + 0.2 * torch.randn(dx, generator=g)), bf16(0.1 * torch.randn(dx, generator=g)))
    dsa.k_norm = (bf16(1 + 0.2 * torch.randn(index_dim, generator=g)), bf16(0.1 * torch.randn(index_dim, generator=g)))

    ln_in, ln_out, selected = [], [], []
    real_ln, real_topk = ref.layer_norm, torch.topk

    def ln(x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        y = real_ln(x, wt, b, eps)
        if x.shape[-1] == index_dim:  # the indexer key norm (the query norm runs over dx)
            ln_in.append(x)
            ln_out.append(y)
        return bf16(y)

    def topk(scores: torch.Tensor, k: int):
        r = real_topk(scores, k)
        selected.append(sorted(r.indices.tolist()))
        return r

    ref.layer_norm, torch.topk = ln, topk
    try:
        st = dsa.new_state()
        x = torch.randn(sum(chunks), dx, generator=g)
        outs, at = [], 0
        for T in chunks:
            outs.append(dsa(x[at:at + T], st))
            at += T
    finally:
        ref.layer_norm, torch.topk = real_ln, real_topk

    cat = lambda rec: torch.cat(rec.out)  # noqa: E731
    return {
        "kv_fp8": kv_fp8, "indexer_fp8": indexer_fp8, "chunks": chunks,
        "dims": {"n_heads": n_heads, "head_dim": head_dim, "index_heads": index_heads, "index_dim": index_dim,
                 "top_k": top_k},
        "q": hex_bf16(cat(dsa.wq)), "k": hex_bf16(cat(dsa.wk)), "v": hex_bf16(cat(dsa.wv)),
        "qi": hex_bf16(cat(dsa.iq)), "wi": hex_bf16(cat(dsa.iw)),
        "index_k": hex_bf16(torch.cat([bf16(y) for y in ln_out])),
        "layer_norm": {"x": hex_bf16(torch.cat(ln_in)), "weight": hex_bf16(dsa.k_norm[0]),
                       "bias": hex_bf16(dsa.k_norm[1]), "eps": 1e-6, "y": hex_f32(torch.cat(ln_out))},
        "selected": selected,
        "out": hex_f32(torch.cat(outs)),
    }


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "tests/fixtures/nemochonk/dsa_golden.json"
    g = torch.Generator().manual_seed(20261221)
    golden = {
        "generator": "tools/nemochonk/emit_dsa_golden.py",
        "fp8": fp8_section(g),
        "dsa": [dsa_case(g, True, True, [8, 1, 1, 1, 1]), dsa_case(g, False, False, [7, 2, 1, 1, 1])],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(golden, indent=1) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
