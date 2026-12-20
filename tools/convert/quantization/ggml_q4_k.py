"""GGML Q4_K blocks from floating-point rows: ggml's reference quantizer, vectorized.

A port of ``quantize_row_q4_K_ref`` and ``make_qkx2_quants`` (ggml-quants.c): each 32-value
sub-block gets an importance-weighted affine fit (weights ``rms(x) + |x|``, 21 trial scales), the
eight scales and mins of a 256-value block are rounded to 6 bits against FP16 ``d`` and ``dmin``,
and the codes are rounded again against those stored scales. Arithmetic is FP32 throughout as in
ggml; sums are taken in another order, so a code can differ from ggml's at an exact tie.

Used for weights that have no encoded Q4_K source of their own (Muse Glimmer's BF16 DFlash2
drafter), so they run on the same GGML Q4_K linears as the model they draft for. It runs in torch on
the CPU (its threads) with ggml's left-to-right FP32 sums, so the blocks are byte-identical to
ggml's (tools/convert/tests check this against its C reference's output).
"""

from __future__ import annotations

import numpy as np
import torch

QK_K = 256
BLOCK_BYTES = 144
_NMAX = 15


def _seq_sum(values: torch.Tensor) -> torch.Tensor:
    """Row sums accumulated left to right in FP32, the order of ggml's loops (torch's own sum and
    CPU cumsum accumulate in another order or in double)."""
    columns = values.t().contiguous()
    total = columns[0].clone()
    for column in columns[1:]:
        total += column
    return total


def _fit_sub_blocks(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """make_qkx2_quants(32, 15, x, weights, ..., rmin=-1, rdelta=0.1, nstep=20, use_mad=false)
    over rows of x [S, 32] FP32: each sub-block's scale, (positive) min and codes. As in ggml, a
    better trial replaces ``min``, which the later trials then measure from."""
    one, zero = torch.tensor(1.0), torch.tensor(0.0)
    # torch's CPU float32 sqrt is not correctly rounded; one taken in double and rounded is.
    av_x = torch.sqrt((_seq_sum(x * x) / 32).double()).float()
    w = av_x[:, None] + x.abs()
    lo = torch.minimum(x.amin(dim=1), zero)
    hi = x.amax(dim=1)
    sum_w = _seq_sum(w)
    sum_x = _seq_sum(w * x)
    flat = hi == lo

    iscale = _NMAX / torch.where(flat, one, hi - lo)
    scale = 1 / iscale
    level = torch.clamp(torch.round(iscale[:, None] * (x - lo[:, None])), 0, _NMAX)
    diff = scale[:, None] * level + lo[:, None] - x
    best = _seq_sum(w * (diff * diff))
    cur_min = lo.clone()
    for step in range(21):
        trial = (torch.tensor(-1.0) + torch.tensor(0.1) * step + _NMAX) / torch.where(flat, one, hi - cur_min)
        aux = torch.clamp(torch.round(trial[:, None] * (x - cur_min[:, None])), 0, _NMAX)
        sum_l = _seq_sum(w * aux)
        sum_l2 = _seq_sum(w * aux * aux)
        sum_xl = _seq_sum(w * aux * x)
        det = sum_w * sum_l2 - sum_l * sum_l
        ok = (det > 0) & ~flat
        det_safe = torch.where(ok, det, one)
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / det_safe
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det_safe
        positive = this_min > 0
        this_scale = torch.where(positive, sum_xl / torch.where(sum_l2 > 0, sum_l2, one), this_scale)
        this_min = torch.where(positive, zero, this_min)
        diff = this_scale[:, None] * aux + this_min[:, None] - x
        error = _seq_sum(w * (diff * diff))
        better = ok & (error < best)
        best = torch.where(better, error, best)
        scale = torch.where(better, this_scale, scale)
        cur_min = torch.where(better, this_min, cur_min)
        level = torch.where(better[:, None], aux, level)
    scale = torch.where(flat, zero, scale)
    level = torch.where(flat[:, None], zero, level)
    return scale, -cur_min, level


def quantize_q4_k(values) -> np.ndarray:
    """Rows [N, K] (K a multiple of 256; NumPy or torch, any float dtype) -> ggml_q4_k blocks
    uint8 [N, K/256 * 144]."""
    x = torch.as_tensor(values).detach().to(device="cpu", dtype=torch.float32).contiguous()
    if x.ndim != 2 or x.shape[1] % QK_K:
        raise ValueError(f"Q4_K quantization needs [N, K] rows with K a multiple of {QK_K}")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("Q4_K quantization needs finite values")
    n, k = x.shape
    blocks = n * (k // QK_K)
    scales, mins, fitted = _fit_sub_blocks(x.reshape(blocks * 8, 32))
    scales = scales.reshape(blocks, 8)
    mins = mins.reshape(blocks, 8)

    # ggml's running maxima start at +0 (so an all-zero block stores +0, not the -0 of -min).
    zero = torch.tensor(0.0)
    max_scale = torch.maximum(scales.amax(dim=1), zero) + 0.0
    max_min = torch.maximum(mins.amax(dim=1), zero) + 0.0
    inv_scale = torch.where(max_scale > 0, 63 / torch.where(max_scale > 0, max_scale, 1.0), zero)
    inv_min = torch.where(max_min > 0, 63 / torch.where(max_min > 0, max_min, 1.0), zero)
    ls = torch.clamp(torch.round(inv_scale[:, None] * scales), max=63).to(torch.uint8)
    lm = torch.clamp(torch.round(inv_min[:, None] * mins), max=63).to(torch.uint8)
    d = (max_scale / 63).to(torch.float16)
    dmin = (max_min / 63).to(torch.float16)

    packed = torch.zeros((blocks, 12), dtype=torch.uint8)
    packed[:, 0:4] = ls[:, 0:4] | ((ls[:, 4:8] >> 4) << 6)
    packed[:, 4:8] = lm[:, 0:4] | ((lm[:, 4:8] >> 4) << 6)
    packed[:, 8:12] = (ls[:, 4:8] & 0x0F) | ((lm[:, 4:8] & 0x0F) << 4)

    # The codes against the stored (rounded) scales, as ggml requantizes them.
    step = d.float()[:, None] * ls.float()
    offset = dmin.float()[:, None] * lm.float()
    live = step != 0
    xs = x.reshape(blocks, 8, 32)
    level = torch.round((xs + offset[:, :, None]) / torch.where(live, step, 1.0)[:, :, None])
    # A sub-block whose stored scale is zero keeps its fitted codes (they decode to -dmin * m).
    level = torch.where(live[:, :, None], torch.clamp(level, 0, _NMAX), fitted.reshape(blocks, 8, 32))
    level = level.to(torch.uint8).reshape(blocks, 4, 2, 32)  # [block, 64-value chunk, half, l]
    qs = (level[:, :, 0, :] | (level[:, :, 1, :] << 4)).reshape(blocks, 128)

    out = torch.empty((blocks, BLOCK_BYTES), dtype=torch.uint8)
    out[:, 0:2] = d.view(torch.uint8).reshape(blocks, 2)
    out[:, 2:4] = dmin.view(torch.uint8).reshape(blocks, 2)
    out[:, 4:16] = packed
    out[:, 16:] = qs
    return out.reshape(n, (k // QK_K) * BLOCK_BYTES).numpy()
