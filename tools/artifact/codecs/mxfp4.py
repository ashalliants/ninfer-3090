"""Exact MXFP4 codes and scales, and the ``mxfp4_up_down_record_v1`` expert-bank layout.

``mxfp4`` (tensor-formats.md Section 3.7) is OCP MX MXFP4: one E2M1 code per weight, two codes per
byte with the even K element in the low nibble, and one E8M0 scale byte per 32 consecutive K values.
These are the bytes of a Mistral MXFP4 checkpoint's ``w1``/``w2`` ``weight`` and ``weight_scale``,
which the layout stores unchanged; ``pack_mxfp4_records`` and ``unpack_mxfp4_records`` are exact
inverses, and ``decode_mxfp4`` gives the represented FP32 values. NInfer has no MXFP4 encoder from
floating point: a converter imports the checkpoint's codes and scales.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..formats import MXFP4, MXFP4_MAX_SCALE_WORD, Mxfp4Format
from ..layouts import _format, _shape, mxfp4_record_geometry

_F32 = np.float32
# E2M1 by four-bit code: sign in bit 3, then 0, 0.5, 1, 1.5, 2, 3, 4, 6 (signed zeros kept).
E2M1_VALUES = np.asarray(
    (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
    dtype=_F32,
)
# 2^(s - 127) for every admitted scale word, exact in FP32 (2^-127 is subnormal); NaN past 252,
# though those words are refused before they are used.
E8M0_VALUES = np.full(256, np.nan, dtype=_F32)
E8M0_VALUES[: MXFP4_MAX_SCALE_WORD + 1] = np.ldexp(
    _F32(1), np.arange(MXFP4_MAX_SCALE_WORD + 1) - 127
).astype(_F32)


def _spec(format: str | Mxfp4Format) -> Mxfp4Format:
    spec = _format(format)
    if not isinstance(spec, Mxfp4Format):
        raise ValueError(f"{spec.name} is not an MXFP4 format")
    return spec


def _uint8(array, shape: tuple[int, ...], label: str) -> np.ndarray:
    if hasattr(array, "detach"):  # a torch tensor: the bytes, on the host
        array = array.detach().cpu().numpy()
    array = np.asarray(array)
    if array.dtype != np.uint8 or array.shape != shape:
        raise TypeError(f"{label} must be uint8 with shape {list(shape)}, got {array.dtype} {list(array.shape)}")
    return array


def check_mxfp4_scales(scales: np.ndarray, label: str = "MXFP4 scales") -> None:
    """Refuse a scale word above 252: 253 and 254 overflow FP32 for some codes, 255 is NaN."""
    if scales.size and int(scales.max()) > MXFP4_MAX_SCALE_WORD:
        bad = int(scales.max())
        raise ValueError(
            f"{label}: E8M0 scale word {bad} is not admitted (MXFP4 scales are 0..{MXFP4_MAX_SCALE_WORD}"
            f"{'; 255 is NaN' if bad == 255 else ''})"
        )


def decode_mxfp4(codes, scales, shape: Sequence[int], format: str | Mxfp4Format = MXFP4) -> np.ndarray:
    """The exact FP32 values of an MXFP4 matrix ``[N, K]`` from its codes and scales.

    *codes* is uint8 ``[N, K / 2]`` (element 2j in the low nibble of byte j, 2j + 1 in the high
    one) and *scales* uint8 ``[N, K / 32]``. ``W[n, k] = e2m1(c[n, k]) * 2^(s[n, k / 32] - 127)``,
    one FP32 product per value, which is exact for every admitted scale.
    """
    spec = _spec(format)
    n, k = _shape(shape, rank=2)
    if k % spec.group_size:
        raise ValueError(f"MXFP4 requires K divisible by {spec.group_size}, got K={k}")
    raw = _uint8(codes, (n, k // 2), "MXFP4 codes")
    s = _uint8(scales, (n, k // spec.group_size), "MXFP4 scales")
    check_mxfp4_scales(s)
    values = np.empty((n, k), dtype=_F32)
    values[:, 0::2] = E2M1_VALUES[raw & 0xF]
    values[:, 1::2] = E2M1_VALUES[raw >> 4]
    grouped = values.reshape(n, k // spec.group_size, spec.group_size)
    grouped *= E8M0_VALUES[s][:, :, None]
    return values


def pack_mxfp4_records(shape: Sequence[int], up_codes, up_scales, down_codes, down_scales) -> np.ndarray:
    """Pack experts' checkpoint bytes into ``mxfp4_up_down_record_v1`` records.

    *shape* is the whole bank ``[experts, hidden, intermediate]``. For ``count`` experts:
    *up_codes* uint8 ``[count, intermediate, hidden / 2]``, *up_scales* ``[count, intermediate,
    hidden / 32]``, *down_codes* ``[count, hidden, intermediate / 2]`` and *down_scales*
    ``[count, hidden, intermediate / 32]`` (a single expert may drop the leading axis). Returns
    uint8 ``[count, record_stride]`` with zero gaps. Scales above 252 are refused.
    """
    g = mxfp4_record_geometry(MXFP4, shape)
    planes = [up_codes, up_scales, down_codes, down_scales]
    planes = [p.detach().cpu().numpy() if hasattr(p, "detach") else np.asarray(p) for p in planes]
    single = planes[0].ndim == 2
    if single:
        planes = [p[None] for p in planes]
    count = planes[0].shape[0]
    out = np.zeros((count, g.record_stride), dtype=np.uint8)
    for (role, offset, rows, row_bytes), plane in zip(g.parts(), planes):
        plane = _uint8(plane, (count, rows, row_bytes), role)
        if role.endswith("scales"):
            check_mxfp4_scales(plane, role)
        out[:, offset : offset + rows * row_bytes] = plane.reshape(count, -1)
    return out


def unpack_mxfp4_records(payload, shape: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The exact inverse of :func:`pack_mxfp4_records` over a complete bank payload.

    Returns up codes, up scales, down codes and down scales with a leading expert axis; rejects a
    payload of the wrong size, nonzero gaps or a scale above 252.
    """
    g = mxfp4_record_geometry(MXFP4, shape)
    if isinstance(payload, np.ndarray):
        if payload.dtype != np.uint8:
            raise TypeError("mxfp4_up_down_record_v1 payload must be uint8")
        raw = payload.reshape(-1)
    else:
        raw = np.frombuffer(payload, dtype=np.uint8)
    if raw.size != g.payload_bytes:
        raise ValueError(f"mxfp4_up_down_record_v1 payload has {raw.size} bytes, expected {g.payload_bytes}")
    records = raw.reshape(g.experts, g.record_stride)
    used = np.zeros(g.record_stride, dtype=bool)
    parts = []
    for role, offset, rows, row_bytes in g.parts():
        used[offset : offset + rows * row_bytes] = True
        part = records[:, offset : offset + rows * row_bytes].reshape(g.experts, rows, row_bytes)
        if role.endswith("scales"):
            check_mxfp4_scales(part, role)
        parts.append(part)
    if records[:, ~used].any():
        raise ValueError("mxfp4_up_down_record_v1 gaps between parts must be zero")
    return parts[0], parts[1], parts[2], parts[3]


def decode_mxfp4_records(payload, shape: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """FP32 values of a whole bank: up ``[E, intermediate, hidden]`` and down ``[E, hidden, intermediate]``."""
    experts, hidden, intermediate = _shape(shape, rank=3)
    up_c, up_s, down_c, down_s = unpack_mxfp4_records(payload, shape)
    up = np.stack([decode_mxfp4(up_c[e], up_s[e], (intermediate, hidden)) for e in range(experts)])
    down = np.stack([decode_mxfp4(down_c[e], down_s[e], (hidden, intermediate)) for e in range(experts)])
    return up, down


__all__ = [
    "E2M1_VALUES",
    "E8M0_VALUES",
    "check_mxfp4_scales",
    "decode_mxfp4",
    "decode_mxfp4_records",
    "pack_mxfp4_records",
    "unpack_mxfp4_records",
]
