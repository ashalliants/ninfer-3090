"""Persistent tensor layouts shared by NInfer converters and reference models.

This module maps already-selected numeric words to their registered byte layout.
It deliberately does not quantize floating-point source weights or assign model
roles to tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
import operator
from types import MappingProxyType
from typing import Sequence


from .formats import (
    GGML_BLOCK_FORMATS,
    GGML_RECORD_FORMATS,
    DirectFormat,
    Fp8RowFormat,
    GgmlBlockFormat,
    GgmlExpertRecordFormat,
    Mxfp4Format,
    Nvfp4Format,
    NumericFormat,
    QuantFormat,
    get_format,
)

PLANE_ALIGNMENT = 256
K_ALIGNMENT = 128


@dataclass(frozen=True, slots=True)
class Layout:
    name: str
    alignment: int
    formats: frozenset[str]


@dataclass(frozen=True, slots=True)
class RowSplitGeometry:
    n: int
    k: int
    k_pad: int
    groups_per_row: int
    base_bytes_per_group: int
    high_bytes_per_group: int
    base_row_bytes: int
    high_row_bytes: int
    scale_row_bytes: int
    base_offset: int
    base_bytes: int
    high_offset: int
    high_bytes: int
    scale_offset: int
    scale_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class BlockScaleGeometry:
    n: int
    k: int
    groups_per_row: int
    k_tiles: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    weight_divisor_offset: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RowScaleGeometry:
    n: int
    k: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class GgmlBlocksGeometry:
    rows: int
    k: int
    blocks_per_row: int
    row_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class GgmlExpertRecordGeometry:
    """``ggml_expert_record_v1``: expert e's record starts at ``e * record_stride``.

    Inside a record, gate (``intermediate`` rows of K = hidden) starts at 0, up at ``up_offset``
    and down (``hidden`` rows of K = intermediate) at ``down_offset``; each part starts on a
    256-byte boundary and the gaps are zero.
    """

    experts: int
    hidden: int
    intermediate: int
    gate_up_row_bytes: int
    down_row_bytes: int
    gate_bytes: int
    up_offset: int
    down_offset: int
    down_bytes: int
    record_bytes: int
    record_stride: int
    payload_bytes: int

    def parts(self) -> tuple[tuple[str, int, int, int], ...]:
        """``(role, offset, rows, row_bytes)`` of the gate, up and down parts of one record."""
        return (
            ("gate", 0, self.intermediate, self.gate_up_row_bytes),
            ("up", self.up_offset, self.intermediate, self.gate_up_row_bytes),
            ("down", self.down_offset, self.hidden, self.down_row_bytes),
        )


@dataclass(frozen=True, slots=True)
class Mxfp4RecordGeometry:
    """``mxfp4_up_down_record_v1``: expert e's record starts at ``e * record_stride``.

    A record holds four parts, each on a 256-byte boundary with zero gaps: up codes
    ``[intermediate, hidden / 2]`` at 0, up scales ``[intermediate, hidden / 32]`` at
    ``up_scale_offset``, down codes ``[hidden, intermediate / 2]`` at ``down_offset`` and down
    scales ``[hidden, intermediate / 32]`` at ``down_scale_offset``. Up is K = hidden, down K =
    intermediate; there is no gate matrix.
    """

    experts: int
    hidden: int
    intermediate: int
    up_code_row_bytes: int
    up_scale_row_bytes: int
    down_code_row_bytes: int
    down_scale_row_bytes: int
    up_code_bytes: int
    up_scale_offset: int
    up_scale_bytes: int
    down_offset: int
    down_code_bytes: int
    down_scale_offset: int
    down_scale_bytes: int
    record_bytes: int
    record_stride: int
    payload_bytes: int

    def parts(self) -> tuple[tuple[str, int, int, int], ...]:
        """``(role, offset, rows, row_bytes)`` of the four parts of one record, in record order."""
        return (
            ("up_codes", 0, self.intermediate, self.up_code_row_bytes),
            ("up_scales", self.up_scale_offset, self.intermediate, self.up_scale_row_bytes),
            ("down_codes", self.down_offset, self.hidden, self.down_code_row_bytes),
            ("down_scales", self.down_scale_offset, self.hidden, self.down_scale_row_bytes),
        )


CONTIGUOUS_LE_V1 = Layout("contiguous_le_v1", 256, frozenset(("bf16", "fp32", "int32")))
ROW_SPLIT_K128_V1 = Layout(
    "row_split_k128_v1",
    256,
    frozenset(("q4_g64_fp16", "q5_g64_fp16", "q6_g64_fp16", "q8_g32_fp16", "t2_g128_fp16")),
)
BLOCK_SCALE_K16_M128X4_V1 = Layout(
    "block_scale_k16_m128x4_v1",
    256,
    frozenset(("nvfp4",)),
)
ROW_SCALE_V1 = Layout(
    "row_scale_v1",
    256,
    frozenset(("fp8_e4m3fn_row_bf16",)),
)
GGML_BLOCKS_V1 = Layout("ggml_blocks_v1", 256, frozenset(GGML_BLOCK_FORMATS))
GGML_EXPERT_RECORD_V1 = Layout(
    "ggml_expert_record_v1", PLANE_ALIGNMENT, frozenset(GGML_RECORD_FORMATS)
)
MXFP4_UP_DOWN_RECORD_V1 = Layout("mxfp4_up_down_record_v1", PLANE_ALIGNMENT, frozenset(("mxfp4",)))

LAYOUTS = MappingProxyType(
    {
        layout.name: layout
        for layout in (
            CONTIGUOUS_LE_V1,
            ROW_SPLIT_K128_V1,
            BLOCK_SCALE_K16_M128X4_V1,
            ROW_SCALE_V1,
            GGML_BLOCKS_V1,
            GGML_EXPERT_RECORD_V1,
            MXFP4_UP_DOWN_RECORD_V1,
        )
    }
)


def align_up(value: int, alignment: int) -> int:
    if value < 0 or alignment <= 0:
        raise ValueError("align_up requires a nonnegative value and positive alignment")
    return (value + alignment - 1) // alignment * alignment


def get_layout(name: str) -> Layout:
    try:
        return LAYOUTS[name]
    except KeyError:
        raise ValueError(f"unknown tensor layout: {name!r}") from None


def _format(value: str | NumericFormat) -> NumericFormat:
    if isinstance(value, str):
        return get_format(value)
    registered = get_format(value.name)
    if value != registered:
        raise ValueError(f"numeric format does not match registered {value.name!r}")
    return registered


def _layout(value: str | Layout) -> Layout:
    if isinstance(value, str):
        return get_layout(value)
    registered = get_layout(value.name)
    if value != registered:
        raise ValueError(f"layout does not match registered {value.name!r}")
    return registered


def _shape(value: Sequence[int], *, rank: int | None = None) -> tuple[int, ...]:
    dims = []
    for dim in value:
        if isinstance(dim, bool):
            raise ValueError("shape dimensions must be positive integers")
        try:
            item = operator.index(dim)
        except TypeError:
            raise ValueError("shape dimensions must be positive integers") from None
        if item <= 0:
            raise ValueError("shape dimensions must be positive integers")
        dims.append(item)
    result = tuple(dims)
    if rank is not None and len(result) != rank:
        raise ValueError(f"layout requires rank {rank}, got rank {len(result)}")
    return result


def row_split_geometry(
    format: str | QuantFormat, shape: Sequence[int]
) -> RowSplitGeometry:
    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row_split_k128_v1 requires a grouped quantized format")
    n, k = _shape(shape, rank=2)
    k_pad = align_up(k, K_ALIGNMENT)
    groups_per_row = k_pad // spec.group_size
    # 2- and 8-bit codes pack whole; 4/5/6-bit codes keep a 4-bit base plane plus a high plane.
    base_bytes_per_group = (
        spec.group_size * spec.bits // 8 if spec.bits in (2, 8) else spec.group_size // 2
    )
    high_bytes_per_group = (
        0 if spec.bits in (2, 4, 8) else spec.group_size * (spec.bits - 4) // 8
    )
    base_row_bytes = groups_per_row * base_bytes_per_group
    high_row_bytes = groups_per_row * high_bytes_per_group
    scale_row_bytes = groups_per_row * 2
    base_bytes = n * base_row_bytes
    high_bytes = n * high_row_bytes
    scale_bytes = n * scale_row_bytes
    high_offset = align_up(base_bytes, PLANE_ALIGNMENT)
    scale_offset = high_offset + align_up(high_bytes, PLANE_ALIGNMENT)
    return RowSplitGeometry(
        n=n,
        k=k,
        k_pad=k_pad,
        groups_per_row=groups_per_row,
        base_bytes_per_group=base_bytes_per_group,
        high_bytes_per_group=high_bytes_per_group,
        base_row_bytes=base_row_bytes,
        high_row_bytes=high_row_bytes,
        scale_row_bytes=scale_row_bytes,
        base_offset=0,
        base_bytes=base_bytes,
        high_offset=high_offset,
        high_bytes=high_bytes,
        scale_offset=scale_offset,
        scale_bytes=scale_bytes,
        payload_bytes=scale_offset + scale_bytes,
    )


def block_scale_geometry(
    format: str | Nvfp4Format, shape: Sequence[int]
) -> BlockScaleGeometry:
    spec = _format(format)
    if not isinstance(spec, Nvfp4Format):
        raise ValueError("block_scale_k16_m128x4_v1 requires NVFP4")
    n, k = _shape(shape, rank=2)
    if n % 128 != 0 or k % 64 != 0:
        raise ValueError(
            "block_scale_k16_m128x4_v1 requires N divisible by 128 "
            "and K divisible by 64"
        )
    code_plane_bytes = n * k // 2
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = n * k // spec.group_size
    weight_divisor_offset = scale_plane_offset + scale_plane_bytes
    return BlockScaleGeometry(
        n=n,
        k=k,
        groups_per_row=k // spec.group_size,
        k_tiles=k // 64,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        weight_divisor_offset=weight_divisor_offset,
        payload_bytes=weight_divisor_offset + 4,
    )


def row_scale_geometry(
    format: str | Fp8RowFormat, shape: Sequence[int]
) -> RowScaleGeometry:
    spec = _format(format)
    if not isinstance(spec, Fp8RowFormat):
        raise ValueError("row_scale_v1 requires a row-scaled FP8 format")
    n, k = _shape(shape, rank=2)
    code_plane_bytes = n * k
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = n * 2
    return RowScaleGeometry(
        n=n,
        k=k,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        payload_bytes=scale_plane_offset + scale_plane_bytes,
    )


def _ggml_rows(
    format: str | GgmlBlockFormat, shape: Sequence[int], *, rank: int | None = None
) -> tuple[GgmlBlockFormat, int, int]:
    spec = _format(format)
    if not isinstance(spec, GgmlBlockFormat):
        raise ValueError("GGML block layouts require a GGML block format")
    dims = _shape(shape, rank=rank)
    if not dims or len(dims) > 16:
        raise ValueError("GGML block layouts support rank 1 through 16")
    k = dims[-1]
    if k % spec.block_elems:
        raise ValueError(
            f"{spec.name} requires K divisible by {spec.block_elems}, got K={k}"
        )
    return spec, prod(dims[:-1]), k


def ggml_blocks_geometry(
    format: str | GgmlBlockFormat, shape: Sequence[int]
) -> GgmlBlocksGeometry:
    """Rows of K/block_elems consecutive blocks; rows and leading axes are row-major."""
    spec, rows, k = _ggml_rows(format, shape)
    blocks_per_row = k // spec.block_elems
    row_bytes = blocks_per_row * spec.block_bytes
    return GgmlBlocksGeometry(rows, k, blocks_per_row, row_bytes, rows * row_bytes)


def ggml_expert_record_geometry(
    format: str | GgmlExpertRecordFormat, shape: Sequence[int]
) -> GgmlExpertRecordGeometry:
    """One record per expert of a routed bank ``[experts, hidden, intermediate]``.

    The record is the expert's gate matrix ``[intermediate, hidden]``, its up matrix of the same
    shape (both in ``format.gate_up``) and its down matrix ``[hidden, intermediate]`` (in
    ``format.down``), each starting on a 256-byte boundary. The stride is the record rounded
    up to 256 bytes, so records stay back to back when every part is a multiple of 256 bytes.
    """
    spec = _format(format)
    if not isinstance(spec, GgmlExpertRecordFormat):
        raise ValueError("ggml_expert_record_v1 requires a GGML expert record format")
    experts, hidden, intermediate = _shape(shape, rank=3)
    if hidden % spec.gate_up.block_elems or intermediate % spec.down.block_elems:
        raise ValueError(
            f"{spec.name} requires hidden divisible by {spec.gate_up.block_elems} and "
            f"intermediate by {spec.down.block_elems}, got {hidden} and {intermediate}"
        )
    gate_up_row_bytes = hidden // spec.gate_up.block_elems * spec.gate_up.block_bytes
    down_row_bytes = intermediate // spec.down.block_elems * spec.down.block_bytes
    gate_bytes = intermediate * gate_up_row_bytes
    up_offset = align_up(gate_bytes, PLANE_ALIGNMENT)
    down_offset = align_up(up_offset + gate_bytes, PLANE_ALIGNMENT)
    down_bytes = hidden * down_row_bytes
    record_bytes = down_offset + down_bytes
    record_stride = align_up(record_bytes, PLANE_ALIGNMENT)
    return GgmlExpertRecordGeometry(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        gate_up_row_bytes=gate_up_row_bytes,
        down_row_bytes=down_row_bytes,
        gate_bytes=gate_bytes,
        up_offset=up_offset,
        down_offset=down_offset,
        down_bytes=down_bytes,
        record_bytes=record_bytes,
        record_stride=record_stride,
        payload_bytes=experts * record_stride,
    )


def mxfp4_record_geometry(
    format: str | Mxfp4Format, shape: Sequence[int]
) -> Mxfp4RecordGeometry:
    """One record per expert of a gateless MXFP4 routed bank ``[experts, hidden, intermediate]``.

    Both K axes (hidden for up, intermediate for down) must be whole 32-value scale groups. The
    stride is the record rounded up to 256 bytes.
    """
    spec = _format(format)
    if not isinstance(spec, Mxfp4Format):
        raise ValueError("mxfp4_up_down_record_v1 requires MXFP4")
    experts, hidden, intermediate = _shape(shape, rank=3)
    if hidden % spec.group_size or intermediate % spec.group_size:
        raise ValueError(
            f"mxfp4_up_down_record_v1 requires hidden and intermediate divisible by "
            f"{spec.group_size}, got {hidden} and {intermediate}"
        )
    up_code_row_bytes = hidden // 2
    up_scale_row_bytes = hidden // spec.group_size
    down_code_row_bytes = intermediate // 2
    down_scale_row_bytes = intermediate // spec.group_size
    up_code_bytes = intermediate * up_code_row_bytes
    up_scale_offset = align_up(up_code_bytes, PLANE_ALIGNMENT)
    up_scale_bytes = intermediate * up_scale_row_bytes
    down_offset = align_up(up_scale_offset + up_scale_bytes, PLANE_ALIGNMENT)
    down_code_bytes = hidden * down_code_row_bytes
    down_scale_offset = align_up(down_offset + down_code_bytes, PLANE_ALIGNMENT)
    down_scale_bytes = hidden * down_scale_row_bytes
    record_bytes = down_scale_offset + down_scale_bytes
    record_stride = align_up(record_bytes, PLANE_ALIGNMENT)
    return Mxfp4RecordGeometry(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        up_code_row_bytes=up_code_row_bytes,
        up_scale_row_bytes=up_scale_row_bytes,
        down_code_row_bytes=down_code_row_bytes,
        down_scale_row_bytes=down_scale_row_bytes,
        up_code_bytes=up_code_bytes,
        up_scale_offset=up_scale_offset,
        up_scale_bytes=up_scale_bytes,
        down_offset=down_offset,
        down_code_bytes=down_code_bytes,
        down_scale_offset=down_scale_offset,
        down_scale_bytes=down_scale_bytes,
        record_bytes=record_bytes,
        record_stride=record_stride,
        payload_bytes=experts * record_stride,
    )


def encoded_size(
    layout: str | Layout,
    format: str | NumericFormat,
    shape: Sequence[int],
) -> int:
    layout_spec = _layout(layout)
    numeric_spec = _format(format)
    if numeric_spec.name not in layout_spec.formats:
        raise ValueError(
            f"layout {layout_spec.name!r} does not accept format {numeric_spec.name!r}"
        )
    if layout_spec is CONTIGUOUS_LE_V1:
        if not isinstance(numeric_spec, DirectFormat):
            raise ValueError("contiguous_le_v1 requires a direct format")
        dims = _shape(shape)
        if len(dims) > 16:
            raise ValueError("contiguous_le_v1 supports rank 0 through 16")
        return prod(dims) * numeric_spec.word_bytes
    if layout_spec is ROW_SPLIT_K128_V1:
        if not isinstance(numeric_spec, QuantFormat):
            raise ValueError("row_split_k128_v1 requires a grouped quantized format")
        return row_split_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is BLOCK_SCALE_K16_M128X4_V1:
        if not isinstance(numeric_spec, Nvfp4Format):
            raise ValueError("block_scale_k16_m128x4_v1 requires NVFP4")
        return block_scale_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is ROW_SCALE_V1:
        if not isinstance(numeric_spec, Fp8RowFormat):
            raise ValueError("row_scale_v1 requires a row-scaled FP8 format")
        return row_scale_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is GGML_BLOCKS_V1:
        return ggml_blocks_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is GGML_EXPERT_RECORD_V1:
        return ggml_expert_record_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is MXFP4_UP_DOWN_RECORD_V1:
        return mxfp4_record_geometry(numeric_spec, shape).payload_bytes
    raise ValueError(f"unsupported tensor layout: {layout_spec.name!r}")
