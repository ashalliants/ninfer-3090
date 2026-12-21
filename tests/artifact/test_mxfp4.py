"""The ``mxfp4`` format and its ``mxfp4_up_down_record_v1`` expert-bank layout."""

from __future__ import annotations

import math
from pathlib import Path
import struct

import numpy as np
import pytest

from tools.artifact import gen_mxfp4_fixture as fixture
from tools.artifact.codecs.mxfp4 import (
    decode_mxfp4,
    decode_mxfp4_records,
    pack_mxfp4_records,
    unpack_mxfp4_records,
)
from tools.artifact.formats import (
    MXFP4,
    MXFP4_MAX_SCALE_WORD,
    NUMERIC_FORMATS,
    decode_e2m1_word,
    decode_e8m0_word,
    get_format,
    valid_mxfp4_scale_word,
)
from tools.artifact.layouts import encoded_size, get_layout, mxfp4_record_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter

LAYOUT = "mxfp4_up_down_record_v1"
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def test_registered_identity():
    assert get_format("mxfp4") is MXFP4 and MXFP4.group_size == 32
    assert get_layout(LAYOUT).formats == frozenset({"mxfp4"}) and get_layout(LAYOUT).alignment == 256
    assert len(NUMERIC_FORMATS) == 62  # tensor-formats.md Section 1 counts them
    for other in ("nvfp4", "bf16", "ggml_q8_0"):
        with pytest.raises(ValueError):
            encoded_size(LAYOUT, other, (2, 64, 64))
    for layout in ("contiguous_le_v1", "block_scale_k16_m128x4_v1", "ggml_expert_record_v1"):
        with pytest.raises(ValueError):
            encoded_size(layout, "mxfp4", (2, 64, 64))


def test_scalar_words():
    for code in range(16):
        value = decode_e2m1_word(code)
        assert abs(value) == E2M1[code & 7] and math.copysign(1.0, value) == (-1.0 if code & 8 else 1.0)
    for s in range(255):
        assert decode_e8m0_word(s) == 2.0 ** (s - 127)
    assert math.isnan(decode_e8m0_word(255))
    assert [s for s in range(256) if valid_mxfp4_scale_word(s)] == list(range(MXFP4_MAX_SCALE_WORD + 1))
    assert MXFP4_MAX_SCALE_WORD == 252
    # 252 keeps every code finite in FP32; 253 overflows the code of magnitude 4.
    fp32_max = float(np.finfo(np.float32).max)
    assert 6.0 * 2.0**125 <= fp32_max < 4.0 * 2.0**126


@pytest.mark.parametrize("scale", [0, 1, 2, 23, 24, 100, 126, 127, 128, 200, 251, 252])
def test_every_code_in_both_nibbles_decodes_exactly(scale):
    # Row r's byte j holds code (2j + r) % 16 low and (2j + r + 1) % 16 high, so each row covers
    # all 16 codes in both positions; one 32-value group per row.
    rows, k = 2, 32
    codes = np.empty((rows, k // 2), dtype=np.uint8)
    for r in range(rows):
        for j in range(k // 2):
            codes[r, j] = ((2 * j + r) % 16) | (((2 * j + r + 1) % 16) << 4)
    scales = np.full((rows, 1), scale, dtype=np.uint8)
    values = decode_mxfp4(codes, scales, (rows, k))
    assert values.dtype == np.float32 and values.shape == (rows, k)
    for r in range(rows):
        for element in range(k):
            byte = int(codes[r, element // 2])
            code = byte & 0xF if element % 2 == 0 else byte >> 4
            want = decode_e2m1_word(code) * 2.0 ** (scale - 127)  # exact as a double
            got = float(values[r, element])
            assert got == want and math.copysign(1.0, got) == math.copysign(1.0, want), (r, element)
            assert _bits(got) == _bits(want)
    # The extremes: 2^-128 (the smallest nonzero, a subnormal) at scale 0, 6 * 2^125 at 252.
    if scale == 0:
        assert float(values[0, 1]) == 2.0**-128 and values[0, 0] == 0
    if scale == 252:
        assert np.abs(values).max() == 6.0 * 2.0**125


def test_even_element_is_the_low_nibble():
    # One byte 0x72: element 0 = code 2 (1.0), element 1 = code 7 (6.0), at scale 2^0.
    codes = np.zeros((1, 16), dtype=np.uint8)
    codes[0, 0] = 0x72
    values = decode_mxfp4(codes, np.array([[127]], dtype=np.uint8), (1, 32))
    assert values[0, :2].tolist() == [1.0, 6.0] and not values[0, 2:].any()


def test_each_group_uses_its_own_scale():
    codes = np.full((1, 32), 0x22, dtype=np.uint8)  # every element 1.0
    values = decode_mxfp4(codes, np.array([[127, 130]], dtype=np.uint8), (1, 64))
    assert (values[0, :32] == 1.0).all() and (values[0, 32:] == 8.0).all()


@pytest.mark.parametrize("bad", [253, 254, 255])
def test_unrepresentable_scales_are_refused(bad):
    codes = np.zeros((1, 16), dtype=np.uint8)
    with pytest.raises(ValueError, match="not admitted"):
        decode_mxfp4(codes, np.array([[bad]], dtype=np.uint8), (1, 32))
    up_c, up_s, down_c, down_s = fixture.planes()
    up_s = up_s.copy()
    up_s[1, 3, 1] = bad
    with pytest.raises(ValueError, match="not admitted"):
        pack_mxfp4_records(fixture.SHAPE, up_c, up_s, down_c, down_s)
    payload = pack_mxfp4_records(fixture.SHAPE, *fixture.planes()).reshape(-1)
    g = mxfp4_record_geometry("mxfp4", fixture.SHAPE)
    payload[g.record_stride + g.down_scale_offset] = bad
    with pytest.raises(ValueError, match="not admitted"):
        unpack_mxfp4_records(payload, fixture.SHAPE)


def test_bad_shapes_and_planes_are_refused():
    for shape in ((512, 768), (512, 768, 4096, 1), (512, 760, 4096), (512, 768, 4080), (0, 768, 4096)):
        with pytest.raises(ValueError):
            mxfp4_record_geometry("mxfp4", shape)
    with pytest.raises(ValueError):
        mxfp4_record_geometry("nvfp4", (2, 64, 64))
    with pytest.raises(ValueError, match="divisible by 32"):
        decode_mxfp4(np.zeros((1, 8), np.uint8), np.zeros((1, 0), np.uint8), (1, 16))
    with pytest.raises(TypeError):
        decode_mxfp4(np.zeros((1, 16), np.int8), np.zeros((1, 1), np.uint8), (1, 32))
    with pytest.raises(TypeError):
        decode_mxfp4(np.zeros((1, 15), np.uint8), np.zeros((1, 1), np.uint8), (1, 32))
    up_c, up_s, down_c, down_s = fixture.planes()
    with pytest.raises(TypeError):  # up and down swapped
        pack_mxfp4_records(fixture.SHAPE, down_c, down_s, up_c, up_s)


def test_nemochonk_record_geometry():
    # NemoChonk-Nano-95B-A7B: 512 experts, latent 768, intermediate 4096, no gate.
    shape = (512, 768, 4096)
    g = mxfp4_record_geometry("mxfp4", shape)
    assert (g.up_code_row_bytes, g.up_scale_row_bytes) == (384, 24)  # the checkpoint's w1 [4096, 384] / [4096, 24]
    assert (g.down_code_row_bytes, g.down_scale_row_bytes) == (2048, 128)  # w2 [768, 2048] / [768, 128]
    assert (g.up_code_bytes, g.up_scale_offset, g.up_scale_bytes) == (1_572_864, 1_572_864, 98_304)
    assert (g.down_offset, g.down_code_bytes) == (1_671_168, 1_572_864)
    assert (g.down_scale_offset, g.down_scale_bytes) == (3_244_032, 98_304)
    assert g.record_bytes == g.record_stride == 3_342_336  # no padding
    assert g.record_stride * 8 == 768 * 4096 * 2 * 4.25  # 4.25 bits per weight
    assert encoded_size(LAYOUT, "mxfp4", shape) == g.payload_bytes == 512 * 3_342_336


def test_small_record_geometry_pads_parts():
    g = mxfp4_record_geometry("mxfp4", fixture.SHAPE)
    assert [part[1:] for part in g.parts()] == [(0, 32, 32), (1024, 32, 2), (1280, 64, 16), (2304, 64, 1)]
    assert (g.record_bytes, g.record_stride, g.payload_bytes) == (2368, 2560, 5120)


def _fixture_files():
    stem = fixture.FIXTURES / fixture.STEM
    return stem.with_suffix(".bin").read_bytes(), np.fromfile(stem.with_suffix(".f32"), dtype="<u4")


def test_fixture_is_current_and_covers_every_code_and_scale():
    payload, expected = _fixture_files()
    up_c, up_s, down_c, down_s = fixture.planes()
    assert payload == pack_mxfp4_records(fixture.SHAPE, up_c, up_s, down_c, down_s).tobytes()
    for codes in (up_c, down_c):
        assert set(np.unique(codes)) == set(range(256))
    assert set(np.unique(np.concatenate((up_s.ravel(), down_s.ravel())))) == set(range(253))
    # The committed values are the scalar rule's, independently of the vectorized codec.
    words = []
    for e in range(fixture.SHAPE[0]):
        for codes, scales in ((up_c[e], up_s[e]), (down_c[e], down_s[e])):
            words += [_bits(v) for v in fixture.scalar_values(codes, scales)]
    assert expected.tolist() == words
    assert (expected == 0x80000000).any() and (expected == 0).any()


def test_codec_matches_fixture_bit_for_bit():
    payload, expected = _fixture_files()
    up, down = decode_mxfp4_records(payload, fixture.SHAPE)
    got = np.concatenate([np.concatenate((up[e].ravel(), down[e].ravel())) for e in range(fixture.SHAPE[0])])
    assert np.array_equal(got.view("<u4"), expected)


def test_records_invert_exactly_with_zero_gaps():
    planes = fixture.planes()
    payload = pack_mxfp4_records(fixture.SHAPE, *planes)
    assert payload.shape == (2, 2560)
    for got, want in zip(unpack_mxfp4_records(payload.reshape(-1), fixture.SHAPE), planes):
        assert np.array_equal(got, want)
    # One expert at a time, without the leading axis, packs to the same record.
    one = pack_mxfp4_records(fixture.SHAPE, *(p[1] for p in planes))
    assert np.array_equal(one[0], payload[1])
    g = mxfp4_record_geometry("mxfp4", fixture.SHAPE)
    for gap in (g.up_scale_offset + g.up_scale_bytes, g.record_bytes):
        broken = payload.copy().reshape(-1)
        broken[gap] = 1
        with pytest.raises(ValueError, match="gaps"):
            unpack_mxfp4_records(broken, fixture.SHAPE)
    with pytest.raises(ValueError, match="bytes"):
        unpack_mxfp4_records(payload.reshape(-1)[:-1], fixture.SHAPE)


def test_writer_reader_round_trip(tmp_path: Path):
    planes = fixture.planes()
    payload = pack_mxfp4_records(fixture.SHAPE, *planes).tobytes()
    path = tmp_path / "bank.ninfer"
    with ArtifactWriter(
        path,
        [TensorSpec("experts", fixture.SHAPE, "mxfp4", LAYOUT)],
        components={"text": {"config": {}}},
        bindings={"experts": {"object": "experts"}},
    ) as writer:
        writer.write_object("experts", payload)
    with Artifact.open(path) as reader:
        obj = reader.object("experts")
        assert (obj.format, obj.layout, tuple(obj.shape), obj.bytes) == ("mxfp4", LAYOUT, fixture.SHAPE, 5120)
        assert obj.offset % 256 == 0
        stored = reader.read_object("experts")
    assert stored == payload
    for got, want in zip(unpack_mxfp4_records(stored, fixture.SHAPE), planes):
        assert np.array_equal(got, want)
    with pytest.raises(ValueError):
        with ArtifactWriter(
            tmp_path / "short.ninfer",
            [TensorSpec("experts", fixture.SHAPE, "mxfp4", LAYOUT)],
            components={"text": {"config": {}}},
            bindings={"experts": {"object": "experts"}},
        ) as writer:
            writer.write_object("experts", payload[:-256])
