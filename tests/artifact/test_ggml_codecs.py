"""GGML block formats: exact decoders against ggml b11316, and the two GGML layouts."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools.artifact.codecs.ggml_blocks import (
    decode_blocks,
    decode_ggml_blocks,
    pack_expert_records,
    unpack_expert_records,
)
from tools.artifact.formats import GGML_BLOCK_FORMATS, GGML_RECORD_FORMATS, get_format
from tools.artifact.layouts import (
    encoded_size,
    ggml_blocks_geometry,
    ggml_expert_record_geometry,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ggml"
FORMATS = sorted(GGML_BLOCK_FORMATS)
ORACLE = os.environ.get("NINFER_GGML_BASE_DLL")


def _fixture(name: str):
    spec = get_format(name)
    blocks = np.fromfile(FIXTURES / f"{name}.blocks", dtype=np.uint8)
    expected = np.fromfile(FIXTURES / f"{name}.f32", dtype="<u4")
    count = blocks.size // spec.block_bytes
    assert blocks.size == count * spec.block_bytes and expected.size == count * spec.block_elems
    return blocks.reshape(count, spec.block_bytes), expected.reshape(count, spec.block_elems)


@pytest.mark.parametrize("name", FORMATS)
def test_decoder_matches_ggml_reference_bit_for_bit(name):
    blocks, expected = _fixture(name)
    spec = get_format(name)
    assert blocks.shape[1] == spec.block_bytes and expected.shape[1] == spec.block_elems
    decoded = decode_blocks(name, blocks).view(np.uint32).reshape(expected.shape)
    mismatch = np.argwhere(decoded != expected)
    assert mismatch.size == 0, f"first mismatch at block/element {mismatch[0].tolist()}"


FINITE_SCALE_FORMATS = {"ggml_nvfp4"}


@pytest.mark.parametrize("name", FORMATS)
def test_fixture_stays_small_and_covers_special_scales(name):
    stem = FIXTURES / name
    assert stem.with_suffix(".blocks").stat().st_size + stem.with_suffix(".f32").stat().st_size <= 80_000
    _, expected = _fixture(name)
    values = expected.view(np.float32)
    assert ((expected == 0x80000000).any() and (expected == 0).any())
    if name in FINITE_SCALE_FORMATS:
        # UE4M3 scales are finite by construction (ggml decodes 0x7F as 0): every scale byte occurs instead.
        blocks, _ = _fixture(name)
        assert np.isfinite(values).all() and set(np.unique(blocks[:, 0:4])) == set(range(256))
        return
    # Signed zeros, infinities and NaNs from the special binary16 scales reach the output.
    assert np.isnan(values).any() and np.isinf(values).any()


def _iq2_xxs_fields(blocks):
    q = blocks[:, 2:66].reshape(-1, 8, 8).astype(np.uint32)
    aux = q[..., 4] | q[..., 5] << 8 | q[..., 6] << 16 | q[..., 7] << 24
    signs = np.stack([(aux >> (7 * l)) & 127 for l in range(4)], axis=-1)
    return q[..., :4], signs


def test_fixtures_cover_every_grid_index_and_sign_pattern():
    blocks, _ = _fixture("ggml_iq2_xxs")
    grid, signs = _iq2_xxs_fields(blocks)
    assert set(np.unique(grid)) == set(range(256))
    assert set(np.unique(signs)) == set(range(128))

    blocks, _ = _fixture("ggml_iq2_s")
    qs = blocks[:, 2:34].reshape(-1, 8, 4).astype(np.int32)
    qh = blocks[:, 66:74].astype(np.int32)
    index = qs | ((qh[:, :, None] << (8 - 2 * np.arange(4))) & 0x300)
    assert set(np.unique(index)) == set(range(1024))
    assert set(np.unique(blocks[:, 34:66])) == set(range(256))

    blocks, _ = _fixture("ggml_iq3_s")
    qs = blocks[:, 2:66].reshape(-1, 8, 8).astype(np.int32)
    qh = blocks[:, 66:74].astype(np.int32)
    index = qs | (((qh[:, :, None] >> np.arange(8)) & 1) << 8)
    assert set(np.unique(index)) == set(range(512))

    blocks, _ = _fixture("ggml_iq1_m")
    qs = blocks[:, 0:32].reshape(-1, 8, 4).astype(np.int32)
    qh = blocks[:, 32:48].reshape(-1, 8, 2).astype(np.int32)
    high = np.stack((qh[..., 0] & 7, qh[..., 0] >> 4 & 7, qh[..., 1] & 7, qh[..., 1] >> 4 & 7), -1)
    assert set(np.unique(qs | high << 8)) == set(range(2048))
    assert {0, 0x08, 0x80, 0x88} == set(np.unique(qh & 0x88))
    words = blocks[:, 48:56].reshape(-1, 4, 2).astype(np.int32)
    words = words[..., 0] | words[..., 1] << 8
    fields = np.stack([(words >> (3 * f)) & 7 for f in range(4)], -1)
    assert set(np.unique(fields)) == set(range(8))

    blocks, _ = _fixture("ggml_iq2_xs")
    qs = blocks[:, 2:66].reshape(-1, 32, 2).astype(np.int32)
    qs = qs[..., 0] | qs[..., 1] << 8
    assert set(np.unique(qs & 511)) == set(range(512))
    assert set(np.unique(qs >> 9)) == set(range(128))
    scales = blocks[:, 66:74]
    assert set(np.unique(scales & 0xF)) == set(np.unique(scales >> 4)) == set(range(16))

    blocks, _ = _fixture("ggml_iq3_xxs")
    assert set(np.unique(blocks[:, 2:66])) == set(range(256))
    aux = blocks[:, 66:98].reshape(-1, 8, 4).astype(np.uint32)
    aux = aux[..., 0] | aux[..., 1] << 8 | aux[..., 2] << 16 | aux[..., 3] << 24
    signs = np.stack([(aux >> (7 * l)) & 127 for l in range(4)], axis=-1)
    assert set(np.unique(signs)) == set(range(128))
    assert set(np.unique(aux >> 28)) == set(range(16))

    blocks, _ = _fixture("ggml_iq4_xs")
    scales_h = blocks[:, 2].astype(np.int32) | blocks[:, 3].astype(np.int32) << 8
    ib = np.arange(8)
    low = (blocks[:, 4 + ib // 2] >> (4 * (ib % 2))) & 0xF
    ls = low | (((scales_h[:, None] >> (2 * ib)) & 3) << 4)
    assert set(np.unique(ls)) == set(range(64))

    blocks, _ = _fixture("ggml_q6_k")
    scales = blocks[:, 192:208].view(np.int8)
    assert scales.min() == -128 and scales.max() == 127

    for name in ("ggml_q4_k", "ggml_q5_k"):
        blocks, _ = _fixture(name)
        q = blocks[:, 4:16].astype(np.int32)  # get_scale_min_k4's 12 packed bytes
        sc = np.concatenate((q[:, 0:4] & 63, (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)), 1)
        m = np.concatenate((q[:, 4:8] & 63, (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)), 1)
        for j in range(8):  # every 6-bit scale and min in every sub-block
            assert set(np.unique(sc[:, j])) == set(np.unique(m[:, j])) == set(range(64))
        d = blocks[:, 0].astype(np.uint16) | blocks[:, 1].astype(np.uint16) << 8
        dmin = blocks[:, 2].astype(np.uint16) | blocks[:, 3].astype(np.uint16) << 8
        special = {0x0000, 0x8000, 0x0001, 0x03FF, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0xFE01}
        assert special <= set(d.tolist()) and special <= set(dmin.tolist())


@pytest.mark.skipif(not ORACLE, reason="set NINFER_GGML_BASE_DLL to ggml-base of llama.cpp b11316")
@pytest.mark.parametrize("name", FORMATS)
def test_decoder_matches_live_oracle_on_random_blocks(name):
    from tools.artifact.gen_ggml_fixtures import Oracle

    oracle = Oracle(ORACLE)
    spec = get_format(name)
    assert oracle.geometry(spec) == (spec.block_elems, spec.block_bytes)
    rng = np.random.default_rng(int.from_bytes(name.encode(), "little") % 2**32)
    blocks = rng.integers(0, 256, size=(100_000, spec.block_bytes), dtype=np.uint8)
    expected = oracle.decode(spec, blocks)
    decoded = decode_blocks(name, blocks).view(np.uint32).reshape(expected.shape)
    assert np.array_equal(decoded, expected)


def test_block_geometry_and_rejections():
    assert ggml_blocks_geometry("ggml_iq2_s", (512, 640, 2560)).payload_bytes == 268_697_600
    assert ggml_blocks_geometry("ggml_q2_0", (512, 2560, 640)).row_bytes == 180
    assert encoded_size("ggml_blocks_v1", "ggml_iq4_xs", (248_320, 2560)) == 337_715_200
    assert encoded_size("ggml_blocks_v1", "ggml_q8_0", (64,)) == 68
    for name, geometry in (
        ("ggml_iq2_xs", (17, 256, 74)),
        ("ggml_iq3_xxs", (18, 256, 98)),
        ("ggml_q4_k", (12, 256, 144)),
        ("ggml_q5_k", (13, 256, 176)),
    ):
        spec = get_format(name)
        assert (spec.ggml_type, spec.block_elems, spec.block_bytes) == geometry
    # The IQ3 packs' gate/up banks [512, 640, 2560]: ten blocks of 74 and 98 bytes per row.
    assert ggml_blocks_geometry("ggml_iq2_xs", (512, 640, 2560)).payload_bytes == 242_483_200
    assert ggml_blocks_geometry("ggml_iq3_xxs", (512, 640, 2560)).row_bytes == 980
    assert encoded_size("ggml_blocks_v1", "ggml_iq3_xxs", (512, 640, 2560)) == 321_126_400
    # The IQ3 packs' dense K-quants: GDN qkv [10240, 2560] and the Q5_K output head [248320, 2560].
    assert ggml_blocks_geometry("ggml_q4_k", (10240, 2560)).row_bytes == 1440
    assert encoded_size("ggml_blocks_v1", "ggml_q5_k", (248_320, 2560)) == 437_043_200
    with pytest.raises(ValueError, match="divisible by 256"):
        encoded_size("ggml_blocks_v1", "ggml_iq1_m", (4, 640))
    with pytest.raises(ValueError, match="does not accept"):
        encoded_size("row_split_k128_v1", "ggml_q8_0", (4, 64))
    with pytest.raises(ValueError, match="does not accept format 'bf16'"):
        encoded_size("ggml_blocks_v1", "bf16", (4, 64))
    with pytest.raises(ValueError, match="GGML block format"):
        ggml_blocks_geometry("bf16", (4, 64))
    with pytest.raises(ValueError, match="whole number"):
        decode_blocks("ggml_q2_0", bytes(17))
    with pytest.raises(ValueError, match="expected 36"):
        decode_ggml_blocks(bytes(34), "ggml_q2_0", (2, 64))


def test_expert_record_geometry_at_the_real_shapes():
    # Qwen3.8-Flash-Next banks [512 experts, hidden 2560, intermediate 640]: parts of 256 B
    # multiples, so the records are back to back (spec section 2.1 byte counts per expert).
    shape = (512, 2560, 640)
    expected = {
        "ggml_rec_iq2_s_q2_0": (524_800, 1_510_400),
        "ggml_rec_iq2_xxs_q2_0": (422_400, 1_305_600),
        "ggml_rec_iq1_m_q2_0": (358_400, 1_177_600),
        # The MTP drafter's bank: 707,788,800 B, Strata's mtp-q2_0.gguf expert bytes.
        "ggml_rec_q2_0_q2_0": (460_800, 1_382_400),
        # The further pairs of the GSQ-RCO IQ3_XXS and IQ3_S packs (IQ4_NL down rows: 360 B).
        "ggml_rec_iq2_xs_q2_0": (473_600, 1_408_000),
        "ggml_rec_iq2_xs_iq4_nl": (473_600, 1_868_800),
        "ggml_rec_iq2_xxs_iq4_nl": (422_400, 1_766_400),
        "ggml_rec_iq2_s_iq4_nl": (524_800, 1_971_200),
        "ggml_rec_iq3_xxs_q2_0": (627_200, 1_715_200),
        "ggml_rec_iq3_xxs_iq4_nl": (627_200, 2_176_000),
        "ggml_rec_iq3_s_q2_0": (704_000, 1_868_800),
        "ggml_rec_iq3_s_iq4_nl": (704_000, 2_329_600),
        "ggml_rec_iq4_xs_iq4_nl": (870_400, 2_662_400),
    }
    # The V4.1-Flash pairs have K-quant downs and need other shapes: see the next test.
    assert set(expected) <= set(GGML_RECORD_FORMATS)
    for name, (gate_bytes, record_bytes) in expected.items():
        g = ggml_expert_record_geometry(name, shape)
        assert (g.gate_bytes, g.up_offset, g.down_offset) == (
            gate_bytes, gate_bytes, 2 * gate_bytes
        )
        down = (921_600, 360) if name.endswith("_iq4_nl") else (460_800, 180)
        assert (g.down_bytes, g.down_row_bytes) == down
        assert g.record_bytes == g.record_stride == record_bytes
        assert encoded_size("ggml_expert_record_v1", name, shape) == 512 * record_bytes
    # 34 IQ2_S, 11 IQ2_XXS and 3 IQ1_M layers hold exactly the GGUF's routed-expert bytes: its
    # IQ2_S, IQ2_XXS, IQ1_M and Q2_0 totals less five 2560 x 640 Q2_0 shared-expert downs.
    total = 512 * (34 * 1_510_400 + 11 * 1_305_600 + 3 * 1_177_600)
    assert total == 35_454_976_000
    assert total == 18_271_436_800 + 4_757_913_600 + 1_101_004_800 + 11_326_924_800 - 5 * 460_800
    for shape, message in (
        ((512, 640), "rank 3"),
        ((4, 2560, 96), "intermediate by 64"),
        ((4, 640, 640), "hidden divisible by 256"),
    ):
        with pytest.raises(ValueError, match=message):
            ggml_expert_record_geometry("ggml_rec_iq2_s_q2_0", shape)
    with pytest.raises(ValueError, match="does not accept"):
        encoded_size("ggml_blocks_v1", "ggml_rec_iq2_s_q2_0", (4, 2560, 640))
    with pytest.raises(ValueError, match="does not accept"):
        encoded_size("ggml_expert_record_v1", "ggml_iq2_s", (4, 2560, 640))


def test_expert_records_invert_exactly_with_zero_gaps():
    # IQ2_XXS rows of 66 B: 64 gate rows are 4224 B, so up starts at 4352 and down at 8704,
    # and the record (8704 + 256 rows of one 18 B Q2_0 block) is padded to 13,312 B.
    name, shape = "ggml_rec_iq2_xxs_q2_0", (3, 256, 64)
    g = ggml_expert_record_geometry(name, shape)
    assert (g.gate_bytes, g.up_offset, g.down_offset) == (4224, 4352, 8704)
    assert (g.record_bytes, g.record_stride) == (8704 + 256 * 18, 13_312)
    rng = np.random.default_rng(5)
    gate = rng.integers(0, 256, size=(3, 64, 66), dtype=np.uint8)
    up = rng.integers(0, 256, size=(3, 64, 66), dtype=np.uint8)
    down = rng.integers(0, 256, size=(3, 256, 18), dtype=np.uint8)
    records = pack_expert_records(name, shape, gate, up, down)
    assert records.shape == (3, g.record_stride)
    assert records[1, : g.gate_bytes].tobytes() == gate[1].tobytes()
    assert records[2, g.up_offset : g.up_offset + g.gate_bytes].tobytes() == up[2].tobytes()
    assert records[0, g.down_offset :].tobytes() == down[0].tobytes()
    assert not records[:, g.gate_bytes : g.up_offset].any()
    unpacked = unpack_expert_records(records.tobytes(), name, shape)
    for a, b in zip(unpacked, (gate, up, down)):
        assert np.array_equal(a, b)
    dirty = records.copy()
    dirty[2, g.up_offset - 1] = 1
    with pytest.raises(ValueError, match="gaps between parts must be zero"):
        unpack_expert_records(dirty.tobytes(), name, shape)
    with pytest.raises(TypeError, match="down rows"):
        pack_expert_records(name, shape, gate, up, down[:, :-1])
    with pytest.raises(ValueError, match="expected"):
        unpack_expert_records(records.tobytes()[:-1], name, shape)


def test_expert_records_with_iq4_nl_down_invert_exactly():
    # IQ3_S rows of 110 B and IQ4_NL down rows of two 18 B blocks (K = 64): 64 gate rows are
    # 7040 B, so up starts at 7168 and down at 14,336, and the record (14,336 + 256 rows of 36 B)
    # is 23,552 B, a multiple of 256.
    name, shape = "ggml_rec_iq3_s_iq4_nl", (2, 256, 64)
    g = ggml_expert_record_geometry(name, shape)
    assert (g.gate_bytes, g.up_offset, g.down_offset) == (7040, 7168, 14_336)
    assert (g.down_row_bytes, g.record_bytes, g.record_stride) == (36, 23_552, 23_552)
    rng = np.random.default_rng(6)
    gate = rng.integers(0, 256, size=(2, 64, 110), dtype=np.uint8)
    up = rng.integers(0, 256, size=(2, 64, 110), dtype=np.uint8)
    down = rng.integers(0, 256, size=(2, 256, 36), dtype=np.uint8)
    records = pack_expert_records(name, shape, gate, up, down)
    assert records[1, g.down_offset :].tobytes() == down[1].tobytes()
    unpacked = unpack_expert_records(records.tobytes(), name, shape)
    for a, b in zip(unpacked, (gate, up, down)):
        assert np.array_equal(a, b)


def test_v41_flash_expert_records_at_the_real_shapes():
    # V4.1-Flash banks [384 experts, hidden 5120, intermediate 2304]. Down rows are K-quant blocks
    # here (2304 = 9 x 256), so a part is rows x (K / 256) x block bytes: IQ1_M 56, IQ2_XXS 66, IQ2_XS 74.
    shape = (384, 5120, 2304)
    block = {"iq1_m": 56, "iq2_xxs": 66, "iq2_xs": 74}
    pairs = [
        ("iq1_m", "iq1_m"), ("iq2_xxs", "iq1_m"), ("iq2_xxs", "iq2_xxs"), ("iq2_xs", "iq1_m"),
        ("iq2_xxs", "iq2_xs"), ("iq1_m", "iq2_xxs"), ("iq2_xs", "iq2_xxs"), ("iq2_xs", "iq2_xs"),
    ]
    assert {f"ggml_rec_{a}_{b}" for a, b in pairs} <= set(GGML_RECORD_FORMATS)
    # The earlier thirteen are tested above, Inkling-2's NVFP4 record below, and Qwen4-35B-A3B's Q8_0 record in
    # test_q8_0_expert_record_at_the_qwen4_shape.
    # + the four UD-Q4_K_XL K-quant records and the ten of the other Unsloth mixes (test_k_quant_expert_records_...)
    assert len(GGML_RECORD_FORMATS) == 13 + len(pairs) + 2 + 4 + 10
    for gate_up, down in pairs:
        name = f"ggml_rec_{gate_up}_{down}"
        g = ggml_expert_record_geometry(name, shape)
        gate_bytes = 2304 * (5120 // 256) * block[gate_up]
        down_bytes = 5120 * (2304 // 256) * block[down]
        assert (g.gate_bytes, g.down_bytes) == (gate_bytes, down_bytes), name
        assert (g.down_row_bytes, g.up_offset) == ((2304 // 256) * block[down], gate_bytes), name
        assert g.record_bytes == 2 * gate_bytes + down_bytes and g.record_stride % 256 == 0, name
        assert encoded_size("ggml_expert_record_v1", name, shape) == 384 * g.record_stride, name
    # The published layer-0 expert of the IQ2_XXS build (IQ1_M everywhere) is 7.74 MB, the smallest.
    assert ggml_expert_record_geometry("ggml_rec_iq1_m_iq1_m", shape).record_bytes == 7_741_440


def test_inkling2_nvfp4_expert_records_at_the_real_shapes():
    # Inkling-2-Mini banks [128 experts, hidden 2304, intermediate 1152], NVFP4 (64 values in 36 bytes) in both
    # parts: a part is rows x (K / 64) x 36.
    shape = (128, 2304, 1152)
    g = ggml_expert_record_geometry("ggml_rec_nvfp4_nvfp4", shape)
    assert (g.gate_bytes, g.down_bytes) == (1152 * 36 * 36, 2304 * 18 * 36) == (1_492_992, 1_492_992)
    assert (g.down_row_bytes, g.up_offset) == (18 * 36, 1_492_992)
    assert g.record_bytes == g.record_stride == 4_478_976  # already a multiple of 256
    assert encoded_size("ggml_expert_record_v1", "ggml_rec_nvfp4_nvfp4", shape) == 128 * 4_478_976


def test_q8_0_expert_record_at_the_qwen4_shape():
    # Qwen4-35B-A3B's Q8_0 GGUF: [256 experts, hidden 2048, intermediate 512], gate/up rows of 2048 values
    # (64 blocks of 34 bytes) and down rows of 512 (16 blocks). Every part and the record are 1,114,112 bytes.
    from tools.artifact.formats import GGML_REC_Q8_0_Q8_0, ggml_record_format
    from tools.artifact.layouts import ggml_expert_record_geometry

    assert ggml_record_format("ggml_q8_0", "ggml_q8_0") is GGML_REC_Q8_0_Q8_0
    g = ggml_expert_record_geometry(GGML_REC_Q8_0_Q8_0.name, (256, 2048, 512))
    parts = list(g.parts())
    assert [p[3] for p in parts] == [2176, 2176, 544]
    assert g.record_stride == 3 * 1_114_112


@pytest.mark.parametrize(
    "gate_up, down",
    [
        # UD-Q4_K_XL
        ("q4_k", "q5_k"), ("q5_k", "q6_k"), ("q4_k", "q6_k"), ("q5_k", "q5_k"),
        # the other Unsloth mixes (UD-IQ2_S to UD-Q6_K_XL) and their NextN drafters (Q4_K and Q6_K throughout)
        ("iq2_s", "iq3_xxs"), ("iq2_s", "iq3_s"), ("iq3_xxs", "iq3_s"), ("iq3_xxs", "iq4_xs"), ("iq3_s", "iq4_xs"),
        ("iq3_s", "q4_k"), ("iq4_xs", "q4_k"), ("q4_k", "q4_k"), ("iq4_xs", "q5_k"), ("q6_k", "q6_k"),
    ],
)
def test_k_quant_expert_records_at_the_qwen4_shape(gate_up, down):
    # Unsloth's Qwen4-35B-A3B mixes: [256 experts, hidden 2048, intermediate 512]. Every type here has 256-value blocks,
    # so a gate/up row is 8 blocks and a down row 2; Q4_K 144 bytes, Q5_K 176, Q6_K 210, IQ2_S 82, IQ3_XXS 98, IQ3_S 110,
    # IQ4_XS 136 (a Q6_K down row is 420 bytes and an IQ3_XXS one 196, not multiples of 16, which the kernels read
    # with 2-byte loads).
    from tools.artifact.formats import ggml_record_format
    from tools.artifact.layouts import ggml_expert_record_geometry

    block = {"q4_k": 144, "q5_k": 176, "q6_k": 210, "iq2_s": 82, "iq3_xxs": 98, "iq3_s": 110, "iq4_xs": 136}
    record = ggml_record_format(f"ggml_{gate_up}", f"ggml_{down}")
    assert record.name == f"ggml_rec_{gate_up}_{down}"
    shape = (256, 2048, 512)
    g = ggml_expert_record_geometry(record.name, shape)
    gate_bytes, down_bytes = 512 * 8 * block[gate_up], 2048 * 2 * block[down]
    assert (g.gate_up_row_bytes, g.down_row_bytes) == (8 * block[gate_up], 2 * block[down])
    assert (g.gate_bytes, g.down_bytes) == (gate_bytes, down_bytes)
    assert g.up_offset % 256 == 0 and g.down_offset % 256 == 0 and g.record_stride % 256 == 0
    rng = np.random.default_rng(7)
    gate = rng.integers(0, 256, size=(2, 512, g.gate_up_row_bytes), dtype=np.uint8)
    up = rng.integers(0, 256, size=(2, 512, g.gate_up_row_bytes), dtype=np.uint8)
    dn = rng.integers(0, 256, size=(2, 2048, g.down_row_bytes), dtype=np.uint8)
    records = pack_expert_records(record.name, (2, 2048, 512), gate, up, dn)
    for a, b in zip(unpack_expert_records(records.tobytes(), record.name, (2, 2048, 512)), (gate, up, dn)):
        assert np.array_equal(a, b)
