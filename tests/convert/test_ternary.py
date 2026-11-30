from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from tools.artifact.codecs.row_split import decode_row_split_codes, encode_row_split
from tools.convert import ternary
from tools.convert.sources.gguf_ternary import (
    TYPE_F32,
    TYPE_PQ2_0,
    TYPE_Q4_0,
    GGUFFile,
    decode_q4_0,
    encode_pq2_0,
    encode_q4_0,
    write_gguf,
)


def _pq2_0_file(tmp_path, rows: int, columns: int, seed: int):
    generator = np.random.default_rng(seed)
    values = generator.integers(-1, 2, size=(rows, columns // 128, 128)).astype(np.int8)
    scales = generator.uniform(0.004, 0.03, size=(rows, columns // 128)).astype(
        np.float16
    )
    blocks = encode_pq2_0(values, scales)
    path = tmp_path / "sample.gguf"
    write_gguf(
        path,
        {"general.architecture": "qwen35"},
        [("w", (rows, columns), TYPE_PQ2_0, blocks.tobytes())],
    )
    return path, values, scales


def test_ternary_source_passes_codes_through_and_decodes_exact_values(tmp_path):
    path, values, scales = _pq2_0_file(tmp_path, 12, 256, 3)
    with GGUFFile(path) as gguf:
        source = ternary.ternary_source(gguf, "w", (12, 256), ternary.rows())
        words = source.read_encoded(2, 7)
        assert words.format == "t2_g128_fp16"
        assert torch.equal(words.codes, torch.from_numpy(values[2:7]))
        assert torch.equal(words.scales, torch.from_numpy(scales[2:7]))
        expected = (
            values[2:7].astype(np.float32) * scales[2:7].astype(np.float32)[:, :, None]
        )
        assert torch.equal(
            source.rows(2, 7), torch.from_numpy(expected.reshape(5, 256))
        )
        payload = encode_row_split(words.codes, words.scales, "t2_g128_fp16", (5, 256))
        decoded_scales, decoded_codes = decode_row_split_codes(
            payload, "t2_g128_fp16", (5, 256)
        )
        assert torch.equal(decoded_codes, words.codes)
        assert torch.equal(decoded_scales, words.scales)


def test_selected_rows_follow_the_row_map(tmp_path):
    path, values, _ = _pq2_0_file(tmp_path, 16, 128, 5)
    order = np.array([9, 3, 12, 3], dtype=np.int64)
    with GGUFFile(path) as gguf:
        source = ternary.ternary_source(gguf, "w", (4, 128), lambda b, e: order[b:e])
        assert torch.equal(
            source.read_encoded(0, 4).codes, torch.from_numpy(values[order])
        )
        assert torch.equal(
            source.read_encoded(1, 3).codes, torch.from_numpy(values[order[1:3]])
        )


def test_grouped_value_heads_pair_with_their_key_head():
    permutation = ternary.tiled_to_grouped_permutation()
    assert sorted(permutation.tolist()) == list(range(48))
    for head in range(48):
        tiled = permutation[head]
        assert tiled % 16 == head // 3 and tiled // 16 == head % 3
    tiled = np.arange(48 * 2).reshape(96, 1)
    grouped = ternary.untile(tiled, 2)
    assert grouped[2:4, 0].tolist() == [32, 33]
    rows = ternary.untiled_rows(4096)(128, 130)
    assert rows.tolist() == [4096 + 16 * 128, 4096 + 16 * 128 + 1]


def test_query_and_gate_rows_split_each_interleaved_head():
    query = ternary.attention_rows(False)(250, 260)
    gate = ternary.attention_rows(True)(0, 3)
    assert query.tolist() == [250, 251, 252, 253, 254, 255, 512, 513, 514, 515]
    assert gate.tolist() == [256, 257, 258]


def test_sign_auxiliary_is_a_bf16_vector():
    signs = torch.tensor([1.0, -1.0] * 512)
    value = ternary.sign_auxiliary(signs)
    assert value.format == "bf16" and value.shape == (1024,)
    words = np.frombuffer(value.data, dtype="<u2")
    assert words[0] == 0x3F80 and words[1] == 0xBF80


def test_sign_metadata_must_be_exact_integers_before_any_cast():
    gguf = types.SimpleNamespace(path="x.gguf")
    assert ternary._exact_integers(gguf, "k", [1, -1]).tolist() == [1, -1]
    assert ternary._exact_integers(gguf, "k", [1.0, -1.0]).tolist() == [1, -1]
    int64_max = np.iinfo(np.int64).max
    exact = ternary._exact_integers(gguf, "k", np.array([int64_max], dtype=np.uint64))
    assert exact.tolist() == [int64_max]
    assert ternary._exact_integers(gguf, "k", np.array([-1, 1], dtype=np.int8)).tolist() == [-1, 1]
    for bad in (
        np.array([2**64 - 1], dtype=np.uint64),
        np.array([int64_max + 1], dtype=np.uint64),
        np.array([1, 2**63 + 1], dtype=np.uint64),
        [1.5, 1],
        [-1.5],
        [float("inf")],
        [float("nan")],
        [1e30],
        ["1"],
        [True],
        np.array([True, False]),
    ):
        with pytest.raises(ValueError):
            ternary._exact_integers(gguf, "k", bad)


def _q4_0_file(tmp_path, rows: int, columns: int, seed: int):
    generator = np.random.default_rng(seed)
    codes = generator.integers(-8, 8, size=(rows, columns // 32, 32)).astype(np.int8)
    scales = generator.uniform(0.001, 0.02, size=(rows, columns // 32)).astype(np.float16)
    blocks = encode_q4_0(codes, scales)
    path = tmp_path / "q4.gguf"
    write_gguf(
        path,
        {"general.architecture": "qwen35"},
        [("w", (rows, columns), TYPE_Q4_0, blocks.tobytes())],
    )
    expected = codes.astype(np.float32) * scales.astype(np.float32)[:, :, None]
    return path, expected.reshape(rows, columns)


def test_q4_0_decodes_ggml_nibble_order_exactly():
    # Low nibbles are elements 0-15, high nibbles 16-31, value d * (q - 8).
    block = np.zeros((1, 1, 18), dtype=np.uint8)
    block[0, 0, :2] = np.array([0.5], dtype="<f2").view(np.uint8)
    block[0, 0, 2] = 0x0F | (0x00 << 4)  # element 0: q = 15, element 16: q = 0
    block[0, 0, 3:] = 0x88  # every other element: q = 8 -> 0
    values = decode_q4_0(block)
    assert values.shape == (1, 32)
    assert values[0, 0] == 0.5 * 7 and values[0, 16] == 0.5 * -8
    assert np.count_nonzero(values) == 2


def test_q4_0_source_reads_mapped_rows_exactly(tmp_path):
    path, expected = _q4_0_file(tmp_path, 4 * ternary.ATTENTION_HEAD_DIM, 64, 7)
    with GGUFFile(path) as gguf:
        query = ternary.q4_0_source(
            gguf, "w", (2 * ternary.ATTENTION_HEAD_DIM, 64), ternary.attention_rows(False)
        )
        gate = ternary.q4_0_source(
            gguf, "w", (2 * ternary.ATTENTION_HEAD_DIM, 64), ternary.attention_rows(True)
        )
        d = ternary.ATTENTION_HEAD_DIM
        # Head 1's query rows are source rows 2d..3d, its gate rows 3d..4d.
        assert torch.equal(query.rows(d, 2 * d), torch.from_numpy(expected[2 * d : 3 * d]))
        assert torch.equal(gate.rows(0, d), torch.from_numpy(expected[d : 2 * d]))
        assert torch.equal(query.values(5, 70), torch.from_numpy(expected.reshape(-1)[5:70]))


def test_gdn_controls_accept_bf16_exact_f32_and_refuse_anything_else(tmp_path):
    exact = (np.arange(-6, 6, dtype=np.float32) * 0.375).reshape(2, 6)
    inexact = exact.copy()
    inexact[1, 2] = np.float32(1.0) + np.float32(2.0**-12)
    path = tmp_path / "controls.gguf"
    write_gguf(
        path,
        {"general.architecture": "qwen35"},
        [
            ("exact", (2, 6), TYPE_F32, exact.astype("<f4").tobytes()),
            ("inexact", (2, 6), TYPE_F32, inexact.astype("<f4").tobytes()),
        ],
    )
    with GGUFFile(path) as gguf:
        words = ternary.gdn_control_words(gguf, "exact")
        assert words.dtype == np.dtype("<u2")
        restored = (words.astype(np.uint32) << 16).view(np.float32)
        assert np.array_equal(restored, exact)
        with pytest.raises(ValueError, match="BF16 cannot hold exactly"):
            ternary.gdn_control_words(gguf, "inexact")


def test_mtp_block_lists_the_released_head():
    names = ternary.mtp_tensors()
    assert len(names) == 15
    assert names["blk.64.nextn.eh_proj.weight"] == ((ternary.HIDDEN, 2 * ternary.HIDDEN), "Q4_0")
    full = ternary.expected_tensors(mtp=True)
    assert set(names) <= set(full) and len(full) == len(ternary.expected_tensors()) + 15


def test_source_membership_does_not_open_or_require_the_source(tmp_path):
    from contextlib import ExitStack

    from tools.convert.__main__ import SourceInputs

    with ExitStack() as stack:
        sources = SourceInputs(object(), {"dflash2": tmp_path / "absent"}, stack)
        assert "mtp" not in sources
        assert "dflash2" in sources and "base" in sources
        assert sources._sources.keys() == {"base"}
