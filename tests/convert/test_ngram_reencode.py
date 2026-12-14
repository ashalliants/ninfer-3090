"""tools.convert.ngram_reencode: a BF16 volume bound to a Q8_0 volume's artifact, checked row by row.

The oracle is the BF16 table itself: the GGUF holds random BF16 rows, the old volume their Q8_0
quantization (llama.cpp's reference rounding), and the new volume must hold the GGUF's words byte
for byte under the old volume's id. Another table, another row count, a non-finite value, a non-BF16
tensor, a volume that is not Q8_0 and an existing output are refused, and a refusal leaves no file
behind. Small chunks check the row-to-block alignment when a chunk starts inside a block.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.convert.gguf_writer import write_gguf
from tools.artifact import ngram_volume as nv
from tools.convert import ngram_reencode as nr

ROWS, WIDTH = 100, 64  # 2 Q8_0 blocks per row: 60 Q8_0 rows (68 B) or 32 BF16 rows (128 B) per 4 KiB block
VOLUME_ID = bytes(range(16))
GGUF_BF16, GGUF_F32 = 30, 0


def _bf16(values: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even BF16 words of FP32 *values*."""
    u = values.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _q8_0(values: np.ndarray) -> np.ndarray:
    """uint8 [n, WIDTH / 32 * 34] Q8_0 rows of FP32 *values* [n, WIDTH] (quantize_row_q8_0_ref)."""
    n = values.shape[0]
    blocks = values.reshape(n, -1, 32)
    d = np.abs(blocks).max(axis=2, keepdims=True) / 127
    q = np.round(blocks * np.where(d != 0, 1 / np.where(d != 0, d, 1), 0)).astype(np.int8)
    out = np.empty((n, blocks.shape[1], 34), np.uint8)
    out[:, :, :2] = d.astype(np.float16).view(np.uint8).reshape(n, -1, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out.reshape(n, -1)


def _table(seed: int, rows: int = ROWS) -> np.ndarray:
    return _bf16(np.random.default_rng(seed).standard_normal((rows, WIDTH)).astype(np.float32) * 0.05)


def _q8_volume(path: Path, words: np.ndarray) -> Path:
    values = (words.astype(np.uint32) << 16).view(np.float32)
    nv.write_volume(path, nv.geometry("ggml_q8_0", words.shape[0], WIDTH), VOLUME_ID, [_q8_0(values)])
    return path


def _gguf(path: Path, words: np.ndarray, type_id: int = GGUF_BF16) -> Path:
    data = words.tobytes() if type_id == GGUF_BF16 else (words.astype(np.uint32) << 16).view(np.float32).tobytes()
    return write_gguf(path, [], [(nr.PLE_TABLE, type_id, (WIDTH, words.shape[0]), data)])


def _quiet(_message: str) -> None:
    pass


def test_bf16_volume_holds_the_gguf_rows_under_the_same_id(tmp_path):
    words = _table(1)
    old = _q8_volume(tmp_path / "model.ngram", words)
    out = tmp_path / "model-bf16.ngram"
    nr.reencode(old, _gguf(tmp_path / "table.gguf", words), out, progress=_quiet)
    header = nv.read_header(out)
    assert header.volume_id == VOLUME_ID
    assert header.geometry == nv.geometry("bf16", ROWS, WIDTH)
    assert (header.geometry.row_bytes, header.geometry.rows_per_block) == (128, 32)
    assert out.stat().st_size == header.geometry.file_bytes
    rows = nv.read_rows(out, header.geometry, range(ROWS))
    assert all(rows[r] == words[r].tobytes() for r in range(ROWS))


def test_chunks_that_start_inside_a_block(tmp_path, monkeypatch):
    # 7-row chunks start mid-block in both volumes (60 and 32 rows per block): the check and the
    # writer must line up each chunk's rows with the old volume's blocks.
    monkeypatch.setattr(nr, "_CHUNK_ROWS", 7)
    words = _table(1)
    old = _q8_volume(tmp_path / "model.ngram", words)
    out = tmp_path / "model-bf16.ngram"
    nr.reencode(old, _gguf(tmp_path / "table.gguf", words), out, progress=_quiet)
    header = nv.read_header(out)
    rows = nv.read_rows(out, header.geometry, range(ROWS))
    assert all(rows[r] == words[r].tobytes() for r in range(ROWS))
    shifted = words.copy()
    shifted[61] = words[60]  # the second block of the old volume, inside the ninth chunk
    _refused(tmp_path, old, _gguf(tmp_path / "shifted.gguf", shifted), "row 61")


def test_a_non_finite_value_is_refused(tmp_path):
    words = _table(1)
    old = _q8_volume(tmp_path / "model.ngram", words)
    bad = words.copy()
    bad[42, 5] = 0x7FC0  # BF16 NaN
    _refused(tmp_path, old, _gguf(tmp_path / "nan.gguf", bad), "row 42")


def _refused(tmp_path: Path, old: Path, gguf: Path, match: str, error=ValueError) -> None:
    out = tmp_path / "out.ngram"
    before = set(tmp_path.iterdir())
    with pytest.raises(error, match=match):
        nr.reencode(old, gguf, out, progress=_quiet)
    assert set(tmp_path.iterdir()) == before  # no volume and no temporary file


def test_another_table_is_refused(tmp_path):
    old = _q8_volume(tmp_path / "model.ngram", _table(1))
    _refused(tmp_path, old, _gguf(tmp_path / "other.gguf", _table(2)), "another table")


def test_a_shifted_row_is_refused(tmp_path):
    words = _table(1)
    shifted = words.copy()
    shifted[ROWS - 1] = words[0]
    old = _q8_volume(tmp_path / "model.ngram", words)
    _refused(tmp_path, old, _gguf(tmp_path / "shifted.gguf", shifted), "row 99")


def test_another_row_count_is_refused(tmp_path):
    old = _q8_volume(tmp_path / "model.ngram", _table(1))
    _refused(tmp_path, old, _gguf(tmp_path / "short.gguf", _table(1, ROWS - 1)), "99 rows")


def test_another_row_width_is_refused(tmp_path):
    old = _q8_volume(tmp_path / "model.ngram", _table(1))
    narrow = _bf16(np.zeros((ROWS, WIDTH // 2), np.float32))
    gguf = write_gguf(tmp_path / "narrow.gguf", [], [(nr.PLE_TABLE, GGUF_BF16, (WIDTH // 2, ROWS), narrow.tobytes())])
    _refused(tmp_path, old, gguf, "hold 64 values")


def test_a_table_that_is_not_bf16_is_refused(tmp_path):
    words = _table(1)
    old = _q8_volume(tmp_path / "model.ngram", words)
    _refused(tmp_path, old, _gguf(tmp_path / "f32.gguf", words, GGUF_F32), "not bf16")


def test_only_a_q8_0_volume_is_re_encoded(tmp_path):
    words = _table(1)
    iq4 = tmp_path / "model.ngram"
    g = nv.geometry("ggml_iq4_nl", ROWS, WIDTH)
    nv.write_volume(iq4, g, VOLUME_ID, [np.zeros((ROWS, g.row_bytes), np.uint8)])
    _refused(tmp_path, iq4, _gguf(tmp_path / "table.gguf", words), "ggml_q8_0 rows")


def test_an_existing_output_is_not_replaced(tmp_path):
    words = _table(1)
    old = _q8_volume(tmp_path / "model.ngram", words)
    out = tmp_path / "out.ngram"
    out.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        nr.reencode(old, _gguf(tmp_path / "table.gguf", words), out, progress=_quiet)
    assert out.read_bytes() == b"keep"


def _reference(volume: Path, table: nv.VolumeGeometry, volume_id: bytes = VOLUME_ID):
    """tools.flash_next.reference's Weights over *volume*, its artifact recording *table*."""
    from tools.flash_next.reference import Weights

    weights = Weights.__new__(Weights)
    weights.config = {"ngram_table": {**table.config(volume_id), "volume_id": volume_id.hex()}}
    weights.volume = volume
    return weights


def test_the_python_reference_reads_the_volume_in_its_own_format(tmp_path):
    words = _table(1)
    old = _q8_volume(tmp_path / "model.ngram", words)
    out = tmp_path / "model-bf16.ngram"
    nr.reencode(old, _gguf(tmp_path / "table.gguf", words), out, progress=_quiet)
    bound = nv.geometry("ggml_q8_0", ROWS, WIDTH)  # what the artifact records
    rows = [0, 33, 61, ROWS - 1]
    exact = (words[rows].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    assert np.array_equal(_reference(out, bound).ngram_rows(rows, WIDTH).numpy(), exact)
    q8 = _reference(old, bound).ngram_rows(rows, WIDTH).numpy()
    assert not np.array_equal(q8, exact) and np.abs(q8 - exact).max() < 0.01
    with pytest.raises(ValueError, match="does not hold this artifact's table"):
        _reference(out, bound, bytes(16)).ngram_rows(rows, WIDTH)
