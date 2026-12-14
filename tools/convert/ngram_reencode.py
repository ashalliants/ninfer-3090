"""Re-encode an artifact's n-gram volume from an unquantized PLE table: a BF16 volume, same rows.

A converted Qwen4-35B-A3B artifact records its n-gram table as GGML Q8_0 rows (its GGUF's), and the
volume beside it holds them. Q8_0 moves the table's values by up to half a block step, which shows in
the logits: on llama.cpp b13171 with ISTA-DASLab's IQ3_XXS GSQ-RCO weights of Qwen4-35B-A3B, swapping
only the n-gram table from BF16 to Q8_0 flips 2.5% of the top-1 tokens over 16 x 4096 tokens of text
(KLD mean 0.008, 99.9th percentile 0.56; measured by the reporter of issue #771).

This writes the BF16 rows of a GGUF's ``per_layer_token_embd.weight`` (``ngram/Qwen4-35B-A3B-ngram-BF16.gguf``
in ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF, or ``BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf`` in
unsloth/Qwen4-35B-A3B-GGUF, byte-identical in a 6,656-row sample) as a volume bound to the same artifact: the header of
the artifact's existing volume gives the row count and the volume id, which the new volume repeats;
its row format is ``bf16``. The engine reads a volume's header before loading and decodes the rows in
the volume's own format (``ngram_table_from_header``), so the artifact is not rewritten.

Every row is checked against the existing volume while it is written: each Q8_0 value ``d * q`` must
lie within 0.6 |d| of the BF16 value (half a step, plus the FP16 rounding of d), else the two tables
are not the same one and nothing is published. Only a Q8_0 volume can be re-encoded: the check is
what makes it safe to give the new volume the old one's id.

    python -m tools.convert.ngram_reencode MODEL.ngram TABLE-BF16.gguf OUT.ngram
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from tools.artifact import ngram_volume
from tools.convert.sources.gguf import GgufFile

PLE_TABLE = "per_layer_token_embd.weight"
_CHUNK_ROWS = 1 << 16  # 16 MiB of 128-value BF16 rows


def _bf16_to_f32(words: np.ndarray) -> np.ndarray:
    return (words.astype(np.uint32) << 16).view(np.float32)


def _q8_0_to_f32(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values and per-value |d| of uint8 [n, row_bytes] Q8_0 rows (34-byte blocks)."""
    n = rows.shape[0]
    blocks = rows.reshape(n, -1, 34)
    d = blocks[:, :, :2].copy().view(np.float16).astype(np.float32)  # [n, b, 1]
    q = blocks[:, :, 2:].view(np.int8).astype(np.float32)  # [n, b, 32]
    return (d * q).reshape(n, -1), np.broadcast_to(np.abs(d), q.shape).reshape(n, -1)


def bf16_table(path: Path) -> np.ndarray:
    """The GGUF's PLE table as uint8 [rows, row_bytes], mapped read-only."""
    gguf = GgufFile(path)
    if PLE_TABLE not in gguf.tensors:
        raise ValueError(f"{path}: no {PLE_TABLE}")
    t = gguf.tensors[PLE_TABLE]
    if t.type.format != "bf16":
        raise ValueError(f"{path}: {PLE_TABLE} is {t.type.format}, not bf16")
    # GgufTensor.offset is absolute, and GgufFile has checked the region lies inside the file.
    return np.memmap(path, np.uint8, "r", offset=t.offset, shape=(t.rows, t.row_bytes))


def reencode(model_volume: Path, gguf: Path, output: Path, *, progress=print) -> None:
    bound = ngram_volume.read_header(model_volume)
    old = bound.geometry
    if old.format != "ggml_q8_0":
        raise ValueError(f"{model_volume}: the check decodes ggml_q8_0 rows, not {old.format}")
    table = bf16_table(gguf)
    rows, row_bytes = table.shape
    if rows != old.rows:
        raise ValueError(f"{gguf}: {rows} rows, the artifact's table has {old.rows}")
    width = row_bytes // 2
    old_width = old.row_bytes // 34 * 32  # values per Q8_0 row (34-byte blocks of 32)
    if row_bytes % 2 or width != old_width:
        raise ValueError(f"{gguf}: {PLE_TABLE} rows are {row_bytes} bytes ({row_bytes / 2:g} values), "
                         f"the artifact's Q8_0 rows hold {old_width} values")
    g = ngram_volume.geometry("bf16", rows, width)
    progress(f"{model_volume.name}: {old.rows} {old.format} rows of {old.row_bytes} bytes, volume id "
             f"{bound.volume_id.hex()} -> {output.name}: bf16 rows of {g.row_bytes} bytes, "
             f"{g.file_bytes / 2**30:.2f} GiB")
    worst = 0.0
    started = time.monotonic()

    def chunks():
        nonlocal worst
        with model_volume.open("rb") as stream:
            for begin in range(0, rows, _CHUNK_ROWS):
                end = min(rows, begin + _CHUNK_ROWS)
                new = np.ascontiguousarray(table[begin:end])
                first, last = begin // old.rows_per_block, (end - 1) // old.rows_per_block
                stream.seek(ngram_volume.BLOCK_BYTES * (1 + first))
                data = stream.read(ngram_volume.BLOCK_BYTES * (last - first + 1))
                q8 = ngram_volume.unpack_blocks(old, data, first)
                q8 = q8[begin - first * old.rows_per_block : end - first * old.rows_per_block]
                values, step = _q8_0_to_f32(q8)
                exact = _bf16_to_f32(new.view(np.uint16).reshape(new.shape[0], -1))
                gap = np.abs(values - exact)
                bound_ = 0.6 * step + np.float32(1e-30)
                ratio = float((gap / bound_).max())  # NaN if any value is not finite
                if not ratio <= 1.0:
                    r = int(np.unravel_index(np.argmax(np.nan_to_num(gap / bound_, nan=np.inf)), gap.shape)[0]) + begin
                    raise ValueError(f"row {r}: the Q8_0 row is not a rounding of the BF16 row "
                                     f"(gap {ratio:.2f} x the bound): another table")
                worst = max(worst, ratio)
                if (begin // _CHUNK_ROWS) % 256 == 0:
                    progress(f"[{time.monotonic() - started:7.1f} s] {begin}/{rows} rows, worst gap "
                             f"{worst:.3f} of the bound")
                yield new

    ngram_volume.write_volume(output, g, bound.volume_id, chunks())
    progress(f"[{time.monotonic() - started:7.1f} s] wrote {output}; worst Q8_0 gap {worst:.3f} of the bound")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_volume", type=Path, help="the artifact's existing n-gram volume (Q8_0 rows)")
    parser.add_argument("gguf", type=Path, help="a GGUF whose per_layer_token_embd.weight is BF16")
    parser.add_argument("output", type=Path, help="the BF16 volume to write (must not exist)")
    args = parser.parse_args(argv)
    reencode(args.model_volume, args.gguf, args.output)


if __name__ == "__main__":
    sys.exit(main())
