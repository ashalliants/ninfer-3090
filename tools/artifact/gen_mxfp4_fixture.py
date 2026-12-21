"""Write the MXFP4 expert-bank fixture shared by the Python and C++ decoder tests.

``tests/fixtures/mxfp4/bank_2x64x32.bin`` is a complete ``mxfp4_up_down_record_v1`` payload of
shape ``[2 experts, hidden 64, intermediate 32]``: every byte value occurs in each code part (so
every E2M1 code in both nibble positions), the scale parts together hold every admitted E8M0 word
0..252, and the parts leave zero gaps. ``bank_2x64x32.f32`` holds the represented values as
little-endian FP32 bit patterns, expert by expert: the up matrix ``[32, 64]`` then the down matrix
``[64, 32]``. The values come from the scalar rule of tensor-formats.md Section 3.7
(``decode_e2m1_word * decode_e8m0_word`` in double precision, then exactly to FP32), not from the
vectorized codec they test.

    python -m tools.artifact.gen_mxfp4_fixture
"""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

from .codecs.mxfp4 import pack_mxfp4_records
from .formats import MXFP4_MAX_SCALE_WORD, decode_e2m1_word, decode_e8m0_word
from .layouts import mxfp4_record_geometry

SHAPE = (2, 64, 32)
FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "mxfp4"
STEM = "bank_2x64x32"


def planes() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Up codes, up scales, down codes and down scales of both experts."""
    experts, hidden, inter = SHAPE
    g = mxfp4_record_geometry("mxfp4", SHAPE)
    code_index = np.arange(experts * (g.up_code_bytes + g.down_code_bytes))
    codes = ((code_index * 37 + 11) % 256).astype(np.uint8)
    scale_index = np.arange(experts * (g.up_scale_bytes + g.down_scale_bytes))
    scales = (scale_index % (MXFP4_MAX_SCALE_WORD + 1)).astype(np.uint8)
    up_c, down_c = np.split(codes.reshape(experts, -1), [g.up_code_bytes], axis=1)
    up_s, down_s = np.split(scales.reshape(experts, -1), [g.up_scale_bytes], axis=1)
    return (
        up_c.reshape(experts, inter, hidden // 2),
        up_s.reshape(experts, inter, hidden // 32),
        down_c.reshape(experts, hidden, inter // 2),
        down_s.reshape(experts, hidden, inter // 32),
    )


def scalar_values(codes: np.ndarray, scales: np.ndarray) -> list[float]:
    """One matrix's values in C order by the scalar rule, as exact Python floats."""
    out = []
    for row_codes, row_scales in zip(codes.tolist(), scales.tolist()):
        for k in range(2 * len(row_codes)):
            byte = row_codes[k // 2]
            code = byte & 0xF if k % 2 == 0 else byte >> 4
            out.append(decode_e2m1_word(code) * decode_e8m0_word(row_scales[k // 32]))
    return out


def main() -> int:
    up_c, up_s, down_c, down_s = planes()
    payload = pack_mxfp4_records(SHAPE, up_c, up_s, down_c, down_s)
    values = []
    for e in range(SHAPE[0]):
        values += scalar_values(up_c[e], up_s[e]) + scalar_values(down_c[e], down_s[e])
    words = struct.pack(f"<{len(values)}f", *values)
    # struct rounds to binary32; every value here is exact, so a round trip must give it back.
    assert list(struct.unpack(f"<{len(values)}f", words)) == values
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / f"{STEM}.bin").write_bytes(payload.tobytes())
    (FIXTURES / f"{STEM}.f32").write_bytes(words)
    print(f"wrote {FIXTURES / STEM}.bin ({payload.size} B) and .f32 ({len(values)} values)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
