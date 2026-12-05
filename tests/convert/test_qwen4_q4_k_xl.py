"""Unsloth's UD-Q4_K_XL Qwen4-35B-A3B: the conversion steps that differ from its Q8_0 GGUF."""

from __future__ import annotations

import numpy as np
import torch

from tools.artifact.codecs.ggml_blocks import decode_blocks
from tools.convert.qwen4_exp import iq4_nl_as_q8_0
from tools.convert.sources.logical import EncodedRows, LogicalSource


def test_iq4_nl_embedding_becomes_exact_q8_0():
    rng = np.random.default_rng(3)
    rows, blocks = 5, 64  # rows of 2048 values
    raw = rng.integers(0, 256, size=(rows, blocks, 18), dtype=np.uint8)
    raw[..., 0:2] = np.frombuffer(np.float16(rng.uniform(0.001, 0.2, size=(rows, blocks))).tobytes(), np.uint8).reshape(
        rows, blocks, 2
    )
    codes = torch.from_numpy(raw.reshape(rows, -1).copy())

    def read_encoded(begin, end):
        return EncodedRows("ggml_iq4_nl", codes[begin:end], torch.empty((end - begin, 0), dtype=torch.uint8))

    source = LogicalSource((rows, blocks * 32), "token_embd.weight", lambda b, e: torch.zeros(e - b), read_encoded)
    converted = iq4_nl_as_q8_0(source).read_encoded(1, 4)
    assert converted.format == "ggml_q8_0" and converted.codes.shape == (3, blocks * 34)
    want = decode_blocks("ggml_iq4_nl", raw[1:4].reshape(-1))
    got = decode_blocks("ggml_q8_0", converted.codes.numpy().reshape(-1))
    assert np.array_equal(np.asarray(want), np.asarray(got))
