"""tools.convert.quantization.ggml_q4_k: ggml's reference Q4_K quantizer, ported.

The golden digests are of the blocks ggml's own C reference (``quantize_row_q4_K_ref`` in
llama.cpp's ggml/src/ggml-quants.c, master on 2026-12-20, built with gcc -O2 on x86-64) wrote for
the inputs below; the port must reproduce them byte for byte. With NINFER_GGML_BASE_DLL set, the
same inputs are also compared against a llama.cpp ggml-base library directly.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest
import torch

from tools.artifact.codecs.ggml_blocks import decode_blocks
from tools.convert.quantization.ggml_q4_k import quantize_q4_k

GOLDEN = {
    "normal": "43e05ededdcbfc42474e1a7b75e5b85c4018448834833e36bbd4fea446c7c272",
    "heavy": "e0aee39f9424ee5308129ea1e4e3d84209e6f69768a019ed97904f8a3eda8c84",
    "special": "fcd2d9eed74e9457ec2b88dad43089a262e33016c9b21da6171e6d270b8394ac",
}


def cases() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261220)
    normal = (rng.standard_normal((6, 512)) * 0.02).astype(np.float32)
    heavy = (rng.standard_t(3, (4, 768)) * 0.01).astype(np.float32)
    special = np.zeros((4, 256), np.float32)  # row 0: all zero
    special[1] = 0.5  # constant positive
    special[2] = -np.linspace(1e-3, 2e-3, 256, dtype=np.float32)  # all negative
    special[3] = rng.standard_normal(256).astype(np.float32) * 1e-4
    special[3, 17] = 3.0  # one outlier
    return {"normal": normal, "heavy": heavy, "special": special}


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_matches_ggml_reference_bytes(name):
    blocks = quantize_q4_k(cases()[name])
    assert hashlib.sha256(blocks.tobytes()).hexdigest() == GOLDEN[name]


def test_shape_and_round_trip():
    x = cases()["normal"]
    blocks = quantize_q4_k(x)
    assert blocks.shape == (6, 2 * 144) and blocks.dtype == np.uint8
    decoded = decode_blocks("ggml_q4_k", blocks).reshape(6, 512)
    error = np.sqrt(np.mean((decoded - x) ** 2)) / np.sqrt(np.mean(x**2))
    assert error < 0.1


def test_accepts_torch_and_bf16():
    x = torch.from_numpy(cases()["normal"]).to(torch.bfloat16)
    expected = quantize_q4_k(x.float().numpy())
    assert np.array_equal(quantize_q4_k(x), expected)


def test_refuses_ragged_and_non_finite():
    with pytest.raises(ValueError, match="multiple of 256"):
        quantize_q4_k(np.zeros((1, 100), np.float32))
    bad = np.zeros((1, 256), np.float32)
    bad[0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        quantize_q4_k(bad)


@pytest.mark.skipif(
    not os.environ.get("NINFER_GGML_BASE_DLL"),
    reason="set NINFER_GGML_BASE_DLL to llama.cpp's ggml-base library",
)
@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_matches_ggml_library(name):
    from tools.convert.requant_experts import Ggml

    x = cases()[name]
    ggml = Ggml(os.environ["NINFER_GGML_BASE_DLL"])
    assert np.array_equal(quantize_q4_k(x), ggml.quantize("ggml_q4_k", x, None))
