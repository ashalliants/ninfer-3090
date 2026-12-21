"""The NemoChonk CPU reference (tools/nemochonk/reference.py): its MXFP4 decoder keeps the artifact's contract."""

from __future__ import annotations

import pytest
import torch

from tools.artifact import formats
from tools.nemochonk import reference as ref


def test_the_scale_bound_matches_the_artifact_contract():
    assert ref.MXFP4_MAX_SCALE_WORD == formats.MXFP4_MAX_SCALE_WORD


def test_dequant_mxfp4_decodes_the_largest_admitted_scale():
    codes = torch.full((1, 16), 0x77, dtype=torch.uint8)  # +6.0 in both nibbles
    scales = torch.full((1, 1), ref.MXFP4_MAX_SCALE_WORD, dtype=torch.uint8)
    w = ref.dequant_mxfp4(codes, scales)
    assert torch.isfinite(w).all() and float(w[0, 0]) == 6.0 * 2.0 ** (ref.MXFP4_MAX_SCALE_WORD - 127)


@pytest.mark.parametrize("word", [253, 254, 255])
def test_dequant_mxfp4_refuses_a_scale_word_outside_the_contract(word):
    codes = torch.full((2, 16), 0x77, dtype=torch.uint8)
    scales = torch.tensor([[0], [word]], dtype=torch.uint8)
    with pytest.raises(ValueError, match=f"scale word {word}"):
        ref.dequant_mxfp4(codes, scales)
