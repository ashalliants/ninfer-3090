"""Closed registry of persistent NInfer tensor numeric formats."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from types import MappingProxyType
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class DirectFormat:
    """One fixed-width word per logical tensor element."""

    name: str
    word_bytes: int


@dataclass(frozen=True, slots=True)
class QuantFormat:
    """Signed grouped codes with one binary16 multiplier per group."""

    name: str
    bits: int
    group_size: int
    qmin: int
    qmax: int


@dataclass(frozen=True, slots=True)
class Nvfp4Format:
    """E2M1 weights with one E4M3FN scale word per K-axis group."""

    name: str
    group_size: int


@dataclass(frozen=True, slots=True)
class Mxfp4Format:
    """OCP MX MXFP4: E2M1 weights with one E8M0 power-of-two scale word per K-axis group of 32."""

    name: str
    group_size: int


@dataclass(frozen=True, slots=True)
class Fp8RowFormat:
    """E4M3FN weights with one BF16 multiplier per logical row."""

    name: str


@dataclass(frozen=True, slots=True)
class GgmlBlockFormat:
    """One ggml block type stored exactly: ``block_bytes`` per ``block_elems`` consecutive K values.

    The block struct and its reference ``dequantize_row_*`` in ggml define the words and their
    reconstruction; ``ggml_type`` is the ``enum ggml_type`` value used by GGUF files.
    """

    name: str
    ggml_type: int
    block_elems: int
    block_bytes: int


@dataclass(frozen=True, slots=True)
class GgmlExpertRecordFormat:
    """One routed expert as one record: gate rows, up rows, then down rows, each part exact GGML
    blocks of its own type. ``gate_up`` encodes gate and up (K = hidden), ``down`` the down
    matrix (K = intermediate); the record carries no scale outside its blocks.
    """

    name: str
    gate_up: GgmlBlockFormat
    down: GgmlBlockFormat


NumericFormat: TypeAlias = (
    DirectFormat
    | QuantFormat
    | Nvfp4Format
    | Mxfp4Format
    | Fp8RowFormat
    | GgmlBlockFormat
    | GgmlExpertRecordFormat
)


BF16 = DirectFormat("bf16", 2)
FP32 = DirectFormat("fp32", 4)
INT32 = DirectFormat("int32", 4)

Q4_G64_FP16 = QuantFormat("q4_g64_fp16", 4, 64, -8, 7)
Q5_G64_FP16 = QuantFormat("q5_g64_fp16", 5, 64, -16, 15)
Q6_G64_FP16 = QuantFormat("q6_g64_fp16", 6, 64, -32, 31)
Q8_G32_FP16 = QuantFormat("q8_g32_fp16", 8, 32, -127, 127)
# Ternary: two-bit two's-complement codes over {-1, 0, +1} (0b10 is outside the language),
# one binary16 multiplier per 128 columns; the native form of ternary checkpoints.
T2_G128_FP16 = QuantFormat("t2_g128_fp16", 2, 128, -1, 1)
NVFP4 = Nvfp4Format("nvfp4", 16)
# OCP MX MXFP4 (tensor-formats.md Section 3.7): the routed experts of NemoChonk-Nano-95B-A7B, stored as
# the checkpoint's code and scale bytes.
MXFP4 = Mxfp4Format("mxfp4", 32)
FP8_E4M3FN_ROW_BF16 = Fp8RowFormat("fp8_e4m3fn_row_bf16")

GGML_Q8_0 = GgmlBlockFormat("ggml_q8_0", 8, 32, 34)
GGML_Q4_K = GgmlBlockFormat("ggml_q4_k", 12, 256, 144)
GGML_Q5_K = GgmlBlockFormat("ggml_q5_k", 13, 256, 176)
GGML_Q6_K = GgmlBlockFormat("ggml_q6_k", 14, 256, 210)
GGML_IQ2_XXS = GgmlBlockFormat("ggml_iq2_xxs", 16, 256, 66)
GGML_IQ2_XS = GgmlBlockFormat("ggml_iq2_xs", 17, 256, 74)
GGML_IQ3_XXS = GgmlBlockFormat("ggml_iq3_xxs", 18, 256, 98)
GGML_IQ4_NL = GgmlBlockFormat("ggml_iq4_nl", 20, 32, 18)
GGML_IQ3_S = GgmlBlockFormat("ggml_iq3_s", 21, 256, 110)
GGML_IQ2_S = GgmlBlockFormat("ggml_iq2_s", 22, 256, 82)
GGML_IQ4_XS = GgmlBlockFormat("ggml_iq4_xs", 23, 256, 136)
GGML_IQ1_M = GgmlBlockFormat("ggml_iq1_m", 29, 256, 56)
GGML_Q2_0 = GgmlBlockFormat("ggml_q2_0", 42, 64, 18)
# ggml's NVFP4 (type 40): four UE4M3 scales, one per 16 values, then 32 bytes of E2M1 nibbles. Not the native
# `nvfp4` format above, which has another layout and a per-tensor divisor.
GGML_NVFP4 = GgmlBlockFormat("ggml_nvfp4", 40, 64, 36)

# The closed set of expert records: every (gate/up, down) type pair of the qwen4exp GGUFs' routed
# experts. The IQ2_XS pack's three, with Q2_0 down:
GGML_REC_IQ2_S_Q2_0 = GgmlExpertRecordFormat("ggml_rec_iq2_s_q2_0", GGML_IQ2_S, GGML_Q2_0)
GGML_REC_IQ2_XXS_Q2_0 = GgmlExpertRecordFormat(
    "ggml_rec_iq2_xxs_q2_0", GGML_IQ2_XXS, GGML_Q2_0
)
GGML_REC_IQ1_M_Q2_0 = GgmlExpertRecordFormat("ggml_rec_iq1_m_q2_0", GGML_IQ1_M, GGML_Q2_0)
# The MTP drafter's routed experts (Strata's mtp-q2_0.gguf): Q2_0 gate/up and down.
GGML_REC_Q2_0_Q2_0 = GgmlExpertRecordFormat("ggml_rec_q2_0_q2_0", GGML_Q2_0, GGML_Q2_0)
# The further pairs of the GSQ-RCO IQ3_XXS and IQ3_S packs (their published tensor allocations),
# whose downs are Q2_0 or IQ4_NL.
GGML_REC_IQ2_XS_Q2_0 = GgmlExpertRecordFormat("ggml_rec_iq2_xs_q2_0", GGML_IQ2_XS, GGML_Q2_0)
GGML_REC_IQ2_XS_IQ4_NL = GgmlExpertRecordFormat("ggml_rec_iq2_xs_iq4_nl", GGML_IQ2_XS, GGML_IQ4_NL)
GGML_REC_IQ2_XXS_IQ4_NL = GgmlExpertRecordFormat(
    "ggml_rec_iq2_xxs_iq4_nl", GGML_IQ2_XXS, GGML_IQ4_NL
)
GGML_REC_IQ2_S_IQ4_NL = GgmlExpertRecordFormat("ggml_rec_iq2_s_iq4_nl", GGML_IQ2_S, GGML_IQ4_NL)
GGML_REC_IQ3_XXS_Q2_0 = GgmlExpertRecordFormat("ggml_rec_iq3_xxs_q2_0", GGML_IQ3_XXS, GGML_Q2_0)
GGML_REC_IQ3_XXS_IQ4_NL = GgmlExpertRecordFormat(
    "ggml_rec_iq3_xxs_iq4_nl", GGML_IQ3_XXS, GGML_IQ4_NL
)
GGML_REC_IQ3_S_Q2_0 = GgmlExpertRecordFormat("ggml_rec_iq3_s_q2_0", GGML_IQ3_S, GGML_Q2_0)
GGML_REC_IQ3_S_IQ4_NL = GgmlExpertRecordFormat("ggml_rec_iq3_s_iq4_nl", GGML_IQ3_S, GGML_IQ4_NL)
GGML_REC_IQ4_XS_IQ4_NL = GgmlExpertRecordFormat("ggml_rec_iq4_xs_iq4_nl", GGML_IQ4_XS, GGML_IQ4_NL)
# Q8_0 throughout: Unsloth's Qwen4-35B-A3B Q8_0 GGUF and its MTP drafter's experts.
GGML_REC_Q8_0_Q8_0 = GgmlExpertRecordFormat("ggml_rec_q8_0_q8_0", GGML_Q8_0, GGML_Q8_0)
# Unsloth's UD-Q4_K_XL Qwen4-35B-A3B GGUF: a K-quant per layer for gate/up and for down.
GGML_REC_Q4_K_Q5_K = GgmlExpertRecordFormat("ggml_rec_q4_k_q5_k", GGML_Q4_K, GGML_Q5_K)
GGML_REC_Q5_K_Q6_K = GgmlExpertRecordFormat("ggml_rec_q5_k_q6_k", GGML_Q5_K, GGML_Q6_K)
GGML_REC_Q4_K_Q6_K = GgmlExpertRecordFormat("ggml_rec_q4_k_q6_k", GGML_Q4_K, GGML_Q6_K)
GGML_REC_Q5_K_Q5_K = GgmlExpertRecordFormat("ggml_rec_q5_k_q5_k", GGML_Q5_K, GGML_Q5_K)
# Unsloth's other Qwen4-35B-A3B mixes (UD-IQ2_S to UD-Q6_K_XL), and their NextN drafters' Q4_K or Q6_K experts.
GGML_REC_IQ2_S_IQ3_XXS = GgmlExpertRecordFormat("ggml_rec_iq2_s_iq3_xxs", GGML_IQ2_S, GGML_IQ3_XXS)
GGML_REC_IQ2_S_IQ3_S = GgmlExpertRecordFormat("ggml_rec_iq2_s_iq3_s", GGML_IQ2_S, GGML_IQ3_S)
GGML_REC_IQ3_XXS_IQ3_S = GgmlExpertRecordFormat("ggml_rec_iq3_xxs_iq3_s", GGML_IQ3_XXS, GGML_IQ3_S)
GGML_REC_IQ3_XXS_IQ4_XS = GgmlExpertRecordFormat("ggml_rec_iq3_xxs_iq4_xs", GGML_IQ3_XXS, GGML_IQ4_XS)
GGML_REC_IQ3_S_IQ4_XS = GgmlExpertRecordFormat("ggml_rec_iq3_s_iq4_xs", GGML_IQ3_S, GGML_IQ4_XS)
GGML_REC_IQ3_S_Q4_K = GgmlExpertRecordFormat("ggml_rec_iq3_s_q4_k", GGML_IQ3_S, GGML_Q4_K)
GGML_REC_IQ4_XS_Q4_K = GgmlExpertRecordFormat("ggml_rec_iq4_xs_q4_k", GGML_IQ4_XS, GGML_Q4_K)
GGML_REC_Q4_K_Q4_K = GgmlExpertRecordFormat("ggml_rec_q4_k_q4_k", GGML_Q4_K, GGML_Q4_K)
GGML_REC_IQ4_XS_Q5_K = GgmlExpertRecordFormat("ggml_rec_iq4_xs_q5_k", GGML_IQ4_XS, GGML_Q5_K)
GGML_REC_Q6_K_Q6_K = GgmlExpertRecordFormat("ggml_rec_q6_k_q6_k", GGML_Q6_K, GGML_Q6_K)
# The pairs of the GSQ-RCO V4.1-Flash IQ2_XXS build, which picks gate/up and down types per layer:
GGML_REC_IQ1_M_IQ1_M = GgmlExpertRecordFormat("ggml_rec_iq1_m_iq1_m", GGML_IQ1_M, GGML_IQ1_M)
GGML_REC_IQ2_XXS_IQ1_M = GgmlExpertRecordFormat("ggml_rec_iq2_xxs_iq1_m", GGML_IQ2_XXS, GGML_IQ1_M)
GGML_REC_IQ2_XXS_IQ2_XXS = GgmlExpertRecordFormat("ggml_rec_iq2_xxs_iq2_xxs", GGML_IQ2_XXS, GGML_IQ2_XXS)
GGML_REC_IQ2_XS_IQ1_M = GgmlExpertRecordFormat("ggml_rec_iq2_xs_iq1_m", GGML_IQ2_XS, GGML_IQ1_M)
GGML_REC_IQ2_XXS_IQ2_XS = GgmlExpertRecordFormat("ggml_rec_iq2_xxs_iq2_xs", GGML_IQ2_XXS, GGML_IQ2_XS)
GGML_REC_IQ1_M_IQ2_XXS = GgmlExpertRecordFormat("ggml_rec_iq1_m_iq2_xxs", GGML_IQ1_M, GGML_IQ2_XXS)
GGML_REC_IQ2_XS_IQ2_XXS = GgmlExpertRecordFormat("ggml_rec_iq2_xs_iq2_xxs", GGML_IQ2_XS, GGML_IQ2_XXS)
GGML_REC_IQ2_XS_IQ2_XS = GgmlExpertRecordFormat("ggml_rec_iq2_xs_iq2_xs", GGML_IQ2_XS, GGML_IQ2_XS)
# Inkling-2-Mini's checkpoint experts of layers 0-19 (docs/maintainer/inkling2-model.md); each expert part also has
# an FP32 multiplier, stored beside the bank.
GGML_REC_NVFP4_NVFP4 = GgmlExpertRecordFormat("ggml_rec_nvfp4_nvfp4", GGML_NVFP4, GGML_NVFP4)


DIRECT_FORMATS = MappingProxyType({item.name: item for item in (BF16, FP32, INT32)})
QUANT_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (Q4_G64_FP16, Q5_G64_FP16, Q6_G64_FP16, Q8_G32_FP16, T2_G128_FP16)
    }
)
NVFP4_FORMATS = MappingProxyType({NVFP4.name: NVFP4})
MXFP4_FORMATS = MappingProxyType({MXFP4.name: MXFP4})
FP8_ROW_FORMATS = MappingProxyType({FP8_E4M3FN_ROW_BF16.name: FP8_E4M3FN_ROW_BF16})
GGML_BLOCK_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (
            GGML_Q8_0,
            GGML_Q4_K,
            GGML_Q5_K,
            GGML_Q6_K,
            GGML_IQ2_XXS,
            GGML_IQ2_XS,
            GGML_IQ3_XXS,
            GGML_IQ4_NL,
            GGML_IQ3_S,
            GGML_IQ2_S,
            GGML_IQ4_XS,
            GGML_IQ1_M,
            GGML_Q2_0,
            GGML_NVFP4,
        )
    }
)
GGML_RECORD_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (
            GGML_REC_IQ2_S_Q2_0,
            GGML_REC_IQ2_XXS_Q2_0,
            GGML_REC_IQ1_M_Q2_0,
            GGML_REC_Q2_0_Q2_0,
            GGML_REC_IQ2_XS_Q2_0,
            GGML_REC_IQ2_XS_IQ4_NL,
            GGML_REC_IQ2_XXS_IQ4_NL,
            GGML_REC_IQ2_S_IQ4_NL,
            GGML_REC_IQ3_XXS_Q2_0,
            GGML_REC_IQ3_XXS_IQ4_NL,
            GGML_REC_IQ3_S_Q2_0,
            GGML_REC_IQ3_S_IQ4_NL,
            GGML_REC_IQ4_XS_IQ4_NL,
            GGML_REC_Q8_0_Q8_0,
            GGML_REC_Q4_K_Q5_K,
            GGML_REC_Q5_K_Q6_K,
            GGML_REC_Q4_K_Q6_K,
            GGML_REC_Q5_K_Q5_K,
            GGML_REC_IQ2_S_IQ3_XXS,
            GGML_REC_IQ2_S_IQ3_S,
            GGML_REC_IQ3_XXS_IQ3_S,
            GGML_REC_IQ3_XXS_IQ4_XS,
            GGML_REC_IQ3_S_IQ4_XS,
            GGML_REC_IQ3_S_Q4_K,
            GGML_REC_IQ4_XS_Q4_K,
            GGML_REC_Q4_K_Q4_K,
            GGML_REC_IQ4_XS_Q5_K,
            GGML_REC_Q6_K_Q6_K,
            GGML_REC_IQ1_M_IQ1_M,
            GGML_REC_IQ2_XXS_IQ1_M,
            GGML_REC_IQ2_XXS_IQ2_XXS,
            GGML_REC_IQ2_XS_IQ1_M,
            GGML_REC_IQ2_XXS_IQ2_XS,
            GGML_REC_IQ1_M_IQ2_XXS,
            GGML_REC_IQ2_XS_IQ2_XXS,
            GGML_REC_IQ2_XS_IQ2_XS,
            GGML_REC_NVFP4_NVFP4,
        )
    }
)
NUMERIC_FORMATS = MappingProxyType(
    {
        **DIRECT_FORMATS,
        **QUANT_FORMATS,
        **NVFP4_FORMATS,
        **MXFP4_FORMATS,
        **FP8_ROW_FORMATS,
        **GGML_BLOCK_FORMATS,
        **GGML_RECORD_FORMATS,
    }
)


def ggml_record_format(gate_up: str, down: str) -> GgmlExpertRecordFormat:
    """The record format of an expert whose gate/up and down matrices use these GGML formats."""

    for item in GGML_RECORD_FORMATS.values():
        if (item.gate_up.name, item.down.name) == (gate_up, down):
            return item
    raise ValueError(f"no expert record format holds {gate_up} gate/up with {down} down")


_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1_word(word: int) -> float:
    """Decode one exact four-bit E2M1 word, including signed zero."""

    if type(word) is not int or not 0 <= word <= 0xF:
        raise ValueError("E2M1 word must be an integer in [0, 15]")
    magnitude = _E2M1_MAGNITUDES[word & 0x7]
    return math.copysign(magnitude, -1.0 if word & 0x8 else 1.0)


def decode_e4m3fn_word(word: int) -> float:
    """Decode one exact eight-bit E4M3FN word."""

    if type(word) is not int or not 0 <= word <= 0xFF:
        raise ValueError("E4M3FN word must be an integer in [0, 255]")
    sign = -1.0 if word & 0x80 else 1.0
    exponent = (word >> 3) & 0xF
    fraction = word & 0x7
    if exponent == 0:
        if fraction == 0:
            return math.copysign(0.0, sign)
        return sign * fraction * (2.0**-9)
    if exponent == 0xF and fraction == 0x7:
        return math.copysign(math.nan, sign)
    return sign * (1.0 + fraction / 8.0) * (2.0 ** (exponent - 7))


def valid_nvfp4_scale_word(word: int) -> bool:
    """Return whether *word* is an admitted nonnegative finite E4M3FN scale."""

    return type(word) is int and 0 <= word <= 0xFF and word & 0x80 == 0 and word != 0x7F


# The largest admitted MXFP4 scale word. With it every E2M1 value times 2^(s - 127) is a finite FP32
# (6 * 2^125 < 2^128); 253 and 254 would overflow FP32 for some codes, and 255 is E8M0's NaN.
MXFP4_MAX_SCALE_WORD = 252


def decode_e8m0_word(word: int) -> float:
    """Decode one E8M0 word: 2^(word - 127) for 0..254; 255 is NaN."""

    if type(word) is not int or not 0 <= word <= 0xFF:
        raise ValueError("E8M0 word must be an integer in [0, 255]")
    return math.nan if word == 0xFF else math.ldexp(1.0, word - 127)


def valid_mxfp4_scale_word(word: int) -> bool:
    """Return whether *word* is an admitted MXFP4 scale: E8M0 0..252 (tensor-formats.md Section 3.7)."""

    return type(word) is int and 0 <= word <= MXFP4_MAX_SCALE_WORD


def valid_fp8_weight_word(word: int) -> bool:
    """Return whether *word* is a finite E4M3FN weight code."""

    return type(word) is int and 0 <= word <= 0xFF and (word & 0x7F) != 0x7F


def valid_fp8_row_scale_word(word: int) -> bool:
    """Return whether *word* is a nonnegative finite BF16 multiplier."""

    if type(word) is not int or not 0 <= word <= 0xFFFF or word & 0x8000:
        return False
    value = struct.unpack("<f", struct.pack("<I", word << 16))[0]
    return math.isfinite(value)


def valid_positive_fp32_word(word: int) -> bool:
    """Return whether an IEEE binary32 word represents a finite positive value."""

    if type(word) is not int or not 0 <= word <= 0xFFFFFFFF:
        return False
    value = struct.unpack("<f", struct.pack("<I", word))[0]
    return math.isfinite(value) and value > 0.0


def get_format(name: str) -> NumericFormat:
    """Return the registered format named *name*."""

    try:
        return NUMERIC_FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown numeric format: {name!r}") from None


__all__ = [
    "BF16",
    "FP32",
    "INT32",
    "Q4_G64_FP16",
    "Q5_G64_FP16",
    "Q6_G64_FP16",
    "Q8_G32_FP16",
    "NVFP4",
    "MXFP4",
    "MXFP4_MAX_SCALE_WORD",
    "FP8_E4M3FN_ROW_BF16",
    "GGML_Q8_0",
    "GGML_Q4_K",
    "GGML_Q5_K",
    "GGML_Q6_K",
    "GGML_IQ2_XXS",
    "GGML_IQ2_XS",
    "GGML_IQ3_XXS",
    "GGML_IQ4_NL",
    "GGML_IQ3_S",
    "GGML_IQ2_S",
    "GGML_IQ4_XS",
    "GGML_IQ1_M",
    "GGML_Q2_0",
    "GGML_REC_IQ2_S_Q2_0",
    "GGML_REC_IQ2_XXS_Q2_0",
    "GGML_REC_IQ1_M_Q2_0",
    "GGML_REC_Q2_0_Q2_0",
    "GGML_REC_IQ2_XS_Q2_0",
    "GGML_REC_IQ2_XS_IQ4_NL",
    "GGML_REC_IQ2_XXS_IQ4_NL",
    "GGML_REC_IQ2_S_IQ4_NL",
    "GGML_REC_IQ3_XXS_Q2_0",
    "GGML_REC_IQ3_XXS_IQ4_NL",
    "GGML_REC_IQ3_S_Q2_0",
    "GGML_REC_IQ3_S_IQ4_NL",
    "GGML_REC_IQ4_XS_IQ4_NL",
    "GGML_REC_Q8_0_Q8_0",
    "GGML_REC_Q4_K_Q5_K",
    "GGML_REC_Q5_K_Q6_K",
    "GGML_REC_Q4_K_Q6_K",
    "GGML_REC_Q5_K_Q5_K",
    "GGML_REC_IQ2_S_IQ3_XXS",
    "GGML_REC_IQ2_S_IQ3_S",
    "GGML_REC_IQ3_XXS_IQ3_S",
    "GGML_REC_IQ3_XXS_IQ4_XS",
    "GGML_REC_IQ3_S_IQ4_XS",
    "GGML_REC_IQ3_S_Q4_K",
    "GGML_REC_IQ4_XS_Q4_K",
    "GGML_REC_Q4_K_Q4_K",
    "GGML_REC_IQ4_XS_Q5_K",
    "GGML_REC_Q6_K_Q6_K",
    "GGML_REC_IQ1_M_IQ1_M",
    "GGML_REC_IQ2_XXS_IQ1_M",
    "GGML_REC_IQ2_XXS_IQ2_XXS",
    "GGML_REC_IQ2_XS_IQ1_M",
    "GGML_REC_IQ2_XXS_IQ2_XS",
    "GGML_REC_IQ1_M_IQ2_XXS",
    "GGML_REC_IQ2_XS_IQ2_XXS",
    "GGML_REC_IQ2_XS_IQ2_XS",
    "DIRECT_FORMATS",
    "QUANT_FORMATS",
    "NVFP4_FORMATS",
    "MXFP4_FORMATS",
    "FP8_ROW_FORMATS",
    "GGML_BLOCK_FORMATS",
    "GGML_RECORD_FORMATS",
    "NUMERIC_FORMATS",
    "DirectFormat",
    "QuantFormat",
    "Nvfp4Format",
    "Mxfp4Format",
    "Fp8RowFormat",
    "GgmlBlockFormat",
    "GgmlExpertRecordFormat",
    "NumericFormat",
    "get_format",
    "ggml_record_format",
    "decode_e2m1_word",
    "decode_e4m3fn_word",
    "decode_e8m0_word",
    "valid_fp8_row_scale_word",
    "valid_fp8_weight_word",
    "valid_mxfp4_scale_word",
    "valid_nvfp4_scale_word",
    "valid_positive_fp32_word",
]
