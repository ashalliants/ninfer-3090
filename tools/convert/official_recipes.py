"""Official representation recipes built from the same public conversion functions."""

from __future__ import annotations

from .dsv4_model import dsv4_gguf
from . import glimmer
from .inkling2_model import inkling2_gguf
from .nemochonk import nemochonk
from .methods import cast_direct, fp8_row_maxabs, ggml_q4_k_quantize, grouped_absmax, import_encoded
from .qwen4_exp import (
    bound_volume_id,
    has_ple,
    encoded_format,
    expert_record_source,
    import_expert_records,
)

Q4 = "q4_g64_fp16"
Q5 = "q5_g64_fp16"
Q6 = "q6_g64_fp16"
Q8 = "q8_g32_fp16"
FP8 = "fp8_e4m3fn_row_bf16"


def _assign(recipe, name, format, *, source=None):
    method = grouped_absmax if format in (Q4, Q5, Q6, Q8) else cast_direct
    recipe.assign(name, format=format, method=method, source=source)


# The DFlash2 drafter projections a recipe may encode as Q4 when a Q8 drafter is a large share of
# every draft step's bytes. The fused query/key/value projection, which the context key/value Uses
# share, stays Q8 for its Q8-only three-output op.
DFLASH2_Q4_PROJECTIONS = (
    "/feature_projection",
    "/attention/output",
    "/mlp/gate",
    "/mlp/up",
    "/mlp/down",
)

def _optional(model, recipe):
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        if name.startswith("vision/"):
            if name == "vision/patch_embedding":
                format = Q6
            elif name.startswith("vision/merger/"):
                format = Q8
            elif name.endswith(
                ("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")
            ):
                format = Q4
            else:
                format = Q5
            _assign(recipe, name, format)
        elif name.startswith(("mtp/", "dflash/", "dflash2/")):
            if name.endswith(
                (
                    "/moe/router",
                    "/moe/shared_score",
                    "/attention_conv/kernel_projection",
                    "/mlp_conv/kernel_projection",
                    "/candidate_selector/hidden_projection",
                )
            ):
                continue
            _assign(recipe, name, Q8)
    for backend in ("dflash", "dflash2"):
        if backend not in model.components:
            continue
        layers = model.components[backend]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{backend}/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


def _dense_groupwise(model, recipe, vocabulary):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", vocabulary)
    _assign(recipe, "text/output_head", vocabulary)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        if name.endswith(
            (
                "/attention/query",
                "/attention/key",
                "/gdn/query",
                "/gdn/key",
                "/mlp/gate",
                "/mlp/up",
            )
        ):
            format = Q4
        else:
            format = Q5
        _assign(recipe, name, format)


def qwen3_6_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q6)


QWEN3_8_27B_LATE_LAYER = 36
QWEN3_8_27B_Q4_ROLES = (
    "/attention/query", "/attention/key", "/gdn/query", "/gdn/key", "/mlp/gate", "/mlp/up",
)
QWEN3_8_27B_LATE_Q4_ROLES = ("/attention/output", "/gdn/output", "/mlp/down")


# First layer at which each of the three roles that have both a Q4 and a Q5 kernel switches from Q4
# to Q5; every layer before it is Q4. Chosen at the old rule's byte budget by
# ``python -m tools.convert.allocation --metric absolute`` (imatrix-weighted rounding error) and
# measured on the RTX 3090 against the previous rule (Q5 in layers 0-35, Q4 from 36): mean KLD to
# Q8_0 0.0318 -> 0.0288 on the first held-out file and 0.0197 -> 0.0183 on a second, never-used one,
# with the same text bytes. docs/maintainer/quality-trade-experiments.md has the rows, and the costs
# (DFlash2 draft acceptance on the bench corpus, Chinese Wikipedia perplexity).
QWEN3_8_27B_Q5_FROM_LAYER = {
    "/attention/output": 23,
    "/gdn/output": 24,
    "/mlp/down": 30,
}


def qwen3_8_27b_text_format(name):
    """The format `qwen3_8_27b` gives one text-layer projection (``text/layers/N/...``)."""

    layer = int(name.split("/")[2])
    if name.endswith(QWEN3_8_27B_Q4_ROLES):
        return Q4
    for role, first_q5_layer in QWEN3_8_27B_Q5_FROM_LAYER.items():
        if name.endswith(role):
            return Q5 if layer >= first_q5_layer else Q4
    return Q5


def qwen3_8_27b_legacy_text_format(name, late_layer=QWEN3_8_27B_LATE_LAYER):
    """The rule `qwen3_8_27b` shipped before the allocation above: Q5 for the three roles in layers
    0-35 and Q4 from ``late_layer``. Kept as the byte budget and baseline of
    ``tools.convert.allocation``."""

    layer = int(name.split("/")[2])
    if name.endswith(QWEN3_8_27B_Q4_ROLES):
        return Q4
    if name.endswith(QWEN3_8_27B_LATE_Q4_ROLES) and layer >= late_layer:
        return Q4
    return Q5


def imatrix_search(sources):
    """Recipe choice for the importance-weighted search encoder with the ``imatrix`` source."""

    return {
        "method": "grouped_search",
        "parameters": {"imatrix": str(sources["imatrix"].path), "negative_scales": True},
    }


def qwen3_8_27b(model, recipe, sources):
    """Qwen3.8-27B for one RTX 3090: the importance-weighted search encoder over every text matrix,
    a 4-bit embedding, a 6-bit head, and 5-bit mixer outputs and MLP down only in the later layers
    (``QWEN3_8_27B_Q5_FROM_LAYER``: attention output from layer 23, GDN output from 24, MLP down
    from 30), 4-bit before that.

    Requires ``--source imatrix=PATH``: a file from ``tools.convert.imatrix`` (the published one is
    imported from Unsloth's Qwen3.8-27B imatrix). Vision, MTP and draft components keep the
    grouped_absmax formats of ``_optional``. Measurements against the previous all-absmax layout
    are in model-cards/Qwen3.8-27B-NInfer-3090/README.md.
    """

    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    search = imatrix_search(sources)
    recipe.assign("text/token_embedding", format=Q4, **search)
    recipe.assign("text/output_head", format=Q6, **search)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        recipe.assign(name, format=qwen3_8_27b_text_format(name), **search)


def qwen3_6_35b_a3b(model, recipe, sources):
    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen3.5 MoE mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/a_projection",
                "/gdn/b_projection",
                "/moe/router",
                "/moe/shared_score",
            )
        ):
            continue
        if "/moe/experts/" in name:
            layer = int(name.split("/")[2])
            format = (
                (Q6 if layer in (34, 38, 39) else Q5) if name.endswith("/down") else Q4
            )
        else:
            format = Q8
        _assign(recipe, name, format)


def minicpm5_15b_a2_5b(model, recipe, sources):
    if "n_routed_experts" not in model.config:
        raise ValueError("this official recipe requires MiniCPM5 mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith("/moe/router"):
            continue
        if "/moe/experts/" in name:
            format = Q6 if name.endswith("/down") else Q4
        elif "/moe/shared/" in name or "/attention/" in name:
            format = Q8
        elif name.endswith("/down"):
            format = Q5
        else:
            format = Q4
        _assign(recipe, name, format)


def qwen3_6_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        layer = int(name.split("/")[2])
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        direct = (
            ("/attention/" in name and not name.endswith("/output") and layer < 24)
            or (name.endswith("/attention/output") and layer in (3, 7))
            or (name.endswith("/gdn/output") and layer == 4)
        )
        if direct:
            continue
        recipe.assign(
            name,
            format="nvfp4",
            method=import_encoded,
            source=model.source(name, quantized, "nvfp4"),
            activation_policy="AllowA4",
        )


def qwen3_8_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        source = model.source(name, quantized)
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            recipe.assign(name, source=source)
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        format = "nvfp4" if "/mlp/" in name and layer < 56 else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def _encoded_format(parameter):
    """The encoded format a parameter's own source provides, or None for plain tensors."""
    if parameter.source.read_encoded is None:
        return None
    try:
        return parameter.source.read_encoded(0, 1).format
    except ValueError as error:
        if "does not provide encoded rows" in str(error):
            return None
        raise


def qwen3_8_27b_nvfp4_qad(model, recipe, sources):
    """nvidia/Qwen3.8-27B-NVFP4-QAD: NVIDIA's quantization-aware-distilled checkpoint, imported word
    for word in the mix ModelOpt chose per matrix (``hf_quant_config.json``).

    NVFP4 (all MLP matrices, the head, and GDN input/output projections in 38 of the 48 GDN layers)
    keeps its codes and E4M3 group scales; its FP32 multiplier becomes the artifact's divisor, within
    one FP32 ULP (``modelopt_matrix_source``). FP8 (every full-attention projection and the other
    ten GDN layers' projections) keeps its codes, with the per-matrix FP32 scale rounded to the
    format's per-row BF16 multiplier: a gain error within 2**-8 per matrix (mean 0.13%, at most
    0.33% in this checkpoint). The BF16 embedding, which ModelOpt left unquantized, becomes
    ``q8_g32_fp16``; GDN a/b projections stay BF16. Vision and MTP use ``_optional``'s formats.

    ModelOpt's export keeps only 11 of the 15 MTP tensors, so ``--components ...,mtp`` needs
    ``--source mtp=DIR`` holding Qwen/Qwen3.8-27B's MTP tensors (its last shard); the 11 shared
    tensors are byte-identical to NVIDIA's.
    """

    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or not parameter.projection:
            continue
        if name == "text/token_embedding":
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        format = _encoded_format(parameter)
        if format not in ("nvfp4", FP8):
            raise ValueError(f"{name}: expected a ModelOpt NVFP4 or FP8 matrix, got {format}")
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def qwen4_exp_gguf(model, recipe, sources):
    """Qwen4Exp (Qwen3.8-Flash-Next and the dense or routed Qwen4 instances) from its GGUF, with
    every tensor stored exactly as in the GGUF. The quantization mix is the GGUF's own (llama.cpp's
    per-tensor types; docs/weight-conversion.md lists the IQ2/IQ3 mixes for each instance).

    Block tensors keep their GGML blocks through ``import_encoded`` (no requantization), each
    layer's routed experts become one ``ggml_expert_record_v1`` bank of per-expert records, and
    direct tensors keep their words (F16 widens to FP32). The PLE table is not an artifact
    object: it is the n-gram volume the model is bound to (a model without a PLE layer has none).
    GGML-format projections permit A8
    activations (ggml's Q8_1 activation path).
    """

    if model.config.get("model_type") != "qwen4_exp_text":
        raise ValueError("this official recipe requires the qwen4exp GGUF model")
    if has_ple(model.config):
        bound_volume_id(model)
    for name, parameter in model.parameters.items():
        bank = expert_record_source(parameter)
        if bank is not None:
            recipe.assign(
                name,
                format=bank.format,
                layout="ggml_expert_record_v1",
                method=import_expert_records,
                activation_policy="AllowA8",
            )
            recipe.group(name, shape=parameter.shape)
            continue
        format = encoded_format(parameter)
        if format is None:
            continue
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            activation_policy="AllowA8" if parameter.projection else None,
        )


def glimmer_vision_bf16(model, recipe, sources):
    """Muse Glimmer's vision tower, every trained BF16 word kept."""
    for name, parameter in model.parameters.items():
        if name.startswith("vision/") and parameter.projection:
            recipe.assign(name, format="bf16", method=cast_direct)


def glimmer_1_5_int4(model, recipe, sources):
    """Muse Glimmer 1.5 from Meta's INT4 QAT checkpoint, every trained text weight kept exactly.

    Each text matrix's fractional_q4 rows become ``ggml_q4_k`` blocks with the stored codes unchanged
    (tools/convert/glimmer.py ``fq4_q4k_blocks``), run on the GGML linears' A8 (Q8_1) activations, the
    arithmetic the model was trained for (dynamic INT8 activations). The token embedding is BF16, which
    holds every trained value exactly. The DFlash2 drafter (BF16 source) takes ggml's Q4_K quantization
    for its attention-output and MLP projections, Q4 for its feature projection and Q8 for the rest.
    The vision tower stays BF16.
    """
    if model.config.get("model_type") != glimmer.MODEL_TYPE:
        raise ValueError("this official recipe requires the Muse Glimmer model")
    _optional(model, recipe)
    glimmer_vision_bf16(model, recipe, sources)
    # The drafter's wide projections (BF16 source) take ggml's own Q4_K quantization, so they run on
    # the target's GGML Q4_K linears, small-T int8 route included (at Q8, or on the Q4 format's A16
    # routes, they cost a fifth of every draft-and-verify round). The feature projection's K, 5 x 6656,
    # has no GGML decode instance, so it takes the Q4 format.
    for name, parameter in model.parameters.items():
        if name == "dflash2/feature_projection":
            recipe.assign(name, format=Q4, method=grouped_absmax)
        elif name.startswith("dflash2/") and name.endswith(DFLASH2_Q4_PROJECTIONS):
            recipe.assign(
                name,
                format="ggml_q4_k",
                method=ggml_q4_k_quantize,
                activation_policy="AllowA8" if parameter.projection else None,
            )
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        format = glimmer.encoded_format(parameter)
        if format is None:
            continue
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            activation_policy="AllowA8" if parameter.projection else None,
        )


def nanbeige_bf16(model, recipe, sources):
    """Nanbeige in BF16 (direct): every projection and the embedding/head are stored as BF16.

    Intended for numerical verification against the HF reference, not for serving.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Nanbeige dense mathematics")
    for name, parameter in model.parameters.items():
        if parameter.projection:
            recipe.assign(name, format="bf16", method=cast_direct)


def nanbeige(model, recipe, sources):
    """Nanbeige for serving on one GPU: every projection stored BF16 direct.

    Q8 quantization, where used, is a load-time requantization (#800), not a stored
    representation: the stored tensors must stay resident BF16 because the program
    binds them through weight_tensor() (direct views only). The embedding and head are
    likewise BF16 direct; the non-projection norms stay direct BF16.
    """
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Nanbeige dense mathematics")
    for name, parameter in model.parameters.items():
        if parameter.projection:
            recipe.assign(name, format="bf16", method=cast_direct)


RECIPES = {
    "qwen3_6_27b": qwen3_6_27b,
    "qwen3_6_27b_nvfp4": qwen3_6_27b_nvfp4,
    "qwen3_8_27b": qwen3_8_27b,
    "qwen3_8_27b_nvfp4": qwen3_8_27b_nvfp4,
    "qwen3_8_27b_nvfp4_qad": qwen3_8_27b_nvfp4_qad,
    "qwen3_6_35b_a3b": qwen3_6_35b_a3b,
    "qwen4_exp_gguf": qwen4_exp_gguf,
    "dsv4_gguf": dsv4_gguf,
    "inkling2_gguf": inkling2_gguf,
    "glimmer_1_5_int4": glimmer_1_5_int4,
    "nemochonk": nemochonk,
    "nanbeige": nanbeige,
    "nanbeige_bf16": nanbeige_bf16,
    "minicpm5_15b_a2_5b": minicpm5_15b_a2_5b,
}
