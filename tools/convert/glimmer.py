"""Muse Glimmer 1.5 architecture adapter (docs/maintainer/glimmer-model.md).

Meta's ``Muse-Glimmer-1.5-30B-INT4`` checkpoint stores every text matrix as ``fractional_q4``: uint4 codes,
one FP16 scale ``s`` and one FP16 fractional offset ``o`` per 256 values along K, ``w = (q + o) * s``
(packed_quant_config.json). This adapter maps it onto the Qwen3.5 family's logical names and exposes each
matrix two ways:

* its values (FP32, the trained weights), for direct BF16 storage (the token embedding: every trained value
  is a BF16 word, so BF16 holds it exactly) or any other recipe;
* its exact rows as ``ggml_q4_k`` blocks (``fq4_q4k_blocks``): one Q4_K super-block per group, the stored
  codes unchanged, ``d = s``, every sub-block scale and min 1 and ``dmin = fp16(-o * s)``. The Q4_K value
  ``d * q - dmin`` differs from ``(q + o) * s`` only by the FP16 rounding of ``o * s`` (at most half an ulp
  of it, far below the BF16 rounding the trained values already carry); no code is re-rounded.

The vision tower comes from the full-precision checkpoint (``Muse-Glimmer-1.5-30B``, ``--source vision=DIR``;
only the shards holding ``model.vision_*`` are read) and keeps every BF16 word. It is Qwen3.5's tower with a
different patch projection, position sampling, window attention and projector, so it takes that tower's logical
names; two matrices have their columns reordered so that the shared encoder feeds them (``add_vision``).

The DFlash2 drafter (``Muse-Glimmer-1.5-30B-assistant``) is the Qwen3-style ``DFlash2DraftModel`` the Qwen3.5
adapter already maps (qwen3_5.draft_config / _Builder.draft).
"""

from __future__ import annotations

import json
import struct
from math import isfinite, isqrt
from typing import Mapping

import numpy as np
import torch

from .model import Model, Parameter
from .qwen3_5 import _Builder as QwenBuilder, _f32, _fixed, _positive, draft_config
from .resources import VISION_RESOURCES, load_resources
from .sources.logical import EncodedRows, LogicalSource, permute_columns, select_rows
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURE = "MuseGlimmerForCausalLM"
MODEL_TYPE = "muse_glimmer_text"
VISION_MODEL_TYPE = "muse_glimmer_vision"
_SOURCE_ARCHITECTURES = ("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM")
GROUP = 256
Q4K_BLOCK_BYTES = 144
# Every 6-bit sub-block scale and min is 1 (ggml get_scale_min_k4): bytes 0-3 the scales of j < 4, 4-7 their
# mins, 8-11 the low four bits of j >= 4's scale and min (and no high bits).
_Q4K_UNIT_SCALES = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0x11, 0x11, 0x11, 0x11], dtype=np.uint8)


def is_glimmer(config: dict) -> bool:
    architectures = config.get("architectures")
    return isinstance(architectures, list) and len(architectures) == 1 and architectures[0] in _SOURCE_ARCHITECTURES


def text_config(source: dict) -> dict:
    """The engine's text config from Meta's config.json (its ``text_config``)."""
    if not is_glimmer(source):
        raise ValueError(f"unsupported Muse Glimmer architecture {source.get('architectures')!r}")
    raw = source.get("text_config", source)
    _fixed(raw, "model_type", MODEL_TYPE, "text")
    _fixed(raw, "hidden_activation", "silu", "text")
    _fixed(raw, "attention_bias", False, "text")
    _fixed(raw, "tie_word_embeddings", False, "text")
    rope = raw.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError("text: scaled RoPE is not implemented")
    result = {"architectures": [ARCHITECTURE], "model_type": MODEL_TYPE, "tie_word_embeddings": False}
    for key in (
        "hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings", "num_attention_heads",
        "num_key_value_heads", "head_dim", "intermediate_size", "sliding_window",
    ):
        result[key] = _positive(raw.get(key), "text." + key)
    if result["num_attention_heads"] % result["num_key_value_heads"] or result["head_dim"] % 2:
        raise ValueError("text: invalid attention geometry")
    for key in ("rms_norm_eps", "post_norm_eps", "qk_scale_factor", "output_multiplier", "final_logit_softcapping"):
        result[key] = _f32(raw.get(key), "text." + key)
    result["rope_theta"] = _f32(rope.get("rope_theta", raw.get("rope_theta")), "text.rope_theta")
    layers = raw.get("layer_types")
    if (
        not isinstance(layers, list)
        or len(layers) != result["num_hidden_layers"]
        or any(k not in ("full_attention", "sliding_attention") for k in layers)
    ):
        raise ValueError("text.layer_types must describe every block")
    # Global (full) layers carry no position encoding: their layer_rope_theta is 0, the sliding ones the RoPE theta.
    thetas = raw.get("layer_rope_theta")
    if thetas is not None:
        if not isinstance(thetas, list) or len(thetas) != len(layers):
            raise ValueError("text.layer_rope_theta must describe every block")
        for i, (kind, theta) in enumerate(zip(layers, thetas)):
            expected = 0 if kind == "full_attention" else result["rope_theta"]
            if theta != expected:
                raise ValueError(f"text.layer_rope_theta[{i}]: {theta!r} is not {expected!r} for a {kind} layer")
    result["layer_types"] = list(layers)
    return result


def vision_config(source: dict, processor: dict, text: dict) -> dict:
    """The engine's vision config from config.json and processor_config.json."""
    raw = source.get("vision_config")
    if not isinstance(raw, dict):
        raise ValueError("Vision requires vision_config")
    _fixed(raw, "model_type", VISION_MODEL_TYPE, "vision")
    _fixed(raw, "hidden_act", "gelu", "vision")
    _fixed(raw, "use_ij_pos_encoding", True, "vision")
    _fixed(source, "projector_hidden_act", "gelu", "vision")
    rope = raw.get("rope_parameters") or {}
    _fixed(rope, "rope_type", "default", "vision")
    result = {"model_type": VISION_MODEL_TYPE}
    for key, field in (
        ("depth", "num_hidden_layers"), ("hidden_size", "hidden_size"), ("intermediate_size", "intermediate_size"),
        ("num_heads", "num_attention_heads"), ("patch_size", "patch_size"), ("temporal_patch_size", "patch_temporal"),
        ("spatial_merge_size", "merge_size"), ("num_position_embeddings", "max_position_embeddings"),
    ):
        result[key] = _positive(raw.get(field), "vision." + field)
    h, merge, side = result["hidden_size"], result["spatial_merge_size"], isqrt(result["num_position_embeddings"])
    if h % result["num_heads"] or (h // result["num_heads"]) % 4 or side % merge:
        raise ValueError("Vision head or position geometry is invalid")
    if (raw.get("pos_emb_height"), raw.get("pos_emb_width")) != (side, side):
        raise ValueError("vision: the position table must be square")
    _fixed(source, "out_hidden_size", h * merge * merge, "vision")
    layers = raw.get("layer_types")
    if (
        not isinstance(layers, list)
        or len(layers) != result["depth"]
        or any(kind not in ("full_attention", "window_attention") for kind in layers)
    ):
        raise ValueError("vision.layer_types must describe every block")
    result["layer_types"] = list(layers)
    result["layer_norm_eps"] = _f32(raw.get("layer_norm_eps"), "vision.layer_norm_eps")
    result["rope_theta"] = _f32(rope.get("rope_theta"), "vision.rope_theta")
    result["projector_hidden_size"] = _positive(source.get("projector_hidden_size"), "vision.projector_hidden_size")
    result["projector_norm_eps"] = text["rms_norm_eps"]
    result["max_image_tokens"] = _positive(processor["image_processor"].get("max_image_tokens"), "max_image_tokens")
    return result


# --------------------------------------------------------------------------- fractional_q4 source


def _fp16_words(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).astype(np.float16)


def fq4_q4k_blocks(packed: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """fractional_q4 rows (uint8 [N, K/2], FP16 [N, K/256] twice) -> ggml_q4_k blocks uint8 [N, K/256 * 144].

    Meta packs value 2j in the low nibble of byte j; Q4_K's 64-value chunk c keeps values 64c..64c+31 in the low
    nibbles of qs[32c..32c+31] and 64c+32..64c+63 in their high nibbles.
    """
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    n, half = packed.shape
    groups = half * 2 // GROUP
    s = np.ascontiguousarray(scale, dtype=np.float16).reshape(n, groups)
    o = np.ascontiguousarray(offset, dtype=np.float16).reshape(n, groups)
    if not (np.isfinite(s).all() and np.isfinite(o).all()):
        raise ValueError("fractional_q4 scales and offsets must be finite")
    codes = np.stack((packed & 0x0F, packed >> 4), axis=-1).reshape(n, groups, 4, 2, 32)  # [n, g, chunk, half, l]
    qs = (codes[:, :, :, 0, :] | (codes[:, :, :, 1, :] << 4)).reshape(n, groups, 128)
    dmin = _fp16_words(-(o.astype(np.float32) * s.astype(np.float32)))
    if not np.isfinite(dmin).all():
        raise ValueError("fractional_q4 offset * scale overflows FP16")
    out = np.empty((n, groups, Q4K_BLOCK_BYTES), dtype=np.uint8)
    out[:, :, 0:2] = s.view(np.uint8).reshape(n, groups, 2)
    out[:, :, 2:4] = dmin.view(np.uint8).reshape(n, groups, 2)
    out[:, :, 4:16] = _Q4K_UNIT_SCALES
    out[:, :, 16:] = qs
    return out.reshape(n, groups * Q4K_BLOCK_BYTES)


def fq4_values(packed: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """The trained values, FP32 [N, K]: (q + o) * s per group, rounded to BF16 as Meta's dequant does."""
    packed = np.asarray(packed, dtype=np.uint8)
    n = packed.shape[0]
    q = np.stack((packed & 0x0F, packed >> 4), axis=-1).reshape(n, -1, GROUP).astype(np.float32)
    s = np.asarray(scale, dtype=np.float16).astype(np.float32).reshape(n, -1, 1)
    o = np.asarray(offset, dtype=np.float16).astype(np.float32).reshape(n, -1, 1)
    values = torch.from_numpy(((q + o) * s).reshape(n, -1))
    return values.to(torch.bfloat16).float().numpy()


def fq4_matrix_source(store: SafetensorsSource, prefix: str, shape: tuple[int, int]) -> LogicalSource:
    """A fractional_q4 matrix: its trained values, and its exact rows as ggml_q4_k blocks."""
    n, k = shape
    if k % GROUP:
        raise ValueError(f"{prefix}: K={k} is not a multiple of {GROUP}")
    names = {suffix: prefix + suffix for suffix in (".weight_packed", ".weight_scale", ".weight_offset")}
    for suffix, (dtype, dims) in {
        ".weight_packed": ("U8", (n, k // 2)),
        ".weight_scale": ("F16", (n, k // GROUP)),
        ".weight_offset": ("F16", (n, k // GROUP)),
    }.items():
        info = store.describe(names[suffix])
        if info.dtype != dtype or tuple(info.shape) != dims:
            raise ValueError(f"{names[suffix]}: expected {dtype} {dims}, got {info.dtype} {tuple(info.shape)}")

    def rows(begin: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        packed = store.read_flat(names[".weight_packed"], begin * k // 2, end * k // 2).numpy().reshape(-1, k // 2)
        g = k // GROUP
        scale = store.read_flat(names[".weight_scale"], begin * g, end * g).numpy().reshape(-1, g)
        offset = store.read_flat(names[".weight_offset"], begin * g, end * g).numpy().reshape(-1, g)
        return packed, scale, offset

    def read_values(begin: int, end: int) -> torch.Tensor:
        first, last = begin // k, -(-end // k)
        values = fq4_values(*rows(first, last)).reshape(-1)
        return torch.from_numpy(values[begin - first * k : end - first * k].copy())

    def read_encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin <= end <= n:
            raise ValueError(f"{prefix}: encoded rows [{begin},{end}) outside {n}")
        blocks = fq4_q4k_blocks(*rows(begin, end))
        return EncodedRows("ggml_q4_k", torch.from_numpy(blocks), torch.empty((end - begin, 0), dtype=torch.uint8))

    return LogicalSource((n, k), f"{store.path}:{prefix}", read_values, read_encoded)


def encoded_format(parameter: Parameter) -> str | None:
    """The block format a parameter's encoded rows are in (its fractional_q4 source), else None."""
    source = parameter.source
    if source.read_encoded is None or len(parameter.shape) != 2:
        return None
    return source.read_encoded(0, 1).format


# --------------------------------------------------------------------------- the model


class _Builder(QwenBuilder):
    def validate_source(self, selected, original, name):
        if selected is not original and name.startswith("text/"):
            raise ValueError(f"{name}: Glimmer text parameters come from the base checkpoint only")
        if not name.startswith("text/"):
            super().validate_source(selected, original, name)

    def text_matrix(self, name, store, source_name, shape, *, inputs=(), rows=None):
        """A fractional_q4 text matrix (``source_name`` its module prefix, e.g. ``...q_proj``)."""
        shape = tuple(shape)

        def factory(selected, format=None):
            self.validate_source(selected, store, name)
            if format not in (None, "ggml_q4_k"):
                raise ValueError(f"{name}: the fractional_q4 source maps exactly onto ggml_q4_k only")
            source_shape = shape if rows is None else (rows[1], shape[1])
            ref = fq4_matrix_source(selected, source_name, source_shape)
            return select_rows(ref, (rows,)) if rows is not None else ref

        self.model.add(Parameter(name, shape, factory(store), factory, tuple(inputs), "bf16", residency="text"))

    def text_vector(self, name, store, source_name, shape):
        shape = tuple(shape)

        def factory(selected, format=None):
            self.validate_source(selected, store, name)
            if format is not None:
                raise ValueError(f"{name}: a norm weight has no encoded source")
            return tensor_source(selected, source_name, shape)

        self.model.add(Parameter(name, shape, factory(store), factory, (), "bf16", residency="text"))

    def glimmer_block(self, prefix, source_prefix, store, config):
        h, d = config["hidden_size"], config["head_dim"]
        q, kv, ff = config["num_attention_heads"] * d, config["num_key_value_heads"] * d, config["intermediate_size"]
        sp = source_prefix
        self.text_vector(prefix + "input_norm", store, sp + "input_layernorm.weight", (h,))
        for role, field, rows in (("query", "q_proj", q), ("key", "k_proj", kv), ("value", "v_proj", kv),
                                  ("gate", "gate_proj", q)):
            self.text_matrix(prefix + "attention/" + role, store, sp + "self_attn." + field, (rows, h),
                             inputs=(prefix + "mixer_input",))
        self.text_matrix(prefix + "attention/output", store, sp + "self_attn.o_proj", (h, q),
                         inputs=(prefix + "attention/gated_output",))
        roles = [prefix + "attention/" + role for role in ("query", "key", "gate", "value")]
        self.group(*roles)
        self.group(*roles[:2])
        self.group(*roles[2:])
        self.text_vector(prefix + "attention_output_norm", store, sp + "post_attention_layernorm.weight", (h,))
        self.text_vector(prefix + "ffn_norm", store, sp + "pre_feedforward_layernorm.weight", (h,))
        for role in ("gate", "up"):
            self.text_matrix(prefix + "mlp/" + role, store, sp + "mlp." + role + "_proj", (ff, h),
                             inputs=(prefix + "ffn_input",))
        self.text_matrix(prefix + "mlp/down", store, sp + "mlp.down_proj", (h, ff), inputs=(prefix + "mlp/product",))
        self.group(prefix + "mlp/gate", prefix + "mlp/up")
        self.text_vector(prefix + "ffn_output_norm", store, sp + "post_feedforward_layernorm.weight", (h,))


def patch_columns(config: dict) -> torch.Tensor:
    """Our patch column (channel, frame, row, column) -> the checkpoint's (frame, channel, row, column)."""
    ps, pt = config["patch_size"], config["temporal_patch_size"]
    theirs = torch.arange(pt * 3 * ps * ps).reshape(pt, 3, ps, ps)
    return theirs.transpose(0, 1).reshape(-1)


def merge_columns(config: dict) -> torch.Tensor:
    """The merged block as its patches one after another -> the checkpoint's pixel shuffle, which interleaves them
    (value d of patch p at ``d * merge^2 + p``)."""
    h, block = config["hidden_size"], config["spatial_merge_size"] ** 2
    return torch.arange(h * block).reshape(h, block).T.reshape(-1)


def add_vision(model: Model, store: SafetensorsSource) -> None:
    """Adds the ``vision`` component from the full-precision checkpoint's directory."""
    text = model.config
    processor = json.loads((store.root / "processor_config.json").read_text(encoding="utf-8"))
    config = vision_config(store.config, processor, text)
    # The engine reads Qwen's two preprocessor resources; Meta keeps both in one file.
    references = {role: f"resource/vision/{role}" for role in VISION_RESOURCES}
    for role, section in zip(VISION_RESOURCES, ("image_processor", "video_processor")):
        value = processor[section]
        for field, key in (("patch_size", "patch_size"), ("temporal_patch_size", "temporal_patch_size"),
                           ("merge_size", "spatial_merge_size")):
            _fixed(value, field, config[key], section)
        model.resources[references[role]] = (json.dumps(value, indent=2) + "\n").encode()
    model.components["vision"] = {"config": config, "target": "text", "resources": references}

    builder = _Builder(model)
    h, width = config["hidden_size"], config["projector_hidden_size"]
    tower, merged = "model.vision_tower.", h * config["spatial_merge_size"] ** 2

    def reordered(name, source_name, shape, columns, inputs):
        def factory(selected, format=None):
            if format is not None:
                raise ValueError(f"{name}: a reordered matrix has no encoded source")
            return permute_columns(tensor_source(selected, source_name, shape), columns)

        model.add(Parameter(name, shape, factory(store), factory, inputs, "bf16", residency="vision"))

    patch = 3 * config["temporal_patch_size"] * config["patch_size"] ** 2
    reordered("vision/patch_embedding", tower + "patch_embedder.patch_embedding.weight", (h, patch),
              patch_columns(config), ("vision/patch_input",))
    builder.add("vision/position_embedding", store, tower + "patch_embedder.position_embedding_table.weight",
                (config["num_position_embeddings"], h))
    for role, field in (("pre_norm", "ln_pre"), ("merger/norm", "ln_post")):
        for kind in ("weight", "bias"):
            builder.add(f"vision/{role}_{kind}", store, f"{tower}{field}.{kind}", (h,))
    builder.vision_layers(store, config, tower + "layers.", fused=False, mlp="fc")
    reordered("vision/merger/fc1", "model.vision_adapter.fc1.weight", (width, merged), merge_columns(config),
              ("vision/merger/input",))
    builder.add("vision/merger/fc2", store, "model.vision_adapter.fc2.weight", (width, width),
                inputs=("vision/merger/activation",))
    builder.add("vision/merger/projection", store, "model.vision_projection.weight", (text["hidden_size"], width),
                inputs=("vision/merger/projection_input",))


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
) -> Model:
    selected = set(components)
    if "text" not in selected or selected - {"text", "vision", "dflash2"}:
        raise ValueError("Muse Glimmer takes the text component and optionally vision and dflash2")
    if "vision" in selected and "vision" not in (companions or {}):
        raise ValueError("vision requires --source vision=DIR, the full-precision Muse-Glimmer-1.5-30B checkpoint")
    companions = {} if companions is None else companions
    config = text_config(base.config)
    records = {"text": {"config": config}}
    if "dflash2" in selected:
        if "dflash2" not in companions:
            raise ValueError("selected dflash2 requires its source")
        draft = companions["dflash2"].config
        # The drafter's own config repeats the target's vocabulary specials and is otherwise Qwen3's.
        records["dflash2"] = {"config": draft_config(draft, config, "dflash2"), "target": "text"}
    refs, resources, count, special = load_resources(base.root, vocab_size=config["vocab_size"],
                                                     overrides=resource_overrides)
    for component, resource_refs in refs.items():
        records[component]["resources"] = resource_refs
    model = Model(records, resources=resources, token_count=count, special_token_ids=special)
    builder = _Builder(model)
    h, r = config["hidden_size"], config["vocab_size"]
    lm = "model.language_model."
    builder.text_matrix("text/token_embedding", base, lm + "embed_tokens", (r, h))
    head_inputs = ("text/final_hidden",) + (("dflash2/final_hidden",) if "dflash2" in selected else ())
    builder.text_matrix("text/output_head", base, "lm_head", (r, h), inputs=head_inputs)
    builder.text_vector("text/final_norm", base, lm + "norm.weight", (h,))
    for i in range(config["num_hidden_layers"]):
        builder.glimmer_block(f"text/layers/{i}/", lm + f"layers.{i}.", base, config)
    if "dflash2" in selected:
        cfg = records["dflash2"]["config"]
        if cfg["dflash_config"]["selector_top_k"] > count:
            raise ValueError("DFlash2 selector_top_k exceeds public token domain")
        builder.draft(companions["dflash2"], cfg, config, "dflash2")
    if "vision" in selected:
        add_vision(model, companions["vision"])
    return model


from pathlib import Path  # noqa: E402  (annotation only)
