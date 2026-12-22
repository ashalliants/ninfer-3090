"""Nanbeige architecture adapter: mathematical config, source axes, and packing groups.

Nanbeige is a dense, post-norm transformer with a plain RoPE GQA attention (no gate,
no query/key/value norms) and a dense SiLU (SwiGLU) MLP. The model is wrapped in a
`num_loops` native loop: each pass runs every one of the `num_hidden_layers` decoder
layers and, unless `skip_loop_final_norm` is set, applies the final norm after the pass.
"""

from __future__ import annotations

from math import isfinite
from pathlib import Path
import struct
from typing import Mapping

from .model import Model, Parameter
from .resources import load_resources
from .sources.logical import LogicalSource, select_rows, transpose_source
from .sources.safetensors import SafetensorsSource, tensor_source
from .sources.compressed_tensors import matrix_source

_TEXT_ARCHITECTURES = {"NanbeigeForCausalLM"}


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name}: expected a positive integer")
    return value


def _f32(value, name):
    if type(value) not in (float, int):
        raise ValueError(f"{name}: expected a real value")
    try:
        result = struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError(f"{name}: not representable as F32") from error
    if not isfinite(result) or result <= 0:
        raise ValueError(f"{name}: expected positive finite F32")
    return result


def _fixed(config, key, value, label):
    if key in config and (
        config[key] != value
        or isinstance(value, bool)
        and type(config[key]) is not bool
    ):
        raise ValueError(f"{label}.{key}: expected {value!r}, got {config[key]!r}")


def _has_model_config(source: SafetensorsSource) -> bool:
    return bool(
        source.config.keys()
        - {
            "quantization_config",
            "_name_or_path",
            "transformers_version",
            "torch_dtype",
            "dtype",
        }
    )


def text_config(source: dict, *, mtp: bool) -> dict:
    architectures = source.get("architectures")
    if (
        not isinstance(architectures, list)
        or len(architectures) != 1
        or architectures[0] not in _TEXT_ARCHITECTURES
    ):
        raise ValueError(f"unsupported Nanbeige text architecture {architectures!r}")
    raw = source.get("text_config", source)
    _fixed(raw, "hidden_act", "silu", "text")
    _fixed(raw, "attention_bias", False, "text")
    result = {
        "architectures": ["NanbeigeForCausalLM"],
        "model_type": "nanbeige_text",
    }
    for key in (
        "hidden_size",
        "vocab_size",
        "num_hidden_layers",
        "max_position_embeddings",
    ):
        result[key] = _positive(raw.get(key), "text." + key)
    tied = raw.get("tie_word_embeddings", source.get("tie_word_embeddings", False))
    if type(tied) is not bool:
        raise ValueError("text.tie_word_embeddings must be boolean")
    result["tie_word_embeddings"] = tied
    result["rms_norm_eps"] = _f32(raw.get("rms_norm_eps", 1e-6), "text.rms_norm_eps")
    for key in ("num_attention_heads", "num_key_value_heads", "head_dim"):
        result[key] = _positive(raw.get(key), "text." + key)
    if result["num_attention_heads"] % result["num_key_value_heads"]:
        raise ValueError("text attention heads must be divisible by KV heads")
    if (result["head_dim"], result["num_attention_heads"], result["num_key_value_heads"]) != (128, 48, 8):
        raise ValueError(
            "nanbeige converter supports only head_dim=128, 48 attention heads, 8 KV heads"
        )
    theta = _f32(raw.get("rope_theta", 10_000_000), "rope_theta")
    result["rope_parameters"] = {"rope_theta": theta}
    result["intermediate_size"] = _positive(
        raw.get("intermediate_size"), "text.intermediate_size"
    )
    num_loops = raw.get("num_loops", 1)
    if type(num_loops) is not int or num_loops < 1:
        raise ValueError("text.num_loops must be a positive integer")
    result["num_loops"] = num_loops
    skip = raw.get("skip_loop_final_norm", False)
    if type(skip) is not bool:
        raise ValueError("text.skip_loop_final_norm must be boolean")
    result["skip_loop_final_norm"] = skip
    result["num_layer_visits"] = result["num_hidden_layers"] * num_loops
    if mtp:
        raise ValueError("Nanbeige does not support an MTP component")
    return result


class _Builder:
    def __init__(self, model: Model):
        self.model = model

    def add(
        self,
        name,
        store,
        source_name,
        shape,
        *,
        inputs=(),
        direct="bf16",
        source_shape=None,
        offset=0,
        rows=None,
        transpose=None,
    ):
        shape = tuple(shape)
        original = shape if source_shape is None else tuple(source_shape)

        def factory(selected, format=None):
            selected_name = source_name
            if name.startswith("text/") and _has_model_config(selected):
                if "text_config" not in selected.config:
                    selected_name = selected_name.replace(
                        "model.language_model.", "model.", 1
                    )
                elif "text_config" not in store.config and selected_name.startswith(
                    "model."
                ):
                    selected_name = selected_name.replace(
                        "model.", "model.language_model.", 1
                    )
            if transpose is not None:
                if format is not None:
                    raise ValueError(f"{name}: transpose source requires value access")
                ref = tensor_source(selected, selected_name, original)
                return transpose_source(ref, transpose, shape)
            if len(original) == 2 and offset == 0:
                ref = matrix_source(selected, selected_name, original, format)
                return select_rows(ref, rows) if rows is not None else ref
            if format is not None:
                raise ValueError(f"{name}: provide an explicit encoded source mapping")
            return tensor_source(
                selected, selected_name, shape, offset=offset, source_shape=original
            )

        self.model.add(
            Parameter(
                name,
                shape,
                factory(store),
                factory,
                tuple(inputs),
                direct,
                residency=name.split("/", 1)[0],
            )
        )

    def group(self, *names):
        self.model.packing_groups.append(tuple(names))

    def attention(self, prefix, source_prefix, store, config):
        h, d = config["hidden_size"], config["head_dim"]
        q, k = config["num_attention_heads"] * d, config["num_key_value_heads"] * d
        for role, source in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            self.add(
                prefix + "attention/" + role,
                store,
                source_prefix + "self_attn." + source + ".weight",
                (q, h) if role == "query" else (k, h),
                inputs=(prefix + "mixer_input",),
            )
        self.add(
            prefix + "attention/output",
            store,
            source_prefix + "self_attn.o_proj.weight",
            (h, q),
            inputs=(prefix + "attention_output_input",),
        )
        self.group(prefix + "attention/query", prefix + "attention/key")
        self.group(prefix + "attention/value")

    def dense(self, prefix, source_prefix, store, h, intermediate):
        for role in ("gate", "up"):
            self.add(
                prefix + "mlp/" + role,
                store,
                source_prefix + "mlp." + role + "_proj.weight",
                (intermediate, h),
                inputs=(prefix + "ffn_input",),
            )
        self.add(
            prefix + "mlp/down",
            store,
            source_prefix + "mlp.down_proj.weight",
            (h, intermediate),
            inputs=(prefix + "mlp/product",),
        )
        self.group(prefix + "mlp/gate", prefix + "mlp/up")

    def block(self, prefix, source_prefix, store, config):
        h = config["hidden_size"]
        self.add(
            prefix + "input_norm", store, source_prefix + "input_layernorm.weight", (h,)
        )
        self.attention(prefix, source_prefix, store, config)
        self.add(
            prefix + "post_attention_norm",
            store,
            source_prefix + "post_attention_layernorm.weight",
            (h,),
        )
        self.dense(prefix, source_prefix, store, h, config["intermediate_size"])


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
) -> Model:
    if components != ("text",):
        raise ValueError("Nanbeige supports only the text component")
    config = text_config(base.config, mtp=False)
    records = {"text": {"config": config}}
    refs, resources, count, special = load_resources(
        base.root,
        vocab_size=config["vocab_size"],
        overrides=resource_overrides,
    )
    for component, resource_refs in refs.items():
        records[component]["resources"] = resource_refs
    # The tokenizer's public token domain (contiguous 0..max) is what is sampled from; it can be
    # smaller than the padded embedding vocabulary (the tail of the embedding is never sampled).
    config["unpadded_vocab_size"] = count
    model = Model(
        records, resources=resources, token_count=count, special_token_ids=special
    )
    builder = _Builder(model)
    h, r = config["hidden_size"], config["vocab_size"]
    text_prefix = "model.language_model." if "text_config" in base.config else "model."
    builder.add(
        "text/token_embedding", base, text_prefix + "embed_tokens.weight", (r, h)
    )
    head_source = (
        text_prefix + "embed_tokens.weight"
        if config["tie_word_embeddings"]
        else "lm_head.weight"
    )
    builder.add(
        "text/output_head", base, head_source, (r, h), inputs=("text/final_hidden",)
    )
    builder.add("text/final_norm", base, text_prefix + "norm.weight", (h,))
    for i in range(config["num_hidden_layers"]):
        builder.block(f"text/layers/{i}/", text_prefix + f"layers.{i}.", base, config)
    return model
