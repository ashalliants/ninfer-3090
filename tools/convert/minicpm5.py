"""MiniCPM5-15B-A2.5B (openbmb) architecture adapter.

The checkpoint is a plain BF16 safetensors tree (``MiniCPM5MoEForCausalLM``): 28 layers, hidden 2048,
32Q/2KV head128 gated attention, layer 0 a dense SwiGLU MLP (intermediate 8192), layers 1-27 MoE with
160 routed experts (top-16, sigmoid+bias routing, intermediate 512) plus one ungated shared expert.
Attention reads ``self_attn.q_proj`` [8192, 2048] whose rows are per-head [query 128 | gate 128] blocks
(HF: view [..., heads, 2*head_dim] then chunk), so query/gate split exactly as the Qwen3.5 adapter's
does. Experts are stored as per-expert tensors (``mlp.experts.{e}.{gate,up,down}_proj``), not one fused
bank. The router is ``mlp.gate.weight`` BF16 [160, 2048] with the FP32 ``e_score_correction_bias``; there
is no shared-expert gate row (the shared expert is ungated), so no ``shared_score`` parameter exists.
"""

from __future__ import annotations


from .model import Model
from .qwen3_5 import _Builder as QwenBuilder, _f32, _fixed, _positive
from .resources import load_resources

ARCHITECTURE = "MiniCPM5MoEForCausalLM"
MODEL_TYPE = "minicpm5_text"


def is_minicpm5(config: dict) -> bool:
    architectures = config.get("architectures")
    return isinstance(architectures, list) and len(architectures) == 1 and architectures[0] == ARCHITECTURE


def text_config(source: dict) -> dict:
    """The engine's text config from MiniCPM5's config.json."""
    if not is_minicpm5(source):
        raise ValueError(f"unsupported MiniCPM5 architecture {source.get('architectures')!r}")
    _fixed(source, "model_type", "minicpm5_moe", "text")
    _fixed(source, "hidden_act", "silu", "text")
    _fixed(source, "attention_bias", False, "text")
    _fixed(source, "use_gated_attention", True, "text")
    _fixed(source, "tie_word_embeddings", False, "text")
    if source.get("rope_scaling") is not None:
        raise ValueError("text: scaled RoPE is not implemented")
    result = {"architectures": [ARCHITECTURE], "model_type": MODEL_TYPE, "tie_word_embeddings": False}
    for key in (
        "hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings", "num_attention_heads",
        "num_key_value_heads", "head_dim", "intermediate_size", "moe_intermediate_size", "n_routed_experts",
        "num_experts_per_tok", "n_shared_experts",
    ):
        result[key] = _positive(source.get(key), "text." + key)
    if result["num_attention_heads"] % result["num_key_value_heads"] or result["head_dim"] % 2:
        raise ValueError("text: invalid attention geometry")
    if result["num_experts_per_tok"] > result["n_routed_experts"]:
        raise ValueError("text: selected experts exceed expert count")
    if result["n_shared_experts"] != 1:
        raise ValueError("text: MiniCPM5 carries exactly one shared expert")
    result["rms_norm_eps"] = _f32(source.get("rms_norm_eps"), "text.rms_norm_eps")
    result["routed_scaling_factor"] = _f32(source.get("routed_scaling_factor"), "text.routed_scaling_factor")
    first_dense = source.get("first_k_dense_replace", 1)
    if not isinstance(first_dense, int) or isinstance(first_dense, bool) or first_dense < 0:
        raise ValueError("text.first_k_dense_replace must be a nonnegative integer")
    if first_dense >= result["num_hidden_layers"]:
        raise ValueError("text: MiniCPM5 needs at least one sparse layer")
    layer_types = source.get("mlp_layer_types")
    if layer_types is not None:
        expected = ["dense"] * first_dense + ["sparse"] * (result["num_hidden_layers"] - first_dense)
        if list(layer_types) != expected:
            raise ValueError("text.mlp_layer_types must be dense layers first, then sparse layers")
    result["first_k_dense_replace"] = first_dense
    # Full rotary over the whole head (the engine's MRoPE-shaped rope block with one section).
    result["rope_parameters"] = {
        "rope_theta": _f32(source.get("rope_theta"), "text.rope_theta"),
        "partial_rotary_factor": 1.0,
        "mrope_section": [result["head_dim"] // 2, 0, 0],
    }
    result["layer_types"] = ["full_attention"] * result["num_hidden_layers"]
    return result


class _Builder(QwenBuilder):
    def attention(self, prefix, source_prefix, store, config):
        h, d = config["hidden_size"], config["head_dim"]
        q, k = config["num_attention_heads"] * d, config["num_key_value_heads"] * d
        for role, gate in (("query", False), ("gate", True)):
            ranges = tuple(
                (head * 2 * d + int(gate) * d, head * 2 * d + (int(gate) + 1) * d)
                for head in range(config["num_attention_heads"])
            )
            self.add(
                prefix + "attention/" + role,
                store,
                source_prefix + "self_attn.q_proj.weight",
                (q, h),
                source_shape=(2 * q, h),
                rows=ranges,
                inputs=(prefix + "mixer_input",),
            )
        for role, source in (("key", "k_proj"), ("value", "v_proj")):
            self.add(
                prefix + "attention/" + role,
                store,
                source_prefix + "self_attn." + source + ".weight",
                (k, h),
                inputs=(prefix + "mixer_input",),
            )
        self.add(
            prefix + "attention/output",
            store,
            source_prefix + "self_attn.o_proj.weight",
            (h, q),
            inputs=(prefix + "attention/gated_output",),
        )
        roles = [prefix + "attention/" + role for role in ("query", "key", "gate", "value")]
        self.group(*roles)
        self.group(*roles[:2])
        self.group(*roles[2:])

    def moe(self, prefix, source_prefix, store, config):
        h, e = config["hidden_size"], config["n_routed_experts"]
        ir, shared = config["moe_intermediate_size"], config["moe_intermediate_size"]
        sp, p = source_prefix + "mlp.", prefix + "moe/"
        self.add(p + "router", store, sp + "gate.weight", (e, h), inputs=(prefix + "ffn_input",))
        self.add(p + "router_bias", store, sp + "gate.e_score_correction_bias", (e,), direct="fp32")
        gate_up, downs = [], []
        for expert in range(e):
            ep = p + f"experts/{expert}/"
            esp = sp + f"experts.{expert}."
            for role in ("gate", "up"):
                self.add(
                    ep + role,
                    store,
                    esp + role + "_proj.weight",
                    (ir, h),
                    inputs=(prefix + "ffn_input",),
                )
                gate_up.append(ep + role)
            self.add(
                ep + "down",
                store,
                esp + "down_proj.weight",
                (h, ir),
                inputs=(ep + "product",),
            )
            downs.append(ep + "down")
        self.group(*gate_up)
        self.group(*downs)
        for role in ("gate", "up"):
            self.add(
                p + "shared/" + role,
                store,
                sp + "shared_experts." + role + "_proj.weight",
                (shared, h),
                inputs=(prefix + "ffn_input",),
            )
        self.add(
            p + "shared/down",
            store,
            sp + "shared_experts.down_proj.weight",
            (h, shared),
            inputs=(p + "shared/product",),
        )
        self.group(p + "shared/gate", p + "shared/up")

    def block(self, prefix, source_prefix, store, config, layer):
        h = config["hidden_size"]
        self.add(prefix + "input_norm", store, source_prefix + "input_layernorm.weight", (h,))
        self.attention(prefix, source_prefix, store, config)
        self.add(
            prefix + "post_attention_norm",
            store,
            source_prefix + "post_attention_layernorm.weight",
            (h,),
        )
        if layer < config["first_k_dense_replace"]:
            self.dense(prefix, source_prefix, store, h, config["intermediate_size"])
        else:
            self.moe(prefix, source_prefix, store, config)


def build_model(base, *, components=("text",), companions=None, resource_overrides=None) -> Model:
    if tuple(components) != ("text",):
        raise ValueError("MiniCPM5 takes the text component only")
    config = text_config(base.config)
    records = {"text": {"config": config}}
    refs, resources, count, special = load_resources(base.root, vocab_size=config["vocab_size"],
                                                     overrides=resource_overrides)
    for component, resource_refs in refs.items():
        records[component]["resources"] = resource_refs
    model = Model(records, resources=resources, token_count=count, special_token_ids=special)
    builder = _Builder(model)
    h, r = config["hidden_size"], config["vocab_size"]
    builder.add("text/token_embedding", base, "model.embed_tokens.weight", (r, h))
    builder.add("text/output_head", base, "lm_head.weight", (r, h), inputs=("text/final_hidden",))
    builder.add("text/final_norm", base, "model.norm.weight", (h,))
    for i in range(config["num_hidden_layers"]):
        builder.block(f"text/layers/{i}/", f"model.layers.{i}.", base, config, i)
    return model
