# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The architecture is the one vLLM implements as
# mistral_large5 (PR #75326, merge ca8a384c); tools/nemochonk/reference.py restates its mathematics.
"""NemoChonk-Nano-95B-A7B (Mistral 5 Nano) from Mistral's consolidated safetensors: the logical model.

The checkpoint (``params.json``, ``consolidated-*.safetensors``, ``tekken.json``) has 72 sublayers in
``hybrid_layer_pattern``: ``M`` a Gated DeltaProduct mixer, ``*`` a DSA sparse-attention mixer, ``-`` a dense FFN
and ``E`` a latent MoE. Each mixer opens a block and the FFN after it (if any) closes it, so the model is 40
blocks; a block's weights sit under the ``layers.N.`` prefixes of its sublayers. Every block reads and writes a
3-stream wide residual. Logical parameters (``text/blocks/B/...``, ``text/mtp/...``) are named by role, not by
sublayer.

Precision, all exact:

- **Routed experts** (MXFP4 codes and E8M0 scales, ``w1`` up [4096, 768] and ``w2`` down [768, 4096], no gate)
  become one ``mxfp4_up_down_record_v1`` bank per MoE block, ``.../moe/experts`` [512, 768, 4096]: the checkpoint
  bytes, unchanged (:func:`import_mxfp4_records`).
- **MXFP8 linears** (a BF16 master weight with a ``qscale_weight``: the DSA projections, the indexer's ``wq_b``, the
  dense and shared FFNs, ``mtp_linear``) are stored as the values the model was trained and served with,
  ``e4m3(clamp(w / s, +-448)) * s`` per 32 inputs (vLLM's ``quantize_weight_to_mxfp8``), which BF16 holds exactly.
  The master weights themselves differ from those values in most elements and are never used.
- **Everything else** keeps its words: BF16 as ``bf16`` (the GDP projections, router, latent projections, norms,
  wide-residual logits, embedding and head), F32 as ``fp32`` (router biases).

The tokenizer resources come from ``tekken.json`` (:mod:`tools.convert.tekken`) and the chat template from
``tools/chat_templates/mistral5.jinja``; ``--resource`` replaces any of them. The vision encoder is not converted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from tools.artifact.codecs.mxfp4 import pack_mxfp4_records
from tools.artifact.formats import MXFP4
from tools.artifact.layouts import MXFP4_UP_DOWN_RECORD_V1, mxfp4_record_geometry

from . import tekken
from .methods import PrepareRequest, PreparedMethod
from .model import Model, Parameter
from .recipe import Recipe
from .resources import TEXT_RESOURCES, token_domain
from .sources.logical import LogicalSource
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURE = "NemoChonkForCausalLM"
MODEL_TYPE = "nemochonk_text"
MXFP8_GROUP = 32
E4M3_MAX = 448.0
CHAT_TEMPLATE = Path(__file__).resolve().parents[1] / "chat_templates" / "mistral5.jinja"
# Recommended sampling (the model card): temperature 1.0, top_p 1.0, min_p 0.005.
GENERATION_DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}

_MIXERS = {"M": "gdp", "*": "dsa"}
_FFNS = {"-": "dense", "E": "moe"}


class NemoChonkError(ValueError):
    """The checkpoint is not the NemoChonk architecture this converter knows."""


def is_nemochonk(root: Path) -> bool:
    """A Mistral consolidated checkpoint whose params.json has the hybrid GDP/DSA pattern and a wide residual."""
    path = Path(root) / "params.json"
    if not path.is_file():
        return False
    params = json.loads(path.read_text())
    return isinstance(params, dict) and "hybrid_layer_pattern" in params and "gdp" in params and \
        "wide_residual" in (params.get("residual") or {})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NemoChonkError(message)


def _positive_int(value, label: str) -> int:
    _require(type(value) is int and value > 0, f"params.json {label} must be a positive integer, got {value!r}")
    return value


def _real(value, label: str) -> float:
    _require(type(value) in (int, float) and value == value, f"params.json {label} must be a number, got {value!r}")
    return float(value)


def blocks_of(pattern: str, sharing: list[str]) -> list[dict]:
    """The 40 blocks of ``hybrid_layer_pattern``: each mixer sublayer, then the FFN sublayer after it (if any)."""
    _require(len(sharing) == len(pattern), "dsa.sharing must name every sublayer")
    blocks: list[dict] = []
    for i, ch in enumerate(pattern):
        if ch in _MIXERS:
            blocks.append({"mixer": _MIXERS[ch], "ffn": "none", "sublayers": [i]})
            # "full": this attention runs its own indexer and top-k. Every attention sublayer of this checkpoint
            # is "full" and every other one "off"; a shared top-k ("shared") is not implemented.
            _require((ch == "*") == (sharing[i] == "full"), f"sublayer {i}: dsa.sharing {sharing[i]!r} for {ch!r}")
        elif ch in _FFNS:
            _require(bool(blocks) and blocks[-1]["ffn"] == "none", f"sublayer {i}: an FFN must follow a mixer")
            blocks[-1]["ffn"] = _FFNS[ch]
            blocks[-1]["sublayers"].append(i)
        else:
            raise NemoChonkError(f"sublayer {i}: unknown pattern character {ch!r}")
    return blocks


def text_config(params: Mapping) -> dict:
    """The engine's text config from params.json, refusing every variant the engine does not implement."""
    p = params
    pattern = p.get("hybrid_layer_pattern")
    _require(isinstance(pattern, str) and len(pattern) == p.get("n_layers"), "hybrid_layer_pattern / n_layers")
    dsa, gdp, moe, mtp = p.get("dsa") or {}, p.get("gdp") or {}, p.get("moe") or {}, p.get("mtp") or {}
    wide = (p.get("residual") or {}).get("wide_residual") or {}
    blocks = blocks_of(pattern, str(dsa.get("sharing", "")).split(","))
    _require(p.get("nope") == "nope" and dsa.get("rope_head_dim") == 0, "only NoPE attention is implemented")
    _require(p.get("ffn_type") == "squared_relu", "ffn_type must be squared_relu")
    _require(p.get("tied_embeddings") is False, "tied embeddings are not implemented")
    _require(p.get("n_kv_heads") == 1, "DSA must be MQA (one KV head)")
    _require(dsa.get("match_nope") is True and dsa.get("ssmax_scaling") is False, "dsa variant")
    _require(p.get("ssmax_scaling") is False and not p.get("yarn") and not p.get("kv_sharing"), "attention variant")
    _require(gdp.get("n_qk_heads") == gdp.get("n_v_heads"), "GDP: q/k and v head counts must match")
    _require(gdp.get("output_gate") == "mamba2", "GDP output gate must be mamba2")
    _require((gdp.get("decay") or {}).get("activation") == "softplus", "GDP decay must be softplus")
    _require((gdp.get("decay") or {}).get("lower_bound") is None, "a GDP decay lower bound is not implemented")
    _require(moe.get("renorm_strategy") == "NORMALIZED_SIGMOID" and moe.get("router_bias_space") == "score",
             "MoE routing must be normalized sigmoid with a score-space bias")
    _require(moe.get("shortcut_moe_pos1") is True and moe.get("expert_latent_rms_norm") is True,
             "MoE must be the shortcut latent MoE")
    _require(moe.get("num_shared_experts") == 1 and moe.get("num_expert_groups") == 1, "MoE groups")
    _require(moe.get("experts_fake_quant") == "mxfp4", "routed experts must be MXFP4")
    _require(wide.get("wide_embedding") is False and wide.get("num_residuals"), "wide residual variant")
    _require(p.get("residual", {}).get("residual_discount") is None, "residual discount")
    _require(mtp.get("norm_strategy") == "megatron" and mtp.get("is_moe") is True, "MTP variant")
    _require(str(mtp.get("target_activation_layers")) == "-1", "MTP must read the final hidden")
    mtp_dsa = mtp.get("dsa") or {}
    for key in ("topk", "n_heads", "head_dim", "rope_head_dim", "norm_eps"):
        _require(mtp_dsa.get(key) == dsa.get(key), f"mtp.dsa.{key} must equal dsa.{key}")
    # The MTP attention runs the same NoPE math as the main DSA, and the emitted config carries no flag for it.
    _require(mtp_dsa.get("match_nope") is True and mtp_dsa.get("ssmax_scaling") is False, "mtp.dsa variant")
    _require(mtp.get("nope") == "nope", "mtp: only NoPE attention is implemented")
    householder = _positive_int(gdp.get("num_householder"), "gdp.num_householder")
    return {
        "architectures": [ARCHITECTURE],
        "model_type": MODEL_TYPE,
        "hidden_size": _positive_int(p.get("dim"), "dim"),
        "vocab_size": _positive_int(p.get("vocab_size"), "vocab_size"),
        "max_position_embeddings": _positive_int(p.get("max_position_embeddings"), "max_position_embeddings"),
        "rms_norm_eps": _real(p.get("norm_eps"), "norm_eps"),
        "blocks": [{"mixer": b["mixer"], "ffn": b["ffn"]} for b in blocks],
        "wide_residual": {"streams": _positive_int(wide.get("num_residuals"), "wide_residual.num_residuals"),
                          "max_forget": _real((wide.get("retention") or {}).get("max_forget"),
                                              "wide_residual.retention.max_forget")},
        "gdp": {"heads": _positive_int(gdp.get("n_qk_heads"), "gdp.n_qk_heads"),
                "key_dim": _positive_int(gdp.get("qk_head_dim"), "gdp.qk_head_dim"),
                "value_dim": _positive_int(gdp.get("v_head_dim"), "gdp.v_head_dim"),
                "conv_kernel": _positive_int(gdp.get("conv_kernel_size"), "gdp.conv_kernel_size"),
                "householder": householder},
        "attention": {"heads": _positive_int(p.get("n_heads"), "n_heads"),
                      "head_dim": _positive_int(p.get("head_dim"), "head_dim"),
                      "kv_fp8": bool(dsa.get("fp8_kv_cache"))},
        "indexer": {"heads": _positive_int(dsa.get("n_heads"), "dsa.n_heads"),
                    "head_dim": _positive_int(dsa.get("head_dim"), "dsa.head_dim"),
                    "top_k": _positive_int(dsa.get("topk"), "dsa.topk"),
                    "norm_eps": _real(dsa.get("norm_eps"), "dsa.norm_eps"),
                    "fp8": bool(dsa.get("fp8_indexer"))},
        "ffn": {"intermediate_size": _positive_int(p.get("hidden_dim"), "hidden_dim"),
                "relu2_clamp": _real(p.get("squared_relu_tanh_clamp_scale"), "squared_relu_tanh_clamp_scale")},
        "moe": {"experts": _positive_int(moe.get("num_experts"), "moe.num_experts"),
                "top_k": _positive_int(moe.get("num_experts_per_tok"), "moe.num_experts_per_tok"),
                "routed_scale": _real(moe.get("routed_scale"), "moe.routed_scale"),
                "expert_intermediate": _positive_int(moe.get("expert_hidden_dim"), "moe.expert_hidden_dim"),
                "latent": _positive_int(moe.get("expert_latent_dim"), "moe.expert_latent_dim")},
        "mtp": {"layers": _positive_int(mtp.get("n_layers"), "mtp.n_layers"),
                "depth": _positive_int(mtp.get("depth"), "mtp.depth"),
                "kv_fp8": bool(mtp_dsa.get("fp8_kv_cache")),
                "indexer_fp8": bool(mtp_dsa.get("fp8_indexer"))},
        "unembedding_fp32": bool(p.get("unemb_logits_in_fp32")),
    }


# --------------------------------------------------------------------------- sources


def mxfp8_values(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """BF16 master rows [N, K] and their trained power-of-two scales [N, K/32] -> the MXFP8 values, FP32 [N, K].

    ``e4m3(clamp(w / s, +-448)) * s`` (round to nearest even), as vLLM's quantize_weight_to_mxfp8 codes the weight
    at load. Every result is a BF16 word.
    """
    n, k = weight.shape
    s = scale.float()
    if s.shape != (n, k // MXFP8_GROUP):
        raise NemoChonkError(f"MXFP8 scales {tuple(s.shape)} do not cover rows {tuple(weight.shape)}")
    mantissa, _ = torch.frexp(s)
    if not bool(torch.all(mantissa == 0.5)):
        raise NemoChonkError("MXFP8 scales must be powers of two")
    grouped = weight.float().view(n, k // MXFP8_GROUP, MXFP8_GROUP) / s[..., None]
    codes = grouped.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()
    return (codes * s[..., None]).view(n, k)


def mxfp8_source(store: SafetensorsSource, name: str, shape: tuple[int, int]) -> LogicalSource:
    """``name`` (a module, e.g. ``layers.5.attention.wq``) as its MXFP8 values."""
    n, k = shape
    weight, scale = name + ".weight", name + ".qscale_weight"
    for tensor, dtype, dims in ((weight, "BF16", (n, k)), (scale, "F32", (n, k // MXFP8_GROUP))):
        info = store.describe(tensor)
        if info.dtype != dtype or tuple(info.shape) != dims:
            raise NemoChonkError(f"{tensor}: expected {dtype} {dims}, got {info.dtype} {tuple(info.shape)}")
    groups = k // MXFP8_GROUP

    def read(begin: int, end: int) -> torch.Tensor:
        first, last = begin // k, -(-end // k)
        w = store.read_flat(weight, first * k, last * k).view(last - first, k)
        s = store.read_flat(scale, first * groups, last * groups).view(last - first, groups)
        return mxfp8_values(w, s).reshape(-1)[begin - first * k : end - first * k].clone()

    return LogicalSource((n, k), f"{store.path}:{name} (MXFP8 values)", read)


@dataclass(frozen=True, slots=True)
class Mxfp4BankSource:
    """One MoE block's routed experts ``[experts, latent, intermediate]``: ``{prefix}experts.E.w1``/``w2``.

    Only :func:`import_mxfp4_records` reads it: the bank is stored exactly, never as values.
    """

    shape: tuple[int, int, int]
    label: str
    store: SafetensorsSource
    prefix: str
    format: str = MXFP4.name
    read_encoded: object = None
    weight_divisor: object = None
    input_divisor: object = None

    def values(self, begin: int = 0, end: int | None = None) -> torch.Tensor:
        raise NemoChonkError(f"{self.label}: an expert bank is imported exactly, never as values")


def mxfp4_bank_source(parameter: Parameter) -> Mxfp4BankSource | None:
    source = parameter.source
    return source if isinstance(source, Mxfp4BankSource) else None


def _expert_planes(store: SafetensorsSource, prefix: str, expert: int, latent: int, inter: int) -> list[np.ndarray]:
    """Expert ``expert``'s up codes, up scales, down codes and down scales, checked against the checkpoint."""
    planes = []
    for tensor, dims in (("w1.weight", (inter, latent // 2)), ("w1.weight_scale", (inter, latent // 32)),
                         ("w2.weight", (latent, inter // 2)), ("w2.weight_scale", (latent, inter // 32))):
        name = f"{prefix}experts.{expert}.{tensor}"
        info = store.describe(name)
        if info.dtype != "U8" or tuple(info.shape) != dims:
            raise NemoChonkError(f"{name}: expected U8 {dims}, got {info.dtype} {tuple(info.shape)}")
        planes.append(store.read_flat(name).numpy().reshape(dims))
    return planes


_RECORD_CHUNK = 16  # experts per write: 51 MiB


def import_mxfp4_records(request: PrepareRequest) -> PreparedMethod:
    """Write one block's experts as ``mxfp4_up_down_record_v1`` records of their checkpoint bytes."""
    target = request.target
    if target.layout != MXFP4_UP_DOWN_RECORD_V1.name or target.format != MXFP4.name:
        raise ValueError("import_mxfp4_records writes mxfp4 as mxfp4_up_down_record_v1")
    if request.parameters:
        raise ValueError("import_mxfp4_records accepts no numerical parameters")
    if len(request.inputs) != 1 or not isinstance(request.inputs[0].source, Mxfp4BankSource):
        raise ValueError("import_mxfp4_records requires exactly one MXFP4 expert bank source")
    source = request.inputs[0].source
    if tuple(target.shape) != source.shape:
        raise ValueError(f"expert bank target {target.shape} differs from its source {source.shape}")
    g = mxfp4_record_geometry(MXFP4, target.shape)
    experts, latent, inter = source.shape

    def produce(output):
        for first in range(0, experts, _RECORD_CHUNK):
            count = min(_RECORD_CHUNK, experts - first)
            planes = [_expert_planes(source.store, source.prefix, e, latent, inter) for e in range(first, first + count)]
            stacked = [np.stack([p[i] for p in planes]) for i in range(4)]
            records = pack_mxfp4_records(target.shape, *stacked)
            output.write_bytes(first * g.record_stride, records.reshape(-1).data)

    return request.job(produce=produce)


# --------------------------------------------------------------------------- the model


class _Builder:
    def __init__(self, model: Model, store: SafetensorsSource) -> None:
        self.model, self.store = model, store

    def _shape(self, tensor: str) -> tuple[int, ...]:
        return tuple(self.store.describe(tensor).shape)

    def direct(self, name: str, tensor: str, shape: tuple[int, ...] | None = None, *, inputs=(), residency="text"):
        """A tensor kept as its words (BF16 as bf16, F32 as fp32)."""
        info = self.store.describe(tensor)
        actual = tuple(info.shape)
        if shape is not None and actual != tuple(shape):
            raise NemoChonkError(f"{tensor}: expected shape {tuple(shape)}, got {actual}")
        formats = {"BF16": "bf16", "F32": "fp32"}
        if info.dtype not in formats:
            raise NemoChonkError(f"{tensor}: unexpected dtype {info.dtype}")
        if self.store.weight_map.get(tensor.removesuffix(".weight") + ".qscale_weight"):
            raise NemoChonkError(f"{tensor}: an MXFP8 linear must be read through mxfp8()")
        self.model.add(Parameter(name, actual, tensor_source(self.store, tensor, actual), inputs=tuple(inputs),
                                 direct_format=formats[info.dtype], residency=residency))

    def mxfp8(self, name: str, module: str, shape: tuple[int, int], *, inputs, residency="text"):
        """An MXFP8 linear, stored as its MXFP8 values in BF16."""
        self.model.add(Parameter(name, tuple(shape), mxfp8_source(self.store, module, shape), inputs=tuple(inputs),
                                 direct_format="bf16", residency=residency))

    def reader(self, prefix: str, kind: str, owner) -> None:
        self.direct(prefix + f"{kind}_read_logit", owner(f"{kind}_connection.reader.read_logit"))
        self.direct(prefix + f"{kind}_write_logit", owner(f"{kind}_connection.writer.write_logit"))
        self.direct(prefix + f"{kind}_retention_logit", owner(f"{kind}_connection.writer.discount.retention_logit"))

    def gdp(self, prefix: str, a: str, c: dict) -> None:
        g, h = c["gdp"], c["hidden_size"]
        heads, dk, dv, n = g["heads"], g["key_dim"], g["value_dim"], g["householder"]
        x = (prefix + "mixer_input",)
        self.direct(prefix + "gdp/query", a + "wq.weight", (heads * dk, h), inputs=x)
        self.direct(prefix + "gdp/key", a + "wk.weight", (heads * n * dk, h), inputs=x)
        self.direct(prefix + "gdp/value", a + "wv.weight", (heads * n * dv, h), inputs=x)
        self.direct(prefix + "gdp/gate", a + "wo_gate.weight", (heads * dv, h), inputs=x)
        self.direct(prefix + "gdp/decay", a + "w_decay.weight", (heads, h), inputs=x)
        self.direct(prefix + "gdp/beta", a + "w_beta.weight", (heads * n, h), inputs=x)
        self.direct(prefix + "gdp/output", a + "wo.weight", (h, heads * dv), inputs=(prefix + "gdp/gated_output",))
        kernel = g["conv_kernel"]
        for role, rows in (("query", heads * dk), ("key", heads * n * dk), ("value", heads * n * dv)):
            self.direct(prefix + f"gdp/{role}_conv", a + f"{role[0]}_conv1d.weight", (rows, kernel))
        self.direct(prefix + "gdp/a_log", a + "decay.A_log", (heads,))
        self.direct(prefix + "gdp/dt_bias", a + "decay.dt_bias", (heads,))
        self.direct(prefix + "gdp/output_norm", a + "o_norm.weight", (heads * dv,))

    def dsa(self, prefix: str, a: str, c: dict, residency: str = "text") -> None:
        h, att, ix = c["hidden_size"], c["attention"], c["indexer"]
        q, d = att["heads"] * att["head_dim"], att["head_dim"]
        x = (prefix + "mixer_input",)
        self.mxfp8(prefix + "dsa/query", a + "wq", (q, h), inputs=x, residency=residency)
        self.mxfp8(prefix + "dsa/key", a + "wk", (d, h), inputs=x, residency=residency)
        self.mxfp8(prefix + "dsa/value", a + "wv", (d, h), inputs=x, residency=residency)
        self.mxfp8(prefix + "dsa/output", a + "wo", (h, q), inputs=(prefix + "dsa/context",), residency=residency)
        i = a + "indexer."
        self.mxfp8(prefix + "indexer/query", i + "wq_b", (ix["heads"] * ix["head_dim"], h),
                   inputs=(prefix + "indexer/query_input",), residency=residency)
        self.direct(prefix + "indexer/key", i + "wk.weight", (ix["head_dim"], h), inputs=x, residency=residency)
        self.direct(prefix + "indexer/weights", i + "weights_proj.weight", (ix["heads"], h), inputs=x,
                    residency=residency)
        self.direct(prefix + "indexer/query_norm", i + "q_input_norm.weight", (h,), residency=residency)
        self.direct(prefix + "indexer/query_norm_bias", i + "q_input_norm.bias", (h,), residency=residency)
        self.direct(prefix + "indexer/key_norm", i + "k_norm.weight", (ix["head_dim"],), residency=residency)
        self.direct(prefix + "indexer/key_norm_bias", i + "k_norm.bias", (ix["head_dim"],), residency=residency)

    def dense_ffn(self, prefix: str, module: str, c: dict) -> None:
        h, f = c["hidden_size"], c["ffn"]["intermediate_size"]
        self.mxfp8(prefix + "ffn/up", module + "w1", (f, h), inputs=(prefix + "ffn_input",))
        self.mxfp8(prefix + "ffn/down", module + "w2", (h, f), inputs=(prefix + "ffn/activation",))

    def moe(self, prefix: str, m: str, c: dict, residency: str = "text") -> None:
        h, moe = c["hidden_size"], c["moe"]
        e, latent, inter = moe["experts"], moe["latent"], moe["expert_intermediate"]
        xs, xf = (prefix + "moe_input",), (prefix + "ffn_input",)
        self.direct(prefix + "moe/shortcut_norm", m + "shortcut_moe_pre_norm.weight", (h,), residency=residency)
        self.direct(prefix + "moe/router", m + "gate.weight", (e, h), inputs=xs, residency=residency)
        self.direct(prefix + "moe/router_bias", m + "router_biases", (e,), residency=residency)
        self.direct(prefix + "moe/latent_down", m + "routed_expert_down_proj.weight", (latent, h), inputs=xs,
                    residency=residency)
        self.direct(prefix + "moe/latent_norm", m + "routed_expert_norm.weight", (latent,), residency=residency)
        self.direct(prefix + "moe/latent_up", m + "routed_expert_up_proj.weight", (h, latent),
                    inputs=(prefix + "moe/latent_output",), residency=residency)
        shared = self.store.describe(m + "shared_experts.w1.weight").shape[0]
        self.mxfp8(prefix + "moe/shared_up", m + "shared_experts.w1", (shared, h), inputs=xf, residency=residency)
        self.mxfp8(prefix + "moe/shared_down", m + "shared_experts.w2", (h, shared),
                   inputs=(prefix + "moe/shared_activation",), residency=residency)
        for expert in (0, e - 1):  # the bank's extent; every expert is checked again when it is written
            _expert_planes(self.store, m, expert, latent, inter)
        if f"{m}experts.{e}.w1.weight" in self.store.weight_map:
            raise NemoChonkError(f"{m}: more than {e} routed experts")
        source = Mxfp4BankSource((e, latent, inter), f"{self.store.path}:{m}experts", self.store, m)
        self.model.add(Parameter(prefix + "moe/experts", source.shape, source, inputs=(prefix + "moe/latent",),
                                 direct_format=source.format, residency=residency))


def _resources(root: Path, config: dict, overrides: Mapping[str, str | Path] | None):
    """Tokenizer, chat template and generation config: from tekken.json and the bundled template, or ``--resource``."""
    overrides = {} if overrides is None else dict(overrides)
    unknown = overrides.keys() - set(TEXT_RESOURCES)
    if unknown:
        raise ValueError(f"resource overrides have no selected consumer: {sorted(unknown)}")
    generated: dict[str, bytes] = {}
    needs_tekken = {"tokenizer.json", "tokenizer_config.json", "generation_config.json"} - overrides.keys()
    if needs_tekken:
        with open(root / "tekken.json", encoding="utf-8") as f:
            tekken_json = json.load(f)
        generation = {**tekken.generation_config(tekken_json), **GENERATION_DEFAULTS}
        for role, value in (("tokenizer.json", tekken.tokenizer_json(tekken_json)),
                            ("tokenizer_config.json", tekken.tokenizer_config(tekken_json)),
                            ("generation_config.json", generation)):
            generated[role] = json.dumps(value, ensure_ascii=False).encode("utf-8")
    if "chat_template.jinja" not in overrides:
        generated["chat_template.jinja"] = CHAT_TEMPLATE.read_bytes()
    payloads, references, parsed = {}, {}, {}
    for role in TEXT_RESOURCES:
        data = Path(overrides[role]).read_bytes() if role in overrides else generated[role]
        if not data:
            raise ValueError(f"{role}: resource is empty")
        if role.endswith(".json"):
            value = json.loads(data.decode("utf-8"))
            if not isinstance(value, dict):
                raise ValueError(f"{role}: resource must contain a JSON object")
            parsed[role] = value
        object_id = f"resource/text/{role}"
        references[role] = object_id
        payloads[object_id] = data
    count, special = token_domain(parsed["tokenizer.json"], parsed["tokenizer_config.json"], config["vocab_size"])
    if count != config["vocab_size"]:
        raise ValueError(f"the tokenizer has {count} tokens, the model {config['vocab_size']}")
    return references, payloads, count, special


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
) -> Model:
    """The logical model. Components: ``text`` (always) and ``mtp`` (the MTP draft layer)."""
    selected = set(components)
    if "text" not in selected or selected - {"text", "mtp"}:
        raise ValueError("NemoChonk takes the text component and optionally mtp")
    if companions:
        raise ValueError("NemoChonk takes no companion sources: its MTP layer is in the base checkpoint")
    root = Path(base.root)
    params = json.loads((root / "params.json").read_text())
    config = text_config(params)
    blocks = blocks_of(params["hybrid_layer_pattern"], params["dsa"]["sharing"].split(","))
    records: dict = {"text": {"config": config}}
    if "mtp" in selected:
        records["mtp"] = {"config": {"layers": config["mtp"]["layers"], "depth": config["mtp"]["depth"]},
                          "target": "text"}
    refs, resources, count, special = _resources(root, config, resource_overrides)
    records["text"]["resources"] = refs
    model = Model(records, resources=resources, token_count=count, special_token_ids=special)
    b = _Builder(model, base)
    h, vocab = config["hidden_size"], config["vocab_size"]
    b.direct("text/token_embedding", "tok_embeddings.weight", (vocab, h))
    b.direct("text/output_head", "output.weight", (vocab, h),
             inputs=("text/final_hidden",) + (("mtp/final_hidden",) if "mtp" in selected else ()))
    b.direct("text/final_norm", "norm.weight", (h,))
    b.direct("text/readout_logit", "wide_residual_readout.read_logit", (config["wide_residual"]["streams"],))
    for index, block in enumerate(blocks):
        prefix = f"text/blocks/{index}/"
        owner: dict[str, str] = {}
        for sub in block["sublayers"]:
            head = f"layers.{sub}."
            for name in base.weight_map:
                if name.startswith(head):
                    rest = name[len(head):]
                    if rest in owner:
                        raise NemoChonkError(f"block {index}: {rest} in two sublayers")
                    owner[rest] = head

        def at(rest: str, owner=owner, index=index) -> str:
            if rest not in owner:
                raise NemoChonkError(f"block {index}: missing {rest}")
            return owner[rest] + rest

        b.direct(prefix + "attention_norm", at("attention_norm.weight"), (h,))
        b.reader(prefix, "attention", at)
        mixer_prefix = owner["attention_norm.weight"] + "attention."
        if block["mixer"] == "gdp":
            _require("attention.indexer.wk.weight" not in owner, f"block {index}: a GDP block has an indexer")
            b.gdp(prefix, mixer_prefix, config)
        else:
            b.dsa(prefix, mixer_prefix, config)
        if block["ffn"] != "none":
            b.direct(prefix + "ffn_norm", at("ffn_norm.weight"), (h,))
            b.reader(prefix, "ffn", at)
        if block["ffn"] == "dense":
            b.dense_ffn(prefix, at("ffn.ffn.w1.weight").removesuffix("w1.weight"), config)
        elif block["ffn"] == "moe":
            b.direct(prefix + "moe/shortcut_read_logit", at("shortcut_moe_reader.read_logit"),
                     (config["wide_residual"]["streams"],))
            b.moe(prefix, at("gate.weight").removesuffix("gate.weight"), config)
        else:
            _require("ffn_norm.weight" not in owner and "gate.weight" not in owner, f"block {index}: stray FFN")
    if "mtp" in selected:
        _require(config["mtp"]["layers"] == 1, "one MTP layer is implemented")
        p = "mtp_layers.0."
        b.direct("mtp/embed_norm", "mtp_norm_e.weight", (h,), residency="mtp")
        b.direct("mtp/hidden_norm", "mtp_norm_h.weight", (h,), residency="mtp")
        b.mxfp8("mtp/projection", "mtp_linear", (h, 2 * h), inputs=("mtp/input",), residency="mtp")
        b.direct("mtp/attention_norm", p + "attention_norm.weight", (h,), residency="mtp")
        b.dsa("mtp/", p + "attention.", config, residency="mtp")
        b.direct("mtp/ffn_norm", p + "ffn_norm.weight", (h,), residency="mtp")
        b.moe("mtp/", p, config, residency="mtp")
        b.direct("mtp/final_norm", "mtp_norm.weight", (h,), residency="mtp")
    return model


def nemochonk(model: Model, recipe: Recipe, sources: Mapping | None = None) -> None:
    """NemoChonk exactly as Mistral trained it: MXFP4 expert records, MXFP8 linears as their BF16 values, the rest
    in its own words."""
    if model.config.get("model_type") != MODEL_TYPE:
        raise ValueError("this official recipe requires the NemoChonk model")
    for name, parameter in model.parameters.items():
        if mxfp4_bank_source(parameter) is not None:
            recipe.assign(name, format=MXFP4.name, layout=MXFP4_UP_DOWN_RECORD_V1.name, method=import_mxfp4_records)
            recipe.group(name, shape=parameter.shape)


def expert_bytes(config: Mapping) -> int:
    """Bytes of one routed expert's record."""
    moe = config["moe"]
    return mxfp4_record_geometry(MXFP4, (1, moe["latent"], moe["expert_intermediate"])).record_stride


def parameter_count(model: Model) -> int:
    return sum(prod(p.shape) for p in model.parameters.values())
