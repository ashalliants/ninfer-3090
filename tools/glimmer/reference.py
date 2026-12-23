#!/usr/bin/env python3
# Written for NInfer-3090 (Muse Glimmer 1.5 bring-up). The mathematics is docs/maintainer/glimmer-model.md, which
# cites its sources: transformers' modeling_muse_glimmer.py and Meta's packed_quant_config.json /
# qat_quantization_spec.json (Muse-Glimmer-1.5-30B-INT4). Nothing here is copied from either; it restates them.
"""A NumPy reference for Muse Glimmer 1.5's text model: every op, and a chunked forward that carries KV state.

It is the oracle the engine's Ops and Program are qualified against, at toy or real shapes:

  * ``unpack_fq4`` / ``dequant_fq4``   Meta's ``fractional_q4`` rows (uint4 codes, group 256, fp16 scale and
    fractional offset) -> codes / float, ``w = (q + offset) * scale``,
  * ``quant_act_int8``                 the trained dynamic per-token symmetric INT8 activation coding,
  * ``quant_kv_fq4``                   the trained 4-bit (group 32, fractional offset) global-layer KV coding,
  * ``Model.forward``                  a chunk of tokens through all 52 layers, carrying each layer's K and V, so a
    sequence may be fed whole or in pieces (the two must agree),
  * ``Model.random``                   a toy model with the real structure (3:1 sliding/global, NoPE globals).

    python tools/glimmer/reference.py --check-transformers      # toy model against transformers (needs torch)
    python tools/glimmer/reference.py --model <INT4 dir> --prompt-ids 200000,... --top 5
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GROUP = 256  # fractional_q4 weight group along K
KV_GROUP = 32  # fractional_q4 KV group along head_dim


# --------------------------------------------------------------------------- fractional_q4 weights


def unpack_fq4(packed: np.ndarray) -> np.ndarray:
    """uint8 [N, K/2] -> uint8 codes [N, K]: column 2j is the low nibble of byte j, column 2j+1 the high nibble."""
    p = np.asarray(packed, dtype=np.uint8)
    return np.stack((p & 0x0F, p >> 4), axis=-1).reshape(p.shape[0], p.shape[1] * 2)


def dequant_fq4(packed: np.ndarray, scale: np.ndarray, offset: np.ndarray, dtype=np.float32) -> np.ndarray:
    """(q + offset) * scale per group of 256 along K, computed in FP32 as Meta's dequant does (then BF16 there;
    every trained value is a BF16 word, so FP32 holds it exactly as long as the product is exact, which
    ``check_bf16_exact`` verifies)."""
    q = unpack_fq4(packed).astype(np.float32)
    n, k = q.shape
    s = np.asarray(scale, dtype=np.float16).astype(np.float32)
    o = np.asarray(offset, dtype=np.float16).astype(np.float32)
    w = (q.reshape(n, k // GROUP, GROUP) + o[..., None]) * s[..., None]
    return w.reshape(n, k).astype(dtype)


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round FP32 to the nearest BF16 (ties to even) and return it widened to FP32."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounding = ((b >> 16) & 1) + 0x7FFF
    return ((b + rounding) & 0xFFFF0000).view(np.float32)


# --------------------------------------------------------------------------- trained activation / KV codings


def fp16_round(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def quant_act_int8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of x -> (int8 codes, fp16 scale per row): scale = fp16(max(amax/127, 2^-24)), q = rtne(x/scale)."""
    x = np.asarray(x, dtype=np.float32)
    amax = np.abs(x).max(axis=-1, keepdims=True)
    scale = fp16_round(np.maximum(amax / np.float32(127.0), np.float32(2.0**-24)))
    q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
    return q, scale


def fake_act_int8(x: np.ndarray) -> np.ndarray:
    q, s = quant_act_int8(x)
    return q.astype(np.float32) * s


def quant_kv_fq4(x: np.ndarray) -> np.ndarray:
    """Fake-quantize rows of head_dim values in groups of 32 with the trained fractional_q4 KV coding."""
    x = np.asarray(x, dtype=np.float32)
    shape = x.shape
    g = x.reshape(-1, KV_GROUP)
    low, high = g.min(axis=1, keepdims=True), g.max(axis=1, keepdims=True)
    span = np.where(high - low > 0, high - low, np.abs(high))
    scale = fp16_round(np.maximum(span / np.float32(15.0), np.float32(2.0**-24)))
    offset = fp16_round(low / scale)
    q = np.clip(np.rint(g / scale - offset), 0, 15)
    return ((q + offset) * scale).reshape(shape).astype(np.float32)


# --------------------------------------------------------------------------- config and ops


@dataclass
class Config:
    hidden: int = 6656
    layers: int = 52
    heads: int = 32
    kv_heads: int = 2
    head_dim: int = 128
    intermediate: int = 19968
    vocab: int = 202048
    window: int = 2048
    rope_theta: float = 500000.0
    eps: float = 1e-5
    post_eps: float = 1e-8
    qk_scale: float = 3.87
    output_multiplier: float = 0.19611613513818404
    softcap: float = 20.0
    layer_types: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.layer_types:
            self.layer_types = ["full" if i % 4 == 3 else "sliding" for i in range(self.layers)]

    def is_global(self, i: int) -> bool:
        return self.layer_types[i] == "full"

    @staticmethod
    def from_hf(path: Path) -> "Config":
        c = json.loads(Path(path).read_text())
        t = c.get("text_config", c)
        types = ["full" if x == "full_attention" else "sliding" for x in t["layer_types"]]
        thetas = t.get("layer_rope_theta")
        if thetas is not None:
            for i, th in enumerate(thetas):
                if (th == 0) != (types[i] == "full"):
                    raise ValueError(f"layer {i}: rope theta {th} does not match type {types[i]}")
        return Config(
            hidden=t["hidden_size"], layers=t["num_hidden_layers"], heads=t["num_attention_heads"],
            kv_heads=t["num_key_value_heads"], head_dim=t["head_dim"], intermediate=t["intermediate_size"],
            vocab=t["vocab_size"], window=t["sliding_window"], rope_theta=t["rope_parameters"]["rope_theta"],
            eps=t["rms_norm_eps"], post_eps=t["post_norm_eps"], qk_scale=t["qk_scale_factor"],
            output_multiplier=t["output_multiplier"], softcap=t["final_logit_softcapping"], layer_types=types)


def rms(x: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x * (np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps)) ** np.float32(-0.5)


def centered_norm(x, w, eps):
    return rms(x, eps) * (np.float32(1.0) + w)


def rope(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """Rotate-half RoPE over the whole head: x [T, heads, D], positions [T]."""
    d = x.shape[-1]
    inv = (1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float32) / d))).astype(np.float32)
    f = positions.astype(np.float32)[:, None] * inv[None, :]
    emb = np.concatenate((f, f), axis=-1)
    cos, sin = np.cos(emb)[:, None, :], np.sin(emb)[:, None, :]
    half = d // 2
    rot = np.concatenate((-x[..., half:], x[..., :half]), axis=-1)
    return (x * cos + rot * sin).astype(np.float32)


def softcap_logits(h: np.ndarray, head: np.ndarray, cfg: Config) -> np.ndarray:
    z = h @ head.T
    return (np.float32(cfg.softcap) * np.tanh(z * np.float32(cfg.output_multiplier) / np.float32(cfg.softcap))).astype(np.float32)


# --------------------------------------------------------------------------- weights


class Weights:
    """Name -> FP32 array. Either a dict (toy) or Meta's INT4 safetensors directory, dequantized on demand."""

    def __init__(self, tensors: dict | None = None, directory: Path | None = None):
        self.tensors = tensors
        self.directory = directory
        if directory is not None:
            from safetensors import safe_open  # noqa: PLC0415

            index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
            self.files = {}
            self.where = index
            self._open = lambda f: self.files.setdefault(f, safe_open(str(directory / f), framework="pt"))

    def raw(self, name: str) -> np.ndarray:
        import torch  # noqa: PLC0415  (safetensors' NumPy reader has no BF16)

        t = self._open(self.where[name]).get_tensor(name)
        return t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy()

    def matrix(self, prefix: str) -> np.ndarray:
        if self.tensors is not None:
            return self.tensors[prefix]
        return dequant_fq4(self.raw(prefix + ".weight_packed"), self.raw(prefix + ".weight_scale"),
                           self.raw(prefix + ".weight_offset"))

    def vector(self, name: str) -> np.ndarray:
        if self.tensors is not None:
            return self.tensors[name]
        return self.raw(name).astype(np.float32)

    def rows(self, prefix: str, ids: np.ndarray) -> np.ndarray:
        """Rows `ids` of a matrix (the embedding) without dequantizing all of it."""
        if self.tensors is not None:
            return self.tensors[prefix][ids]
        p, s, o = (self.raw(prefix + suffix) for suffix in (".weight_packed", ".weight_scale", ".weight_offset"))
        return dequant_fq4(p[ids], s[ids], o[ids])


LM = "model.language_model"


@dataclass
class State:
    k: list = field(default_factory=list)  # per layer [positions, kv_heads, D]
    v: list = field(default_factory=list)
    position: int = 0


class Model:
    def __init__(self, cfg: Config, weights: Weights, act_int8: bool = False, kv_fq4: bool = False):
        self.cfg, self.w = cfg, weights
        self.act_int8, self.kv_fq4 = act_int8, kv_fq4
        self._cache: dict = {}

    def _lin(self, x: np.ndarray, prefix: str) -> np.ndarray:
        if self.act_int8:
            x = fake_act_int8(x)
        w = self._cache.get(prefix)
        if w is None:
            w = self.w.matrix(prefix)
            if self.w.tensors is not None or len(self._cache) < 0:
                self._cache[prefix] = w
        return (x @ w.T).astype(np.float32)

    def new_state(self) -> State:
        c = self.cfg
        z = np.zeros((0, c.kv_heads, c.head_dim), np.float32)
        return State(k=[z.copy() for _ in range(c.layers)], v=[z.copy() for _ in range(c.layers)])

    def attention(self, i: int, x: np.ndarray, state: State, positions: np.ndarray) -> np.ndarray:
        c, p = self.cfg, f"{LM}.layers.{i}.self_attn"
        t = x.shape[0]
        q = self._lin(x, p + ".q_proj").reshape(t, c.heads, c.head_dim)
        k = self._lin(x, p + ".k_proj").reshape(t, c.kv_heads, c.head_dim)
        v = self._lin(x, p + ".v_proj").reshape(t, c.kv_heads, c.head_dim)
        q = rms(q, c.eps) * np.float32(c.qk_scale)
        k = rms(k, c.eps)
        if not c.is_global(i):
            q, k = rope(q, positions, c.rope_theta), rope(k, positions, c.rope_theta)
        elif self.kv_fq4:
            k, v = quant_kv_fq4(k), quant_kv_fq4(v)
        state.k[i] = np.concatenate((state.k[i], k))
        state.v[i] = np.concatenate((state.v[i], v))
        keys, values = state.k[i], state.v[i]
        n = keys.shape[0]
        kpos = np.arange(n)
        mask = kpos[None, :] <= positions[:, None]
        if not c.is_global(i):
            mask &= kpos[None, :] > positions[:, None] - c.window
        group = c.heads // c.kv_heads
        out = np.empty((t, c.heads, c.head_dim), np.float32)
        scaling = np.float32(c.head_dim**-0.5)
        for h in range(c.heads):
            kh, vh = keys[:, h // group], values[:, h // group]
            s = (q[:, h] @ kh.T) * scaling
            s = np.where(mask, s, -np.inf)
            s = s - s.max(axis=1, keepdims=True)
            e = np.exp(s)
            out[:, h] = (e / e.sum(axis=1, keepdims=True)) @ vh
        a = out.reshape(t, -1) * (1.0 / (1.0 + np.exp(-self._lin(x, p + ".gate_proj"))))
        return self._lin(a.astype(np.float32), p + ".o_proj")

    def mlp(self, i: int, x: np.ndarray) -> np.ndarray:
        p = f"{LM}.layers.{i}.mlp"
        g, u = self._lin(x, p + ".gate_proj"), self._lin(x, p + ".up_proj")
        return self._lin((g / (1.0 + np.exp(-g)) * u).astype(np.float32), p + ".down_proj")

    def layer(self, i: int, h: np.ndarray, state: State, positions: np.ndarray) -> np.ndarray:
        c, p, w = self.cfg, f"{LM}.layers.{i}", self.w
        a = self.attention(i, centered_norm(h, w.vector(p + ".input_layernorm.weight"), c.eps), state, positions)
        h = h + centered_norm(a, w.vector(p + ".post_attention_layernorm.weight"), c.post_eps)
        m = self.mlp(i, centered_norm(h, w.vector(p + ".pre_feedforward_layernorm.weight"), c.eps))
        return (h + centered_norm(m, w.vector(p + ".post_feedforward_layernorm.weight"), c.post_eps)).astype(np.float32)

    def forward(self, ids, state: State, taps: list[int] | None = None, logits: str = "all"):
        """ids [T] -> (logits [T or 1, vocab], {layer: residual output [T, H]} for each tap)."""
        c = self.cfg
        ids = np.asarray(ids, dtype=np.int64)
        positions = state.position + np.arange(len(ids))
        h = rms(self.w.rows(f"{LM}.embed_tokens", ids), c.eps)
        captured = {}
        for i in range(c.layers):
            h = self.layer(i, h, state, positions)
            if taps and i in taps:
                captured[i] = h.copy()
        state.position += len(ids)
        h = rms(h, c.eps) * self.w.vector(f"{LM}.norm.weight")
        if logits == "last":
            h = h[-1:]
        if self.act_int8:
            h = fake_act_int8(h)
        head = self._cache.get("lm_head")
        if head is None:
            head = self.w.matrix("lm_head")
            if self.w.tensors is not None:
                self._cache["lm_head"] = head
        return softcap_logits(h, head, c), captured

    @staticmethod
    def random(cfg: Config, seed: int = 0) -> "Model":
        r = np.random.default_rng(seed)
        t, H, D = {}, cfg.hidden, cfg.head_dim
        f = lambda *s: (r.standard_normal(s) * 0.5 / np.sqrt(s[-1])).astype(np.float32)  # noqa: E731
        t[f"{LM}.embed_tokens"] = r.standard_normal((cfg.vocab, H)).astype(np.float32)
        t["lm_head"] = f(cfg.vocab, H)
        t[f"{LM}.norm.weight"] = (1 + 0.1 * r.standard_normal(H)).astype(np.float32)
        for i in range(cfg.layers):
            p = f"{LM}.layers.{i}"
            for n, shape in (("q_proj", (cfg.heads * D, H)), ("k_proj", (cfg.kv_heads * D, H)),
                             ("v_proj", (cfg.kv_heads * D, H)), ("gate_proj", (cfg.heads * D, H)),
                             ("o_proj", (H, cfg.heads * D))):
                t[f"{p}.self_attn.{n}"] = f(*shape)
            t[f"{p}.mlp.gate_proj"] = f(cfg.intermediate, H)
            t[f"{p}.mlp.up_proj"] = f(cfg.intermediate, H)
            t[f"{p}.mlp.down_proj"] = f(H, cfg.intermediate)
            for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                      "post_feedforward_layernorm"):
                t[f"{p}.{n}.weight"] = (0.2 * r.standard_normal(H)).astype(np.float32)
        return Model(cfg, Weights(tensors=t))


# --------------------------------------------------------------------------- checks


def toy_config() -> Config:
    return Config(hidden=64, layers=8, heads=4, kv_heads=2, head_dim=16, intermediate=96, vocab=97, window=5)


def check_transformers() -> None:
    """The toy model through transformers' MuseGlimmerTextModel (eager attention) against Model.forward."""
    import torch  # noqa: PLC0415
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig  # noqa: PLC0415
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel  # noqa: PLC0415

    cfg = toy_config()
    ref = Model.random(cfg, seed=1)
    hf_cfg = MuseGlimmerTextConfig(
        hidden_size=cfg.hidden, num_hidden_layers=cfg.layers, num_attention_heads=cfg.heads,
        num_key_value_heads=cfg.kv_heads, head_dim=cfg.head_dim, intermediate_size=cfg.intermediate,
        vocab_size=cfg.vocab, sliding_window=cfg.window, rms_norm_eps=cfg.eps, post_norm_eps=cfg.post_eps,
        qk_scale_factor=cfg.qk_scale, output_multiplier=cfg.output_multiplier,
        final_logit_softcapping=cfg.softcap, pad_token_id=0,
        layer_types=["full_attention" if g == "full" else "sliding_attention" for g in cfg.layer_types],
        layer_rope_theta=[0 if g == "full" else cfg.rope_theta for g in cfg.layer_types],
        rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta})
    hf_cfg._attn_implementation = "eager"
    model = MuseGlimmerTextModel(hf_cfg).eval().to(torch.float32)
    sd = {}
    for name, value in ref.w.tensors.items():
        key = name.removeprefix(f"{LM}.")
        if key == "lm_head":
            continue
        if key in ("embed_tokens",) or key.endswith("_proj"):
            key += ".weight"
        sd[key] = torch.from_numpy(value)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert not [m for m in missing if "rotary" not in m], missing
    ids = np.array([3, 17, 5, 88, 41, 2, 9, 60, 33, 12, 7, 70, 1, 50], dtype=np.int64)
    with torch.no_grad():
        h = model(input_ids=torch.from_numpy(ids)[None]).last_hidden_state[0].numpy()
    head = ref.w.tensors["lm_head"]
    hf_logits = softcap_logits(h, head, cfg)
    whole, _ = ref.forward(ids, ref.new_state())
    st = ref.new_state()
    a, _ = ref.forward(ids[:6], st)
    b, _ = ref.forward(ids[6:], st)
    chunked = np.concatenate((a, b))
    e1 = np.abs(whole - hf_logits).max()
    e2 = np.abs(whole - chunked).max()
    print(f"toy vs transformers: max |dlogit| {e1:.3e}; whole vs chunked {e2:.3e}")
    assert e1 < 1e-3 and e2 < 1e-4, (e1, e2)
    # fractional_q4 round trip on random data
    r = np.random.default_rng(2)
    codes = r.integers(0, 16, size=(4, 512), dtype=np.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    assert np.array_equal(unpack_fq4(packed), codes)
    print("ok")


def write_kld_base(model_dir: Path, text: Path, n_ctx: int, out: Path, act_int8: bool, kv_fq4: bool) -> None:
    """ninfer-perplexity's KL-divergence base (apps/perplexity/evaluation.h): a 20-byte header (magic
    "_logits_", n_ctx, n_vocab, n_chunk as int32), the chunk's int32 tokens, then one row per position
    n_ctx/2 .. n_ctx-2: FP32 scale and FP32 floor (4 uint16 slots), then each log-probability as
    uint16 round((lp - floor) / scale) with floor max(min lp, -20)."""
    import struct

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    ids = [200000] + tokenizer(text.read_text(), add_special_tokens=False).input_ids
    if len(ids) < n_ctx:
        raise SystemExit(f"{text} holds {len(ids)} tokens with BOS, fewer than --context {n_ctx}")
    ids = ids[:n_ctx]
    cfg = Config.from_hf(model_dir / "config.json")
    model = Model(cfg, Weights(directory=model_dir), act_int8=act_int8, kv_fq4=kv_fq4)
    logits, _ = model.forward(ids, model.new_state(), logits="all")
    first, last = n_ctx // 2, n_ctx - 2
    vocab = logits.shape[1]
    with open(out, "wb") as f:
        f.write(b"_logits_" + struct.pack("<iii", n_ctx, vocab, 1))
        f.write(np.asarray(ids, dtype="<i4").tobytes())
        padded = 2 * ((vocab + 1) // 2)
        for position in range(first, last + 1):
            z = logits[position].astype(np.float64)
            m = z.max()
            lp = z - (m + np.log(np.exp(z - m).sum()))
            floor = np.float32(max(lp.min(), -20.0))
            scale = np.float32(max((lp.max() - floor) / 65535.0, 1e-30))
            q = np.clip(np.rint((lp - floor) / scale), 0, 65535).astype("<u2")
            row = np.zeros(padded, dtype="<u2")
            row[:vocab] = q
            f.write(struct.pack("<ff", scale, floor))
            f.write(row.tobytes())
    print(json.dumps({"kld_base": str(out), "tokens": n_ctx, "rows": last - first + 1}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-transformers", action="store_true")
    ap.add_argument("--model", type=Path, help="Meta's Muse-Glimmer-1.5-30B-INT4 directory")
    ap.add_argument("--prompt-ids", help="comma-separated token ids")
    ap.add_argument("--act-int8", action="store_true", help="the trained INT8 activation coding")
    ap.add_argument("--kv-fq4", action="store_true", help="the trained 4-bit global-layer KV coding")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--save", type=Path, help="write the last position's logits (float32 .npy)")
    ap.add_argument("--generate", type=int, default=0, help="greedy tokens to decode after the prompt")
    ap.add_argument("--kld-write", type=Path,
                    help="write a KL-divergence base for ninfer-perplexity --kld-base: BOS + --text tokens, "
                         "one chunk of --context tokens")
    ap.add_argument("--text", type=Path, help="the text --kld-write tokenizes (with the model's tokenizer)")
    ap.add_argument("--context", type=int, default=1024)
    args = ap.parse_args()
    if args.check_transformers:
        check_transformers()
        return
    if args.kld_write:
        if not args.model or not args.text:
            ap.error("--kld-write needs --model and --text")
        write_kld_base(args.model, args.text, args.context, args.kld_write, args.act_int8, args.kv_fq4)
        return
    if not args.model or not args.prompt_ids:
        ap.error("--model and --prompt-ids, or --check-transformers")
    cfg = Config.from_hf(args.model / "config.json")
    model = Model(cfg, Weights(directory=args.model), act_int8=args.act_int8, kv_fq4=args.kv_fq4)
    ids = [int(x) for x in args.prompt_ids.split(",")]
    logits, _ = model.forward(ids, model.new_state(), logits="last")
    last = logits[-1]
    if args.save:
        np.save(args.save, last)
    top = np.argsort(-last)[: args.top]
    print(json.dumps({"top": [[int(t), float(last[t])] for t in top]}), flush=True)
    state, out = None, []
    if args.generate:
        state = model.new_state()
        logits, _ = model.forward(ids, state, logits="last")
        for _ in range(args.generate):
            nxt = int(np.argmax(logits[-1]))
            out.append(nxt)
            print(json.dumps({"token": nxt, "logit": float(logits[-1][nxt])}), flush=True)
            logits, _ = model.forward([nxt], state)
        print(json.dumps({"generated": out}))


if __name__ == "__main__":
    main()
