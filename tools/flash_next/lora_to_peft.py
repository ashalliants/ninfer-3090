"""Convert a Qwen3.8-Flash-Next LoRA into the PEFT directory `ninfer-serve --lora NAME=DIR` reads.

    python -I tools/flash_next/lora_to_peft.py SOURCE OUT_DIR

SOURCE is either
  * a llama.cpp LoRA GGUF (general.type = adapter, adapter.type = lora) on ssm_out, attn_output and
    ffn_down_shexp, such as nazeshinjite's rank-1 form of huihui's v2 abliteration; or
  * a PEFT directory whose adapter also targets the routed experts through target_parameters
    (`mlp.experts`), such as a Heretic MPOA adapter.

The engine applies LoRA on linear_attn.out_proj, self_attn.o_proj and mlp.shared_expert.down_proj
(src/models/qwen4_exp/lora.h). Routed experts have no LoRA route; an abliteration's expert edit
W_e' = W_e - k d d^T W_e is instead written to routed_ablation.safetensors as each layer's unit
direction d and strength k, which the engine applies to every routed expert's output exactly. The
converter accepts an expert LoRA only in that form: rank 1, the same B column b for every expert
(d = b / |b|) and, as Heretic writes it, A_e = -d^T W_e, so k = scale * |b|. The last condition
needs the base weights to check; it was checked on layer 5 of the Hugging Face checkpoint (shared
expert and experts 0-7: relative error 0.25%, the BF16 rounding) and is documented, not re-checked
here.

GGUF names map to the Hugging Face ones:
    blk.N.ssm_out         -> model.language_model.layers.N.linear_attn.out_proj
    blk.N.attn_output     -> model.language_model.layers.N.self_attn.o_proj
    blk.N.ffn_down_shexp  -> model.language_model.layers.N.mlp.shared_expert.down_proj
A GGUF keeps the Gated DeltaNet's value heads tiled (artifact head j pairs with key head j % key
heads), PEFT the Hugging Face order (head i pairs with key head i / group), so an ssm_out A's
columns are moved a head at a time: HF head (j % key_heads) * group + j // key_heads takes GGUF head
j. The engine moves them back when it loads the adapter.

Only numpy is needed. Values are copied exactly (GGUF F32/F16 to F32, PEFT tensors in their dtype).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys

import numpy as np

# Qwen3.8-Flash-Next's Gated DeltaNet geometry (config.json linear_num_{key,value}_heads,
# linear_value_head_dim).
KEY_HEADS = 16
VALUE_HEADS = 48
VALUE_HEAD_DIM = 128

GGUF_MODULES = {
    "ssm_out": "linear_attn.out_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj",
}
PEFT_PREFIX = "base_model.model.model.language_model.layers."
# Parallel within this many radians counts as "the same direction" (BF16 B columns: about 1e-3).
PARALLEL_COS = 0.999


class ConvertError(Exception):
    pass


# ----------------------------------------------------------------------------------------- GGUF
_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _read_value(f, kind):
    if kind in _GGUF_SCALARS:
        fmt = _GGUF_SCALARS[kind]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if kind == 8:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 1 << 20:
            raise ConvertError("GGUF string too long")
        return f.read(n).decode("utf-8")
    if kind == 9:
        sub, n = struct.unpack("<IQ", f.read(12))
        if n > 1 << 24:
            raise ConvertError("GGUF array too long")
        return [_read_value(f, sub) for _ in range(n)]
    raise ConvertError(f"unknown GGUF value type {kind}")


def read_gguf(path):
    """Returns (metadata dict, {name: float32 array in row-major [ne[n-1], ..., ne[0]]})."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ConvertError(f"{path} is not a GGUF file")
        version, tensors, kvs = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ConvertError(f"GGUF version {version} is not supported")
        if tensors > 1 << 16 or kvs > 1 << 16:
            raise ConvertError("GGUF header counts are implausible")
        meta = {}
        for _ in range(kvs):
            (n,) = struct.unpack("<Q", f.read(8))
            key = f.read(n).decode("utf-8")
            (kind,) = struct.unpack("<I", f.read(4))
            meta[key] = _read_value(f, kind)
        infos = []
        for _ in range(tensors):
            (n,) = struct.unpack("<Q", f.read(8))
            name = f.read(n).decode("utf-8")
            (dims,) = struct.unpack("<I", f.read(4))
            if dims > 4:
                raise ConvertError(f"tensor {name} has {dims} dimensions")
            ne = struct.unpack(f"<{dims}Q", f.read(8 * dims))
            kind, offset = struct.unpack("<IQ", f.read(12))
            infos.append((name, ne, kind, offset))
        alignment = int(meta.get("general.alignment", 32))
        base = (f.tell() + alignment - 1) // alignment * alignment
        size = os.path.getsize(path)
        out = {}
        for name, ne, kind, offset in infos:
            if kind not in (0, 1):
                raise ConvertError(f"tensor {name} is GGML type {kind}; only F32 and F16 LoRAs are supported")
            dtype = np.float32 if kind == 0 else np.float16
            count = int(np.prod(ne))
            start = base + offset
            if start + count * np.dtype(dtype).itemsize > size:
                raise ConvertError(f"tensor {name} runs past the end of the file")
            f.seek(start)
            values = np.frombuffer(f.read(count * np.dtype(dtype).itemsize), dtype=dtype).astype(np.float32)
            out[name] = values.reshape(tuple(reversed(ne)))
        return meta, out


# ----------------------------------------------------------------------------------- safetensors
_ST_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


def read_safetensors(path):
    """Returns ({name: (dtype string, shape, raw bytes)}, metadata)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 64 << 20:
            raise ConvertError(f"{path}: header too large")
        header = json.loads(f.read(n))
        payload = f.read()
    meta = header.pop("__metadata__", {})
    out = {}
    for name, entry in header.items():
        if entry["dtype"] not in _ST_DTYPES:
            raise ConvertError(f"{path}: tensor {name} is {entry['dtype']}")
        begin, end = entry["data_offsets"]
        out[name] = (entry["dtype"], list(entry["shape"]), payload[begin:end])
    return out, meta


def as_float32(dtype, shape, raw):
    if dtype == "BF16":
        bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return bits.view(np.float32).reshape(shape)
    return np.frombuffer(raw, dtype=_ST_DTYPES[dtype]).astype(np.float32).reshape(shape)


def write_safetensors(path, tensors, metadata=None):
    """tensors: {name: (dtype string, shape, raw bytes)} or {name: float32 array}."""
    header = {}
    blobs = []
    at = 0
    for name in sorted(tensors):
        value = tensors[name]
        if isinstance(value, np.ndarray):
            value = ("F32", list(value.shape), np.ascontiguousarray(value, dtype=np.float32).tobytes())
        dtype, shape, raw = value
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + len(raw)]}
        blobs.append(raw)
        at += len(raw)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    text += b" " * ((8 - len(text) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for raw in blobs:
            f.write(raw)


# ------------------------------------------------------------------------------- the conversion
def tiled_to_grouped_columns(a, key_heads=KEY_HEADS, value_heads=VALUE_HEADS, head_dim=VALUE_HEAD_DIM):
    """An out_proj A [r, value_heads * head_dim] in GGUF (tiled) head order, in HF (grouped) order."""
    group = value_heads // key_heads
    rank = a.shape[0]
    heads = a.reshape(rank, value_heads, head_dim)
    out = np.empty_like(heads)
    for j in range(value_heads):
        out[:, (j % key_heads) * group + j // key_heads] = heads[:, j]
    return out.reshape(rank, value_heads * head_dim)


def config_json(rank, alpha, targets, source):
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": sorted(targets),
        "lora_dropout": 0.0,
        "bias": "none",
        "use_dora": False,
        "use_rslora": False,
        "base_model_name_or_path": "Qwen/Qwen3.8-Flash-Next",
        "ninfer_converted_from": source,
    }


def convert_gguf(path, out_dir):
    meta, tensors = read_gguf(path)
    if meta.get("general.type") != "adapter" or meta.get("adapter.type") != "lora":
        raise ConvertError(f"{path} is not a llama.cpp LoRA adapter (general.type adapter, adapter.type lora)")
    alpha = float(meta.get("adapter.lora.alpha", 0.0))
    pairs = {}
    for name, value in tensors.items():
        m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight\.lora_([ab])", name)
        if not m:
            raise ConvertError(f"tensor {name} is not blk.N.<module>.weight.lora_a/b")
        layer, module, half = int(m.group(1)), m.group(2), m.group(3)
        if module not in GGUF_MODULES:
            raise ConvertError(f"tensor {name} adapts {module}; Flash-Next LoRA supports {sorted(GGUF_MODULES)}")
        pairs.setdefault((layer, module), {})[half] = value
    rank = None
    out = {}
    for (layer, module), halves in sorted(pairs.items()):
        if set(halves) != {"a", "b"}:
            raise ConvertError(f"blk.{layer}.{module} has only lora_{next(iter(halves))}")
        a, b = halves["a"], halves["b"]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ConvertError(f"blk.{layer}.{module} has mismatched lora_a {a.shape} and lora_b {b.shape}")
        if rank is None:
            rank = a.shape[0]
        elif rank != a.shape[0]:
            raise ConvertError("the adapter's modules have different ranks")
        if module == "ssm_out":
            a = tiled_to_grouped_columns(a)
        stem = f"{PEFT_PREFIX}{layer}.{GGUF_MODULES[module]}"
        out[f"{stem}.lora_A.weight"] = a
        out[f"{stem}.lora_B.weight"] = b
    if rank is None:
        raise ConvertError(f"{path} holds no LoRA tensors")
    # llama.cpp scales B A by alpha / r; with no alpha it scales by 1, as PEFT does with alpha = r.
    if alpha == 0.0:
        alpha = float(rank)
    targets = {GGUF_MODULES[module].split(".")[-1] for _, module in pairs}
    os.makedirs(out_dir, exist_ok=True)
    write_safetensors(os.path.join(out_dir, "adapter_model.safetensors"), out)
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(config_json(rank, alpha, targets, os.path.basename(path)), f, indent=2)
    return {"modules": len(pairs), "rank": rank, "alpha": alpha, "routed_layers": 0}


def convert_peft(directory, out_dir):
    with open(os.path.join(directory, "adapter_config.json")) as f:
        config = json.load(f)
    if config.get("peft_type") != "LORA":
        raise ConvertError("adapter_config.json peft_type is not LORA")
    rank, alpha = int(config["r"]), float(config["lora_alpha"])
    if config.get("use_rslora"):
        raise ConvertError("use_rslora adapters are not converted (the engine reads them directly when they need no conversion)")
    scale = alpha / rank
    tensors, _ = read_safetensors(os.path.join(directory, "adapter_model.safetensors"))
    linear = {}
    experts = {}
    for name, value in tensors.items():
        m = re.fullmatch(r"base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.lora_([AB])\.weight", name)
        if m:
            experts.setdefault(int(m.group(1)), {})[m.group(2)] = value
        else:
            linear[name] = value
    routed = {}
    for layer, halves in sorted(experts.items()):
        if set(halves) != {"A", "B"}:
            raise ConvertError(f"layer {layer} mlp.experts has only lora_{next(iter(halves))}")
        a = as_float32(*halves["A"])
        b = as_float32(*halves["B"])
        if rank != 1 or b.ndim != 2 or a.ndim != 2 or b.shape[1] != a.shape[0]:
            raise ConvertError(f"layer {layer} mlp.experts is not a rank-1 LoRA per expert (A {a.shape}, B {b.shape})")
        norms = np.linalg.norm(b, axis=0)
        if np.any(norms == 0):
            raise ConvertError(f"layer {layer} mlp.experts has an expert with a zero B column")
        d = b[:, 0] / norms[0]
        cos = (d @ b) / norms
        if np.min(cos) < PARALLEL_COS:
            raise ConvertError(
                f"layer {layer} mlp.experts B columns are not one shared direction (min cos {np.min(cos):.4f}); only "
                "an abliteration's expert edit can be converted")
        if np.max(norms) / np.min(norms) > 1.01:
            raise ConvertError(f"layer {layer} mlp.experts B columns differ in length; only one strength per layer converts")
        routed[f"layers.{layer}.direction"] = d.astype(np.float32)
        routed[f"layers.{layer}.strength"] = np.array([scale * float(np.mean(norms))], dtype=np.float32)
    if not linear and not routed:
        raise ConvertError("the adapter holds no tensors")
    targets = set()
    for name in linear:
        m = re.search(r"\.([a-z_]+)\.lora_[AB]\.weight$", name)
        if m:
            targets.add(m.group(1))
    os.makedirs(out_dir, exist_ok=True)
    write_safetensors(os.path.join(out_dir, "adapter_model.safetensors"), linear)
    if routed:
        write_safetensors(os.path.join(out_dir, "routed_ablation.safetensors"), routed,
                          {"source": os.path.basename(os.path.normpath(directory)), "form": "W' = W - k d d^T W"})
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(config_json(rank, alpha, targets, os.path.basename(os.path.normpath(directory))), f, indent=2)
    return {"modules": len(linear) // 2, "rank": rank, "alpha": alpha, "routed_layers": len(routed) // 2}


def convert(source, out_dir):
    if os.path.isdir(source):
        return convert_peft(source, out_dir)
    return convert_gguf(source, out_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="a llama.cpp LoRA GGUF, or a PEFT directory with a routed-expert LoRA")
    parser.add_argument("out_dir", help="the PEFT directory to write (created)")
    args = parser.parse_args(argv)
    try:
        summary = convert(args.source, args.out_dir)
    except ConvertError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {args.out_dir}: {summary['modules']} LoRA modules at r={summary['rank']} "
          f"alpha={summary['alpha']:g}, {summary['routed_layers']} routed-ablation layers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
