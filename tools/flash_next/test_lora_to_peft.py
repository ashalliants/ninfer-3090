"""Self-test of lora_to_peft.py on synthetic adapters. Run: python -I tools/flash_next/test_lora_to_peft.py

  * a llama.cpp LoRA GGUF: names mapped, values exact, the ssm_out A's value heads moved from the
    GGUF's tiled order to the Hugging Face grouped order (and the engine's inverse map,
    lora_tiled_gdn_columns, recovers the GGUF order), alpha carried;
  * a PEFT adapter with a Heretic-style routed-expert LoRA, checked against base expert weights
    (--base): the linear modules copied byte for byte, the experts written as one unit direction and
    strength per layer, and that ablation equal to the expert LoRA's own update, also when A and B
    split the scale differently (A_e = -c d^T W_e); --unchecked-experts converts and says so;
  * refusals: an A that is not -c d^T W_e, an expert LoRA with neither --base nor
    --unchecked-experts, a --base without the adapter's layers, an adapter whose only LoRA is on the
    experts, experts with different B directions, a GGUF module with no route, a lone lora_a.
"""
import json
import os
import struct
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lora_to_peft as m  # noqa: E402


def check(condition, message):
    if not condition:
        print("FAIL:", message)
        sys.exit(1)


def gguf_string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, meta, tensors):
    """meta: {key: str | float}; tensors: {name: float32 array (row-major, GGUF ne reversed)}."""
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, value in meta.items():
        out += gguf_string(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + gguf_string(value)
        else:
            out += struct.pack("<I", 6) + struct.pack("<f", value)
    offset = 0
    blobs = []
    for name, value in tensors.items():
        ne = tuple(reversed(value.shape))
        out += gguf_string(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
        out += struct.pack("<IQ", 0, offset)
        raw = value.astype(np.float32).tobytes()
        raw += b"\0" * ((32 - len(raw) % 32) % 32)
        blobs.append(raw)
        offset += len(raw)
    out += b"\0" * ((32 - len(out) % 32) % 32)
    with open(path, "wb") as f:
        f.write(out + b"".join(blobs))


def engine_tiled(a, key_heads=m.KEY_HEADS, value_heads=m.VALUE_HEADS, head_dim=m.VALUE_HEAD_DIM):
    """The engine's lora_tiled_gdn_columns (src/models/qwen4_exp/lora.cpp): HF order to GGUF order."""
    group = value_heads // key_heads
    heads = a.reshape(a.shape[0], value_heads, head_dim)
    out = np.empty_like(heads)
    for j in range(value_heads):
        out[:, j] = heads[:, (j % key_heads) * group + j // key_heads]
    return out.reshape(a.shape)


def test_gguf(tmp):
    rng = np.random.default_rng(1)
    VW, H, QW, I = m.VALUE_HEADS * m.VALUE_HEAD_DIM, 16, 24, 8
    ssm_a = rng.standard_normal((1, VW)).astype(np.float32)
    tensors = {
        "blk.0.ssm_out.weight.lora_a": ssm_a,
        "blk.0.ssm_out.weight.lora_b": rng.standard_normal((H, 1)).astype(np.float32),
        "blk.3.attn_output.weight.lora_a": rng.standard_normal((1, QW)).astype(np.float32),
        "blk.3.attn_output.weight.lora_b": rng.standard_normal((H, 1)).astype(np.float32),
        "blk.3.ffn_down_shexp.weight.lora_a": rng.standard_normal((1, I)).astype(np.float32),
        "blk.3.ffn_down_shexp.weight.lora_b": rng.standard_normal((H, 1)).astype(np.float32),
    }
    src = os.path.join(tmp, "a.gguf")
    write_gguf(src, {"general.type": "adapter", "adapter.type": "lora", "adapter.lora.alpha": 1.0}, tensors)
    out = os.path.join(tmp, "gguf-out")
    summary = m.convert(src, out)
    check(summary == {"modules": 3, "rank": 1, "alpha": 1.0, "routed_layers": 0, "checked_layers": 0},
          f"GGUF summary {summary}")
    config = json.load(open(os.path.join(out, "adapter_config.json")))
    check(config["r"] == 1 and config["lora_alpha"] == 1.0 and config["peft_type"] == "LORA", "GGUF config")
    written, _ = m.read_safetensors(os.path.join(out, "adapter_model.safetensors"))
    P = m.PEFT_PREFIX
    a = m.as_float32(*written[P + "0.linear_attn.out_proj.lora_A.weight"])
    check(not np.array_equal(a, ssm_a), "ssm_out A was not reordered")
    check(np.array_equal(engine_tiled(a), ssm_a), "the engine's map does not invert the converter's")
    # Head j of the GGUF is HF head (j % 16) * 3 + j // 16: head 1 -> 3, head 16 -> 1.
    D = m.VALUE_HEAD_DIM
    check(np.array_equal(a[0, 3 * D:4 * D], ssm_a[0, 1 * D:2 * D]), "GGUF head 1 is not HF head 3")
    check(np.array_equal(a[0, 1 * D:2 * D], ssm_a[0, 16 * D:17 * D]), "GGUF head 16 is not HF head 1")
    for gguf, peft in (("blk.3.attn_output.weight.lora_a", "3.self_attn.o_proj.lora_A.weight"),
                       ("blk.3.attn_output.weight.lora_b", "3.self_attn.o_proj.lora_B.weight"),
                       ("blk.3.ffn_down_shexp.weight.lora_a", "3.mlp.shared_expert.down_proj.lora_A.weight"),
                       ("blk.0.ssm_out.weight.lora_b", "0.linear_attn.out_proj.lora_B.weight")):
        check(np.array_equal(m.as_float32(*written[P + peft]), tensors[gguf]), f"{peft} differs from {gguf}")

    bad = dict(tensors)
    bad["blk.1.ffn_up.weight.lora_a"] = np.zeros((1, 4), np.float32)
    bad["blk.1.ffn_up.weight.lora_b"] = np.zeros((H, 1), np.float32)
    write_gguf(src, {"general.type": "adapter", "adapter.type": "lora"}, bad)
    expect_refusal(lambda: m.convert(src, os.path.join(tmp, "x")), "ffn_up", "a module with no route")
    lone = {"blk.0.ssm_out.weight.lora_a": ssm_a}
    write_gguf(src, {"general.type": "adapter", "adapter.type": "lora"}, lone)
    expect_refusal(lambda: m.convert(src, os.path.join(tmp, "x")), "only lora_a", "a lone lora_a")


def bf16(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def test_peft_experts(tmp):
    rng = np.random.default_rng(2)
    H, I, E, k = 32, 12, 6, 2.5
    d = rng.standard_normal(H)
    d /= np.linalg.norm(d)
    W = rng.standard_normal((E, H, I))  # Hugging Face mlp.experts.down_proj: [experts, hidden, intermediate]
    P = m.PEFT_PREFIX
    shared_a = rng.standard_normal((1, I)).astype(np.float32)
    base_dir = os.path.join(tmp, "base")
    os.makedirs(base_dir)
    m.write_safetensors(os.path.join(base_dir, "model-00002-of-00002.safetensors"),
                        {"model.language_model.layers.4.mlp.experts.down_proj": ("BF16", [E, H, I], bf16(W).tobytes())})
    m.write_safetensors(os.path.join(base_dir, "model-00001-of-00002.safetensors"),
                        {"model.language_model.layers.9.mlp.experts.down_proj": ("BF16", [E, H, I], bf16(W).tobytes())})
    src = os.path.join(tmp, "heretic")
    os.makedirs(src)
    config = {"peft_type": "LORA", "r": 1, "lora_alpha": 1, "target_modules": ["down_proj"],
              "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]}
    json.dump(config, open(os.path.join(src, "adapter_config.json"), "w"))

    def write_adapter(A, B, shared=True):
        tensors = {
            P + "4.mlp.experts.lora_A.weight": ("BF16", [E, I], bf16(A).tobytes()),
            P + "4.mlp.experts.lora_B.weight": ("BF16", [H, E], bf16(B).tobytes()),
        }
        if shared:
            tensors[P + "4.mlp.shared_expert.down_proj.lora_A.weight"] = ("BF16", [1, I], bf16(shared_a).tobytes())
            tensors[P + "4.mlp.shared_expert.down_proj.lora_B.weight"] = ("BF16", [H, 1], bf16(d[:, None]).tobytes())
        m.write_safetensors(os.path.join(src, "adapter_model.safetensors"), tensors)
        return tensors

    A = np.stack([-(d @ W[e]) for e in range(E)])  # [E, I]: A_e = -d^T W_e, as Heretic writes it
    B = np.repeat((k * d)[:, None], E, axis=1)  # [H, E]
    x = rng.standard_normal(I)
    # The scale split between A and B does not matter: c is fitted against the base weights.
    for split in (1.0, 0.4):
        tensors = write_adapter(split * A, B / split)
        out = os.path.join(tmp, f"heretic-out-{split}")
        summary = m.convert(src, out, base=base_dir)
        check(summary["modules"] == 1 and summary["routed_layers"] == 1 and summary["checked_layers"] == 1,
              f"PEFT summary {summary}")
        written_config = json.load(open(os.path.join(out, "adapter_config.json")))
        check("target_parameters" not in written_config, "target_parameters survived the conversion")
        linear, _ = m.read_safetensors(os.path.join(out, "adapter_model.safetensors"))
        check(set(linear) == {P + "4.mlp.shared_expert.down_proj.lora_A.weight",
                              P + "4.mlp.shared_expert.down_proj.lora_B.weight"}, "linear modules")
        for name in linear:
            check(linear[name] == tensors[name], f"{name} was not copied byte for byte")
        routed, meta = m.read_safetensors(os.path.join(out, "routed_ablation.safetensors"))
        check(meta.get("checked_layers", "").startswith("4:"), f"checked_layers metadata {meta}")
        direction = m.as_float32(*routed["layers.4.direction"])
        strength = float(m.as_float32(*routed["layers.4.strength"])[0])
        check(abs(np.linalg.norm(direction) - 1) < 1e-6, "direction is not unit length")
        check(abs(strength - k) < 0.03, f"split {split}: strength {strength} is not {k}")
        # The engine's ablation y - k d (d . y) against the expert LoRA's own update W_e x + B_e A_e x.
        a_used = m.as_float32(*tensors[P + "4.mlp.experts.lora_A.weight"])
        b_used = m.as_float32(*tensors[P + "4.mlp.experts.lora_B.weight"])
        for e in range(E):
            y = W[e] @ x
            lora = y + b_used[:, e] * (a_used[e] @ x)
            ablated = y - strength * direction * (direction @ y)
            err = np.linalg.norm(lora - ablated) / np.linalg.norm(lora - y)
            check(err < 0.02, f"split {split}, expert {e}: ablation differs from the LoRA update by {err:.4f}")

    # Without the base weights: refused, unless asked to convert unchecked (and the output says so).
    write_adapter(A, B)
    expect_refusal(lambda: m.convert(src, os.path.join(tmp, "u")), "--unchecked-experts", "an unchecked expert LoRA")
    summary = m.convert(src, os.path.join(tmp, "u2"), unchecked_experts=True)
    check(summary["routed_layers"] == 1 and summary["checked_layers"] == 0, f"unchecked summary {summary}")
    _, meta = m.read_safetensors(os.path.join(tmp, "u2", "routed_ablation.safetensors"))
    check(meta.get("checked_layers", "").startswith("none"), f"unchecked metadata {meta}")
    # A base that does not hold the adapter's layer.
    only9 = os.path.join(base_dir, "model-00001-of-00002.safetensors")
    expect_refusal(lambda: m.convert(src, os.path.join(tmp, "v"), base=only9), "holds no mlp.experts.down_proj",
                   "a --base without the adapter's layers")
    # An A that is not -c d^T W_e (B still one shared direction).
    write_adapter(rng.standard_normal((E, I)), B)
    expect_refusal(lambda: m.convert(src, os.path.join(tmp, "w"), base=base_dir), "is not -c d^T W_e",
                   "an arbitrary expert A")
    # An adapter whose only LoRA is on the experts would write an adapter the engine cannot load.
    write_adapter(A, B, shared=False)
    expect_refusal(lambda: m.convert(src, os.path.join(tmp, "x"), base=base_dir), "only LoRA is on the routed experts",
                   "a routed-only adapter")
    # Experts whose B columns point different ways are not an abliteration.
    B2 = B.copy()
    B2[:, 3] = k * rng.standard_normal(H) / np.sqrt(H)
    write_adapter(A, B2)
    expect_refusal(lambda: m.convert(src, os.path.join(tmp, "y"), base=base_dir), "one shared direction",
                   "mixed expert directions")


def expect_refusal(call, needle, what):
    try:
        call()
    except m.ConvertError as error:
        check(needle in str(error), f"{what}: refused with '{error}', expected '{needle}'")
        return
    check(False, f"{what} was not refused")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_gguf(tmp)
        test_peft_experts(tmp)
    print("lora_to_peft: all checks passed")


if __name__ == "__main__":
    main()
