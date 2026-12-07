"""Prepare Tencent's DSpine head (tencent/Qwen3.8-27B-DSpine-b16) for conversion.

The head's serial proposal walk reads two vocabulary tables that Tencent's SGLang worker builds at
startup from the target's output head (sglang_dspine/kernels/dspine.py `build_serial_tables`). The
engine takes them as artifact tensors instead, so this tool builds them once:

    TG[v]  = bf16(bf16(lm_head[v] * final_norm) @ W_last)        [vocab, rank]
    TSV[v] = bf16(bf16(sqrt(C) * codebook[v]) @ [G_p; A]^T)        [vocab, 2 * rank]

with W_last the last layer's feature write and [G_p; A] the predecessor-gate and prev projections.
The output directory holds a config.json copy, the tables, and an index that maps every tensor of
the original checkpoint (left where it is) plus the two tables, so it converts like any source:

    python -m tools.convert.dspine_tables --draft DIR --target QWEN3_8_27B_DIR --out OUT_DIR
    python -m tools.convert --components text,dflash2 --source dflash2=OUT_DIR ...

The tables use the target's BF16 head, not the quantized one the engine serves: the head only
decides which tokens the target is asked to verify.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .sources.safetensors import SafetensorsSource

BRIDGE = "selected_prefix_bridge."
CHUNK = 8192


def _head_rows(target: SafetensorsSource):
    """A reader of rows [begin, end) of the target's output head (the embedding when tied)."""
    for name in ("lm_head.weight", "model.language_model.lm_head.weight"):
        if name in target.weight_map:
            break
    else:
        name = next(
            n
            for n in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight")
            if n in target.weight_map
        )
    info = target.describe(name)
    vocab, width = info.shape

    def rows(begin: int, end: int) -> torch.Tensor:
        return target.read_flat(name, begin * width, end * width).view(end - begin, width)

    return vocab, width, rows


def build_tables(draft: Path, target: Path, device: str) -> dict[str, torch.Tensor]:
    config = json.loads((draft / "config.json").read_text())
    code = config["dflash_config"]["selected_prefix_code_bridge"]
    code_size, rank = code["code_size"], code["rank"]
    layers = config["num_hidden_layers"]
    vocab, width, head_rows = _head_rows(SafetensorsSource(target))
    with safe_open(draft / "model.safetensors", "pt", device="cpu") as f:
        norm = f.get_tensor("norm.weight").to(device, torch.float32)
        write_last = f.get_tensor(BRIDGE + "feature_write_weights")[layers - 1].to(device)
        pv = torch.cat(
            [f.get_tensor(BRIDGE + "predecessor_gate.weight"), f.get_tensor(BRIDGE + "prev.weight")]
        ).to(device)
        codebook = f.get_tensor(BRIDGE + "codebook")
    if codebook.shape != (vocab, code_size):
        raise ValueError(f"codebook {tuple(codebook.shape)} does not match the target head")
    if write_last.shape != (width, rank) or pv.shape != (2 * rank, code_size):
        raise ValueError("bridge tensors do not match the target hidden width")
    sqrt_c = math.sqrt(code_size)
    tg = torch.empty(vocab, rank, dtype=torch.bfloat16)
    tsv = torch.empty(vocab, 2 * rank, dtype=torch.bfloat16)
    wl, pvt = write_last.float(), pv.float().T
    for begin in range(0, vocab, CHUNK):
        end = min(begin + CHUNK, vocab)
        rows = head_rows(begin, end).to(device, torch.float32)
        scaled = (rows * norm).to(torch.bfloat16).float()
        tg[begin:end] = (scaled @ wl).to(torch.bfloat16).cpu()
        codes = (sqrt_c * codebook[begin:end].to(device, torch.float32)).to(torch.bfloat16).float()
        tsv[begin:end] = (codes @ pvt).to(torch.bfloat16).cpu()
    return {BRIDGE + "tg_table": tg, BRIDGE + "tsv_table": tsv}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--draft", type=Path, required=True, help="the DSpine checkpoint folder")
    parser.add_argument("--target", type=Path, required=True, help="the Qwen3.8-27B folder")
    parser.add_argument("--out", type=Path, required=True, help="a new, empty output folder")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    tables = build_tables(args.draft, args.target, args.device)
    save_file(tables, args.out / "dspine_tables.safetensors")
    shutil.copy(args.draft / "config.json", args.out / "config.json")
    original = (args.draft / "model.safetensors").resolve()
    weight_map = {name: str(original) for name in SafetensorsSource(original).weight_map}
    weight_map.update({name: "dspine_tables.safetensors" for name in tables})
    (args.out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1)
    )
    print(f"wrote {args.out} ({len(tables)} tables, {len(weight_map)} tensors indexed)")


if __name__ == "__main__":
    main()
