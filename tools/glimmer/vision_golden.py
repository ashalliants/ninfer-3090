#!/usr/bin/env python3
"""Goldens for Muse Glimmer 1.5's vision path, from transformers' own modules.

    python -I tools/glimmer/vision_golden.py CHECKPOINT_DIR OUT_DIR [--device cuda]

CHECKPOINT_DIR is the full-precision Muse-Glimmer-1.5-30B: config.json and the safetensors holding
``model.vision_*`` (the text shards are not read). Needs a transformers with the position-table fix of
huggingface/transformers#50847 (5.18.0 lacks it and reads the wrong entries on images that are not square; this
tool refuses it). Hold the GPU lock for ``--device cuda``. For each case OUT_DIR receives

  NAME.patches   the image's prepared patches as the engine's processor stores them: BF16, 2x2 merge blocks in
                 raster order, each patch (channel, frame, row, column)
  NAME.expected  FP32 [tokens, text hidden]: what transformers scatters into the text embeddings, computed in FP32

and cases.txt lists ``NAME patch_rows patch_columns bf16_error``: the relative error of transformers' own BF16 run
against its FP32 run, the yardstick for the engine's BF16 tower. tests/models/qwen3_5/test_glimmer_vision_real.cpp reads them.
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors import safe_open
from transformers.models.muse_glimmer import configuration_muse_glimmer, modeling_muse_glimmer

# (patch rows, patch columns): one token, a wide strip, one whole window, whole and partial windows on grids that are
# not square, a tall one, and the largest image (4096 tokens).
CASES = {"token": (2, 2), "strip": (4, 38), "window": (32, 32), "wide": (50, 82), "tall": (86, 34), "largest": (128, 128)}


def picture(height: int, width: int, seed: int) -> np.ndarray:
    """Smooth gradients, hard edges, text and a little noise: uint8 [H, W, 3]."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    rgb = np.stack((x / width * 255, y / height * 255, 127 + 120 * np.sin((x + 2 * y) / 23)), axis=-1)
    image = Image.fromarray(rgb.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for i in range(6):
        x0, y0 = int(rng.integers(0, width)), int(rng.integers(0, height))
        size = int(rng.integers(8, max(9, min(height, width) // 2)))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        (draw.ellipse if i % 2 else draw.rectangle)((x0, y0, x0 + size, y0 + size), fill=color)
        draw.text((x0, y0), f"case {seed} item {i}", fill=(255, 255, 255))
    noisy = np.asarray(image).astype(np.int32) + rng.integers(-6, 7, (height, width, 3))
    return np.clip(noisy, 0, 255).astype(np.uint8)


class Tower(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        m = modeling_muse_glimmer
        self.vision_tower = m.MuseGlimmerVisionModel._from_config(config.vision_config, attn_implementation="sdpa")
        self.vision_adapter = m.MuseGlimmerVisionAdapter(config)
        self.vision_projection = torch.nn.Linear(config.projector_hidden_size, config.text_config.hidden_size, bias=False)
        self.perception_emb_norm = m.MuseGlimmerRMSNorm(eps=config.text_config.rms_norm_eps, with_scale=False)

    def forward(self, pixels, grid):
        x = self.vision_tower(pixel_values=pixels, grid_thw=grid).last_hidden_state
        return self.perception_emb_norm(self.vision_projection(self.vision_adapter(x)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if "[0, 2, 1]" not in inspect.getsource(modeling_muse_glimmer.MuseGlimmerVisionPatchEmbedder.forward):
        parser.error("this transformers lacks huggingface/transformers#50847: images that are not square come out wrong")
    args.out.mkdir(parents=True, exist_ok=True)

    config = configuration_muse_glimmer.MuseGlimmerConfig.from_pretrained(args.checkpoint)
    ps, pt = config.vision_config.patch_size, config.vision_config.patch_temporal
    tower = Tower(config).eval()
    state = {}
    for file in sorted(args.checkpoint.glob("*.safetensors")):
        with safe_open(file, framework="pt") as shard:
            state.update({k[6:]: shard.get_tensor(k) for k in shard.keys() if k.startswith("model.vision_")})
    tower.load_state_dict(state, strict=True)

    inputs, lines = {}, {}
    for seed, (name, (rows, cols)) in enumerate(CASES.items()):
        pixels = torch.from_numpy(picture(rows * ps, cols * ps, seed)).float().div(127.5).sub(1.0)
        # [rows, cols, channel, y, x]
        patches = pixels.reshape(rows, ps, cols, ps, 3).permute(0, 2, 4, 1, 3)
        theirs = patches.unsqueeze(2).expand(-1, -1, pt, -1, -1, -1).reshape(rows * cols, -1)
        ours = patches.unsqueeze(3).expand(-1, -1, -1, pt, -1, -1)
        ours = ours.reshape(rows // 2, 2, cols // 2, 2, -1).transpose(1, 2).contiguous()
        ours.to(torch.bfloat16).view(torch.int16).numpy().tofile(args.out / f"{name}.patches")
        inputs[name] = (theirs, torch.tensor([[1, rows, cols]]))
        lines[name] = f"{name} {rows} {cols}"

    expected = {}
    for dtype in (torch.float32, torch.bfloat16):
        tower.to(device=args.device, dtype=dtype)
        for name, (pixels, grid) in inputs.items():
            with torch.inference_mode():
                got = tower(pixels.to(args.device, dtype), grid.to(args.device)).float().cpu()
            if dtype is torch.float32:
                expected[name] = got
                got.numpy().tofile(args.out / f"{name}.expected")
                continue
            error = (got - expected[name]).norm() / expected[name].norm()
            lines[name] += f" {error:.6f}"
            cosine = torch.nn.functional.cosine_similarity(got, expected[name], dim=-1)
            print(f"{name}: transformers BF16 vs FP32: relative error {error:.4f}, cosine min {cosine.min():.5f} "
                  f"mean {cosine.mean():.6f}", flush=True)
        if dtype is torch.float32:  # the BF16 pass starts from the checkpoint's words again
            tower.load_state_dict(state, strict=True)
    (args.out / "cases.txt").write_text("\n".join(lines.values()) + "\n")


if __name__ == "__main__":
    main()
