---
library_name: ninfer
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B-INT4
base_model_relation: quantized
tags:
  - ninfer
  - muse-glimmer
  - int4
  - quantization-aware-training
  - dflash2
  - speculative-decoding
  - conversational
  - cuda
  - rtx-3090
---

# Muse Glimmer 1.5 30B for NInfer (RTX 3090)

> **Maintained at [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090)**: the engine, converter and release builds these artifacts are made and tested with. Releases, issues and updates live there, and a star helps others find it.

This model card is the version-controlled source for
[WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090](https://huggingface.co/WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090).

The repository contains Meta's [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B),
a 30B dense model released 2026-12-18, from Meta's own INT4 quantization-aware-trained checkpoint
([Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)), with Meta's
DFlash2 drafter ([Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant))
and vision tower converted in, so it reads text and images. It is in the native `.ninfer` artifact format of the RTX 3090 fork of NInfer,
[ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090). It is not a Transformers checkpoint,
Safetensors distribution or GGUF file, and it needs this fork's executables with Muse Glimmer support,
including the Q4_K drafter projections: builds without them refuse the artifact at startup.

These are modified weights: Meta's INT4 codes in another container format, and Meta's BF16 drafter
quantized. The text weights are not re-rounded (below).

## What is in it

- **Text model**: Meta stores every text matrix as uint4 codes with one FP16 scale and one FP16 offset per
  256 values. The converter re-encodes each group as one GGML Q4_K super-block with the codes unchanged
  (every sub-block scale and min 1, `dmin` the FP16 product of offset and scale), so no code is re-rounded
  and the artifact holds the weights as Meta trained them. The token embedding is BF16, exact. The decode
  path's KL divergence against an FP32 NumPy forward of Meta's INT4 weights is 0.0008, with 97.85% of tokens
  agreeing on the top choice (1,024 tokens of English prose).
- **DFlash2 drafter**: Meta's 5-layer drafter, quantized from its BF16 source. Its attention-output and MLP
  projections are GGML Q4_K, encoded by a port of ggml's own `quantize_row_q4_K_ref` that matches ggml byte
  for byte, so they run on the same int8 tensor-core kernel as the target's verify linears. Its feature
  projection is Q4 and its query/key/value projections Q8. The drafter only proposes tokens: the target
  verifies every one, so it changes speed, not what the model says.
- **Resources**: Meta's tokenizer, chat template and configuration.

- **Vision tower**: Meta's 50-layer image encoder from the full-precision checkpoint, in BF16 with every value
  unchanged. The engine keeps it in RAM and borrows VRAM for it while it encodes an image.

## Which file

| File | Size | Use it for |
|---|---:|---|
| **`glimmer15-vision.ninfer`** | 21.83 GiB | Text and images. Needs v0.28.1 or newer for images; v0.28.0 serves it as text only |
| `glimmer15.ninfer` | 18.25 GiB | Text only: the same text model and drafter, byte for byte |

## Artifact

| Field | Value |
|---|---|
| Filename | `glimmer15-vision.ninfer` |
| Size | 23,441,319,168 bytes (21.83 GiB) |
| SHA-256 | `0f8ab7b69ca5d00c35ab3dace9a8822ed66ce3e533b814028c28451c234cbfc6` |
| Container version | 3 |
| Architecture | `MuseGlimmerForConditionalGeneration` |
| Public model name | `Muse-Glimmer-1.5-30B-NInfer-3090` |
| Components | text, DFlash2, vision |
| Stored objects | 1,100 (1,094 tensors and 6 resources) |

```bash
printf '%s  %s\n' \
  '0f8ab7b69ca5d00c35ab3dace9a8822ed66ce3e533b814028c28451c234cbfc6' \
  'glimmer15-vision.ninfer' | sha256sum --check
```

The repository also holds [`glimmer15.ninfer.conversion.json`](https://huggingface.co/WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090/blob/4100f4710509a898dd6334d93e4192b214dd37da/glimmer15.ninfer.conversion.json), the
converter's report for the text model and drafter (every object, its sources, format and method); the vision
tower was added to that file afterwards, every other object unchanged.

## Measurements

One RTX 3090 (24 GB) at a 315 W power limit, Linux under WSL, one request, BF16 KV, greedy: DFlash2
decode on 2026-12-21 with tree verification (the engine's default), the rest on 2026-12-20. The throttle
state was sampled; the figures below are from runs with no thermal slowdown.

Since 2026-12-30 the launcher uses the `k8i4` KV cache (INT8 keys, packed INT4 rotated values), which holds 2.5 times the
tokens of BF16 and decoded as fast in a same-day comparison. It is slightly lossy: over 18,423 tokens of text its top choice matched the
BF16 cache's 97.4% of the time. `NINFER_KV_DTYPE=bf16` goes back to the exact cache, with less context.

| | Plain | DFlash2 (15 drafts, adaptive 7, n-gram copies, tree verification) |
|---|---:|---:|
| Chat: eight thinking-off prompts, 1,024 tokens each | 49.2 tok/s | **162.5 tok/s** (32% of drafts accepted, 4.16 tokens a round) |
| Code: an ISO 8601 parser with tests, 1,536 tokens | | **253.1 tok/s** (252.5 in a second pass) |
| Prefill, served (`k8i4` KV, native Windows, 2026-12-30) | 2.90k tok/s at 4.5K tokens, **3.02k** at 16K | **3.09k** at 4.1K, 2.98k at 15K, 2.43k at 79K |
| Context, launcher defaults (`k8i4` KV, native Windows, 2026-12-30) | 262,144 tokens | 157,696 tokens |

How fast DFlash2 runs depends on how predictable the text is: code and structured answers gain the
most, open-ended prose the least. Prefill runs in 4,096-token chunks through cuBLAS int8 with both sides
rotated block by block (a Hadamard transform), which measured the same KL divergence from the BF16 model
as the slower route before it (0.000757). DFlash2 verifies a tree of the drafter's
best candidates rather than a single chain, at the same cost a round, so more drafts survive (12-16%
faster than the chain on these prompts). The decode figures need an engine build from 2026-12-21 or later, the prefill and context ones
one from 2026-12-30 or later; the artifact is unchanged. `NINFER_PREFILL_CHUNK=1024` trades prefill speed for context.

Several requests at once share one KV pool, with their prefill and decode batched. These figures are
from the launcher's defaults of 2026-12-20, with BF16 KV, sampled at temperature 1.0 on a coding prompt:

| Requests at once | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| DFlash2, all requests together | 323 tok/s | 361 | **446** | **486** |
| Plain, all requests together | 49 | 89 | 166 | 292 |
| Context shared by them, DFlash2 / plain | 65,536 / 134,144 | 43,008 / 134,144 | 39,936 / 133,120 | 18,432 / 132,096 |

Four prompts arriving together prefill at 2.78k tok/s in all. With `k8i4`, eight requests with DFlash2 share 32,768 tokens.

Images, on 2026-12-24 under native Windows with that day's launcher defaults (one request, BF16 KV, 65,536 tokens of context,
three passes, no thermal slowdown):

| New image | Encode | First token |
|---|---:|---:|
| 640 x 480 | **0.25 s** | 0.70-0.75 s |
| 1280 x 720 | **0.85 s** | 1.58-1.74 s |
| 1920 x 1080 | **2.08 s** | 3.41-3.58 s |
| 4000 x 3000 (scaled to 3.2 megapixels) | **3.24 s** | 5.46-5.59 s |

An image seen before comes from the prefix cache. Having images on does not slow text requests; with several
requests at once or without DFlash2 it takes 1,024 tokens of the context.

## Run it

Build [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090), then:

```text
scripts\download-model.bat glimmer15
scripts\run.bat glimmer15
```

or on Linux `scripts/download-model.sh glimmer15` and `scripts/run.sh glimmer15`. The launcher serves an
OpenAI-compatible API on `http://127.0.0.1:8080/v1` with DFlash2 on. `NINFER_SPEC=none` serves the longest
context instead, and `NINFER_CONCURRENCY=4` serves four requests at once. Direct use:

```bash
ninfer-serve models/glimmer15-vision.ninfer --kv-dtype k8i4 --max-context 262144 --fit-context 32768 --vram-headroom-mib 1024 --prefill-chunk 4096 \
  --spec dflash2 --draft-tokens 15 --adaptive-draft-tokens 7 --ngram-draft-tokens 15 \
  --vision --vision-residency overlay
```

Tool calls, reasoning effort (`low` to `xhigh`) and Meta's full chat template work as in Meta's reference.

## Provenance

| Field | Value |
|---|---|
| Text model, tokenizer, template | `meta-models/Muse-Glimmer-1.5-30B-INT4` @ `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` |
| DFlash2 drafter | `meta-models/Muse-Glimmer-1.5-30B-assistant` @ `f8417c127ef82fd30337acd210ea2a89c9f9f65c` |
| Vision tower | `meta-models/Muse-Glimmer-1.5-30B` @ `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |
| Recipe | `glimmer_1_5_int4` in `tools/convert/official_recipes.py` |

[`artifact-manifest.json`](https://huggingface.co/WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090/blob/4100f4710509a898dd6334d93e4192b214dd37da/artifact-manifest.json) has the object inventory, the converter command and the
sources. Converting the same sources again gives the same bytes apart from the artifact's random identifier.

## Limits

- On a 24 GB card, DFlash2 with eight requests at once leaves 32,768 tokens of context for all of them.
- The launcher's `k8i4` KV cache is slightly lossy; `--kv-dtype bf16` is exact. Every layer keeps the
  whole context, though 39 of the 52 only read the last 2,048 tokens.
- Images, not video: send frames as images. An image takes up to 4,096 tokens. One CUDA device. No CPU offload, and NInfer does not execute generated tool calls.

## License

Apache License 2.0, matching Meta's [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
checkpoints. Use is also subject to Meta's [Muse Glimmer Usage Policy](https://huggingface.co/WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090/blob/4100f4710509a898dd6334d93e4192b214dd37da/USAGE_POLICY.md), which Meta ships
with the model.

---

Built and maintained by [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090). Development is sponsored by [NeverMetered](https://nevermetered.com/?ref=ninfer-3090-hf), hosted Qwen3.8-27B for coding agents.
