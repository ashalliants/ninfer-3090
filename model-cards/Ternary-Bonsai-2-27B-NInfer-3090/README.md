---
library_name: ninfer
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
base_model: prism-ml/Ternary-Bonsai-2.5-27B-GGUF
base_model_relation: quantized
tags:
  - ninfer
  - qwen3.8
  - ternary
  - bonsai
  - multimodal
  - conversational
  - cuda
  - rtx-3090
  - tesla-v100
---

# Ternary Bonsai 2.5 27B for NInfer (RTX 3090, Tesla V100)

> **Maintained at [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090)**: the engine, converter and release builds these artifacts are made and tested with. Releases, issues and updates live there, and a star helps others find it.

![Ternary Bonsai 2 27B on one RTX 3090: half the weights, nearly twice the speed](assets/bonsai2-27b-speed.svg)

*The chart is the previous artifact, Ternary Bonsai 2 27B, on an RTX 3090; 2.5 has not been measured on that card yet.*

This model card is the version-controlled source for
[WarlaxZ/Ternary-Bonsai-2-27B-NInfer-3090](https://huggingface.co/WarlaxZ/Ternary-Bonsai-2-27B-NInfer-3090).

Created using Bonsai by Prism ML.

The repository contains Prism ML's
[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), a ternary
(-1, 0, +1 with an FP16 scale per 128 weights, 2.125 bits per weight) build of
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), converted to the native `.ninfer` artifact
format by the RTX 3090 fork of NInfer,
[ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090). It is not a Transformers
checkpoint, Safetensors distribution or GGUF file, and it needs this fork's executables: older
builds refuse it at startup because they do not know the `t2_g128_fp16` weight format.

**Since 2026-11-30 this repository holds Bonsai 2.5**, Prism ML's successor to Ternary Bonsai 2 with
the same architecture and formats. The Bonsai 2 artifact stays available at revision
[`983a9be2`](https://huggingface.co/WarlaxZ/Ternary-Bonsai-2-27B-NInfer-3090/tree/983a9be22f3623f3a2799655741d2a92db86d37d),
which older `download-model` scripts pin.

## What is in it

- **Text tower**: Prism ML's PQ2_0 GGUF, imported without rounding. Every text projection except the
  GDN A/B controls, the output head and the token table is stored as `t2_g128_fp16`: the ternary
  codes and per-128 scales are Prism's own. The weights are Hadamard-rotated in the checkpoint, so
  the runtime rotates the matching activations (fused into the ops that produce them). The recipe
  undoes llama.cpp's exporter conventions (GDN value-head order, `1 + w` norms, `ssm_a`).
- **Vision**: the Qwen3.8-27B vision tower and frontend resources, which share the geometry.
- **MTP head** and **DFlash2 adapter**: the heads ProCreations trained against Bonsai 2
  ([MTP](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-MTP),
  [DFlash2](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2)); 2.5 was fine-tuned
  from Bonsai 2 and nobody has trained a DFlash2 adapter against it. Prism ML ships its own MTP head
  inside the 2.5 GGUF, and this fork's converter can use it (`docs/weight-conversion.md`), but on a
  Tesla V100 ProCreations' head drafts far better for 2.5: 75% acceptance and 3.24 tokens per round
  against 48% and 2.44, so 85.1 against 64.0 tok/s with 3 drafts (both measured before the `dp4a`
  decode change). The adapter's
  feature, output and MLP projections are stored as Q4: against a 2.125-bit target the drafter is a
  large share of every draft step's bytes. On four prompts this decoded 4.5% faster than a Q8
  adapter, with acceptance length 3.97 against 4.00.
- **Proposal head**: the 131,072 most frequent tokens' rows of the ternary output head, in their own
  encoding. It is lossless and loaded only with `--lm-head-draft`. On this card it measured no
  difference in decode speed, so it is optional.

## Artifact

| Field | Value |
|---|---|
| Filename | `bonsai2_5_27b.ninfer` |
| Size | 9,520,051,456 bytes (8.87 GiB) |
| SHA-256 | `b3f240440abec21a4e59f9a826010a003689765acdc0bcf590f19f095b24a83d` |
| Container version | 3 |
| Architecture | `Qwen3_5ForCausalLM` |
| Public model name | `bonsai2.5-27b` |
| Components | text, vision, MTP, DFlash2, proposal head |
| Stored objects | 1,193 (1,187 tensors and 6 resources) |

```bash
printf '%s  %s\n' \
  'b3f240440abec21a4e59f9a826010a003689765acdc0bcf590f19f095b24a83d' \
  'bonsai2_5_27b.ninfer' | sha256sum --check
```

The repository also holds `bonsai2_5_27b.ninfer.conversion.json`, the converter's report (every
object, its sources, format and method).

## Measurements

### Bonsai 2.5 on a Tesla V100

On an 80-SM Tesla V100 PCIe at 150 W, Ternary Bonsai 2.5 27B with MTP3 and INT8 KV
served a sorting tutorial at 84.4–88.3 tok/s at 2K (per-run medians) and 73.2–75.4 at 16K.
Two simultaneous 2K requests reached 82.4–87.0 tok/s aggregate, up from 64.7–65.6 with
`NINFER_SM70_T2_HMMA=0`. Some narrow operators slowed down, and four of six greedy outputs
changed between settings. See the [80-SM measurements](https://github.com/ashalliants/ninfer-3090/blob/master/docs/tesla-v100.md#ternary-verification-on-an-80-sm-v100).

One Tesla V100-PCIE-32GB (sm_70, 200 W limit), Linux, CUDA 12.9, 2026-11-30,
`ninfer_bench --kv-dtype int8 -r 2 --warmup 1` (bench corpus, greedy). "Now" is a build with the
`sm_70` ternary prefill on FP16 cuBLAS (#659) and decode on native `dp4a` (#683), both from
[jajmangold](https://github.com/jajmangold); "before" is master `ff334f836`. The card reached its
power limit during prefill; no run showed thermal slowdown:

| | Now | Before |
|---|---:|---:|
| Prefill, 1,024 / 4,096 / 16,384 tokens | **1,095 / 1,068 / 979 tok/s** | 325 / 321 / 311 |
| Decode, MTP 3 drafts (`-pg 2048,256`) | **112.8 tok/s** (78% accepted, 3.32 per round) | 85.1 (75%, 3.24) |
| Decode, plain | 67.6 tok/s | 34.0 |
| Decode, DFlash2 7 drafts | NOT RUN | 56.0 (22%, 2.50) |

Served on the same card (2026-12-16, `ninfer-serve`, MTP3, `--prefill-chunk 2048`, INT8 KV, 262,144 context,
one request, needle-recall prose, 200 W, no thermal throttling), with the V100 prompt kernels ported from
[volta-revival-35B](https://github.com/ddominet/volta-revival-35B): prefill **1,080-1,094 tok/s** at 8K tokens,
899-907 at 30K and 746-748 at 72.8K, against 1,017-1,033 / 856-863 / 717-718 before (A B B A).

On this card MTP is the drafter to use. Volta has no int8 tensor-core instructions, so these
ternary GEMMs used to emulate them; prefill now dequantises each ternary matrix to FP16 exactly and
runs cuBLAS, and decode runs a native `dp4a` kernel.

On an 80-SM V100 PCIe at 150 W, Bonsai 2.5 27B with MTP3 and INT8 KV served one sorting
tutorial request at a time. The default attention split caps gave 82.5–83.0 tok/s at 2K
(per-process medians), 70.8–71.4 at 17K and 59.2 at 45K. The largest operator
gains were at multiple rows. This experiment measured single-stream serving only.
See the [full comparison](https://github.com/ashalliants/ninfer-3090/blob/master/docs/tesla-v100.md#int8-attention-split-caps-on-an-80-sm-v100).

### Bonsai 2 on an RTX 3090 (previous artifact)

Everything below was measured on the previous artifact, Ternary Bonsai 2 27B, which has the same
architecture, formats and drafter heads. **Bonsai 2.5 has not been measured on an RTX 3090 yet.**

One RTX 3090 (24 GB), CUDA 12.8, Windows, greedy decoding, `--kv-dtype int8` unless stated. These
are single-card, few-prompt measurements: treat them as indicative.

**Quality.** `ninfer-perplexity --quick --kv-dtype int8` on `perplexity-1m`: **5.627**. The
reference implementation this port follows (pxzleo/ninfer-all) reports 5.631 for the same artifact
and protocol.

**Prefill**, `ninfer_bench`, 1,024-token chunks. Unlike the rest of this section, re-measured
2026-10-24 under **Linux** on an RTX 3090 at its stock 350 W (CUDA 12.8, build `1d3e508f`):

| Prompt | 1k | 4k | 16k |
|---|---:|---:|---:|
| tok/s | 2,905 | 2,820 | 2,618 |

**Decode**, one short coding prompt, 300 tokens, thinking off:

| Mode | tok/s |
|---|---:|
| Plain | 88 |
| MTP, 3 drafts | 199 |
| DFlash2, 7 drafts | 297 (4.89 tokens per round) |

Four varied prompts (code, networking, arithmetic, an email) with DFlash2 and 7 drafts averaged
249.9 tok/s, from 173 to 325 depending on how predictable the text was. For comparison, this
fork's 6-bit Qwen3.8-27B on the coding prompt decodes 48 tok/s plain and 195 with DFlash2.

**Several requests at once** (2026-11-23, Linux under WSL, 315 W limit): `ninfer_bench --concurrency N -n 128 --kv-dtype int8 --max-ctx 4096 --spec mtp --draft-tokens 3 -r 3 --warmup 1`, the protocol of the Qwen3.6-35B-A3B figures, gives 175.7 / 305.3 / 457.7 / **572.5 tok/s** aggregate at 1 / 2 / 4 / 8 requests (90.2 plain at one), agreeing with a first run within 0.4%. On native Windows (2026-11-23, 315 W, master `311ad169a`) the same command gives 174.3 / 305.1 / 455.9 / **573.2 tok/s**: the same within noise.

**Context.** The full 262,144 tokens fit with `--kv-dtype rk4v4` (the Linux launcher's KV), with 11.2 GiB of the card still free, and 9.6 GiB free with DFlash2 on (2026-11-23).

**Single stream with DFlash2 on chat prompts** (2026-11-23, Linux under WSL, 315 W limit): `ninfer-serve --kv-dtype rk4v4 --max-context 262144 --spec dflash2 --draft-tokens 7 --no-thinking`, the 12 greedy chats of 300 tokens the Inkling-2-Mini 3090 figures use: **234.5 tok/s** mean, from 138 (a short story) to 437 (a code answer), and 363.6 on an arithmetic prompt. On native Windows (same command and chats, 2026-11-23, 315 W) the mean is **238.2 tok/s** (141-439 across the chats) and the arithmetic prompt 372.2, the best of two runs; the other run, 240.3, had one thermal-slowdown sample and is set aside. After a 245,373-token document (every token computed, prefill 1,070 tok/s, TTFT 3 m 50 s) a 55-token answer decodes at 74.2 tok/s with DFlash2 (60.9 with MTP3, 3 drafts).

**Memory.** Weights are 6.70 GiB on the device without drafter heads and 7.28 GiB with MTP, against
14.6 GiB for the fork's 6-bit Qwen3.8-27B.

**Tests.** Against this artifact the fork's real-engine tests pass for prefix reuse, grammar,
scoring, vision overlay, DFlash2, n-gram drafting and agent continuation.

## Run it

Build [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090), then:

```text
scripts\download-model.bat bonsai2-27b
```

or on Linux `scripts/download-model.sh bonsai2-27b` (the key fetches 2.5 since 2026-11-30). Direct
CLI use:

```bash
./build/apps/ninfer models/bonsai2_5_27b.ninfer \
  --prompt "Explain prefill and decode in three sentences." \
  --max-context 32768 --kv-dtype int8 \
  --spec mtp --draft-tokens 3
```

On an RTX 3090, Bonsai 2 decoded fastest with `--spec dflash2 --draft-tokens 7`; on a Tesla V100,
2.5 decodes fastest with MTP.

## Provenance

| Field | Value |
|---|---|
| Ternary text tower | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` @ `28a7093cc25bc151cc2b284c5570f12ce343fdcf`, `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (SHA-256 `ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23`) |
| Vision and resources | `Qwen/Qwen3.8-27B` @ `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| MTP head | `ProCreations/Ternary-Bonsai-2-27B-MTP` @ `efffdea64c1f9e93cc7fa6bb24f72ae9d66ecf51` |
| DFlash2 adapter | `ProCreations/Ternary-Bonsai-2-27B-DFlash2` @ `4cfb6ad03268fed0f60ca96c1a659c0b1c77e50b` |
| Recipe | `bonsai2_27b_ternary` in `tools/convert/ternary.py` |

[`artifact-manifest.json`](artifact-manifest.json) has the object inventory, the converter command
and every source hash. The ternary import and the Hadamard-rotated runtime follow the work of
[pxzleo/ninfer-all](https://github.com/pxzleo/ninfer-all) and its upstream
[iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all).

## Limits

- Prefill is dominated by the ternary integer GEMMs (81% of a 4k prompt), which sustain roughly half
  of this card's measured int8 tensor-core peak, so a faster kernel could still help. Activations
  are quantised to int8; an int4 emulation raised perplexity by about 2.9% and is not used.
- `--prefill-cublas` is slower than the default on this artifact.
- NInfer executes on one CUDA device, or splits layers across up to eight GPUs on Linux. It does
  not do CPU offload, and it does not execute generated tool calls.

## License

Apache License 2.0, matching [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B),
[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (copyright Prism
ML, Inc.) and the ProCreations MTP and DFlash2 heads.

---

Built and maintained by [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090). Development is sponsored by [NeverMetered](https://nevermetered.com/?ref=ninfer-3090-hf), hosted Qwen3.8-27B for coding agents.
