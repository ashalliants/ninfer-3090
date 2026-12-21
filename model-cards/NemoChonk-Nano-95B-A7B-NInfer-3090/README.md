---
library_name: ninfer
pipeline_tag: text-generation
inference: false
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B
base_model_relation: quantized
tags:
  - ninfer
  - mistral-5
  - nemochonk
  - moe
  - mxfp4
  - conversational
  - cuda
  - rtx-3090
---

# NemoChonk-Nano-95B-A7B (Mistral 5 Nano) for NInfer (RTX 3090)

[![GitHub: ashalliants/ninfer-3090](https://img.shields.io/badge/GitHub-ashalliants%2Fninfer--3090-2a78d6?logo=github)](https://github.com/ashalliants/ninfer-3090)
[![Stars](https://img.shields.io/github/stars/ashalliants/ninfer-3090?style=flat&color=2a78d6)](https://github.com/ashalliants/ninfer-3090/stargazers)
[![Release](https://img.shields.io/github/v/release/ashalliants/ninfer-3090?label=release&color=2a78d6)](https://github.com/ashalliants/ninfer-3090/releases/latest)

> **Maintained at [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090)**: the engine, converter and builds this artifact is made and tested with. Releases, issues and updates live there, and a star helps others find it.

This model card is the version-controlled source for
[WarlaxZ/NemoChonk-Nano-95B-A7B-NInfer-3090](https://huggingface.co/WarlaxZ/NemoChonk-Nano-95B-A7B-NInfer-3090).

The repository holds Mistral's [NemoChonk-Nano-95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B)
(Mistral 5 Nano Preview), a 95.2B-parameter mixture-of-experts model with 6.7B parameters active per token,
converted from Mistral's official MXFP4 checkpoint for NInfer
([ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090)). Mistral sizes the model for one H100;
NInfer runs it on one **RTX 3090** (24 GB) by keeping the dense weights on the card and streaming the routed
experts from this artifact.

The files are in NInfer's native `.ninfer` format. It is not a Transformers checkpoint, Safetensors
distribution or GGUF file, and it needs NInfer's executables with NemoChonk support: builds without it refuse
the artifact at startup.

**Preview.** NemoChonk support is new: one request at a time, text only, no speculative decoding yet.
Performance figures are coming; they will be published here and in the
[repository's README](https://github.com/ashalliants/ninfer-3090#models) once they are measured on the
released engine.

## A lossless conversion

Nothing is re-quantized. The artifact holds the numbers the model computes with, as Mistral shipped them:

- **Routed experts**: 28 MoE layers of 512 experts each, plus the MTP layer's. Mistral stores them in MXFP4 (E2M1
  codes with one E8M0 scale per 32 values), and the artifact keeps those bytes unchanged.
- **MXFP8 linears** (the sparse-attention projections, the indexer query, the dense and shared FFNs): the
  checkpoint ships BF16 master weights with a scale, and the model runs them coded to FP8 E4M3 per 32 values.
  The converter stores those coded values, which BF16 holds exactly.
- **Everything else** (Gated DeltaProduct mixers, router, latent projections, norms, embedding and head) is
  copied as shipped, BF16 or FP32.
- **Resources**: Mistral's Tekken tokenizer and the Mistral 5 chat template (`[THINK]` reasoning, `[TOOL_CALLS]`
  tool calls, reasoning effort low, high or max).

The converter's tests check the real artifact against the source byte for byte. Not included: the vision
encoder (this artifact is text only).

## Hardware

- **GPU**: one RTX 3090 (24 GB, `sm_86`). About 10 GB of dense weights live on the card, with the attention
  state and a working area; what is left becomes a VRAM tier for the most-used experts.
- **Routed experts**: 44.6 GiB. They stay in the artifact and are read as tokens need them, through a pinned
  RAM cache (8 GiB by default, `--expert-cache-mib`) and the VRAM tier. Keep the files on an NVMe drive:
  a slower drive makes every cache miss slower.
- **RAM**: the default cache pins 8 GiB, and the operating system's file cache helps beside it; a 32 GB
  machine is enough. A resident mode, coming with the next engine update, holds
  every expert in VRAM or pinned RAM instead of reading the file, when about 33 GiB of RAM can be pinned
  (a 64 GB machine).
- **Disk**: 55.7 GiB for the two artifact files.

## Artifact

| File | Bytes | SHA-256 |
|---|---:|---|
| `nemochonk-mxfp4.ninfer` | 32,000,000,000 | `321ba2d08c948ca6b72210a4bfce671cf7262ca61cc87c35e4089c92ac69867e` |
| `nemochonk-mxfp4.ninfer.part-0001` | 27,800,478,464 | `4ac117965b60cb62cb495237d2a70075ce7f100b6985ed0df55d05ff44a1da62` |

| Field | Value |
|---|---|
| Total size | 59,800,478,464 bytes (55.69 GiB) |
| Container version | 3 |
| Architecture | `NemoChonkForCausalLM` (text) |
| Components | text, MTP (one layer; not used by the engine yet) |
| Stored objects | 1,114 (1,110 tensors and 4 resources) |

Keep both files in the same folder: the engine reads the `.part-0001` continuation as part of the model.
[`SHA256SUMS`](SHA256SUMS) lists both, so from the download folder:

```bash
sha256sum --check SHA256SUMS
```

The repository also holds
[`nemochonk-mxfp4.ninfer.conversion.json`](https://huggingface.co/WarlaxZ/NemoChonk-Nano-95B-A7B-NInfer-3090/blob/cf8e8183b97d1158ed2d73a0025a08dcf0506689/nemochonk-mxfp4.ninfer.conversion.json),
the converter's report (every object, its source tensors, format and method; not fetched by the download
scripts, so not in `SHA256SUMS`: its SHA-256 is
`32cf51c4df6a7e8f0830183aec3a7f9265d9d8c968db941aa4b570da66510bef`), and
[`artifact-manifest.json`](artifact-manifest.json), the inventory and provenance.

## Run it

Get NInfer from [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090) (the build guides are
in its README), then download the model and start the server:

```text
scripts\download-model.bat nemochonk
scripts\run.bat nemochonk
```

or on Linux:

```bash
scripts/download-model.sh nemochonk
scripts/run.sh nemochonk
```

The downloader fetches both files, pinned to a revision, and checks their size and SHA-256. The launcher
serves an OpenAI- and Anthropic-compatible API on `http://127.0.0.1:8080/v1` with 65,536 tokens of context
(`NINFER_CONTEXT` changes it; `NINFER_EXPERT_CACHE_MIB` sizes the RAM cache). Direct use:

```bash
ninfer-serve models/nemochonk-mxfp4.ninfer --max-concurrency 1 --max-context 65536 --kv-capacity 65536 --prefill-chunk 2048
```

Sampling follows Mistral's recommendation (temperature 1.0, top-p 1.0, min-p 0.005). Reasoning effort maps
onto the model's low, high and max.

## Limits

- One request at a time; others wait in the queue.
- Text only: the vision encoder is not converted.
- No speculative decoding yet: the MTP layer is in the artifact but not used.
- No constrained output (JSON schemas, grammars, a required or named `tool_choice`); such requests are refused
  with a message naming Mistral 5.

## Provenance

| Field | Value |
|---|---|
| Source | `mistralai/NemoChonk-Nano-95B-A7B` @ `001e8a39c5a0559a4da5683056bcc5547f0a2a18` (consolidated MXFP4 checkpoint, `params.json`, `tekken.json`) |
| Recipe | `nemochonk` in `tools/convert/nemochonk.py` |
| Command | `python3 -m tools.convert --model NemoChonk-Nano-95B-A7B --recipe nemochonk --components text,mtp --device cpu --name NemoChonk-Nano-95B-A7B --out nemochonk-mxfp4.ninfer` |

The model's architecture as NInfer implements it is described in the repository's
[maintainer doc](https://github.com/ashalliants/ninfer-3090/blob/master/docs/maintainer/nemochonk-model.md).

## License

The [Mistral 5 Ecosystem Open-Weight License](LICENSE.md), the license Mistral releases
[NemoChonk-Nano-95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B) under. This artifact is a
copy of Mistral's model in another format, so the license and its notice apply to it unchanged (Attribution
notice: 2026 - Mistral). In short, it is MIT-style, except that operating the model as a service for third
parties, or use by a company whose group revenue exceeds 1 billion US dollars a year, needs a separate
commercial license from Mistral. Read [LICENSE.md](LICENSE.md) for the exact terms.

---

Built and maintained by [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090). Development is sponsored by [NeverMetered](https://nevermetered.com/?ref=ninfer-3090-hf), hosted Qwen3.8-27B for coding agents.
