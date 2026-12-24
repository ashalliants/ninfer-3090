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

**Preview.** NemoChonk support is new: up to eight requests at once (four by default), text only.
Serving one request at a time, it drafts with its own MTP layer by default, which is faster with the same output.

## Performance

One RTX 3090 (315 W limit, PCIe 4.0 x16), native Windows 11, 64 GB of RAM, the model on NVMe, served by
`run.bat nemochonk` (four lanes, 32,768 tokens of context each). Greedy, 400-token answers, two fresh server
sessions with matching results, no thermal throttling:

| | tok/s |
|---|---:|
| one stream | **62.2** (61.7-62.2; 65.1-65.6 decode on the 400-token answer) |
| four different questions at once, total | **105.7** (105.3-105.7; 26.3-26.4 each) |
| set to one request at a time (`NINFER_CONCURRENCY=1`), average of eight answers | **71.0** (69.2-71.0; 65 to 86 by the text; 64.1-64.2 without drafting) |

TTFT is 0.2-0.6 s for a short prompt. Every routed expert was pinned in RAM, with 4,469 of them cached in VRAM: an
expert that is routed and not there is copied once, into the place of the one least worth keeping, while the block's mixer still runs.
With two requests or more, the experts the next block will probably route are copied ahead as well. Details and the measurements below the engine are in the
[repository's performance notes](https://github.com/ashalliants/ninfer-3090/blob/master/docs/performance/measurement-log.md#rtx-3090-sm_86-nemochonk-nano-95b-a7b-2026-12-22).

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

- **GPU**: one RTX 3090 (24 GB, `sm_86`). About 6.1 GB of dense weights live on the card (the 1.5 GiB token
  embedding is in pinned RAM), with the attention state and a working area; what is left holds the most-used experts.
- **Routed experts**: 44.6 GiB, all pinned in RAM, with the most-used also in VRAM (about 13 GiB).
- **RAM**: 64 GB, with about 50 GiB free at startup, for the figures above (close WSL and other large programs); down
  to about 45 GiB a few experts live in VRAM only, at the same speed. With about 40 GiB free each expert is in VRAM or in RAM instead, which is slower (37 tok/s for one stream, 50 for
  four). With less, the server pins what fits and reads the rest from
  the model file when they are routed (partial residency, a little slower); when it cannot pin even about
  3.3 GiB beside its headroom it reads every expert through a pinned RAM cache (8 GiB by default, `--expert-cache-mib`), which a 32 GB machine can run.
  The startup log says which mode it chose and why. Keep the files on an NVMe drive.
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
| Components | text, MTP (one layer; drafts by default when serving one request at a time) |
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
serves an OpenAI- and Anthropic-compatible API on `http://127.0.0.1:8080/v1`, four requests at once with
32,768 tokens of context each (`NINFER_CONCURRENCY` sets 1 to 8, `NINFER_CONTEXT` the context). Direct use:

```bash
ninfer-serve models/nemochonk-mxfp4.ninfer --max-concurrency 4 --max-context 32768 --kv-capacity 32768 --prefill-chunk 2048
```

Sampling follows Mistral's recommendation (temperature 1.0, top-p 1.0, min-p 0.005). Reasoning effort maps
onto the model's low, high and max.

## Limits

- Up to eight requests at once; more wait in the queue. On an RTX 3090 four at once give about 105 tok/s in total, one
  alone 62, and 71 on average when the server is set to one request at a time.
- Text only: the vision encoder is not converted.
- Speculative decoding with the MTP layer is on by default only when serving one request at a time (`--max-concurrency 1`), and only
  with RAM for the MTP layer's experts too: with about 50 GB free it usually is, but Windows sometimes pins less, and the server then
  runs without it at the plain speed (the startup log says so; starting it again can bring it back). `--spec none` turns it off. With four lanes it is
  off, as only a lone request drafts: `--spec mtp --draft-tokens 2` there gives one stream 63.6-64.6 tok/s instead of 61.0-61.3 on our test prompt (more or less by the text), and four at once 98 in total instead
  of 102, with the same output. It needs the experts resident; when they are read from the model file it stays off.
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
