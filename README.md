# NInfer-3090

[![Release](https://img.shields.io/github/v/release/ashalliants/ninfer-3090?label=release&color=2a78d6)](https://github.com/ashalliants/ninfer-3090/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/ashalliants/ninfer-3090/total?color=2a78d6)](https://github.com/ashalliants/ninfer-3090/releases)
[![Stars](https://img.shields.io/github/stars/ashalliants/ninfer-3090?style=flat&color=2a78d6)](https://github.com/ashalliants/ninfer-3090/stargazers)
[![Host checks](https://github.com/ashalliants/ninfer-3090/actions/workflows/host-checks.yml/badge.svg)](https://github.com/ashalliants/ninfer-3090/actions/workflows/host-checks.yml)
[![License](https://img.shields.io/github/license/ashalliants/ninfer-3090?color=2a78d6)](LICENSE)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-WarlaxZ-2a78d6)](https://huggingface.co/WarlaxZ)

**Your own coding assistant, on the graphics card you already have.** NInfer runs today's best open models on one
RTX 3090 or Tesla V100, fast enough for real agent work: **194 tokens per second** writing code with Qwen3.8-27B.
Point Claude Code, Codex, Cursor or Cline at it and go. No per-token bill, and nothing leaves your machine.

**[Download](https://github.com/ashalliants/ninfer-3090/releases/latest)** · [Quick start](#quick-start) · [Speeds](docs/performance.md) · [Models](docs/models.md) · [Does it fit?](https://ashalliants.github.io/ninfer-3090/config-calculator.html) · [Docs](docs/README.md)

[![Illustrative animation: NInfer-3090 decodes Qwen3.8-27B 2.1x faster than llama.cpp on an RTX 3090, from published figures. Click for the MP4.](docs/assets/ninfer-demo.gif)](docs/assets/ninfer-demo.mp4)

*Illustration at published speeds, not a recording. The llama.cpp figure is a third party's from August 2026, on another
machine. A newer, tuned llama.cpp narrows the gap to about 1.5x: [comparison](docs/performance.md#against-other-engines).*

![Recording of the live page: a graphics card with fans for eyes sleeps, wakes when four requests arrive, and streams of dots show it reading a prompt and writing four replies, with each one's speed.](docs/assets/live-gpu.gif)

*The live page that comes with the server, recorded in real time: Qwen3.8-27B answering four requests at once on one RTX 3090.*

## Why people use it

- **It's fast.** 1.5-2x llama.cpp's published speeds for Qwen3.8-27B on a 3090.
- **It runs models that shouldn't fit.** A 95B model at 71 tokens per second on a 24 GB card, with 64 GB of RAM.
- **It remembers long sessions.** Up to a million tokens of context (Muse Glimmer 1.5 on a 24 GB card), and follow-up turns skip what was already read.
- **It works with your tools.** OpenAI and Anthropic APIs, tool calls, strict JSON output and images.
- **It comes with a chat page.** Nothing to install, and the pages and games the model writes run [beside the chat](#chat-in-your-browser).
- **It shares.** Up to eight requests at once on one card, for a small team or a pack of agents.
- **It's two commands.** Ready-made Windows and Linux downloads. No Python, Docker or compiler needed.

## How fast?

Tokens per second on **one card**. Most people read at 5 to 10.

| Model | | RTX 3090 (24 GB) | Tesla V100 (32 GB) |
|---|---|---:|---:|
| **Qwen3.8-27B**<br>best all-rounder | writing code<br>chat<br>8 requests at once | **192**<br>145<br>**494** in total | 147<br>103<br>— |
| **Qwen4-35B-A3B**<br>newest mixture of experts | mixed prompts | **269** | 156 |
| **Qwen3.6-35B-A3B**<br>quick, and shares well | chat<br>reading your prompt | 271-286<br>**8,848** | 192<br>3,984 |
| **Muse Glimmer 1.5 30B**<br>Meta's dense model | writing code<br>chat | **253**<br>162 | — |
| **NemoChonk-Nano-95B**<br>the biggest | mixed prompts | **71** | — |

Our own measurements, on those physical cards. **—** means not measured yet.

**[All models, both cards, side by side →](docs/performance.md)** including context sizes, RAM needs and test conditions.

### Against other engines

| | NInfer | llama.cpp | |
|---|---:|---:|---:|
| Qwen3.8-27B, chat, RTX 3090 | **145** | [66](https://hackmd.io/@thc1006/qwen3-8-27b-speculative-decoding-rtx-3090) to [88](https://github.com/L-Forster/open-jet/blob/master/megakernel/docs/BENCHMARKS.md) | **1.6-2.2x** |
| Qwen4-35B-A3B, RTX 3090 | **248** | [148](https://github.com/UnsignedChad/qwen4-freetoken-mtp) | **1.6x** |
| Qwen3.6-35B-A3B, Tesla V100, same card and prompts | **192** | 140 | **1.3x** |

The first two rows use other people's published llama.cpp figures, from their own machines and prompts. All rows use
speculative decoding on both sides.

**Where we've led, and when:**

- **Tesla V100, 25 November 2026:** faster than the next-best engine we could run or find on every model we served there.
  1.34x llama.cpp on Qwen3.6-35B-A3B, 1.21x Lapilli on Qwen3.8-27B, 1.02x Lapilli on Flash-Next and 1.34x Strata on Inkling-2-Mini.
- **Tesla V100, 6 December 2026:** 1.19x the fastest single-card Qwen4-35B-A3B speed we could find.
- **RTX 3090, 26 November 2026:** ahead of HyperQwen's published Qwen3.8-27B speeds for one chat (133 against 131) and for
  eight at once (421 against 407).

[All comparisons and sources →](docs/performance.md#against-other-engines)

> **Sponsored by [NeverMetered](https://nevermetered.com/?ref=ninfer-3090)** — hosted Qwen3.8-27B for coding agents,
> priced by parallel streams instead of tokens. No per-token bills, no 5-hour windows and no weekly
> caps: point Claude Code, Codex, Cursor, Cline or anything else that speaks the OpenAI or
> Anthropic API at it and let your agents run all day. No 3090 of your own, or want your agents off
> your desktop's GPU? Plans start with a day pass, and every verified account gets a few free
> requests a day. Thank you to NeverMetered for supporting this project.

## Quick start

You need an RTX 3090 or 3090 Ti, a recent NVIDIA driver and about 20 GB of disk. Nothing to build.
An RTX 4090 uses the same download, but we [haven't measured current releases on one](docs/rtx-4090-early.md).

**1. Download** the archive for your system from [the latest release](https://github.com/ashalliants/ninfer-3090/releases/latest)
and unpack it.

**2. Get the model and start it**, from the unpacked folder.

Windows (you can also double-click the two files):

```powershell
.\download-model.bat qwen38-27b
.\run.bat qwen38-27b
```

Linux (Ubuntu 24.04 shown; the first line needs [NVIDIA's CUDA package repository](https://developer.nvidia.com/cuda-downloads)):

```bash
sudo apt install cuda-libraries-12-8 ffmpeg libcurl4t64 libzstd1
./download-model.sh qwen38-27b
./run.sh qwen38-27b
```

**3. Say hello.** When the model is ready, its chat page opens in your browser. The launcher also prints the links, to the
chat and to a live dashboard with speeds and ready-to-copy client settings. (`NINFER_OPEN_CHAT=off` stops it opening by itself.)

**4. Connect your tool** to `http://127.0.0.1:8080/v1` and leave the API key blank. That is the OpenAI address; the
Anthropic Messages API is served too.

The first download is about 19 GB and resumes if it stops. If something else is using the card, the server starts with a
shorter context and tells you.

<details>
<summary><b>Tesla V100 32 GB (Linux)</b></summary>

Download `ninfer-v100-linux-x64-*.tar.gz`; the 3090 archives don't start on a V100. This launcher listens on your network,
so it needs an API key:

```bash
tar -xzf ninfer-v100-linux-x64-*.tar.gz && cd ninfer-v100-linux-x64-*/
./download-model.sh qwen38-27b
NINFER_API_KEY=<a secret> ./run-v100.sh qwen38-27b
```

The [V100 guide](docs/tesla-v100.md) covers what to install first, cooling and the other models.

</details>

### Pick a model

Use the name in both commands above.

| You want | Name | Good to know |
|---|---|---|
| **A coding assistant** (start here) | `qwen38-27b` | Reads images, long context |
| Quick answers for a few people | `qwen36-35b-a3b` | Reads images, two to three requests at once by default |
| Meta's 30B model | `glimmer15` | RTX 3090. Reads images from v0.28.1 |
| The biggest model a 3090 can run | `nemochonk` | Preview, text only. Needs 64 GB of RAM and an NVMe drive |
| A 512-expert model | `qwen38-flash-next` | Preview. Needs 64 GB of RAM and an NVMe drive |

Serving several people? Set `NINFER_CONCURRENCY=4` first. Qwen4-35B-A3B, Inkling-2-Mini and Ternary Bonsai run
too, with a longer command: [all models](docs/models.md) · [all launcher settings](docs/launchers.md).

### Chat in your browser

Ask for a page or a game and press **Preview** to run it beside the chat, shut off from your chats and the internet. Chats stay in
your browser, and pictures and text files can go in with a question. [More about the chat page](docs/serving.md#chat-page)

[![The chat page: Qwen3.8-27B has written a space game, which is running in the preview beside the chat.](docs/assets/chat.png)](docs/serving.md#chat-page)

## What it does

- **APIs:** OpenAI Chat Completions and Responses, Anthropic Messages, tool calls, JSON Schema and grammars, metrics, a built-in chat page, a live dashboard and an optional history page.
- **Speed without changing the model's mind:** drafting guesses ahead, and the model checks every token.
- **Long sessions:** cached conversations move to system RAM or disk when the card is full, and can survive a restart.
- **Vision:** images on Qwen3.8-27B, Qwen3.6-35B-A3B and others, at little or no cost in context.
- **LoRA adapters**, chosen per request, beside the base model.
- **Several GPUs** on Linux (preview), so a 27B's full context fits. [What works](docs/multi-gpu.md).

[Features and limits](docs/features.md) · [HTTP serving](docs/serving.md) · [Command line](docs/cli.md)

**What it doesn't do:** other graphics cards aren't tuned or supported, though some may work. It serves up to 8 requests at
once (16 for some models), so it isn't a datacenter server. Each process runs one model, in its own `.ninfer` format.

## Documentation

| | |
|---|---|
| [Performance](docs/performance.md) | Every model on both cards, and other engines |
| [Models](docs/models.md) | Downloads, sizes and how to run each one |
| [Launchers and profiles](docs/launchers.md) | Settings, several users, sharing the card with a desktop |
| [Tesla V100 guide](docs/tesla-v100.md) | Setup, results and limits |
| [Windows](docs/rtx-3090-windows.md) · [Linux](docs/rtx-3090-linux.md) · [Build from source](docs/building.md) | Platform guides |
| [KV formats](docs/kv-formats.md) · [Several GPUs](docs/multi-gpu.md) · [Everything else](docs/README.md) | Going deeper |

What's new: [releases](https://github.com/ashalliants/ninfer-3090/releases).

## Contributing

Issues, pull requests and measurements from your own card are very welcome. Please read the
[pull request policy](PR_POLICY.md) first. This is a community project, maintained on a best-effort basis.

If NInfer saved you time, [a star](https://github.com/ashalliants/ninfer-3090) helps other 3090 and V100 owners find it.

## Credits

NInfer-3090 is derived from [Neroued/ninfer](https://github.com/Neroued/ninfer), which targets the RTX 5090. Its author
develops it as a personal project, and you can [support them on Ko-fi](https://ko-fi.com/neroued). It also adapts code from
[Infernix](https://github.com/wallawalla47/infernix) by wallawalla47 and
[volta-revival-35B](https://github.com/ddominet/volta-revival-35B) by ddominet, both Apache-2.0. Thank you to
[everyone who has contributed](CONTRIBUTORS.md), where the adapted code is listed in full.

Licensed under [Apache 2.0](LICENSE).
