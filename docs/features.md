# Features, APIs and limits

What NInfer can do, what its server speaks, and what it does not do yet.

## Features

- Native SM86 CLI and server applications for Linux and Windows, with prebuilt release archives and
  launchers that pick measured flags.
- OpenAI Chat Completions, Responses, and Anthropic Messages APIs.
- Structured JSON output (`response_format` / `text.format` / `output_config.format`), enforced
  during sampling under every speculative backend.
- MTP3 and DFlash2 speculative decoding, with ReplaySSM keeping speculation inside 24 GB.
- Seven KV-cache formats, from `bf16` to the 4-bit-key `rk4v4` that reaches the native 262K context,
  plus per-layer INT8-family mixes (`--kv-dtype rk4v4x12,int8x4`).
- Image understanding on Qwen3.8-27B and Qwen3.6-35B-A3B, with overlay residency that keeps the
  vision tower off the device between images.
- Prefix reuse and a host-tier context cache for repeated or shared prompts, backed by one pinned
  Host budget (`--host-context-mib`) that `--auto-host-cache` can size from the machine's free RAM.
- `none`, `low`, `medium`, and `xhigh` reasoning effort on Qwen3.8.
- Concurrent cohorts of one to eight requests.
- Layer-pipeline execution across several GPUs on Linux (preview). It was measured on real 2x RTX 3090 and 2x RTX A4000
  boxes with an earlier engine, not yet with the current one: [what works](multi-gpu.md#what-works-with-a-split).
- Per-request prompt grafts: named phantom-KV prefixes injected by token replay or direct KV
  injection, including under MTP and DFlash2 speculation.
- Per-request LoRA adapters on the dense models, Muse Glimmer 1.5, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next and Qwen4-35B-A3B: PEFT adapters
  loaded with `--lora NAME=PATH` and selected with `"lora": "NAME"`, served beside the base model
  ([LoRA adapters](serving.md#lora-adapters)). On Qwen3.8-Flash-Next and Qwen4-35B-A3B that includes output-head
  (`lm_head`) adapters such as the Qwen4-35B-A3B Multilingual-Fix LoRA.

## Serving APIs

The server supports:

- OpenAI Chat Completions;
- OpenAI Responses Core with streaming and local continuation state;
- Anthropic Messages;
- constrained output: JSON mode, JSON Schema, GBNF grammar, choice and regex, plus strict and
  forced tool calls ([docs](serving.md#output-constraints));
- compatible-prefix reuse of retained conversations, with a checkpoint at the stable boundary before
  each response, so a client that resends the last reply rewritten (its reasoning dropped, say)
  recomputes only from there; editing an earlier message may fall back to an earlier checkpoint or
  a full prefill;
- retained conversations survive a restart in a local context store (`--context-store`),
  optionally copied to an S3-compatible bucket ([docs](serving.md#context-store));
- Prometheus metrics at `GET /metrics` ([docs](serving.md#metrics)) and a read-only `GET /props`;
- a live dashboard page at `GET /dashboard`: throughput, draft acceptance, lanes, a request timeline, GPU
  readings, and the served models (loadable in router mode) with copy-paste client settings and a test message ([docs](serving.md#dashboard));
- a chat page at `GET /chat`, with pictures, files and chats kept in the browser ([docs](serving.md#chat-page));
- replies that survive a dropped connection: a request with an `Idempotency-Key` runs once, and can be collected again for 10 minutes ([docs](serving.md#lost-connections-and-repeated-requests));
- an optional history of requests, tokens, speeds and energy that survives restarts, in one size-limited file,
  with its own page (`--history`, [docs](serving.md#history));
- prompt-rendered function tools and parsed tool calls (returned to the client, not executed), with
  text arguments streamed as they are written ([docs](serving.md));
- bounded pending-request admission and JSONL request logs.

See [HTTP serving](serving.md) and [CLI usage](cli.md).

### Qwen3.8 reasoning effort

Qwen3.8-27B supports distinct reasoning-effort modes. `xhigh` injects the checkpoint's extended
deliberation instruction, asking it to validate assumptions and consider alternatives — a real
prompt-template change, not a sampling alias.

| Value | Qwen3.8 behavior |
|---|---|
| `none` | Disable thinking |
| `low` | Keep reasoning brief and focused |
| `medium` | Use normal Qwen3.8 thinking |
| `xhigh` | Use extended deliberation and verification |

OpenAI Chat Completions accepts a top-level `reasoning_effort` field:

```json
{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "Solve this carefully..."}],
  "reasoning_effort": "xhigh",
  "max_tokens": 4096
}
```

OpenAI Responses uses `"reasoning": {"effort": "xhigh"}`. Anthropic Messages uses
`"output_config": {"effort": "xhigh"}`. For the native CLI, pass
`--reasoning-effort low|medium|xhigh`, or `--no-thinking` to disable reasoning. Chat Completions
returns hidden reasoning separately as `message.reasoning_content`.

### Speculative decoding with DFlash2

Qwen3.8-27B artifacts carrying the DFlash2 companion weights support `--spec dflash2` with draft
counts 1..15 and either full or optimized proposal heads; [CLI usage](cli.md) discusses the
draft count. **DFlash2 runs with `--vision`**, verified against the committed `image_chart`
fixture: target verification carries its own continuation RoPE position, so a multimodal row keeps
its per-sequence `rope_delta` through verification. On that fixture it accepts 85.7% of drafts
(7.00 tokens/round) and produces byte-identical output to the non-speculative vision run.
`--spec dflash` (v1) is a 35B-A3B backend and is refused by a 27B artifact.

### How cohort batching works

The C number is the maximum number of requests NInfer can run together. C1 favors one interactive
user; C8 can combine up to eight active requests into each GPU step for much higher total output.

Follow-up requests do not need to arrive at the same instant. When a running request finishes, the
next waiting request can join at a safe generation boundary. Empty or finished lanes are skipped,
so a C8 server also works normally with only one, two, or four active users.

This is deliberately more bounded than datacenter-style dynamic batching. The maximum number of
users and GPU memory are chosen when the server starts. In return, memory use stays predictable on
a 24 GB card and the server can reuse fast CUDA Graphs instead of rebuilding work continuously.

## Current limits

- One model per process, on one GPU or split into pipeline stages with `--devices` (Linux). No
  tensor parallelism. Weights live in VRAM except in two cases: the `qwen4exp` models
  (Qwen3.8-Flash-Next and Qwen4-35B-A3B) keep their routed experts in pinned host RAM behind a VRAM
  expert cache (`--expert-cache-mib`, `--partial-ram-residency`), and can compute some cache misses
  on the CPU (`--cpu-verify-misses`, `--prefill-cpu-share`); and `--vision-residency overlay` keeps
  the Vision tower in pinned host memory (see [serving](serving.md)). Other models' weights are
  not offloaded. The pipeline on the current context engine has been verified only with stages
  sharing one GPU (`--devices 0,0`); distinct GPUs are unverified on this build. Several models and
  options refuse a split: see [Several GPUs](multi-gpu.md#what-the-server-refuses).
- Concurrency is fixed at startup and limited to 1-8, or 1-16 for Inkling-2 and for Qwen3.6-35B-A3B
  (mixture-of-experts) when rounds above eight requests decode plain (`--mtp-batch-drafts` ending in 0,
  or no `--spec`); the compact 35B-A3B fits C1-C6 at 4K and
  Qwen3.8-27B fits C8/8K with MTP3 through ReplaySSM.
- The shared KV pool is fixed at startup and is not divided statically among request lanes.
- This is bounded small-scale batching, not preemptive large-scale continuous batching.
- Tool calls are returned to the client but are not executed by NInfer.
- Qwen3.8-Flash-Next (preview) serves one request at a time by default (`NINFER_CONCURRENCY=N` opts into up to
  eight; two gave a small gain on a burst of agent requests, more are not measured) with INT8 KV. It has been built and
  run on Windows only (Linux is neither built nor tested; its disk tier reads and writes one
  request at a time there).
- This fork targets `sm_86`. NVFP4 A4, FP8 A8 and TMA *weight and activation* kernels require
  Blackwell and are unavailable; FP8 and NVFP4 weights are admitted through their A16 dequantizing
  routes. KV-cache storage is a separate axis: all seven KV formats, including row-scaled FP8 E4M3,
  run on SM86.
- `sm_80` (Ampere GA100, e.g. an unlocked NVIDIA CMP 170HX) is an added but **unmeasured**
  compatibility target: it shares sm_86's instruction set and runs Qwen3.8-27B correctly at roughly
  3090-like speed with no route tables tuned for it yet.
- `sm_70` (Tesla V100 32 GB) is a **first-class, measured** target alongside the RTX 3090: it is
  built and run on a physical V100-PCIE-32GB, where Qwen3.8-27B, Qwen3.8-Flash-Next and
  Inkling-2-Mini are tuned and measured. Ampere-only instructions are emulated only where no Volta
  route exists. It builds from source on Linux; see the [V100 guide](tesla-v100.md) and
  [the Volta port notes](maintainer/volta-port.md).
