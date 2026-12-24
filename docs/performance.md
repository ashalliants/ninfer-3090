# How fast is it?

Find your model, read across to your card. Every NInfer number here was measured on that physical card,
and **—** means nobody has measured it yet.

**On this page:** [one request](#one-request-at-a-time) · [reading prompts](#how-fast-it-reads-your-prompt) ·
[several at once](#several-requests-at-once) · [context and memory](#will-it-fit) ·
[3090 or V100?](#rtx-3090-or-tesla-v100) · [details per model](#details-per-model) ·
[other engines](#against-other-engines) · [how we measure](#how-we-measure)

![Tokens per second for one request, each model on an RTX 3090 and on a Tesla V100](assets/speed-by-model.svg)

## One request at a time

Tokens per second while the answer is being written. A token is about three quarters of a word.
**Chat** is an average over everyday prompts, and **code** is writing code, which speculative decoding makes faster.

| Model | RTX 3090<br>chat | RTX 3090<br>code | Tesla V100<br>chat | Tesla V100<br>code |
|---|---:|---:|---:|---:|
| [**Qwen3.8-27B**](#qwen38-27b) (recommended) | **133** | **194** | 103 | 147 |
| [**Qwen4-35B-A3B**](#qwen4-35b-a3b) | **269** | **246** | 156 | 163 |
| [Qwen3.6-35B-A3B](#qwen36-35b-a3b) | 271-286 | — | 192 | 253 |
| [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) | 162 | 253 | — | — |
| [Inkling-2-Mini 26B](#inkling-2-mini) | 104 | 115 | 129 | 115 |
| [Qwen3.8-Flash-Next](#qwen38-flash-next), 2-bit | 103-113 | — | 77-106 | 129 |
| [NemoChonk-Nano-95B](#nemochonk-nano-95b-a7b) | 71 | 70 | — | — |
| [Ternary Bonsai 27B](#ternary-bonsai-27b) | 238 | 437 | 112 | — |

Prompt sets differ between models, so compare the two cards along a row before you compare rows. The
[details](#details-per-model) name the prompts, settings and power limit behind each figure.

## How fast it reads your prompt

Tokens per second of prompt processing (prefill). At 3,000 tok/s, a 30,000-token codebase is read in 10 seconds.
Follow-up turns skip what is already cached.

| Model | RTX 3090 | Tesla V100 |
|---|---:|---:|
| **Qwen3.8-27B** | **3,222** at 4K · 1,899 at 98K | 1,020 at 4K |
| **Qwen4-35B-A3B** | — | 965 at 9K · 1,617 at 99K<br>**4,840** at 8K with the UD-Q4_K_XL build |
| Qwen3.6-35B-A3B | **8,848** at 4K | 3,984 at 4K · 3,118 at 40K |
| Muse Glimmer 1.5 30B | 2,610 at 4K and 17K | — |
| Inkling-2-Mini 26B | 2,421 at 8K | 2,727 at 8K (2,170 by default) |
| Qwen3.8-Flash-Next, 2-bit | 2,345 at 4K · 2,372 at 128K | 990 at 4K |
| Ternary Bonsai 27B | 2,905 at 1K · 2,618 at 16K | 1,095 at 1K · 979 at 16K |

## Several requests at once

Total tokens per second across all requests, for several people or several agents on one card.

| Model | RTX 3090 | Tesla V100 |
|---|---:|---:|
| **Qwen3.8-27B** | 320 with 4 · **477** with 8 | 122 with 2 |
| Qwen3.6-35B-A3B | 411 with 4 · **453** with 6 | **435** with 8 |
| Muse Glimmer 1.5 30B | 446 with 4 · **486** with 8 | — |
| Inkling-2-Mini 26B | 228 with 4 · **282** with 8 | 210 with 8 · **248** with 16 |
| Ternary Bonsai 27B | 457 with 4 · **573** with 8 | — |
| NemoChonk-Nano-95B | **105** with 4 | — |
| Qwen3.8-Flash-Next, 2-bit | 115 with 2 | — |
| Qwen4-35B-A3B | — | 118 with 2, no faster than queueing |

NInfer batches up to 8 requests (16 for Inkling-2-Mini and Qwen3.6-35B-A3B in some modes). To serve dozens at once
from one card, use a datacenter-style batching server instead.

## Will it fit?

The longest context measured, and the system RAM to have. Try your own combination in the
[fit calculator](https://ashalliants.github.io/ninfer-3090/config-calculator.html).

| Model | Context on RTX 3090 (24 GB) | Context on Tesla V100 (32 GB) | System RAM |
|---|---|---|---|
| **Qwen3.8-27B** | **262,144**; 188,416 on a Windows desktop | 262,144 | 8 GiB cache by default; you can lower it |
| **Qwen4-35B-A3B** | 32,768 tested | **1,048,576** | 32 GB on the 3090; 64 GB on the V100 (32 GiB is pinned) |
| Qwen3.6-35B-A3B | 262,144; 212,992 on a Windows desktop | 65,536 tested | 8 GiB cache by default; you can lower it |
| Muse Glimmer 1.5 30B | 65,536; 134,144 without drafting | — | nothing special |
| Inkling-2-Mini 26B | 137,216; 262,144 with low-bit KV | 262,144 | 8 GiB cache by default |
| Qwen3.8-Flash-Next, 2-bit | 32,768 by default | 262,144 | **64 GB** (about 40 GiB free) and an NVMe drive |
| NemoChonk-Nano-95B | 32,768 for each of 4 requests | — | **64 GB** (about 50 GiB free) and an NVMe drive |
| Ternary Bonsai 27B | 262,144 | 262,144 | nothing special |

The 27B's 262,144 on the 3090 was measured with MTP drafting. With the default DFlash2 drafter it is extrapolated for
a card with no desktop attached. The server lowers the context to what fits and says so.

## RTX 3090 or Tesla V100?

- **RTX 3090:** faster on almost everything here, runs on Windows and Linux, and is the best choice for the 27B.
- **Tesla V100 32 GB:** slower per token on most models, but 8 GB more memory. It gives Flash-Next its full 262K
  context and Qwen4-35B-A3B a million tokens. Inkling-2-Mini is faster on it. Linux only, and it needs its own cooling.

V100 figures were measured at a 200 W limit unless noted, on a slow PCIe Gen3 x4 link. [V100 guide](tesla-v100.md).

## Details per model

Each table lists the best clean run for that workload. "Power" is the card's limit during the run.
Commands, ranges and every earlier result are behind the links.

### Qwen3.8-27B

| Tokens per second | RTX 3090 | Tesla V100 |
|---|---:|---:|
| Writing code | **194.6** | 147.0 |
| Chat | 133.2 | 103.5 |
| Returning a file with edits | **384.4** | — |
| Structured JSON | — | 190.0 |
| No drafting | 47.7 | 45.0 |
| Deep in a long context | 94.0 at 98K | 69.5 at 43K · 56.7 at 172K |
| 4 requests, short prompts, reading included | 248.9 | — |

- **3090:** 315 W, Windows, launcher defaults (DFlash2 with n-gram copies). The 477 tok/s with 8 requests used MTP at
  350 W; at 315 W it is 421. From three requests up, the launcher switches to MTP by itself.
  [Conditions](performance/measurement-log.md#qwen38-27b-against-the-best-published-rtx-3090-figures-2026-11-26) ·
  [several requests](performance/measurement-log.md#qwen38-27b-mtp-by-default-from-three-lanes-2026-12-24)
- **V100:** 200 W, DFlash2. For stories and non-English text use MTP there: 71-78 tok/s against 41-69.
  [Conditions](tesla-v100.md#qwen38-27b)
- **Higher-accuracy build** (NVIDIA NVFP4 QAD), V100 only so far: 99 tok/s on code and 64 on stories, reading 1,145
  tok/s at 8K. [Conditions](tesla-v100.md#qwen38-27b-nvidias-nvfp4-qad-checkpoint)

### Qwen4-35B-A3B

| Tokens per second | RTX 3090<br>UD-IQ4_XS | RTX 3090<br>UD-Q4_K_XL | Tesla V100<br>Q8_0 | Tesla V100<br>UD-Q4_K_XL |
|---|---:|---:|---:|---:|
| Average over mixed prompts | **269.3** | 223.6 | 156.4 | — |
| Writing code | 246.1 | 220.3 | 163.2 | 193.2 |
| Story | 222.7 | 199.7 | 110.0 | 104.6 |
| Returning a file with edits | — | — | 345.6 | 305.6 |
| No drafting | 171.4 | 129 | — | — |

- **Which build:** UD-IQ4_XS is the fastest on a 3090. Q8_0 is the most precise and is the V100's.
- **3090:** 315 W, WSL, before Qwen's December update to the drafter, which has not been re-measured there.
  [Conditions](performance/measurement-log.md#qwen4-35b-a3b-against-other-engines-reported-rtx-3090-figures-2026-12-06)
- **V100:** 200 W. As a batch labeller, UD-Q4_K_XL handles 7.8-8.2 short requests a second.
  [Conditions](tesla-v100.md#qwen4-35b-a3b)

### Qwen3.6-35B-A3B

| Tokens per second | RTX 3090 | Tesla V100 |
|---|---:|---:|
| Questions about documents | 271-286 | — |
| Conversation | — | 192.7 |
| Writing code | — | 253.7 |
| Structured JSON | — | 319.1 |
| No drafting | 204.5 | 155 |

- **3090:** served through the launcher at 1.3K to 29K-token prompts. The benchmark tool, without the server, reaches 313.
  [Conditions](performance/measurement-log.md#v0160-release-binaries-all-three-models-2026-10-14)
- **V100:** 200 W, MTP (DFlash for JSON). [Conditions](tesla-v100.md#qwen36-35b-a3b)

### Muse Glimmer 1.5 30B

RTX 3090 only, 315 W, WSL: **162.5** tok/s over eight chats, **253.1** on code and 49.2 without drafting.
Reading a new 1280x720 image takes 0.85 s, on Windows, and text speed doesn't change with images on.
[Conditions](performance/measurement-log.md#rtx-3090-sm_86-muse-glimmer-15-tree-verification-for-dflash2-2026-12-21) ·
[several requests](performance/measurement-log.md#rtx-3090-sm_86-muse-glimmer-15-several-requests-at-once-2026-12-20) ·
[images](performance/measurement-log.md#rtx-3090-sm_86-muse-glimmer-15-images-2026-12-24)

### Inkling-2-Mini

| Tokens per second | RTX 3090 | Tesla V100 |
|---|---:|---:|
| Average over 12 chats | 104 | **129.0** (DFlash2 drafter) · 112.5 (DSpark) |
| Writing code | 115.5 | 115.4 (DSpark, 250 W) |
| No drafting | 104 | 79.8 |

- **3090:** 315 W. Drafting only helps on code, so leave it off otherwise.
  [Conditions](performance/measurement-log.md#inkling-2-mini-on-the-rtx-3090-2026-11-23)
- **V100:** 200 W unless noted, at the full 262,144-token context with images on. The 2,727 tok/s prompt reading needs
  `--prefill-chunk 8192`. [Conditions](../model-cards/Inkling-2-Mini-NInfer-V100/README.md)

### Qwen3.8-Flash-Next

A 512-expert model far bigger than either card's memory. Its experts wait in system RAM and the busiest are cached on the GPU.

| Tokens per second | RTX 3090<br>2-bit | RTX 3090<br>3-bit | Tesla V100<br>2-bit | Tesla V100<br>3-bit |
|---|---:|---:|---:|---:|
| With drafting | 103-113 | 61-64 | 77 (French) to 129.6 (code) | 56-64 |
| No drafting | 82-84 | 46-56 | 53 (250 W) | — |

- **Which build:** the 2-bit one for speed and images. The 3-bit one scores about 7% better on perplexity and is text only.
- [3090 conditions](performance/measurement-log.md#v0160-release-binaries-all-three-models-2026-10-14) ·
  [the two builds compared](launchers.md#which-flash-next-build) · [V100 conditions](tesla-v100.md#qwen38-flash-next).
  The two-request figure (115) comes from a rented RTX 3090 at 420 W.

### NemoChonk-Nano-95B-A7B

RTX 3090 only, 315 W, Windows, 64 GB of RAM. A 95B model on a 24 GB card: **71** tok/s when set to serve one request at a
time (65-86 depending on the text), or 62 for one and **105.7** for four when set to serve four.
[Conditions](performance/measurement-log.md#rtx-3090-sm_86-nemochonk-nano-95b-a7b-2026-12-22)

### Ternary Bonsai 27B

| Tokens per second | RTX 3090<br>Bonsai 2 | Tesla V100<br>Bonsai 2.5 |
|---|---:|---:|
| Average over 12 chats | **238.2** | — |
| Benchmark text, MTP | — | 112.8 |
| Best code answer | 437 | — |
| Arithmetic | 372.2 | — |
| No drafting | 88-90 | 67.6 |

The two cards ran different releases of the model, with different tests, so don't read this as a card comparison.
[3090 conditions](performance/bonsai2-27b-rtx3090.md) · [V100 conditions](tesla-v100.md#ternary-bonsai-25-27b)

## Against other engines

Checked on **2026-12-24** against each project's own page. Unless a row says "same box", their numbers are theirs:
other machines, prompts, quants and power limits. Treat gaps under about 10% as a tie.

**In short:** NInfer is well ahead of llama.cpp on both cards. Engines tuned for a single model or a single card now report
higher speeds than ours on several workloads, and the tables show where.

### Where we've led, and when

Each line was checked against what other projects had published by that date.

| Date | Card | What we led |
|---|---|---|
| 2026-11-25 | Tesla V100 | Every model we served, against the next-best engine we could run or find: Qwen3.6-35B-A3B **1.34x** llama.cpp, Qwen3.8-27B **1.21x** Lapilli, Flash-Next **1.02x** Lapilli, Inkling-2-Mini **1.34x** Strata |
| 2026-11-26 | RTX 3090 | Qwen3.8-27B against HyperQwen: 133.2 to 131.2 on chat, 421 to 407 with eight requests |
| 2026-12-06 | Tesla V100 | Qwen4-35B-A3B: **1.19x** the fastest single-card figure we could find (llama.cpp's 103.8) |
| 2026-12-07 | RTX 3090 | Qwen4-35B-A3B: **1.57-1.68x** the llama.cpp MTP figures we could find |

The tables below are today's standings.

### Qwen3.8-27B on one RTX 3090

| Engine | One request, drafting | No drafting | Several requests | Long context | Power |
|---|---:|---:|---:|---:|---:|
| **NInfer** | 133 chat · 194 code | 47.7 | 320 with 4 · 421 with 8 | 94 at 98K | 315 W |
| [llama.cpp](https://github.com/L-Forster/open-jet/blob/master/megakernel/docs/BENCHMARKS.md), tuned by open-jet | 88 short prompts | 43.8 | 137 with 4 | 55 at 102K | 480 W |
| [llama.cpp](https://hackmd.io/@thc1006/qwen3-8-27b-speculative-decoding-rtx-3090), tuned by thc1006 | 66 | 41.6 | — | — | 420 W |
| [HyperQwen](https://github.com/syv-ai/HyperQwen/blob/main/docs/benchmarks.md) (vLLM) | 131 chat, the same prompts as ours | — | 286 with 4 · 407 with 8 · **1,035 with 64** | — | 250 W |
| [open-jet megakernel](https://github.com/L-Forster/open-jet/blob/master/megakernel/docs/BENCHMARKS.md) | **166** short prompts (96 story, 248 a small function) | **48.7** | **424** with 4 | **116** at 102K | 480 W |

- **Ahead:** 1.5-2.0x llama.cpp on chat, on different prompts.
- **Level:** HyperQwen for up to eight requests, on less power than ours.
- **Behind:** open-jet's engine, at 480 W against our 315 W. It reports 130 on the short prompts at 250 W. HyperQwen is the
  one to use for dozens of requests at once.

### Qwen4-35B-A3B on one RTX 3090

| Engine | Tokens per second, one request | Power |
|---|---:|---:|
| **NInfer** | 269 average · 246 code · 223 story | 315 W |
| [llama.cpp](https://github.com/UnsignedChad/qwen4-freetoken-mtp), native MTP | 148 | not stated |
| [llama.cpp](https://llamaperf.com/report/4c977734-80c8-4bd9-b3b4-f2e680f18467), patched kernel | 159 | not stated |
| [FreeToken](https://github.com/UnsignedChad/qwen4-freetoken-mtp) | 198 code | not stated |
| [Strata](https://llamaperf.com/report/3be2172b-e2b2-4dfd-911a-43b21fc48f9e) | 259 at 41K context | not stated |
| [inference.rs](https://llamaperf.com/report/94929935-5e8d-4b59-9d07-98228a99f368) | 265 code · 172 prose | not stated |
| [HyperQwen](https://github.com/syv-ai/HyperQwen) | 226 prose · **385-400** maths and code | 270 W |

- **Ahead:** llama.cpp (1.57-1.68x with MTP on both sides) and FreeToken.
- **Behind:** HyperQwen on maths and code, and inference.rs by 7% on code.

### On one Tesla V100 32 GB

[Lapilli](https://github.com/chris83-dev/lapilli-v100) figures are v0.16's, from an SXM2 card at **300 W**; ours are from a
PCIe card at **200 W**. "Conversation" and "JSON" are the same two test prompts for every engine.

| Model and test | **NInfer** | llama.cpp (same box) | Lapilli v0.16 |
|---|---:|---:|---:|
| Qwen3.6-35B-A3B, conversation | 192 | 140 | **303** |
| Qwen3.6-35B-A3B, JSON | 319 | 293 | **496** |
| Qwen3.6-35B-A3B, reading 4K | 3,984 | 3,280 | **7,059** |
| Qwen3.8-27B, conversation | **103** | — | 93 |
| Qwen3.8-27B, JSON | 190 | — | **234** |
| Qwen3.8-27B, reading 4K | 1,020 | — | **1,351** |
| Inkling-2-Mini, conversation | 106 | — | **149** |
| Inkling-2-Mini, JSON | 179 | — | **259** |

- **Ahead:** llama.cpp, by 1.34x on average over seven prompts on the same card.
- **Behind:** Lapilli v0.16 on most tests, at 1.5x our power limit. An older Lapilli that we ran on our own card in November
  was slower than ours on average. The new one has not been re-run there.

Full sources and the November comparison: [3090](performance/measurement-log.md#qwen38-27b-against-the-best-published-rtx-3090-figures-2026-11-26),
[3090 with Qwen4](performance/measurement-log.md#qwen4-35b-a3b-against-other-engines-reported-rtx-3090-figures-2026-12-06),
[V100](tesla-v100.md#methodology-and-sources). Something out of date?
[Open an issue](https://github.com/ashalliants/ninfer-3090/issues) and we'll fix it.

## How we measure

- **Real server, real text.** One-request figures go through `ninfer-serve` with real prompts unless the row says
  otherwise. Reading speeds and some multi-request figures come from the bundled `ninfer_bench`.
- **The best clean run**, with correct output and no thermal throttling. Ranges are in the linked sections.
- **Speed depends on the text.** Drafting guesses the next few tokens and the model checks them. Code and JSON are
  easier to guess than prose, so they run faster. The model still has the final say on every token.
- **Never carried over.** A number from one card, build or model is never reused for another.

## More detail

| Looking for | Go to |
|---|---|
| Which launcher settings to use | [launchers and profiles](launchers.md) |
| Speed and quality of each KV-cache format | [KV formats](kv-formats.md) |
| Every dated measurement, experiment and rejected idea | [measurement log](performance/measurement-log.md) |
| V100 setup, limits and full results | [Tesla V100 guide](tesla-v100.md) |
| Upstream's corpus runs, on an **RTX 5090** | [Qwen3.8-27B](performance/qwen3.8-27b.md) · [Qwen3.6-35B-A3B](performance/qwen3.6-35b-a3b.md) · [Qwen3.6-27B](performance/qwen3.6-27b.md) · [method](performance/methodology.md) |

**Updating this page:** change the number in its row, keep one figure per cell, and put the write-up in the
[measurement log](performance/measurement-log.md) with a link from the model's section.
