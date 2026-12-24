# NInfer-3090

[![Release](https://img.shields.io/github/v/release/ashalliants/ninfer-3090?label=release&color=2a78d6)](https://github.com/ashalliants/ninfer-3090/releases/latest)
[![License](https://img.shields.io/github/license/ashalliants/ninfer-3090?color=2a78d6)](LICENSE)
[![Host checks](https://github.com/ashalliants/ninfer-3090/actions/workflows/host-checks.yml/badge.svg)](https://github.com/ashalliants/ninfer-3090/actions/workflows/host-checks.yml)
[![Stars](https://img.shields.io/github/stars/ashalliants/ninfer-3090?style=flat&color=2a78d6)](https://github.com/ashalliants/ninfer-3090/stargazers)
[![Downloads](https://img.shields.io/github/downloads/ashalliants/ninfer-3090/total?color=2a78d6)](https://github.com/ashalliants/ninfer-3090/releases)
[![Decode, one RTX 3090](https://img.shields.io/badge/decode-195%20tok%2Fs%20on%20code%20(DFlash2)-2a78d6)](#performance-on-an-rtx-3090)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-WarlaxZ-2a78d6)](https://huggingface.co/WarlaxZ)
[![Fit calculator: try it live](https://img.shields.io/badge/fit%20calculator-try%20it%20live-2a78d6)](https://ashalliants.github.io/ninfer-3090/config-calculator.html)

[![Illustrative animation: NInfer-3090 decodes Qwen3.8-27B 2.1x faster than llama.cpp on an RTX 3090, from published figures. Click for the MP4.](docs/assets/ninfer-demo.gif)](docs/assets/ninfer-demo.mp4)

*Illustrative animation, drawn at published decode speeds. The llama.cpp figure is a third party's, from a
different machine and prompt set, so read the ratio as indicative. The measurements and caveats are in the
[Qwen3.8-27B model card](model-cards/Qwen3.8-27B-NInfer-3090/README.md).*

**[Download](https://github.com/ashalliants/ninfer-3090/releases/latest)** · [Quick start](#quick-start) · [Models](#models) · [Benchmarks](#performance-on-an-rtx-3090) · [Documentation](docs/README.md) · [Hugging Face](https://huggingface.co/WarlaxZ)

![NInfer-3090 throughput on one RTX 3090](docs/assets/perf-banner.svg)

**On one RTX 3090, ahead of every other engine's published Qwen3.8-27B figure but one:**
194.6 tok/s on code against open-jet's 140 (1.39x), 133.2 on chat against syv-ai HyperQwen's 131.2,
47.7 without speculation against 42.9, 421 tok/s at eight requests against 407, and 1.2x the prefill
speed. The loss: at 98K tokens of context we decode 94.0 tok/s against open-jet's 95.9. Their figures
are their own, from other machines; sources and conditions:
[RTX 3090 comparison](docs/performance.md#qwen38-27b-against-the-best-published-rtx-3090-figures-2026-11-26).

[![Qwen3.8-27B on one RTX 3090: ashalliants/ninfer-3090 against the best published figures, per workload](docs/assets/rtx3090-qwen38-27b.svg)](docs/performance.md#qwen38-27b-against-the-best-published-rtx-3090-figures-2026-11-26)

**Qwen4-35B-A3B on the same card leads with MTP, without drafts and on average with DFlash2, not yet on code.** On
Unsloth's UD-IQ4_XS, the quant most other reports use, it averages 269.3 tok/s with DFlash2 beside MTP, 248.6
with MTP2 and 171.4 without drafts (five prompts, 315 W): above every MTP and llama.cpp figure reported for one
3090 (1.24x FreeToken's 198 on code, 1.57-1.68x llama.cpp's MTP figures), inference.rs's 141 without drafts and
Strata's DFlash2 259 (1.07x over six prompts), and below inference.rs's DFlash2 265 on code (244.8 with
DFlash2, 246.1 with MTP2: 0.92-0.93x). Our published UD-Q4_K_XL build averages 223.6 (v0.24.0). These 3090 figures use the original MTP weights: Qwen's
2026-12-07 update (+12-16% for MTP3 alone on the V100; in our published files since 2026-12-07) is NOT RE-MEASURED on the 3090. Their
figures are their own; sources and conditions:
[RTX 3090 comparison](docs/performance.md#qwen4-35b-a3b-against-other-engines-reported-rtx-3090-figures-2026-12-06),
[chart](docs/assets/rtx3090-qwen4-35b-a3b.svg).

**Also first class on a 32 GB Tesla V100**, where it is faster than the next-best engine we could run
or find on the same card for every model it serves: 1.34x llama.cpp's decode on Qwen3.6-35B-A3B,
1.21x Lapilli's on Qwen3.8-27B (1.38x prefill), 1.02x Lapilli's on Flash-Next, and 1.83x the
fastest reported Inkling-2-Mini decode (Strata's). On Qwen4-35B-A3B it decodes 1.19x the fastest
reported single-card figure (llama.cpp's 103.8 tok/s), with 163 tok/s on code; two V100s running
another engine are still faster ([its chart](docs/assets/v100-qwen4-35b-a3b.svg)). Per-model charts, the losses and every source:
[Tesla V100 comparison](docs/tesla-v100.md#comparison-charts).

[![Tesla V100 32 GB: ashalliants/ninfer-3090's speed-up over the next-best engine on the same card, per model, for decode and prefill](docs/assets/v100-headline.svg)](docs/tesla-v100.md#comparison-charts)

**Run a 27B model at about 140 tokens per second on one gaming GPU.** NInfer-3090 is a local LLM
server with a drop-in OpenAI and Anthropic API, so Claude Code, Codex, Cursor, Cline and other
tools can point at your own RTX 3090 instead of a paid service. On the same card it decodes up to
2.1x faster than llama.cpp ([how that was measured](model-cards/Qwen3.8-27B-NInfer-3090/README.md)).

Under the hood it is a specialized C++20/CUDA inference engine for **Qwen3.8-27B**, Qwen3.6 and, as a
Windows preview, the 512-expert **Qwen3.8-Flash-Next** on one
24 GB NVIDIA GeForce RTX 3090, or split as a pipeline across several GPUs on Linux. The native SM86
runtime loads the official groupwise `.ninfer` artifacts, serves OpenAI- and Anthropic-compatible
APIs, and supports paged KV, compatible-prefix reuse, structured JSON output, CUDA Graphs, MTP and
DFlash2 speculative decoding, vision, reasoning-effort control, ReplaySSM state transactions, and
concurrent cohorts through **C8**. A 32 GB **Tesla V100** (`sm_70`, built from source on Linux) runs
Qwen3.8-27B and Qwen3.8-Flash-Next too, and is the first home of **Inkling-2-Mini**: [V100 guide](docs/tesla-v100.md).
Inkling-2-Mini runs on the RTX 3090 as well, on Windows and Linux, with 137,216 tokens of context (all 262,144 on the opt-in low-bit KV).

> **Two cards, both first class: the RTX 3090 (24 GB, `sm_86`) and the Tesla V100 32 GB (`sm_70`).**
> This project is built for, and tuned on, exactly these two GPUs. Every kernel route, schedule and
> launcher default, and every NInfer figure published here for a single card, is measured on a
> physical 3090 or V100, never carried over from another card. The exceptions are stated where they
> appear: the third-party llama.cpp baseline in the animation above; the 27B's 262,144-token context
> under the default profile, which is extrapolated; the pipeline-parallel figures, measured on rented
> 2x RTX 3090 and 2x RTX A4000 boxes ([pipeline stages](#several-gpus-pipeline-stages---devices-ab)); and
> `sm_80`, an added compatibility target with no measured figures. Other NVIDIA GPUs may build and
> run, but they are not targets: no tuning, no published numbers, no guarantees.

> **New: Inkling-2-Mini** (Thinking Machines, 2026-11-20), a 26B-total looped MoE (5.4B active per token) with
> 128 experts, now runs on one Tesla V100 with images, its full 262,144-token context and its own DSpark
> speculative drafter (up to 120.7 tok/s), served to up to 8 requests at once over the same OpenAI and
> Anthropic APIs. It runs on one RTX 3090 too: 104 tok/s and 137,216 tokens of context, or the full 262,144 with images and DSpark
> on the opt-in low-bit KV. See [Inkling-2-Mini](#inkling-2-mini-new-v100-and-rtx-3090).

> **Inkling-2-Mini: exact, and the fastest V100 figures we know of.**
> - **Nothing re-quantized on our side.** The artifact is Unsloth's UD-Q8_K_XL (their KLD reference quant) converted
>   losslessly: unpacking the expert records reproduces every source tensor byte for byte.
> - **Speculation that never changes the answer.** With DSpark on, greedy output equals plain greedy decode, and a
>   sampled request draws the same tokens plain sampling draws under the same seed, on every DSpark request
>   measured ([model card](model-cards/Inkling-2-Mini-NInfer-V100/README.md)). Unsloth's DSpark notes for llama.cpp
>   say its greedy output with the drafter "is not guaranteed to be bit identical to a run without it".
> - **Faster on the same card.** On one Tesla V100 32 GB at 200 W, NInfer decodes **112.5 tok/s** with DSpark and
>   **79.8** plain (12-chat averages at the full 262,144-token context with images and INT8 KV; **120.7** on maths at
>   250 W), and prefills **2,727 tok/s** at 8K with `--prefill-chunk 8192` (131,072 context), 2,170 at the default
>   chunk (2,125 with DSpark and images at the full 262,144). The other published V100 port, Csavoldi's Inkling port onto Lapilli
>   ([report](https://github.com/chris83-dev/lapilli-v100/blob/f9b7dd093a9ff018bc68f177f81a1d27d3ffec91/docs/community/inkling2-mini.md),
>   official NVFP4 experts), reports 69 tok/s writing without a drafter (its DSpark kernels need sm_120a) and 850
>   tok/s reading a short prompt. Those figures are theirs, from a different machine and prompts, so read the
>   ratios as indicative.
> - **Opt in to more speed.** `--speed fast` trades a little accuracy for speed (structured output 163.5 tok/s
>   against 133.1 exact, 12 chats +8.5% on a V100); the default stays exact. See the
>   [spec](docs/maintainer/inkling2-model.md#speed-fast).

### Performance by model and card

Every figure below was measured on the card in its row: one GPU, one model, defaults unless noted.
Decode is one stream unless the column says otherwise.

| Model | Card | Max context | Prefill | Decode, one stream | Decode, all lanes |
|---|---|---:|---:|---:|---:|
| **Qwen3.8-27B** (dense) | RTX 3090 | **262,144** | **3,222 tok/s** at 4K | **194.6 tok/s** on code, 133 on chat, 94.0 at 98K context (DFlash2 + n-gram copies, 315 W); 140 on chat in an earlier session | **477 tok/s** at C8 (MTP3; 421 at 315 W) |
| Qwen3.6-35B-A3B (MoE) | RTX 3090 | 262,144, shared by 3 lanes | 8,848 tok/s at 4K | 313 tok/s (MTP3 + draft head) | 453 tok/s at C6 (MTP3) |
| Ternary Bonsai 2 27B | RTX 3090 | **262,144** (with DFlash2, 9.6 GiB free) | 2.8-2.9K tok/s | 88-90 plain; **238** mean over 12 chats, 372 maths (DFlash2, 7 drafts, Windows; 235 and 364 under WSL); 74 after a 245K-token document | **573 tok/s** at C8 (MTP3; 572.5 under WSL) |
| Qwen3.8-Flash-Next (preview, Windows) | RTX 3090 | 32K default | 2,345-2,422 tok/s at 4K-128K | 108-113 tok/s (MTP), 78-81 plain | ~115 tok/s at C2 (MTP; 103-125, Linux) |
| **Qwen3.8-27B** | Tesla V100 32 GB | 262,144 | ~1,020 tok/s at 4.4K | **147 tok/s** on code (DFlash2 K7 + n-gram 15, 200 W, master `d309f3d8`); 116.5 thinking and 190 on structured JSON (DFlash2); 72-79 story, Chinese and French (MTP3); **69.5 at 43K and 56.7 at 172K context** (MTP3; 53.0 and 26.4 before) | **122 tok/s** at C2 (MTP3, 200 W); 95 with DFlash2 K7 (90 before) |
| **Qwen3.8-27B, NVIDIA NVFP4 QAD** (new: higher accuracy) | Tesla V100 32 GB | **262,144**, two lanes, with vision | **1,145 tok/s** at 8K, 934 at 30K, 767 at 72.8K (served, MTP3, `--prefill-chunk 2048`, 200 W; 1,077 / 887 / 736 before the volta-revival-35B port); 746 at 3.8K and 204 at 22 tokens on 2026-11-26 (one request, `ninfer`) | **99 tok/s** on code, 64 story (MTP3, served, 200 W); 40.6 plain (one request, `ninfer`) | |
| Ternary Bonsai 2.5 27B | Tesla V100 PCIe, 80 SMs, 150 W | 32,768 | — | [84.4–88.3 tok/s at 2K, 73.2–75.4 at 16K, 82.4–87.0 aggregate for two 2K streams](docs/tesla-v100.md#ternary-verification-on-an-80-sm-v100) (MTP3, INT8 KV, sorting tutorial) | |
| Ternary Bonsai 2.5 27B | Tesla V100 32 GB | 262,144 (prompts to 72.8K tested) | **1,095 tok/s** at 1K, 979 at 16K (`ninfer_bench`, FP16 cuBLAS prefill; 325 before, 200 W); served: 1,094 at 8K, 907 at 30K, 748 at 72.8K (MTP3, `--prefill-chunk 2048`, 200 W; 1,033 / 863 / 718 before the volta-revival-35B port) | **112.8 tok/s** (MTP3, 78% accepted); 67.6 plain (34.0 before; native `dp4a` decode) | |
| Ternary Bonsai 2.5 27B | Tesla V100 PCIe, 80 SMs, 150 W | 65,536 | — | [82.5–83.0 tok/s at 2K, 70.8–71.4 at 17K, 59.2 at 45K](docs/tesla-v100.md#int8-attention-split-caps-on-an-80-sm-v100) (INT8 attention split caps, MTP3, sorting tutorial) | |
| Qwen3.8-Flash-Next | Tesla V100 32 GB | 262,144 | ~990 tok/s at 3.8K (250 W) | **129.6 tok/s** (MTP7 + draft vocabulary, code); 103-106 thinking, 82-83 story, 81 Chinese, 77 French (200 W); flat from 10K to 221K context; the UD-IQ3_XXS build with MTP3 + n-gram copies: 76-77 tok/s on an edited Python file and 122 on a shell script, against 71 and 87 without copies (2026-12-16) | |
| Qwen3.6-35B-A3B (MoE) | Tesla V100 32 GB | 65,536 tested | **3,984 tok/s** at 4.2K, 3,118 at 40.2K (200 W) | **253.7 tok/s** on code, 265 thinking, 303 structured JSON, 172.6-192.7 story, Chinese, French and conversation (MTP3 + draft head, 200 W); **319 structured JSON** with DFlash K7; 155 plain | **435-437 tok/s** at C8 (MTP drafts by batch width; 337-348 with MTP3 at every width), 320-337 at C2; a burst of 8 chats starts 29% sooner (707 → **502 ms** mean time to first token) with `--prefill-batch-tokens` (opt-in) |
| **Qwen4-35B-A3B** (new, Q8_0) | Tesla V100 32 GB | **1,048,576** | **1.62k tok/s** at 99K real text, 1.55k at 24.7K; 1,269-1,342 at 285K (200 W; 842 at 840K before the tensor-core expert kernels, not re-measured); the router's Q5_K/Q6_K-expert requant (`requant_experts.py`, every expert in VRAM): **4,821 tok/s** at 37.6K, 4,738 at 72.8K (router flags, `--prefill-chunk 4096`, 200 W; 2,846 and 2,700 before the volta-revival-35B port; Q8_0 not re-measured) | **163.2 tok/s** on code, **163.1** thinking (DFlash2 + MTP, temperature 0.6), **253.6** greedy maths, **345.6** greedy returning an edited file (+ n-gram copies, against 293.2 without); 95.8-108.5 story, Chinese and French (139.7 code and 103.9-112.0 prose with MTP2 alone); with Qwen's 2026-12-07 MTP weights (in the published files since 2026-12-07; re-download to update an older copy) MTP3 alone gives **148.4** tok/s greedy over six prompts against 132.6 for MTP2 before (+12%); CPU miss service, 200 W; [conditions](docs/tesla-v100.md#qwen4-35b-a3b) | one request at a time by default, up to eight with `NINFER_CONCURRENCY=N` (two lanes: 118.5 tok/s total with `--mtp-rows-verify`, 93 without, against 120 queued) |
| **Qwen4-35B-A3B, UD-Q4_K_XL** (new) | RTX 3090 | 32,768 tested | not measured | v0.24.0, the published build (newer builds measured 1-2% faster on this file with MTP2; [UD-IQ4_XS](docs/performance.md#qwen4-35b-a3b-against-other-engines-reported-rtx-3090-figures-2026-12-06) is faster again): **220.3 tok/s** on code, 236.6 thinking, 199.7 story, 203.0 Chinese, 194.5 French (MTP2, 600 tokens, one request, WSL, 315 W; throttle sampled only at the end of each run, not yet validated as thermal-clean); 129 plain (one story run, measured before the in-place expert decode); **with RadixArk's DFlash2 drafter beside MTP, 223.6 tok/s against 206.2 with MTP2 alone** on a newer prompt set (greedy mean of five prompts, same sitting): 312.9 on a word problem (+34%), 271.7 on maths (+21%), 231.2 French (+10%), but 4-5% slower on code and story, output identical (315 W, throttle sampled through the run, power cap only); [conditions](model-cards/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/README.md#measurements), [DFlash2](model-cards/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/README.md#dflash2-drafter-beside-mtp) | |
| **Qwen4-35B-A3B, UD-Q4_K_XL** (new) | Tesla V100 32 GB | 262,144 tested | **4,840 tok/s** at 7.9K, 4,839 at 28.9K (`--prefill-chunk 4096 --prefill-batch-tokens 4096`, MTP2, 200 W; 3,165 and 2,989 before the volta-revival-35B port) | **305.6 tok/s** greedy returning an edited file (DFlash2 + MTP + n-gram copies, against 263.4 without), 193.2 code, 104.6 story (262,144 context, 200 W); the batch preset (MTP2 + n-gram copies, no drafter, one request) **509 tok/s** on an edited Python file and 513 on a shell script, against 195 and 194 without copies (2026-12-16); [conditions](docs/tesla-v100.md#qwen4-35b-a3b) | batch labelling: **7.79-8.21 requests/s** with 8 in flight (`--prefill-batch-tokens 4096 --prefill-chunk 4096 --ngram-ram-mib auto`, MTP2, 200 W), against 4.82-4.85 without batching and 6.67 for Qwen3.6-35B-A3B on the same job; 5.37-5.38 one at a time; [conditions](docs/tesla-v100.md#qwen4-35b-a3b) |
| **Inkling-2-Mini** (new) | RTX 3090 | **137,216** plain, 89,088 with DSpark and vision; **262,144** with both on `--kv-dtype rk4v4` (lossy, opt-in) | **2,421 tok/s** at 8.4K, 65,536 context with vision (Windows; 2,410 under WSL); 2,416 at 1.2K | **104 tok/s** plain (12 chats, WSL; 101.8 on Windows); 115.5 best with DSpark (code) | **282 tok/s** at C8 (plain, WSL; 277 on Windows) |
| **Muse Glimmer 1.5** (new, dense 30B, INT4 QAT) | RTX 3090 | **134,144** plain, 65,536 with DFlash2 (BF16 KV, `--fit-context 32768`, `--prefill-chunk 4096`; `--vram-headroom-mib 1024` plain) | **2.61k tok/s** at 4.5K and 17K (2.52k with DFlash2), cuBLAS int8 with rotated weights and activations, KLD unchanged | **162.5 tok/s** on chat (8 prompts, 1,024 tokens), **253.1** on code (DFlash2 15/7 adaptive + n-gram copies + tree verification, greedy, 315 W, WSL); 49.2 plain | **486 tok/s** at C8 (DFlash2, 7 drafts), 446 at C4, 361 at C2; 292 plain at C8 (sampled, 315 W, WSL) |
| **Inkling-2-Mini** (new) | Tesla V100 32 GB | **262,144** with DSpark and vision | **2,727 tok/s** at 8K, 131,072 context, `--prefill-chunk 8192` (200 W); 2,170 at the default chunk (1,962 at 1K, 1,339 at 100K); 2,125 at 8K at the full 262,144 with DSpark and vision | **120.7 tok/s** (DSpark, maths, 250 W); 112.5 average over 12 chats, 79.8 plain (262,144 with vision, INT8 KV, 200 W) | **198 tok/s** at C8 (plain) |

RTX 3090 rows use the Linux launcher defaults (`rk4v4` KV) unless marked Windows. The 27B's code,
chat, 98K-context and 315 W C8 figures were measured on 2026-11-26 under Windows at a 315 W limit
(master `178d3b5e`; the 98K figure with the small-T P-tile fix, [conditions](docs/performance.md#qwen38-27b-against-the-best-published-rtx-3090-figures-2026-11-26));
its 477 at C8 on 2026-10-02 at the stock 350 W. The V100 was
measured over a 3.3 GB/s eGPU link (PCIe Gen3 x4) on a 59 GiB host: Qwen rows on 2026-11-18 (the
two-lane figure 2026-11-20; the 27B's single-stream decode re-measured 2026-11-25 at 200 W on master `d309f3d8` (the comparison-chart run) and its plain and two-lane figures 2026-11-24, with `--verify-a8` and the int8-activation DFlash2 drafter, both the default in a V100 build, [conditions](docs/tesla-v100.md#qwen38-27b); Flash-Next decode re-measured 2026-11-25 at 200 W with the router's flags, with the MTP draft vocabulary now derived from the tokenizer; [conditions](docs/tesla-v100.md#qwen38-flash-next); Qwen3.6-35B-A3B on 2026-11-25 at 200 W and its concurrent decode 2026-11-29 (N different greedy chats of 256 tokens at once), [conditions](docs/tesla-v100.md#qwen36-35b-a3b)), Inkling-2-Mini on 2026-11-22 (master `dad1623b`, 250 W limit; the 12-chat decode figures re-measured 2026-11-23 at 200 W; prefill re-measured 2026-11-24 at 200 W with `--prefill-cublas`, the layers 20-23 experts on the tensor-core kernels). Inkling-2-Mini on the RTX 3090:
2026-11-23 under WSL and natively on Windows (master `311ad169a`), 315 W limit, its layers 20-23 experts held as their exact MXFP8 re-encoding (the default there).
Ternary Bonsai 2 27B's context and C8 figures: 2026-11-23, WSL and Windows, 315 W limit
([method](docs/performance/bonsai2-27b-rtx3090.md#several-requests-and-context)). Flash-Next's two-lane figure is the median of four runs on a rented Linux RTX 3090 (420 W limit, 2026-11-11;
[method](docs/performance.md#a-linux-aio-bug-found-and-fixed-this-session-and-the-tuned-profiles-absolute-numbers-rtx-3090-2026-11-11)).
The V100 Qwen4-35B-A3B UD-Q4_K_XL and Q5_K/Q6_K prefill figures and the served prefill of the 27B NVFP4 QAD and Ternary Bonsai 2.5 were measured on 2026-12-15/16 at 200 W (peak 70 C, no thermal throttling) with the `sm_70` prompt kernels ported from [volta-revival-35B](#upstream), needle-recall prose, prompt tokens over time to first token, A B B A against master ([conditions](docs/tesla-v100.md#qwen4-35b-a3b)).
A blank cell has not been measured.
Full methods: [RTX 3090 benchmarks](#performance-on-an-rtx-3090), [V100 guide](docs/tesla-v100.md),
[Inkling-2-Mini spec](docs/maintainer/inkling2-model.md).

**Two Qwen3.8-27B builds, so you can pick.** `qwen38-27b` (the default) is this fork's own Q4/Q5
conversion and the fastest. `qwen38-27b-qad` is [NVIDIA's quantization-aware-distilled NVFP4
checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD), which NVIDIA trained to match the
BF16 model (within half a point on GPQA Diamond, IFBench and MMMU Pro by NVIDIA's own evaluation),
and it reads closer to full precision than the default here too (lower perplexity on every domain
measured). It is slower: served on a Tesla V100 with MTP3 it decodes 99 tok/s on code and 64 on
prose against the default's 110 and 77 with MTP3, and its DFlash2 (124 on code) trails the default's
139. Measured on the V100 only so
far. [Model card](model-cards/Qwen3.8-27B-NVFP4-QAD-NInfer-V100/README.md) ·
[V100 numbers](docs/tesla-v100.md#qwen38-27b-nvidias-nvfp4-qad-checkpoint)

**Qwen3.8-Flash-Next (preview, Windows)** runs on the same card too: a 512-expert MoE at 2 bits per
weight with its experts pinned in host RAM, at **1.15-1.18x Strata's plain decode** and
**109-113 tok/s with MTP**. A second, 3-bit build (Unsloth's UD-IQ3_XXS) reads about 7% better by perplexity at
roughly half the speed, so you can pick. [Details](#qwen38-flash-next-preview) · [every re-measurement](#latest-benchmarks)


![Qwen3.8-27B on one RTX 3090: llama.cpp against NInfer-3090 (llama.cpp figures from a third party's published run)](docs/assets/llamacpp-vs-ninfer-27b.svg)

![Qwen3.8-27B: upstream artifact vs this fork's 3090 conversion](docs/assets/qwen38-artifact-gains.svg)

The default 27B is this fork's own conversion ([model card](model-cards/Qwen3.8-27B-NInfer-3090/README.md)):
an importance-weighted encoder with signed scales and fewer bytes per decoded token, for a smaller
file, output closer to full precision, and faster decode on the same card.

The goal is the most rippin' Qwen inference stack for the 3000 series. It is a community project
maintained on a best-effort basis: issues and PRs are very welcome, but support and feature
requests are not guaranteed.

> **Sponsored by [NeverMetered](https://nevermetered.com/?ref=ninfer-3090)** — hosted Qwen3.8-27B for coding agents,
> priced by parallel streams instead of tokens. No per-token bills, no 5-hour windows and no weekly
> caps: point Claude Code, Codex, Cursor, Cline or anything else that speaks the OpenAI or
> Anthropic API at it and let your agents run all day. No 3090 of your own, or want your agents off
> your desktop's GPU? Plans start with a day pass, and every verified account gets a few free
> requests a day. Thank you to NeverMetered for supporting this project.

> **Model files are v3.** A v2 `.ninfer` from an earlier release is refused at load. Upgrade it
> instead of re-downloading — see [Models](#models).

## Contents

- [Quick start](#quick-start) — download, fetch a model, run
- [Building from source](#building-from-source)
- [Features](#features) and [serving APIs](#serving-apis)
- [Models](#models), including [Inkling-2-Mini](#inkling-2-mini-new-v100-and-rtx-3090) (new, V100 and RTX 3090), [Muse Glimmer 1.5](#muse-glimmer-15-new-rtx-3090) (new, RTX 3090) and [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b-mistral-5-nano-preview-rtx-3090) (preview, RTX 3090)
- [Performance on an RTX 3090](#performance-on-an-rtx-3090), starting with the [latest benchmarks](#latest-benchmarks)
- [Tesla V100](docs/tesla-v100.md) — building, running and measured performance on `sm_70`
- [Choosing a KV format](#choosing-a-kv-format)
- [Several GPUs](#several-gpus-pipeline-stages---devices-ab)
- [Current limits](#current-limits)
- [Release history](#release-history)
- [Upstream, contributors and contributing](#upstream)

## Quick start

**You do not need to build anything.** Prebuilt archives for Windows x64 and Linux x64 are on
[the latest release](https://github.com/ashalliants/ninfer-3090/releases/latest), each with
`ninfer-serve`, the CLI, the benchmark tool, every launcher and, on Windows, the DLLs. Both
platforms need an RTX 3090 or 3090 Ti and a recent NVIDIA driver. A **Tesla V100 32 GB** has its own
Linux archive (below).

**Windows 11** — download `ninfer-rtx3090-windows-x64-*.zip`, unzip it, and from that folder:

```powershell
.\download-model.bat qwen38-27b          # downloads qwen3_8_27b.ninfer (~19 GB, resumable)
.\run.bat qwen38-27b                      # serves on 127.0.0.1:8080, one user, up to 188,416 tokens, DFlash2
```

Double-clicking either file asks which model instead; Qwen3.8-27B is the recommended choice. The
[MoE alternative](#qwen36-35b-a3b), `qwen36-35b-a3b`, serves more lanes.

**Linux** — download `ninfer-rtx3090-linux-x64-*.tar.gz`, and:

```bash
tar -xzf ninfer-rtx3090-linux-x64-*.tar.gz && cd ninfer-rtx3090-linux-x64-*/
./download-model.sh qwen38-27b           # downloads qwen3_8_27b.ninfer (~19 GB, resumable)
./run.sh qwen38-27b                      # one user, 262,144 tokens (headless), DFlash2 + draft head, vision
```

**Tesla V100 32 GB (Linux)** — download `ninfer-v100-linux-x64-*.tar.gz` (the 3090 archives do not start on a V100),
unpack it, and use its V100 launcher, which listens on the network, so set `NINFER_API_KEY` first:

```bash
tar -xzf ninfer-v100-linux-x64-*.tar.gz && cd ninfer-v100-linux-x64-*/
./download-model.sh qwen38-27b           # ~19 GB, resumable
NINFER_API_KEY=<a secret> ./run-v100.sh qwen38-27b   # MTP3 with INT8 KV, 262,144 tokens; also qwen38-flash-next, qwen36-35b-a3b
```

For NVIDIA's higher-accuracy NVFP4 QAD build of the same 27B (slower decode), use `qwen38-27b-qad` in
both commands.

[V100 guide](docs/tesla-v100.md) for Flash-Next, Inkling-2-Mini and the measurements.

Then point your harness at `http://127.0.0.1:8080/v1`. It is an OpenAI-compatible endpoint (the
Anthropic Messages API is served too), so anything that speaks `/v1/chat/completions` works; leave
the API key blank.

The downloaders fetch `qwen38-27b`, `qwen38-27b-qad`, `qwen36-35b-a3b` or `qwen36-27b`. Each pins a HuggingFace
revision, stages under a revision-scoped name so a resume can only ever continue the same artifact,
and verifies size and SHA-256 before promoting it.

The platform guides cover GPU checks, Docker, native builds and model mounts:
[Linux](docs/rtx-3090-linux.md) · [Windows](docs/rtx-3090-windows.md).

### Launchers and profiles

| Command (`run.bat` / `run.sh`) | Best for |
|---|---|
| `run qwen38-27b` | **Recommended.** Qwen3.8-27B, one user, DFlash2, cuBLAS prefill; 188K on Windows, 262K headless |
| `NINFER_SPEC=mtp` + `run qwen38-27b` | Qwen3.8-27B at the full 262K with two lanes, MTP3 instead of DFlash2 |
| `NINFER_CONCURRENCY=4` + `run qwen38-27b` | Several users at once: from three lanes the 27B drafts with MTP3 by itself, up to 131K each from a pool of about 330K tokens; [24-37% faster at four users](docs/performance.md#qwen38-27b-mtp-by-default-from-three-lanes-2026-12-24) than DFlash2 |
| `run qwen38-27b-qad` | NVIDIA's NVFP4 QAD build of Qwen3.8-27B: closer to full precision, slower decode; MTP3, two lanes, 262K (preview: measured on the V100, not yet on the RTX 3090) |
| `run qwen36-35b-a3b` | Qwen3.6-35B-A3B, MTP3, cuBLAS prefill, vision; 213K with two lanes on Windows, 262K with three on Linux |
| `run glimmer15` | Meta's Muse Glimmer 1.5 30B: DFlash2 15/7 with n-gram copies, 64K context; text and images; `NINFER_CONCURRENCY=N` serves N requests at once (`NINFER_SPEC=none`: up to 134,144 tokens, slower decode) |
| `run glimmer15-uncensored` | The same model and settings with an [uncensoring LoRA](https://huggingface.co/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA) on every request; `"lora": ""` in a request gets the original model |
| `run nemochonk` | **Preview.** Mistral 5 NemoChonk-Nano-95B-A7B from the official MXFP4 weights: four requests at once, 32K context each, text only, routed experts resident in VRAM and pinned RAM (keep the model on NVMe). See [NemoChonk](#nemochonk-nano-95b-a7b-mistral-5-nano-preview-rtx-3090) |
| `run qwen38-27b int8` | Reference profile: one user, INT8 KV (the quality default), 64K context |
| `run qwen38-27b c8` | Reference profile: eight lanes at 8K, highest aggregate throughput |
| `run.bat qwen38-flash-next` | **Preview, Windows.** Qwen3.8-Flash-Next from the IQ2_XS GGUF: one user, 32K, MTP speculation with the drafter artifact, images with the vision artifact; needs ~38 GiB of free host RAM (~40 with images). See [Qwen3.8-Flash-Next](#qwen38-flash-next-preview) |
| `run.bat qwen38-flash-next-iq3` | **Preview, Windows.** The same model from Unsloth's UD-IQ3_XXS GGUF: better text quality, about half the speed, text only; needs ~42 GiB of available host RAM and runs with `--partial-ram-residency`. See [which build](#which-flash-next-build) |

The defaults are the server's own: `ninfer-serve models/qwen3_8_27b.ninfer` alone uses the same settings, which it picks
for the model and the card. `--print-settings` shows them, and once you give an option that shapes the engine (lanes,
context, KV, speculation) it does as you say; add `--profile tuned` to keep the rest. The launchers find the files, turn
your `NINFER_` variables into options, and explain a failed start ([serving](docs/serving.md#tuned-settings)).

Every default profile but Flash-Next's serves images when its model file has a vision tower (vision in overlay residency, which costs about 10 MiB of
device reservation), uses `rk4v4` KV, and backs the context cache with 8 GiB of pinned host RAM
(`--host-context-mib 8192`): one budget that retained conversation state, KV pages and the snapshots
of paused requests share once they leave the card. It is host memory, not GPU memory, and Windows
now pins all of it too (earlier releases clamped it there to about 4.6 GiB).

**Overrides**, from the environment: `NINFER_HOST`, `NINFER_PORT`, `NINFER_MODEL`, `NINFER_SERVER`,
`NINFER_CHAT_TEMPLATE`, `NINFER_ALLOWED_HOST` (more names the server answers to, such as
`gpubox.lan`; see [Host and Origin checks](docs/serving.md#host-and-origin-checks)) for every profile, plus `NINFER_CONTEXT`, `NINFER_CONCURRENCY`,
`NINFER_KV_CAPACITY`, `NINFER_KV_DTYPE`, `NINFER_SPEC`, `NINFER_DRAFT_TOKENS`, `NINFER_PREFILL_CHUNK`,
`NINFER_VISION`, `NINFER_HOST_CONTEXT_MIB` (8192), `NINFER_MIN_P` (0.03) and `NINFER_PRESENCE_PENALTY` (0.5) for the
default ones; the last two are the loop guard, and `default` leaves the registered sampling preset in force. On Qwen3.8-Flash-Next those two are passed only when set, so its registered presets stay in force by default, and `NINFER_REASONING_LOOP` applies there too. Other serving flags are opt-in overrides too: `NINFER_AUTO_HOST_CACHE=on`, `NINFER_MAX_OUTPUT_TOKENS`, `NINFER_MLP_A8_DECODE=on`, `NINFER_CONTEXT_STORE` and `NINFER_REASONING_LOOP=stop|conclude`. Any other `ninfer-serve` flag works the same way as `NINFER_<FLAG>` (`--cors` is `NINFER_CORS=on`, `--prefill-stall-budget-ms 40` is `NINFER_PREFILL_STALL_BUDGET_MS=40`). The reasoning-loop guard stays off unless set: it has not yet fired on a real Qwen3.8 run, and its thresholds were measured on other models ([serving](docs/serving.md#openai-chat-completions), under `--reasoning-loop`). The launchers bind `127.0.0.1`;
`NINFER_HOST=0.0.0.0` exposes the server to the LAN, **unauthenticated**. On Windows,
`set NINFER_SPEC=mtp && run.bat qwen38-27b`; on Linux, `NINFER_SPEC=mtp ./run.sh qwen38-27b`.

**Custom chat templates.** `NINFER_CHAT_TEMPLATE` points the launcher at a local Jinja file, which
overrides the artifact's built-in template for that run — handy for a model-specific fixed template
instead of the maintained one. It maps straight to `ninfer-serve`'s own `--chat-template FILE`
(`docs/serving.md`), so it works the same way if you drive the server binary directly, e.g. from an
unpacked release archive without the launcher:

```bash
# Linux, release archive root (add whatever other serving flags you'd normally pass)
./ninfer-serve models/qwen3_8_27b.ninfer --host 127.0.0.1 --port 8080 \
  --chat-template my-template.jinja
```

```powershell
# Windows, release archive root (add whatever other serving flags you'd normally pass)
ninfer-serve.exe models\qwen3_8_27b.ninfer --host 127.0.0.1 --port 8080 `
  --chat-template my-template.jinja
```

The template engine (`third_party/llama-jinja`) is from the same family llama.cpp uses, so templates
written for llama.cpp — including third-party "fixed" chat templates distributed for specific
models — generally work unmodified. Changes to the file take effect on the next restart.

**Lanes share one KV pool.** `--kv-capacity` is the pool and `--max-context` the per-request cap,
and the launchers set both to the profile's context. Any one request can use the full context, but
the lanes' requests together hold at most that many tokens at a time, so two users can't each keep a
200K conversation resident. Requests take KV pages as they advance rather than reserving them up
front; when the pool runs short the server first drops retained cache entries, then pauses the
younger request (saving a snapshot to host memory, or replaying its tokens later) and resumes it
once there is room. A lane adds only its fixed state, not a second pool.

**If the GPU is busy** (a desktop, a browser or a game holding VRAM), the default profiles still
start: their context is a ceiling, and the server starts at the largest context that fits the
memory free at launch, keeping 256 MiB spare, and prints one line saying what it chose
(`context lowered to 172,032 tokens (asked for 188,416) ...`). Closing what holds the GPU and
restarting gets the full context back. If not even 32,768 tokens fit, it stops and says how much
memory is missing. An explicit `NINFER_CONTEXT` (or `NINFER_KV_CAPACITY`) is honoured as given and
fails loudly; `NINFER_FALLBACK=off` makes the profile's context exact. Directly,
`ninfer-serve --max-context N --fit-context MIN` does the same. By hand, drop a lane first, then
speculation (worth 992 MiB on the 35B-A3B), and vision last.

**To size a profile that is not listed, [open the fit calculator](https://ashalliants.github.io/ninfer-3090/config-calculator.html).** It
takes a model, a KV format and a context length and tells you whether it fits in 24 GiB, the
largest context you could run instead, and what the choice costs in decode speed and perplexity.
Every constant in it is measured on an RTX 3090 against this fork. It is a single self-contained
file with no network access, so [`docs/config-calculator.html`](docs/config-calculator.html) also
works opened straight from a checkout.

<a href="https://ashalliants.github.io/ninfer-3090/config-calculator.html">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/config-calculator-dark.png">
    <img alt="The fit calculator: Qwen3.8-27B with an int8 KV cache at 32,768 tokens fits in 17.27 of 22.50 GiB, with a memory budget bar and the largest context that fits. Click to open the live page." src="docs/assets/config-calculator-light.png" width="840">
  </picture>
</a>

The measurement history behind every default is in
[launcher profiles](docs/maintainer/launcher-profiles.md).

### Qwen3.8-27B

The recommended model. A dense model rather than an MoE, so slower per token but more predictable:

```powershell
.\download-model.bat qwen38-27b          # downloads qwen3_8_27b.ninfer (~19 GB, resumable)
.\run.bat qwen38-27b                      # one user, up to 188,416 tokens, DFlash2, cuBLAS prefill, rk4v4, vision
```

```bash
./download-model.sh qwen38-27b
./run.sh qwen38-27b                       # one user, 262,144 tokens (headless), same flags
```

The default is the fast profile — about 1.7x the previous prefill and 1.39x the decode:

```
--spec dflash2 --draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15
--prefill-cublas --prefill-chunk 4096 --kv-dtype rk4v4 --gdn-state-fp16 --vision --vision-residency overlay
```

`--ngram-draft-tokens 15` copies text the conversation already contains (a file it read, a tool
result) instead of drafting it: agent turns that write back a file decode 53-76% faster. It stays on
with `NINFER_CONCURRENCY=2`, where the other lane is slowed by at most about 3% when it isn't
copying. Set `NINFER_NGRAM=off` to turn it off.

`--adaptive-draft-tokens 3` is an opt-in extra (not in any profile): it captures a second, narrower
DFlash2 round and runs it while a request's drafts are mostly rejected. See
[the CLI guide](docs/cli.md#adaptive-draft-window).

`NINFER_SPEC=mtp` swaps to `--spec mtp --draft-tokens 3` and `--prefill-chunk 2048`, which runs
the full 262,144 tokens with two lanes sharing the pool. From three lanes (`NINFER_CONCURRENCY=3` or
more) MTP is the default on the RTX 3090, being faster there than DFlash2 (`NINFER_SPEC=dflash2` goes
back; so does asking for n-gram copies or an adaptive window, which need it). It caps each request at 131,072 tokens instead and sizes the lanes' shared pool to the card
(`--kv-capacity auto --device-state-slots 0`): four long agent sessions then run at once rather than
two: 119.9 tok/s aggregate against 98.7 (+21%), and the worst first-token wait 13 s instead of 41 s.

Every `qwen38-27b` profile except `none` (not `qwen38-27b-qad`, whose token embedding is Q8) keeps only the token embedding's first 8,192 rows in VRAM
(`--hot-embedding-rows 8192`; the rest is read from pinned RAM): the same output bit for bit, no
measured speed change, and 622 MiB more for the KV cache. `NINFER_HOT_EMBEDDING_ROWS=0` turns it
off. Measurements are in [performance](docs/performance.md#qwen38-27b-hot-embedding-rows-and-a-shared-kv-pool-for-long-agent-sessions-2026-11-26).

| Profile | lanes | context | KV | measured beside a desktop |
|---|---|---|---|---|
| **`tuned`** (default, DFlash2), Windows | 1 | 188,416 | rk4v4 | starts with 1.48-1.61 GiB spare (2026-11-26, desktop holding 1.5 GiB); without the hot embedding rows it fitted to 182,272 that day; 196,608 started once in two tries |
| `tuned` (default, DFlash2), Linux | 1 | 262,144 | rk4v4 | headless extrapolation; fitted to the free memory if it does not fit |
| `NINFER_SPEC=mtp` | 2 | 262,144 | rk4v4 | starts with 1.90 GiB free on Windows (1.17 GiB without the hot embedding rows, 2026-11-26) |
| `NINFER_CONCURRENCY=4` (MTP3 from three lanes) | 4 | 131,072 each, pool sized to the card | rk4v4 | pool 330,240 tokens on Windows, 932 MiB free (2026-11-26): four 75-84K-token agent sessions all run at once, 119.9 tok/s aggregate against 98.7 with the old one-context pool |
| `int8` | 1 | 65,536 | int8 | 2.85 GiB left unused |

**Accuracy vs context: the profiles keep plain `rk4v4` on purpose.** It is the smallest KV format,
which is what lets them reach the full context (at a 32K cache `rk8v4` decodes faster; see below),
but it is also the 27B's lossiest (+3.56 mnat NLL against `int8`). If you would rather trade some
context for accuracy, add a [per-layer mix](#per-layer-mixes---kv-dtype-rk4v4x12int8x4-opt-in) yourself:

| `--kv-dtype` | ΔNLL vs `int8` | KV bytes/token | Trade on a 24 GB card (not yet measured on a 3090) |
|---|---:|---:|---|
| **`rk4v4`** (profile default) | +3.56 | 17,920 | smallest, most context |
| `rk4v4x12,int8x4` | +1.69 | 21,888 | half the loss; 22% more KV per token plus an INT8 attention workspace (2.26 GiB more than `rk4v4` at 262,144 on the V100), so the fitted context comes down |
| `rk4v4x4,int8x12` | −0.13 | 29,824 | `int8`-level accuracy; 66% more KV per token, so expect a clearly shorter context |

The launchers fit the context to the free memory, so a mix runs; it just holds fewer tokens. On the
V100, `rk4v4x12,int8x4` was no slower than `rk4v4` (decode +3%, 162K prefill +18%).

DFlash2 takes one lane because its advantage is largest at one stream (+38.6% decode at C1, +31.6%
at C2), and its draft weights use most of the ~1.45 GB that the full context needs beside a
desktop. The 27B is tighter than the 35B-A3B because of the model, not the
tuning: 16 full-attention layers × 4 KV heads × 256 head_dim is **3.2× the KV per token** of the
35B-A3B's 10 × 2 × 256. The linear memory model behind these contexts is in
[launcher profiles](docs/maintainer/launcher-profiles.md#qwen38-27b-tuned).

**Fast prefill costs context.** The `tuned` profile's cuBLAS prefill at chunk 4096 is part of every
context figure above. Its runtime reservation against leaner settings, measured 2026-10-02
(`ninfer_bench`, DFlash2 K=7, `rk4v4`, 4K prompt; about 17 KiB of KV per token):

| Prefill setting | runtime reservation | prefill | context it costs |
|---|---:|---:|---:|
| **cuBLAS, chunk 4096 (launcher default)** | **1,536 MiB** | **3,246 tok/s** | — |
| default route, chunk 4096 | 1,285 MiB | 1,900 tok/s | cuBLAS itself: ~250 MiB, ~15K tokens |
| cuBLAS, chunk 2048 | 1,298 MiB | 2,975 tok/s | ~240 MiB, ~14K tokens |
| default route, chunk 1024 | 797 MiB | 1,773 tok/s | whole setup: ~740 MiB, ~44K tokens |

On the 27B the speed comes from the cuBLAS route itself — a larger chunk on the default route barely
helps — so the launcher trades about 44K tokens of context for 83% faster prefill, which pays for
itself in agent sessions that ingest long prompts. `NINFER_PREFILL_CHUNK=2048` keeps 92% of the
speed for ~14K tokens back. (The 35B-A3B makes the same trade differently: there the chunk size,
not the route, carries most of the gain; see [its section](#qwen36-35b-a3b).)

The default Qwen3.8-27B artifact stores its token embedding as Q4 and its head as Q6, so the
`--embedding-q4` and `--lm-head-q6` load-time transcodes the upstream file needed are not passed.
`--gdn-state-fp16` (FP16 recurrent state, -72 MiB per device state slot) is measured free on
quality. The 27B's StateImage is
74.5 MiB with the FP16 state; retained ones beyond the card's slots, KV pages and paused requests'
snapshots share the **8 GiB of pinned host RAM** that `--host-context-mib 8192` sets aside — host,
not device. Lower it with `NINFER_HOST_CONTEXT_MIB` if the box is short on RAM (`0` keeps the cache
on the card).

### Qwen3.6-35B-A3B

The MoE alternative, for more lanes. The launchers run `rk4v4` KV (twice INT8's context per GiB for
+0.24% perplexity, with [KV value centring](docs/maintainer/kv-value-centring.md)), MTP3 speculation plus the draft head, vision, and since 2026-10-02 the cuBLAS
prefill route at chunk 4096 (8,848 tok/s on a 4K prompt, against 5,470 on the old default route at
chunk 512). That route's larger runtime reservation costs context beside a desktop:

| Profile (`rk4v4`, MTP3 + draft, vision) | lanes | context | starts beside a desktop |
|---|---|---|---|
| **Linux — default** | 3 | 262,144 | not re-measured with the cuBLAS route; fitted to the free memory if it does not fit |
| **Windows — default** | 2 | 212,992 | yes, 220 MiB free (229,376 refused, 27 MB short) |
| `NINFER_PREFILL_CHUNK=1024` on Windows | 2 | 262,144 | yes, 138 MiB free; 7,140 tok/s prefill, default route |
| `NINFER_CONCURRENCY=4` | 4 | 262,144 | no, 48 MB short; a headless card should fit |

Measured 2026-09-24. With `rk8v4` the same profile needed the ~1.5 GiB a desktop holds, so Windows
ran one user at 147,456 tokens; `rk4v4` stores the same context in 31% less memory.

### Qwen3.8-Flash-Next (preview)

The 48-layer, 512-expert Qwen3.8-Flash-Next runs in two builds that you choose between (below). The
first is the ISTA DASLab GSQ-RCO IQ2_XS GGUF,
converted exactly (no re-quantization) into a 39.2 GB `.ninfer` plus a 29.1 GB n-gram volume
beside it (`tools/convert/qwen4_exp.py`; [plan](docs/maintainer/flash-next-plan.md)). It also runs
on a 32 GB Tesla V100 under Linux with its full 262,144-token context
([V100 guide](docs/tesla-v100.md)). Start it with:

```bat
set NINFER_MODEL=K:\ninfer-models\qwen4exp\qwen4exp-iq2xs-mtp-vision.ninfer
run.bat qwen38-flash-next
```

The `-mtp` artifact is the same conversion with Strata's MTP drafter added (`--mtp-gguf`,
[weight conversion](docs/weight-conversion.md)); with it the launcher turns on MTP speculation (up
to 3 drafts per round), which gives the same output as plain decoding. The `-mtp-vision` artifact
also carries the vision tower from the model's `mmproj` GGUF (`--mmproj`); with it the launcher
passes `--vision`, and the server answers OpenAI and Anthropic requests with images (a 768 x 512
image is 384 tokens and encodes in about 0.1 s; the tower waits in host RAM and borrows VRAM from
the expert cache only while it encodes). A plain `qwen4exp-iq2xs.ninfer` runs without speculation.

It pins all 33 GiB of routed experts in host RAM (startup refuses, saying how much is missing, when
Windows cannot keep 2 GiB free beside them), keeps the most-used ~11,000-12,500 experts in a VRAM
cache whose state is saved beside the model so the next start is warm, and serves one request at a
time at up to 32K tokens with INT8 KV. Repeated and continued prompts reuse their prefix from a
4 GiB pinned host-RAM cache (`NINFER_PREFIX_CACHE=off` turns it off): a repeated 28K-token prompt
starts answering in 0.1 s instead of 11.7 s, and the next turn of that conversation in 0.95 s
([measurements](docs/maintainer/flash-next-context-cache.md#measurements)). Checkpoints can also
live on local disk (`--context-nvme-mib`, with RAM as their cache, or alone with
`--host-context-mib 0`) and survive a restart (`--context-store DIR`, `NINFER_CONTEXT_STORE` in the
launcher). One lane is the default; `NINFER_CONCURRENCY=N` opts into up to eight (only two have been measured). Measured on this RTX 3090 with a warm expert cache: decode
after 1K / 8K / 32K prompts is 108-109 / 111 / 112-113 tok/s with MTP and 81 / 80 / 78 without
(Strata with MTP 105 / 112 / 107, plain 71 / 70 / 66); prefill is 2,345 / 2,422 / 2,372 tok/s at
4K / 32K / 128K with the volume on NVMe (Strata 1,912 / 2,397 / 2,184). Re-run on 2026-10-13 on this
release's binary with the model and volume on the C: NVMe drive, plain decode and prefill reproduced
(82 / 83 / 81 tok/s, 2,350-2,450 tok/s at 8K-30K); MTP decode on that run's own prompts (document
summaries rather than the earlier prompt set) was 96-98 tok/s, 1.16-1.22x plain, because
speculation pays off less on text that is harder to predict. Decode speed and its breakdown are in
[the plan](docs/maintainer/flash-next-plan.md#pr-13-measurements); the server reference is
[docs/serving.md](docs/serving.md#qwen38-flash-next-preview).

#### Which Flash-Next build?

`run.bat qwen38-flash-next-iq3` serves the same model from Unsloth's Dynamic v3.1 `UD-IQ3_XXS` GGUF
(about 3.0 bits per routed weight against 2.35 for the IQ2_XS build). It reads better and runs
slower, and it cannot take images. Measured on this RTX 3090 with a warm expert cache, the model and the
n-gram volume on one SATA SSD, 512 generated tokens, medians of 5 requests after a 1K / 8K / 30K prompt
([model card](model-cards/Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-3090/README.md) has the ranges):

| | IQ2_XS (`qwen38-flash-next`) | UD-IQ3_XXS (`qwen38-flash-next-iq3`) |
|---|---:|---:|
| Perplexity, six fixed texts, 5,114 positions (lower is better) | 6.315 | **5.859** (-7.2%; paired -0.075 +- 0.012 nats) |
| Decode with MTP, tok/s | **115 / 111 / 106** | 61 / 62 / 64 |
| Decode without MTP, tok/s | **84 / 86 / 83** | 46 / 55 / 56 |
| Prefill, tok/s | **1,142 / 2,225 / 2,293** | 650 / 894 / 905 |
| Images | yes | no |
| Available RAM needed to start | about 40 GiB | about 42 GiB |

Pick IQ2_XS for speed and images, UD-IQ3_XXS for the best text quality. The UD-IQ3_XXS build keeps its
experts partly in VRAM and partly in pinned host RAM (`--partial-ram-residency`, on in the launcher),
which is why it takes no images and prefills slower. Both read one n-gram volume, downloaded once by
`download-model`. The quality figures compare the two builds with each other on short fixed texts, not
with the unquantized model. How its files are made, including the one place the converter rounds, is in
[weight conversion](docs/weight-conversion.md#convert-a-gguf).

A later session measured a batch of opt-in speed options from #383 ("Basalt learnings") against
off, each on an RTX 3090, ABBA A/B, 12 repetitions: `--prefill-cpu-share 0.4` is the clear win on
prefill (+15.47% median, every repetition faster); `--moe-gate-up-registers` the best decode-side
gain (+2.49%). The tuned settings (`--profile tuned`, which the launchers use) turns on every option that
measured as a confirmed win or wash; the full per-option table, including the regressions left off
(`--ngram-prefetch`, `--cpu-verify-misses`, `--hc-int8`, `--ggml-decode-mma`), is in
[docs/performance.md](docs/performance.md#basalt-learnings-options-measured-relative-to-off-rtx-3090-2026-11-11)
and [docs/serving.md](docs/serving.md#qwen38-flash-next-preview). These are per-option deltas
against off, not a combined number: no run measured every winning option stacked together.

A later session built a genuinely batched draft-and-verify across both lanes of `NINFER_CONCURRENCY=2`
(today's two-lane mode otherwise always falls back to plain, non-speculative decoding the moment a
second request joins a round). It works and is bitwise-exact, but ships **off by default** behind
a new flag, `--mtp-rows-verify`: a reproducible bug leaves one of the two lanes' acceptance near
zero every round once they genuinely speculate together, which currently makes 2-lane decode
*slower* than the plain fallback it would replace. Correctness is unaffected either way. Details,
the six other bugs found and fixed getting there, and what the flag needs
(`--mtp-joint-acceptance`) are in
[docs/maintainer/mtp-multi-row-lanes-design.md](docs/maintainer/mtp-multi-row-lanes-design.md#finished-built-and-tested----but-shipped-off-by-default-2026-11-11-same-session)
and [docs/performance.md](docs/performance.md#batched-multi-row-mtp-verification-implemented-but-gated-off-by-default-rtx-3090-2026-11-11).

**Keep the n-gram volume on your fastest drive.** The 29 GB `.ngram` file is read on every prompt,
the 40 GB model only once at load. If the model sits on a SATA SSD or a hard disk, copy just the
`.ngram` file to an NVMe drive and point the launcher at it; the model can stay where it is:

```bat
set NINFER_NGRAM_VOLUME=C:\ninfer-models\qwen4exp\qwen4exp-iq2xs.ninfer.ngram
run.bat qwen38-flash-next
```

With the plain model on a SATA SSD, that made prefill 1.37x / 1.11x / 1.13x faster at 4K / 32K /
128K prompts and steadier from one prompt to the next; plain decode barely moved (+0.8%). The plain
and `-mtp` artifacts share one volume (the `-mtp` conversion reuses it), so one copy serves both.
The launcher stops with a message if the file is missing, and the server refuses a volume that
belongs to another conversion.

## Building from source

Only needed if you are changing the code — the release archives are prebuilt for `sm_86`. A Tesla
V100 (`sm_70`) always builds from source: `scripts/v100_build.sh`, then `scripts/run-v100.sh` (see the
[V100 guide](docs/tesla-v100.md)).

`scripts/build.ps1` (Windows) and `scripts/build.sh` (Linux/WSL) pin the toolchain this project
needs and fail with a message naming the real cause when one is missing. Three things are not the
defaults on a typical machine: MSVC 14.4x from **VS 2022 BuildTools** (CUDA 12.8 rejects VS 2026's
14.50), **CUDA 12.8** forced through `CUDACXX`, and the **Ninja** generator. Both builds need CUDA
12.8 or newer and CMake 3.28 or newer; Linux uses GCC 13 with system packages or the pinned vcpkg
manifest.

```powershell
.\scripts\build.ps1                  # configure + build into build-ninja
.\scripts\build.ps1 -Test            # ... and run the test suite
.\scripts\build.ps1 -Package         # ... and build the release archive
```

From a plain `cmd` window, or by double-clicking, use `scripts\build.bat`: the same build with the same options.

```bash
./scripts/build.sh --test --package
```

On Bazzite and other distributions the Dockerfile is the shortest path:
`docker build --tag ninfer-3090:sm86 .`. NixOS is supported through `flake.nix`. The
[Linux](docs/rtx-3090-linux.md) and [Windows](docs/rtx-3090-windows.md) guides have the details.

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
- Layer-pipeline execution across several GPUs on Linux, verified on real 2x RTX 3090 and 2x RTX
  A4000 hardware.
- Per-request prompt grafts: named phantom-KV prefixes injected by token replay or direct KV
  injection, including under MTP and DFlash2 speculation.
- Per-request LoRA adapters on the dense models, Muse Glimmer 1.5, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next and Qwen4-35B-A3B: PEFT adapters
  loaded with `--lora NAME=PATH` and selected with `"lora": "NAME"`, served beside the base model
  ([LoRA adapters](docs/serving.md#lora-adapters)). On Qwen3.8-Flash-Next and Qwen4-35B-A3B that includes output-head
  (`lm_head`) adapters such as the Qwen4-35B-A3B Multilingual-Fix LoRA.

## Serving APIs

The server supports:

- OpenAI Chat Completions;
- OpenAI Responses Core with streaming and local continuation state;
- Anthropic Messages;
- constrained output: JSON mode, JSON Schema, GBNF grammar, choice and regex, plus strict and
  forced tool calls ([docs](docs/serving.md#output-constraints));
- compatible-prefix reuse of retained conversations, with a checkpoint at the stable boundary before
  each response, so a client that resends the last reply rewritten (its reasoning dropped, say)
  recomputes only from there; editing an earlier message may fall back to an earlier checkpoint or
  a full prefill;
- retained conversations survive a restart in a local context store (`--context-store`),
  optionally copied to an S3-compatible bucket ([docs](docs/serving.md#context-store));
- Prometheus metrics at `GET /metrics` ([docs](docs/serving.md#metrics)) and a read-only `GET /props`;
- a live dashboard page at `GET /dashboard`: throughput, draft acceptance, lanes, a request timeline, GPU
  readings, and the served models (loadable in router mode) with copy-paste client settings and a test message ([docs](docs/serving.md#dashboard));
- prompt-rendered function tools and parsed tool calls (returned to the client, not executed);
- bounded pending-request admission and JSONL request logs.

See [HTTP serving](docs/serving.md) and [CLI usage](docs/cli.md).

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
counts 1..15 and either full or optimized proposal heads; [CLI usage](docs/cli.md) discusses the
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

## Models

| Model | Artifact | Size | Notes |
|---|---|---:|---|
| **Qwen3.8-27B** | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen3.8-27B-NInfer-3090/tree/349987303604180bef448d0accbb838b4465d862) | 17.68 GiB | **Recommended.** Validated at C1–C8 with ReplaySSM. This fork's [3090 conversion](model-cards/Qwen3.8-27B-NInfer-3090/README.md): imatrix-weighted encoder, 4-bit embedding, 6-bit head. Carries vision, MTP and the DFlash2 bundle for `--spec dflash2` |
| **Qwen3.8-27B, NVIDIA NVFP4 QAD** (new) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100/tree/ca21fddeb4077f717f23505144005901f7339a5f) | 18.99 GiB | **Higher accuracy, slower.** NVIDIA's [quantization-aware-distilled NVFP4/FP8 checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) imported exactly ([model card](model-cards/Qwen3.8-27B-NVFP4-QAD-NInfer-V100/README.md)), with vision, MTP and the row above's DFlash2 drafter. Lower perplexity than the row above on every domain measured; on a V100 MTP3 decodes 99 tok/s on code against its 110 (DFlash2, `NINFER_SPEC=dflash2`: 124 on code, slower than MTP3 on prose). Measured on the Tesla V100; not yet on the RTX 3090 |
| Ternary Bonsai 2.5 27B | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Ternary-Bonsai-2-27B-NInfer-3090/tree/31c41bc865cfbb6e32ec8d99708994c0061ae92b) | 8.87 GiB | Prism ML's ternary Qwen3.8-27B (2.125 bits per weight), Bonsai 2's successor, this fork's [conversion](model-cards/Ternary-Bonsai-2-27B-NInfer-3090/README.md) with vision, ProCreations' Bonsai 2 MTP and DFlash2 heads and a proposal head. 6.7 GiB of weights. On a Tesla V100: 34.0 tok/s plain, 85.1 with MTP3. The RTX 3090 figures elsewhere in this README were measured on [Bonsai 2](https://huggingface.co/WarlaxZ/Ternary-Bonsai-2-27B-NInfer-3090/tree/983a9be22f3623f3a2799655741d2a92db86d37d) (2.5: NOT RUN on the 3090). Run it with `ninfer` or `ninfer-serve` directly: it has no `run.bat` profile yet |
| Qwen3.6-35B-A3B | [pinned v3 artifact](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer/tree/ee4495803bc4f8015b8a7e22d4cf9b67de8e27c6) | 21.23 GiB | Carries the DFlash bundle for `--spec dflash` |
| Qwen3.6-27B | [pinned v3 artifact](https://huggingface.co/neroued/Qwen3.6-27B-NInfer/tree/3e3d9a3951c452c1ca80bd7a2860c7f3bfc5a829) | 16.29 GiB | Supported with more runtime headroom |
| Qwen3.8-Flash-Next (preview) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen3.8-Flash-Next-NInfer-3090/tree/c7dfb9694fc3cb3d40298afbfe2e3a8c172241fa) | 38.20 GiB in two files + 27.13 GiB n-gram volume | Windows, one request at a time (up to eight opt-in), 64 GB RAM. This fork's [exact conversion](model-cards/Qwen3.8-Flash-Next-NInfer-3090/README.md) of the GSQ-RCO IQ2_XS GGUF with the MTP drafter and vision tower. Keep the n-gram volume on NVMe |
| **Inkling-2-Mini** (new, V100 and RTX 3090) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Inkling-2-Mini-NInfer-V100/tree/e348ad671599db1db110447b9d9ebfb898070f67) | 22.27 GiB with DSpark and vision | Tesla V100 32 GB (Linux, up to 16 requests at once) or RTX 3090 (measured under WSL and on Windows). This fork's [exact conversion](model-cards/Inkling-2-Mini-NInfer-V100/README.md) of Unsloth's UD-Q8_K_XL GGUF: lossless, unpacking the expert records reproduces every source tensor byte for byte. See [Inkling-2-Mini](#inkling-2-mini-new-v100-and-rtx-3090) |
| Qwen3.8-Flash-Next, UD-IQ3_XXS (preview) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-3090/tree/196f11834dfe4fc21342f0255bcee034a5120ae7) | 53.17 GiB in two files + the 27.13 GiB n-gram volume of the row above | Windows, one request at a time (up to eight opt-in, not measured), 64 GB RAM (about 42 GiB available), text only. This fork's [conversion](model-cards/Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-3090/README.md) of Unsloth's Dynamic v3.1 UD-IQ3_XXS GGUF with the MTP drafter: lower perplexity than the row above, about half the speed |
| **Qwen4-35B-A3B, UD-Q4_K_XL** (new, RTX 3090) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/tree/32968213d0d64711b23333074e4a13ed751fc937) | 23.58 GiB + a 10.90 GiB n-gram volume | Unsloth's Dynamic UD-Q4_K_XL GGUF (Q4_K/Q5_K/Q6_K experts) with the MTP drafter (Qwen's 2026-12-07 update since that day; re-download an older copy), text only, measured under WSL with 32 GB of RAM with the earlier drafter (NOT RE-MEASURED with the update). See the [model card](model-cards/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/README.md); `download-model qwen4-35b-a3b-q4-k-xl` fetches it |
| **Qwen4-35B-A3B, UD-IQ4_XS** (new, RTX 3090) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/tree/e5aed9bde549e1bcf980d2ac4f7ca9fefc703494) | 19.47 GiB + a 10.90 GiB n-gram volume | Unsloth's Dynamic UD-IQ4_XS GGUF (IQ4_XS/Q4_K experts, all resident in VRAM) with the MTP drafter (Qwen's 2026-12-07 update since that day; re-download an older copy), text only, measured under WSL with 32 GB of RAM: **269.3 tok/s** with DFlash2 beside MTP, 248.6 with MTP2, 171.4 with no drafts (five-prompt greedy mean, 315 W, the earlier drafter; NOT RE-MEASURED with the update). See the [model card](model-cards/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/README.md); `download-model qwen4-35b-a3b-iq4-xs` fetches it. |
| **Qwen4-35B-A3B** (new, Tesla V100) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-NInfer-V100/tree/ba1040f43473854ca29ca16da799b73b05ca73fe) | 39.5 GB in two files + a 21.8 GB n-gram volume + RadixArk's 0.8 GB DFlash2 drafter | Qwen's 35B-A3B MoE from Unsloth's Q8_0 GGUF, streamed from Hugging Face during conversion, with the MTP drafter (Qwen's 2026-12-07 update since that day: MTP3 alone +12% on the V100; re-download an older copy) and the vision tower (images and video, `--vision`); the download adds RadixArk's DFlash2 drafter (from their repository), which the launcher drafts with beside MTP. Linux, one request at a time (up to eight opt-in; two were measured), 1,048,576 context, 31.9 GiB of pinned host RAM for the experts. RTX 3090: NOT RUN. See the [maintainer doc](docs/maintainer/qwen4-exp-model.md#qwen4-35b-a3b-from-unsloths-q8_0-gguf) |
| **Muse Glimmer 1.5** (new, RTX 3090) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090/tree/4100f4710509a898dd6334d93e4192b214dd37da) | 21.83 GiB with Meta's DFlash2 drafter and vision tower | Meta's 30B dense model (2026-12-18) from its INT4 QAT weights, re-encoded as Q4_K without re-rounding a code, so the artifact holds the weights as trained. With Meta's DFlash2 drafter for `--spec dflash2` (3.3x on chat), its wide projections at Q4_K. Text and images, the vision tower kept in RAM between images. BF16 KV or opt-in `k8i4`, one or several requests at once. Tree verification requires BF16. KL divergence 0.0008 against an FP32 reference of the same weights. See the [maintainer doc](docs/maintainer/glimmer-model.md) |
| **NemoChonk-Nano-95B-A7B** (preview, RTX 3090) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/NemoChonk-Nano-95B-A7B-NInfer-3090/tree/cf8e8183b97d1158ed2d73a0025a08dcf0506689) | 55.69 GiB in two files | Mistral 5 Nano Preview (95.2B total, 6.7B active) from Mistral's official MXFP4 checkpoint, converted losslessly: the routed experts byte for byte, the MXFP8 linears as their coded values. About 6.1 GB of dense weights on the card (coded in fewer bytes at load, every value kept); the 44.6 GiB of routed experts pinned in RAM with the most-used cached in VRAM (with less RAM, each in one of the two, or partly read from the artifact). Four requests at once, text only; 62 tok/s for one stream and 105 in total for four on Windows with 64 GB of RAM, or 71 tok/s when set to serve one request at a time. See the [model card](model-cards/NemoChonk-Nano-95B-A7B-NInfer-3090/README.md) |

`download-model qwen38-27b`, `qwen38-27b-qad`, `bonsai2-27b`, `qwen36-35b-a3b`, `qwen36-27b`, `inkling2-mini`, `qwen4-35b-a3b`, `qwen4-35b-a3b-q4-k-xl`, `qwen4-35b-a3b-iq4-xs` or `glimmer15` (`.bat` on Windows, `.sh` on Linux)
fetches the pinned revision into `models/` and verifies it (`download-model nemochonk` fetches NemoChonk's two files). `download-model qwen38-flash-next`
fetches the Flash-Next model, its second file and the n-gram volume the same way (`qwen38-flash-next-iq3`
fetches the UD-IQ3_XXS build, which reuses the same volume if it is already there), and `download-model qwen4-35b-a3b` does the same for Qwen4-35B-A3B and its own 21.8 GB volume; it asks which folder the volume goes in (`NINFER_NGRAM_DIR` answers in advance), because the volume is
read on every prompt and an NVMe drive prefills 1.1-1.4x faster than a SATA SSD. **Optional bundles cost nothing in VRAM
unless selected**: the DFlash and DFlash2 weights are bound only with `--spec dflash`/`--spec
dflash2`.

**Upgrading a v2 file.** This release reads only the v3 `.ninfer` container; v1 and v2 files are
refused at load. Upgrade an existing official v2 file instead of re-downloading it:

```text
python tools/upgrade_ninfer_v2_to_v3.py models/qwen3_8_27b.ninfer models/qwen3_8_27b.v3.ninfer
```

The upgrade needs only the Python standard library, runs on Windows and Linux, keeps every weight
byte, and installs the maintained chat template ([weight conversion](docs/weight-conversion.md#upgrade-an-existing-v2-artifact)).
A load error about the container version means either an older executable reading a v3 file, or
this executable reading a v1/v2 file that needs the upgrade. Many of the published RTX 3090 figures
were measured against the v2 revisions (`18dfc887` for Qwen3.8-27B, `c8b8c1c0`/`560f227e` for
Qwen3.6-35B-A3B), whose weight bytes are unchanged in v3. Qwen3.8-27B figures published before
2026-10 used upstream's weights (`neroued/Qwen3.8-27B-NInfer` `1cbd84e7`, 19.03 GiB); the current
pin is a different encoding with fewer weight bytes per token and needs this fork's executables.

**Every downloader shipped here is pinned and verified, with one deliberate exception.** The Nix
app `download-qwen36-35b-v2` tracks upstream `main` to try a newer artifact than the measured one,
so it has no size or hash to check and cannot safely resume. It writes to its own filename, refuses
to resume, and is not the artifact the tests or the published figures use.

### NemoChonk-Nano-95B-A7B (Mistral 5 Nano, preview, RTX 3090)

Mistral's [NemoChonk-Nano-95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B) (Mistral 5 Nano
Preview) is a 95.2B mixture-of-experts model with 6.7B parameters active per token, which Mistral sizes for one
H100. NInfer runs it on one RTX 3090 from Mistral's own MXFP4 weights, converted without re-quantizing anything
([model card](https://huggingface.co/WarlaxZ/NemoChonk-Nano-95B-A7B-NInfer-3090)): about 6.1 GB of dense weights
(coded in fewer bytes at load, every value kept) stay on the card, and the 44.6 GiB of routed experts are pinned in RAM with the most-used cached in the VRAM left
over. That takes about 50 GiB of free RAM at startup, so close WSL and other large programs on a 64 GB machine. With
less than about 45 GiB, each expert is kept in VRAM or in RAM (about 40 GiB), or the server pins what fits and reads the rest from the
model file when they are routed: slower, and a reason to keep the model on an NVMe drive.

```
scripts/download-model.sh nemochonk        # scripts\download-model.bat nemochonk on Windows
scripts/run.sh nemochonk                   # scripts\run.bat nemochonk
```

The launcher serves four requests at once with 32,768 tokens of context each (`NINFER_CONCURRENCY` sets 1 to 8,
`NINFER_CONTEXT` the context), text only, with reasoning effort (low, high, max) and tool calls as Mistral's
template defines them. On an RTX 3090 under Windows with 64 GB of RAM it decodes **62 tok/s for one stream**
(65 tok/s once it is answering) and **105 tok/s in total for four different questions at once**. If you only ever send one
request at a time, set `NINFER_CONCURRENCY=1`: the model then drafts with its own MTP layer, for **71 tok/s** on average with the same
output, 65 to 86 by the text; `NINFER_SPEC=none` turns drafting off
([figures](docs/performance.md#rtx-3090-sm_86-nemochonk-nano-95b-a7b-2026-12-22)). The model's architecture and the state of its
support are in the [maintainer doc](docs/maintainer/nemochonk-model.md); its license is Mistral's
[Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B/blob/main/LICENSE.md),
which asks for a commercial license from Mistral for serving it to third parties as a service.

### Muse Glimmer 1.5 (new, RTX 3090)

Meta's Muse Glimmer 1.5 (2026-12-18), a 30B dense model, runs from Meta's own INT4 quantization-aware
weights. The converter stores every 4-bit code unchanged as `ggml_q4_k`, so nothing is re-quantized: the
artifact is the checkpoint Meta trained, and the decode path's KL divergence against an FP32 NumPy forward
of those weights is 0.0008 (97.85% of tokens agree on the top choice). Download it with Meta's DFlash2
drafter and vision tower converted in ([model card](https://huggingface.co/WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090)), then
serve it:

```
scripts/download-model.sh glimmer15        # scripts\download-model.bat glimmer15 on Windows
scripts/run.sh glimmer15                   # scripts\run.bat glimmer15
```

That decodes 3.3x faster than without the drafter: 162.5 tok/s over eight chats and 253.1 on code, at
65,536 tokens of context. It is this command (the launcher adds the context fit):

```
ninfer-serve glimmer15-vision.ninfer --kv-dtype bf16 --max-context 65536 --kv-capacity 65536 --prefill-chunk 4096 \
    --spec dflash2 --draft-tokens 15 --adaptive-draft-tokens 7 --ngram-draft-tokens 15 \
    --vision --vision-residency overlay
```

It reads images in messages and tool results. The vision tower waits in pinned RAM (3.6 GiB) and borrows VRAM
only while it encodes, so the context stays 65,536 tokens. A new 1280x720 image takes 0.85 s to encode, a
4000x3000 one 3.2 s ([measurements](docs/performance.md#rtx-3090-sm_86-muse-glimmer-15-images-2026-12-24)). It takes no
video. A `glimmer15.ninfer` downloaded before 2026-12-24 is text only and still runs; download again for images.

`NINFER_SPEC=none scripts/run.sh glimmer15` serves the longest context instead: 134,144 tokens (133,120 with images on) at 49.2
tok/s, with prefill at 2.61k tok/s (`NINFER_PREFILL_CHUNK=1024`: 146,432 tokens, prefill 1.97k). Its profile keeps 1 GiB of the card free, which matters under WSL
and Windows, where the default lets the KV pool spill into system RAM. To build the artifact yourself,
convert Meta's checkpoint ([steps](docs/maintainer/glimmer-model.md#weights)).

`NINFER_CONCURRENCY=4 scripts/run.sh glimmer15` serves four requests at once from one shared KV pool,
prefill and decode batched together: 446 tok/s in all with DFlash2 (140 each), 486 at eight lanes, and
2.78k tok/s of prefill across four prompts arriving together. From three lanes the launcher drafts 7
tokens a round, and from five it prefills in 1,024-token chunks so DFlash2 fits beside the extra lanes
on a 24 GB card ([measurements](docs/performance.md#rtx-3090-sm_86-muse-glimmer-15-several-requests-at-once-2026-12-20)).

`glimmer15-uncensored` in place of `glimmer15`, in both scripts, serves the same model with an 8 MB LoRA
adapter made to remove its refusals
([grumd0's](https://huggingface.co/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA), Apache-2.0,
downloaded from their repository). A request that sends `"lora": ""` gets the original model
([measurements](docs/serving.md#lora-on-muse-glimmer-15)).

The target verifies every token. Its verify linears read each weight once for all 16 columns on the
int8 tensor cores, which halves a verify layer's time (up to 64 columns, so several requests verify in one batch); the drafter's wide projections run on the same
kernel, and the engine switches between 15 and 7 drafts by recent acceptance. Tool calls, reasoning effort (`low` to `xhigh`) and the full
chat template work as Meta's reference does ([maintainer doc](docs/maintainer/glimmer-model.md)).

### Inkling-2-Mini (new, V100 and RTX 3090)

[Inkling-2-Mini](https://thinkingmachines.ai/model-card/inkling-2-mini/) is Thinking Machines'
26.2B-total MoE, 3.4B active per layer pass and 5.4B per token: 24 layers, of which the middle 12 run three times per token (48 layer
visits), 128 experts with top-8 sigmoid routing, NVFP4 experts on layers 0-19, and a learned
relative attention bias instead of RoPE. It takes text and images; it has no video input.

On one Tesla V100 32 GB, `ninfer-serve` serves it over the OpenAI chat, Anthropic messages and
Responses routes, with streaming, tool calls, reasoning and thinking budgets, and images with
`--vision`. Its own trained block drafter, DSpark, speculates on greedy and sampled requests
(`--spec dspark`); greedy output is plain decoding's, and a sampled request draws plain sampling's tokens
under the same seed. Measured through `ninfer-serve` on master `dad1623b` (2026-11-22, 250 W limit, PCIe
Gen3 x4 eGPU) unless a figure says 200 W:

- **Decode:** up to **120.7 tok/s** with DSpark (a maths prompt; code 115.4, lists 99.8, prose 88.2), and
  93.4-94.4 tok/s on average over 12 chat requests against 78.5-78.8 plain. Sampled at temperature 0.8,
  83.5 against 74.9 plain. Re-measured on master `dc867300` (2026-11-23) at **200 W** in the full serving
  configuration (`--max-context 262144 --vision --kv-dtype int8`, both adapters loaded but unused): **94.3 tok/s**
  with DSpark (94.32-94.37 over two legs, 61.0% of drafts accepted) against **78.0** plain (78.03-78.04). Cheaper drafting rounds (2026-11-28: int8-activation drafter projections, a
  4-bit drafter head copy, one-launch history copies; greedy output unchanged) raise DSpark to **108.9 tok/s** in the
  same configuration (99.4 on the master build before them, same box and day).
  Candidate picks and up to 7 drafts a round on V100 builds (2026-11-28, same output) take it to **110.7 tok/s**, and
  structured output from 140.7 to **170.2** at 8,192 context. MXFP8 experts and per-entry NVFP4 verify on V100
  builds (2026-11-28, same output) take it to **112.5 tok/s** (110.5 on master the same day) and plain to **79.8**
  (78.2) in that configuration, and struct to **172.7** at 8,192. Inco's DFlash2 drafter
  (`--spec dflash2 --draft-model DIR`, read from its `incoai/Inkling-2-Mini-DFlash2` release, same output) reaches
  **129.0 tok/s** in that configuration, and 106.0 / 92.6 / 172.7 on Lapilli's conv, prose and struct prompts at 8,192.
- **Prefill** (200 W, 2026-11-24, real-text prompts; the `--prefill-cublas` default of a V100 build: the
  prefill's controllers, router and busiest experts on cuBLAS, and layers 20-23's BF16-bank experts on the
  tensor-core kernels): up to **2,727 tok/s** (a 7,974-token prompt, TTFT 2.92 s, at
  `--max-context 131072 --prefill-chunk 8192`); 2,227 at 34K and 1,577 at 100K at that chunk. At the default
  chunk (2048, which the engine picks) 2,170 tok/s at 8K (TTFT 3.68 s), 1,962 at 1K (0.55 s), 1,839 at 34K and
  1,339 at 100K (74.8 s). At the full 262,144 with DSpark and vision (chunk 2048): 2,125 tok/s at 8K (TTFT
  3.75 s), 1,930 at 1K, 1,809 at 34K and 1,324 at 100K. Those are 3-9% above the layers 20-23 experts on cuBLAS
  (2,071, 1,807, 1,764 and 1,300 at 131,072; 2,033, 1,779, 1,734 and 1,285 at 262,144), and 0.6-1.2% at chunk 8192. A wider chunk prefills a long prompt faster but resumes a chat
  only at its multiples (see prefix reuse), and with FP16 KV it does not fit beside DSpark and vision at 262,144.
  A 230-token image prompt answers its first token in 375-398 ms (250 W).
- **Context:** the full 262,144 tokens with DSpark and vision on. Decode at 100K context runs at 48 tok/s.
- **Low-bit KV (opt-in, lossy):** `--kv-dtype rk4v4` (or `int8`, `rk8v4`) codes the 8 global KV rings in 4 or 8 bits:
  plain decode **41.1 tok/s at 200K** context against 34.8 (+18%), 53.2 against 47.8 at 100K; it frees 5,952 MiB at
  262,144 (`int8`: 3,968), so DSpark keeps its Q8 head and whole-context window beside vision (12 chats 93.4 against
  89.4 tok/s). KLD from FP16 is 2.8x the FP32 noise floor for `rk4v4` and 1.06x for `int8`; needles at 100K and 200K
  are found. One request at a time; prefill past 100K is 5-8% slower. Off by default. `rk8v4` and `rk4v4` centre
  their values ([KV value centring](docs/maintainer/kv-value-centring.md#inkling-2), on by default with them), which
  cuts their KLD by 14% and about 2%.
- **Several requests:** `--max-concurrency` up to 16, **248.2 tok/s** aggregate at 16 (210.8 at 8, 179.4 at 4;
  2026-11-28), each request's tokens the same as alone. Requests at N > 1 decode without DSpark.
  With `--kv-capacity N|auto` (opt-in) the requests share one KV pool, as the other models' lanes do: at 16 requests
  asking for 131,072 context, each can take all 131,072 from 287,104 shared positions instead of 20,992 each, at the
  same decode speed (257.8 against 257.9 tok/s, 2026-11-30).
- **Adapters:** LoRAs on any linear module (attention, routed experts, head) and per-visit ablation grafts
  (`--lora`, `--graft`, selected per request). Two uncensoring adapters take the refusals on 20 harmful prompts from
  20/20 to 0/20 and decode 4-5% slower; [ccore's 3D Coder](https://huggingface.co/ccore/Inkling-2-Mini-3D-Coder)
  (Three.js scenes, r 16 on every module) prefills about 1.5x slower than the base model and can loop in long reasoning: serve it with `--reasoning-loop conclude`, which lets it finish its scenes. Other requests run the base model unchanged.
- **Accuracy:** with the exact FP32 program (`--kv-dtype fp32`), greedy text matches CPU llama.cpp (Unsloth's
  PR at the same revision) on 58 of 58 checked positions, and image prompts on 48 of 48 tokens from identical
  pixels. The defaults (FP16 KV, tensor-core prefill) differ from it by about as much as reordering FP32 sums.
- **Prefix reuse:** on by default; a prompt that starts with the same tokens and images resumes from a pool in pinned
  host memory (`--host-context-mib`, default 8 GiB), and the result reports `reused_prompt_tokens`. Conversations keep
  their cache when other requests run in between (title tasks, other users), and a system prompt many users share is
  kept once: on an RTX 3090, 5 users taking 4 turns with a title request after each finish in 32.9 s instead of
  89.0 s, later turns answering in 0.95 s instead of 4.23 s. A chat's second turn at 8K
  answers in 1.03 s instead of 3.93 s (200 W, 262,144 with DSpark, vision and INT8 KV; 6,144 positions reused at the default chunk 2048; 1.77 s at
  `--prefill-chunk 4096`, 3.04 s at 8192, which reuses nothing below 8,192), at 34K in 1.51 s instead of 21.4 s
  (250 W).
- **Not yet:** the context store (cached prompts surviving a restart), JSON-schema output and logprobs.

**On an RTX 3090** (24 GB) the same artifact runs, measured under WSL on 2026-11-23 (315 W limit). Its layers 20-23
experts, 7.6 GiB of BF16 in the file, are the checkpoint's MXFP8 values: the 3090 holds them as MXFP8 (3.9 GiB),
re-encoded at load and checked exact, so every output is the same, bit for bit (`--mxfp8-experts`, automatic when the
BF16 weights would leave under 4 GiB free; a V100 build always does, as the MXFP8 kernels are faster there).

- **Decode:** **104 tok/s** plain, the mean over 12 greedy chats (103.3-103.9 at 64K and 131K context). 2.9% faster
  than holding the experts in BF16 (100.6), since a token reads half the bytes for those layers.
- **Context:** 137,216 tokens plain; 118,784 with DSpark; 106,496 with vision; 89,088 with both (`--fit-context`
  finds the largest multiple of 1,024 that fits beside the desktop; a busier desktop leaves less). With the opt-in low-bit global rings (`--kv-dtype rk4v4`, lossy,
  one request at a time) the full 262,144 fits plain (1.5 GiB to spare) and with DSpark and vision both on; decode
  after a 111,650-token prompt is 69.5 tok/s against 58.7 with FP16 rings (+18%), and the 12 chats run at 102.7.
- **Prefill:** 2,410 tok/s on an 8.4K-token prompt (TTFT 3.5 s) and 1,784 on 1.2K (0.65 s), at 65,536 context with
  vision on. Long prompts, every token computed: at 131,072 context (FP16 rings, chunk 512) 1,650 tok/s at 8.4K,
  1,440 at 36K (TTFT 25 s) and 1,090 at 112K (1 m 43 s); at 262,144 with `rk4v4` (chunk 2048) 1,424 at 112K
  (78 s), 1,030 at 200K (3 m 13 s) and 887 at 254K (4 m 46 s), decode after them 69.5, 56.0 and 49.9 tok/s.
- **Several requests:** `--max-concurrency` up to 8, **282 tok/s** aggregate at 8 (153 at 2, 228 at 4), each
  request's tokens the same as alone. Asked for 262,144 at 8, each request gets 11,520 positions.
- **Native Windows** (2026-11-23, master `311ad169a`, same card and limit): the same start, log and greedy text as under
  WSL. Plain decode 101.4-101.8 tok/s over the 12 chats (2% under WSL); prefill at 65,536 with vision 2,421 tok/s at
  8.4K (TTFT 3.5 s) and 2,416 at 1.2K (0.48 s; the first prompt after a start is slower); at 131,072, 1,640 at 8.4K,
  1,449 at 36K and 1,077 at 112K (1 m 44 s). `--fit-context` found 128,000-136,192 plain, 113,664-116,736 with DSpark,
  101,376-105,472 with vision and 80,896-87,040 with both, depending on what the desktop held; `rk4v4` fits all
  262,144 with DSpark and vision. `--max-concurrency 8`: 277 tok/s aggregate (224 at 4, 150 at 2; 16 is NOT RUN on the 3090).
- **DSpark** gains less here than on the V100, because plain decode is already fast: 103.5 against 103.3 tok/s on
  the 12 chats, 115.5 on a code prompt, but 73-74 against 98 for a short reply after a 1.2K-token prompt. Leave it off
  unless the work is mostly code.

```bash
scripts/download-model.sh inkling2-mini      # WarlaxZ/Inkling-2-Mini-NInfer-V100, 22.3 GiB, and the DFlash2 drafter, pinned and verified
#   on Windows: scripts\download-model.bat inkling2-mini
ninfer-serve models/inkling2-mini-q8.ninfer --vision --spec dflash2 --draft-model models/inkling2-dflash2   # Tesla V100, fastest
ninfer-serve models/inkling2-mini-q8.ninfer --vision --spec dspark                        # Tesla V100, no drafter download
ninfer-serve models/inkling2-mini-q8.ninfer --vision --max-context 65536                  # RTX 3090
```

The [model card](model-cards/Inkling-2-Mini-NInfer-V100/README.md) has the file hashes and sources. To
convert it yourself, take the three GGUFs from `unsloth/Inkling-2-Mini-GGUF` and the tokenizer files and
chat template from the `thinkingmachines/Inkling-2-Mini` checkpoint (`CKPT` below), then:

```bash
CKPT=/path/to/Inkling-2-Mini   # the thinkingmachines/Inkling-2-Mini checkpoint directory
python3 -m tools.convert --recipe inkling2_gguf --device cpu \
  --model Inkling-2-Mini-UD-Q8_K_XL.gguf \
  --mtp-gguf dspark-Inkling-2-Mini-Q8_0.gguf \
  --mmproj mmproj-BF16.gguf \
  --resource tokenizer.json=$CKPT/tokenizer.json \
  --resource tokenizer_config.json=$CKPT/tokenizer_config.json \
  --resource chat_template.jinja=$CKPT/chat_template.jinja \
  --out models/inkling2-mini-q8.ninfer
```

The design, the conversion map and every measurement are in
[docs/maintainer/inkling2-model.md](docs/maintainer/inkling2-model.md).

### MiniCPM5 D128 KV cache

On the combined MiniCPM5 series, [`--kv-dtype k8i4`](docs/performance.md#minicpm5-d128-kv-cache) raised decode from 103.7 to 166.5–167.0 tok/s at 6,144 input tokens on an 80-SM V100, measured before its values were stored rotated. Shorter inputs gave mixed results.

## Performance on an RTX 3090

Headline numbers; the full measurements, methods, rejected experiments and earlier baselines are in
[performance](docs/performance.md#rtx-3090-sm_86-findings--this-fork). Upstream's per-model pages
under `docs/performance/` were measured on an RTX 5090 and are not a statement about this fork.

### Latest benchmarks

**Qwen3.8-Flash-Next (preview, Windows), same card.** A 512-expert MoE at 2 bits per weight, with all
33 GiB of experts pinned in host RAM: **1.15-1.18x Strata's plain decode** (81 / 80 / 78 tok/s after
a 1K / 8K / 32K prompt against 71 / 70 / 66), **109-113 tok/s with MTP** (the launcher default, same
tokens as plain decoding; 102.6 after a 128K prompt, in a separate run with the context raised above this release's 32K default) and **2,345 tok/s prefill** at 4K, 1.23x Strata's,
when the n-gram volume sits on NVMe. One request at a time by default (up to eight opt-in with `NINFER_CONCURRENCY=N`), 32K context in this release. Details
[below](#qwen38-flash-next-preview).

Re-measured on the v0.16.0 release binaries through `ninfer-serve` (2026-10-14, launcher flags, real
text, medians of four requests): **112 / 113 / 104 tok/s decode with MTP** after a 1.3K / 8.8K /
29K-token prompt against 84 / 82 / 83 without (1.34x to 1.38x at the shorter two, 1.26x at 29K), at
1,281 to 2,328 tok/s prefill, and a repeated 29K prompt answers its first word in 0.14 s. Measure
only after the model and `.ngram` volume have been read from disk once: a first run after clearing
RAM read 93 tok/s decode and a third of the prefill speed. Prefix reuse also works across forked
conversations on both Flash-Next and the 27B: after a 1+2 conversation was continued as 1+2+3 and
forked as 1+2+4, each branch could be continued again and reused its whole shared prefix, so a
14K-token branch step reached its first word in about 1.3-1.6 s against 5.7-6.5 s cold.
[Details](docs/performance.md#v0160-release-binaries-all-three-models-2026-10-14).

A batch of opt-in options from #383 ("Basalt learnings") were measured on an RTX 3090 (2026-11-11,
each against the same option off, ABBA, 12 reps): **+15.47% prefill** with `--prefill-cpu-share 0.4`
(the clear win, every repetition faster), **+2.49% decode** with `--moe-gate-up-registers` (the best
decode-side gain). The tuned settings (`--profile tuned`, which the launchers use) turns on every option that
measured as a win or a wash; two options measured as clear regressions and stayed off
(`--ngram-prefetch`, `--cpu-verify-misses`). [Details](docs/performance.md#basalt-learnings-options-measured-relative-to-off-rtx-3090-2026-11-11).

![Qwen3.8-Flash-Next on one RTX 3090: NInfer-3090 against Strata 0.1.38 on the same GGUF](docs/assets/flash-next-speed.svg)

The 27B speed rows were re-measured on 2026-10-02 for the 3090 conversion `download-model` now
fetches, in one sitting with upstream's artifact on the same binaries. Decode is
`tools/bench/run_chat_decode.py` on syv-ai's eight thinking-off prompts (1,024 tokens, INT8 KV,
greedy), where upstream's artifact gives 127 tok/s at C1 and 482 at C8. The 27B prefill is
`ninfer_bench` pp4096 on the cuBLAS route the launcher enables, chunk 4096, `rk4v4` KV, re-measured
2026-10-24 on an RTX 3090 at its stock 350 W under Linux (+0.156% perplexity for the route). The earlier 187 and
523 came from runs whose workload was not recorded and that this harness does not reproduce on
either artifact. The 35B prefill was measured on 2026-10-02 with its launcher settings (cuBLAS
route, chunk 4096, `rk4v4`; 5,470 tok/s on the previous default-route chunk 512). Its one-stream
decode is `ninfer_bench` tg512 with MTP3 and the draft head, `rk8v4` KV, on the v0.16.0 release
binaries (2026-10-14); its all-lanes figure is `ninfer_bench` with six concurrent requests of 128
tokens each, MTP3, INT8 KV and a 4,096-token context (2026-10-24, stock 350 W, Linux).
The 27B's 262,144 was measured with MTP3 and the draft head; the default DFlash2 profile reaches it
on a headless card by extrapolation, and the server fits the context to the free memory where it
does not. Sources and conditions are in the sections below.

#### Faster than v0.15.1

![Qwen3.8-27B on one RTX 3090: v0.15.1 against this release](docs/assets/perf-uplift.svg)

Measured 2026-10-13 on one RTX 3090, with the launcher's settings, as interleaved runs in one
sitting (so the pairs compare; the headline table above is an earlier session's absolute figures):

- **Long prompts are read faster.** A 16K prompt prefills 6% faster, 32K 12% and 64K 19%
  (1,823 to 2,172 tok/s). Prompts of 4K and below gain 1-2%.
- **Agent turns that write a file back decode faster.** Text copied from the prompt decodes at
  454 tok/s against 243 at 2K context (+87%) and 403 against 254 at 32K (+59%). That is the best
  case; a replay of whole agent sessions (four sessions of Read, Edit and explain turns, up to
  117K tokens) gained 42% decode at one lane, with turns that explain rather than copy unchanged
  to 5% slower. Method and tables: [performance](docs/performance.md#n-gram-copy-drafting-rtx-3090-qwen38-27b).
- **Unchanged:** decode of text that is not a copy (-0.2% to -0.4%, same cost per round), and
  memory, apart from 18 MiB more reserved for copying.

Full table, method and what was not measured:
[performance/qwen3.8-27b](docs/performance/qwen3.8-27b.md#v0151-against-master-on-rtx-3090-2026-10-13).

### Qwen3.8-27B

**Decode by speculative backend and concurrency.** Aggregate decode tok/s through the serving
route, thinking off, greedy; measured 2026-09-19 on upstream's artifact with a workload that was not
recorded (the headline table above is the reproducible re-measurement):

| C | MTP3 | DFlash2 K=7 | change |
|---:|---:|---:|---:|
| 1 | 135.0 | **187.1** | +38.6% |
| 2 | 238.2 | **313.5** | +31.6% |
| 4 | 387.4 | **406.2** | +4.9% |
| 8 | **522.8** | does not fit | — |

On mixed work with the tuned settings MTP3 is ahead from three lanes, and has been the default there since
2026-12-24: [248.9 tok/s against 200.6 at four](docs/performance.md#qwen38-27b-mtp-by-default-from-three-lanes-2026-12-24).

**Prefill** reaches 2,989 tok/s at 4K with `--prefill-cublas --prefill-chunk 4096` (+0.156%
perplexity) and 1,649 tok/s on the default route. NInfer processes one long prefill at a time, so
cohort batching speeds up decode but not prompt ingestion.

**Re-measured on the v0.16.0 release binaries (2026-10-14, the launcher's `tuned` settings, rk4v4
KV).** Prefill is 3,143 tok/s at 4K and 2,893 at 16K in `ninfer_bench`. Through `ninfer-serve` on real
text, DFlash2 K=7 with n-gram copies decodes **126 tok/s** after a 1.3K-token prompt, 126 after 8.8K
and 110 after 29K; MTP3 gives 116, 119 and 114. `ninfer_bench` decodes from a one-token seed, so its
speculative rows (for example DFlash2 at 61 tok/s) are far below chat speed and only compare builds.
Method, the KV-format comparison and the tests run:
[performance](docs/performance.md#v0160-release-binaries-all-three-models-2026-10-14).

**Against every other engine's published figures (2026-11-26).** On one RTX 3090 at 315 W, with the
launcher's settings, NInfer decodes 194.6 tok/s on code (open-jet reports 140), 133.2 on syv-ai's
eight chat prompts (HyperQwen reports 131.2 greedy), 47.7 without speculation (open-jet 42.9,
llama.cpp 41.5) and 421 tok/s at eight requests (HyperQwen 407), and prefills 2,367 tok/s at 1.2K
tokens (HyperQwen 1,940 at 1K). At 98K tokens of context it decodes 94.0 tok/s against open-jet's
95.9, the one workload where another engine reports more. The other figures are their authors' own;
chart, method and sources: [RTX 3090 comparison](docs/performance.md#qwen38-27b-against-the-best-published-rtx-3090-figures-2026-11-26).

**Against vLLM on the same card (2026-10-02).** On the eight thinking-off prompts of
[syv-ai/qwen38-27b-rtx3090](https://github.com/syv-ai/qwen38-27b-rtx3090) with MTP3 and INT8 KV,
NInfer decodes 118.9 tok/s at C1 and 477 at C8 with the default 27B artifact (2026-10-02;
upstream's artifact on the same binaries: 112.7 and 482), against the 111-124 and 407.3 that
project reports for patched vLLM. Their card is capped at 250 W against this one's 350 W and they report 5-8%
run-to-run spread, so C1 is parity and C8 a lead, measured on different machines. That comparison
predates DFlash2 and the cuBLAS prefill route.

An opt-in integer-activation MLP route for cohort decode (`--mlp-a8-decode`) adds about 1.3% at C8
for a small, oracle-bounded change in output;
[details](docs/performance.md#integer-activation-mlp-at-decode---mlp-a8-decode-opt-in).

### Qwen3.6-35B-A3B

Aggregate decode with several requests at once, measured 2026-10-24 on an RTX 3090 at its stock
350 W: `ninfer_bench --concurrency N`, 128 output tokens per request from a one-token prompt, MTP3,
INT8 KV, a 4,096-token context, greedy, mean of three repetitions after a warm-up:

| Concurrent requests | Aggregate decode | MTP acceptance |
|---:|---:|---:|
| 1 | 231.1 tok/s | 51.3% |
| 2 | 323.0 tok/s | 56.3% |
| 4 | 411.3 tok/s | 56.1% |
| 6 | **452.8 tok/s** | 55.3% |

Single-stream decode with the launcher's speculation (MTP3 and the draft head) measures
**311.0 tok/s** in `ninfer_bench` tg512 with `rk8v4` KV on the same card and day, against 199.4
without speculation.
Re-measured on the v0.16.0 release binaries (2026-10-14): prefill **8,468 tok/s at 4K** and 7,749 at
16K (`ninfer_bench`, `rk8v4`, cuBLAS route); through `ninfer-serve` with the launcher's settings, 5,351
to 7,481 tok/s prefill and **272-286 tok/s decode** at 1.3K to 29K-token prompts, and 312.7 tok/s in
`ninfer_bench` tg512 with MTP3 against 204.5 without
([method and caveats](docs/performance.md#v0160-release-binaries-all-three-models-2026-10-14)).

A longer 512-token-per-request check reached **286.8 tok/s at C1** and **399.1 aggregate tok/s at
C2**. Compatible-prefix reuse was validated end to end: a repeated 26-token prompt reused 24 tokens,
reducing measured prefill from 371 ms to 10 ms.

### Vision

- **Qwen3.8-27B**: a 1,920×1,080 image expanded to 2,074 prompt tokens and was read correctly, with
  MTP3, INT8 KV and a 32K context: 3.29 s TTFT, 98.1 tok/s decode, 96.7% MTP acceptance.
- **Qwen3.6-35B-A3B**: three 1,920×1,080 images, 2,081 prompt tokens each, were read correctly with
  3.76–4.07 s TTFT and about 159 tok/s decode. That v0.6 test ran without speculation at 32K,
  because vision was then resident on the device; the overlay residency the launchers now use is
  what lets vision run beside MTP3 at the full context.

The artifacts also declare multi-image and video support; these tests validated still images.

## Choosing a KV format

All seven SM86 KV formats, measured on Qwen3.8-27B (this fork's 3090 conversion). Size and
perplexity are what most people weigh; the decode column is the one that surprises, because the
smallest formats are not the fastest.

| KV profile | Bytes/token | KV at 2,048 tokens | Perplexity | vs `bf16` | Decode at 32K depth |
|---|---:|---:|---:|---:|---:|
| `bf16` | 65,536 | 128.00 MiB | 4.302517 | — | 44.03 tok/s |
| `int8` | 33,792 | 66.00 MiB | **4.302505** | −0.0003% | 45.91 tok/s |
| `fp8` | 33,024 | 64.50 MiB | 4.302770 | +0.0059% | 39.92 tok/s |
| `rk8v4` | 26,112 | 51.00 MiB | 4.308870 | +0.148% | **46.29 tok/s** |
| `k8v4` | 25,728 | 50.25 MiB | 4.307089 | +0.106% | 36.22 tok/s |
| `nvfp4` | 18,432 | 36.00 MiB | 4.312298 | +0.227% | 39.33 tok/s |
| `rk4v4` | **17,920** | **35.00 MiB** | 4.311406 | +0.207% | 45.64 tok/s |

Measured 2026-10-24 in one session on an RTX 3090 at its stock 350 W under Linux. Perplexity is
`ninfer-perplexity` on the fixed `ninfer-ppl-1m-v1` corpus, `--quick`, context/stride 4096/2048,
261,167 scored tokens — the same corpus and window for every row. Decode is `ninfer_bench -pg
32768,128`: 128 timed steps on top of a 32,768-token prefill, no speculation, the mean of three
repetitions after a warm-up. Attention re-reads the whole cache each step, so a format's cost only
shows at depth. The [fit calculator](https://ashalliants.github.io/ninfer-3090/config-calculator.html)
has the 4K and 16K points and the same sweep for the 35B-A3B, Bonsai and Qwen3.6-27B.

**Which to use:**

- **`int8`** is the quality default. Its perplexity is indistinguishable from `bf16` — within
  0.00002, below this harness's own reproducibility — and it has the flattest decode curve on the
  27B (−4.5% from 4K to 32K).
- **`rk4v4`** is what the launchers use, for context: 31% smaller than `rk8v4` at nearly the same
  decode and prefill speed, for +0.12% perplexity over `int8` (+0.21% before
  [KV value centring](docs/maintainer/kv-value-centring.md), on by default since 2026-12). It is the format that reaches the
  native 262,144-token context on the 27B, even alongside MTP3 and the draft head.
- **`rk8v4`** is the fastest format at a 32K cache on both the 27B (46.3 tok/s) and the 35B
  (187.6 tok/s), 23% smaller than `int8`, for +0.06% perplexity with value centring (+0.15%
  without).
- **`nvfp4`** is superseded by `rk4v4`, which is 3% smaller, scores better, and decodes 16% faster
  at 32K on both models.
- **`fp8`** scores within 0.006% of `bf16`, better than any smaller format, but costs 26% more KV
  than `rk8v4` and 14% of its decode speed at 32K.
- **`k8v4`** is 1.5% smaller than `rk8v4` with slightly better perplexity, but has the worst falloff
  measured: −23% from 4K to 32K on both models.

**With speculation the gap stays small.** With MTP3 and the draft head (`ninfer_bench -pg P,128`,
same session), `int8` decodes 157.7 tok/s after a 4K prompt against 154.0 on `rk8v4` and 153.0 on
`rk4v4`, and all three are level after 32K (143.3-145.0 tok/s). Pick the format for context and
quality; under speculation it moves decode speed by 3% at most.

NVFP4 A4 and FP8 A8 *weight and activation* kernels are a separate axis and need Blackwell; see
[Current limits](#current-limits).

### RotorQuant (`rk8v4`)

Keys keep the rotated INT8 group-64 encoding; values are stored as signed 4-bit codes, two per byte,
over a **group-32** scale. Values use a finer group than keys because four bits resolve a group to
only 15 levels, so a single outlier would otherwise set the quantization step for 64 neighbours.
Halving the value group to 32 costs one extra FP16 scale per 64 dimensions and **halves the
perplexity penalty**, from +0.146% to +0.082% (both without value centring), without costing any context at the automatic-sizing
boundary — but recovers only about 15% of the acceptance loss, because acceptance turns on exact
token agreement rather than mean error. The cache append stores the values it is given. On Qwen3.8-27B and
Qwen3.6-35B-A3B, [KV value centring](docs/maintainer/kv-value-centring.md) (on by default) first
subtracts a calibrated mean and rotates what is left, and undoes both on the attention output. With
centring off, or on a model without means, values are stored as they are and nothing is undone.

### Lloyd-Max 4-bit keys (`rk4v4`)

`rk4v4` keeps `rk8v4`'s value plane and halves its keys: each rotated key dimension is a 4-bit
index into the 16-level Lloyd-Max quantizer for a Gaussian, with one FP16 scale per 64 dimensions.
That is the TurboQuant idea (rotate, then snap each coordinate to a fixed non-uniform codebook)
without its 1-bit residual stage, which measured no better.

Each codebook level is stored as a fixed INT8 code, so an expanded key is an ordinary rotated INT8
key and attention keeps `rk8v4`'s INT8 tensor-core QK path unchanged. Both attention kernels load
the packed keys into registers ahead of use and expand them with byte permutes straight into the
existing INT8 key tile, which adds no shared memory; that is what keeps it off the slow path the
`nvfp4` and `k8v4` kernels take (see [TODO.md](TODO.md), "KV decode falloff").

Measured together on one RTX 3090 (stock 350 W, Linux), Qwen3.8-27B, this fork's 3090 conversion, 2026-10-24:

| KV profile | Bytes/token | Perplexity | vs `int8` | Decode 4K / 16K / 32K | Prefill at 32K |
|---|---:|---:|---:|---|---:|
| `int8` | 33,792 | 4.302505 | — | 48.1 / 46.8 / 45.9 tok/s | 1,610 tok/s |
| `rk8v4` | 26,112 | 4.308870 | +0.148% | 49.3 / 47.7 / 46.3 tok/s | 1,608 tok/s |
| **`rk4v4`** | **17,920** | 4.311406 | +0.207% | 49.1 / 47.3 / 45.6 tok/s | 1,597 tok/s |
| `nvfp4` | 18,432 | 4.312298 | +0.228% | 47.3 / 43.2 / 39.3 tok/s | 941 tok/s |

Perplexity is `ninfer-perplexity --quick` on `ninfer-ppl-1m-v1` (4096/2048). Decode is
`ninfer_bench -pg P,128`, no speculation, the mean of three repetitions after a warm-up; prefill is
the same runs' 32,768-token prompt on the default route. `rk4v4` decodes within 1.5% of `rk8v4` at
every depth and prefills within 1%. Qwen3.6-35B-A3B, same protocol: `rk4v4` decodes at 97-98% of
`rk8v4` (182.9 against 187.6 tok/s at 32K) and 16% faster than `nvfp4` (157.5). Across the attention
op benchmark's 18 decode/verify shapes it is at a geometric mean of 1.001x `rk8v4`'s time and 2-3x
faster than `nvfp4` at 32K.

**Context on Qwen3.8-27B**, measured with `--kv-capacity auto` and the standard 1 GiB headroom with a
desktop running (1.8 GiB in use):

| One request | `int8` | `rk8v4` | `rk4v4` |
|---|---:|---:|---:|
| no speculation | 171,648 tokens | 228,032 tokens | **262,144** (native maximum; 1.75 GiB still free) |
| MTP3 + draft head | — | 182,336 tokens | **262,144** (native maximum) |
| KV payload at 131,072 tokens | — | 3.19 GiB | **2.19 GiB** |

For a shared pool serving several lanes, the same memory holds 1.46x as many `rk4v4` tokens as
`rk8v4` tokens.

### Per-layer mixes (`--kv-dtype rk4v4x12,int8x4`, opt-in)

The 27B keeps its whole KV cache in 16 full-attention layers, and they are not equally sensitive:
on Qwen3.8-27B the last four carry half of `rk4v4`'s perplexity penalty and the first four none of it.
`--kv-dtype` also takes a per-layer spec, runs of `FORMATxCOUNT` over those layers in model order,
mixing `int8`, `rk8v4` and `rk4v4` (the MTP layer stays `int8`), so the bytes go where they buy the
most. It is opt-in and lossy like its members; nothing defaults to it.

Measured on a Tesla V100 at 200 W (2026-11-23), `ninfer-perplexity` on the held-out corpus, `--quick`,
context/stride 65,536/32,768 (391,000 tokens, 6 domains); ΔNLL is the paired per-domain difference
from `int8` in millinats, with its standard error over the domains. These figures predate
[KV value centring](docs/maintainer/kv-value-centring.md), which now applies to a mix's `rk` layers by
default (`--kv-value-means off` reproduces them); they have not been re-measured with it:

| KV | Bytes/token | Perplexity | ΔNLL vs `int8` |
|---|---:|---:|---:|
| `int8` | 33,792 | 4.16760 | — |
| **`rk4v4x4,int8x12`** | **29,824** | 4.16706 | −0.13 (se 0.36) |
| `rk4v4x4,int8x4,rk4v4x4,int8x4` | 25,856 | 4.17029 | +0.65 (se 0.32) |
| `rk8v4` | 26,112 | 4.17761 | +2.41 (se 0.73) |
| **`rk4v4x12,int8x4`** | **21,888** | 4.17463 | +1.69 (se 0.47) |
| `rk4v4` | 17,920 | 4.18245 | +3.56 (se 0.58) |

- **`rk4v4x4,int8x12`** is `int8` within noise in 12% fewer bytes.
- **`rk4v4x12,int8x4`** halves `rk4v4`'s penalty for 22% more bytes, and beats `rk8v4` in 16% fewer.
- `rk4v4x4,int8x4,rk4v4x4,int8x4` has `rk8v4`'s size at a quarter of its penalty.

Speed on the V100 through `ninfer-serve` with MTP3 (the V100 router's 27B flags, two interleaved
runs per format, which agreed within 0.1%): `rk4v4x12,int8x4` decodes 3% faster than `rk4v4` at 40K
and 162K (43.5 / 20.9 against 42.2 / 20.3 tok/s) and prefills a 162K prompt 18% faster; `rk4v4x4,int8x12`
decodes like `int8` at 40K (48.4 against 47.9 tok/s) and 5% slower at 162K (24.4 against 25.7), and
prefills 30% slower at 40K. The 12 short chats are level (62.7-63.7 tok/s). The RTX 3090 has not been
measured with a mix; its sizes are the same, so a mix trades context for perplexity there. Details
in [quality-trade-experiments.md](docs/maintainer/quality-trade-experiments.md#per-layer-kv-precision---kv-dtype-mixes).

## Several GPUs: pipeline stages (`--devices A,B,...`)

`--devices 0,1` splits the model's layers into one pipeline stage per GPU. Each stage owns its
layers whole: weights, the KV cache of its attention layers, the recurrent state of its GDN layers
and the scratch it runs in. The point is memory. A model that does not fit one card, or a context
that does not, spreads across several, and every card's memory is usable for KV.

```
ninfer-serve model.ninfer --devices 0,1
ninfer model.ninfer --devices 0,1,2 --stage-layers 20,22,22 --prompt "..."
```

- **`--stage-layers A,B,...`** sets the layers per stage. Without it the split follows each
  device's free memory, so the first GPU, which also carries the embedding and head, takes fewer
  layers and the most KV cache fits on every card at once.
- **The first GPU also holds the embedding, the output head and the round state.** The last stage
  sends the residual back to it, one extra hop per forward pass.
- **It is a memory feature, not a speed feature.** The stages run in sequence and each reads only
  its own weights, so a single stream decodes about as fast as one GPU, minus the boundary hops.
- **Linux only for real multi-GPU.** Repeating one id (`--devices 0,0`) puts several stages on one
  card, saves no memory, and exercises the whole stage path; it is how the path is tested without a
  second GPU, and it works on Windows too.
- **Works with a split:** the context cache and prefix reuse (including pausing and replaying a
  request under KV pressure), CUDA graphs, MTP, DFlash/DFlash2 (the draft stays on the first device
  and the target layers it reads cross back to it), every KV format, and resident vision (the tower
  and its encode stay on the first device, so the first stage's layer budget carries it),
  `--vision-residency overlay` (its window borrows only the first device's memory), prompt grafts,
  and worker failure recovery.
- **Check vision on a split with `tools/vision_smoke.py`.** It starts `ninfer-serve` with the flags you give
  it, sends a single image and concurrent multi-image requests, and exits 1 on any failure, for example
  `python tools/vision_smoke.py --exe ./ninfer-serve --model models/qwen3_8_27b.ninfer -- --devices 0,1
  --vision-residency overlay --max-concurrency 2 --max-context 24576 --kv-capacity 49152 --kv-dtype int8`.
  (Releases up to v0.16.0 fail overlay vision on a split with "Paged KV page ranges are only defined for a
  single-rank pool"; resident vision is not affected.)
- **Boundary transfers stage through pinned host memory.** Peer access is not needed, and no
  consumer PCIe pair measured so far offers it. Measured with `tools/tp_probe.cu` on rented 2x A4000
  and 2x 3090 PCIe boxes, a staged transfer took about 0.03 ms at a decode-sized payload and several
  milliseconds at a prefill-chunk-sized one, depending on the slot's link width.

Measured on two rented Linux boxes (Qwen3.6-27B, int8 KV, no peer access on either): on 2x RTX 3090
(PCIe 3.0 x16) greedy output is byte-identical to one card, decode is 48.5 tok/s against 46.9 on one
card (105.3 against 100.2 with MTP3), prefill is unchanged, and `--kv-capacity auto` resolves the
full 262,144-token context that one 24 GB card refuses. On 2x RTX A4000 the 27B runs at 262,144
tokens with 24.1 tok/s decode (52.6 with MTP3) and 825 tok/s prefill. The tables, the cases checked
and the design are in `docs/maintainer/pipeline-parallel-plan.md`.

### MiniCPM5 standalone lookup

On the combined MiniCPM5 series, [`--ngram-draft-tokens 7`](docs/performance.md#minicpm5-standalone-lookup) raised seeded file-copy decode from 215.4 to 301.7 tok/s on an 80-SM V100. Chat slowed by 1.2%.

## Current limits

- One model per process, on one GPU or split into pipeline stages with `--devices` (Linux). No
  tensor parallelism. Weights live in VRAM except in two cases: the `qwen4exp` models
  (Qwen3.8-Flash-Next and Qwen4-35B-A3B) keep their routed experts in pinned host RAM behind a VRAM
  expert cache (`--expert-cache-mib`, `--partial-ram-residency`), and can compute some cache misses
  on the CPU (`--cpu-verify-misses`, `--prefill-cpu-share`); and `--vision-residency overlay` keeps
  the Vision tower in pinned host memory (see [serving](docs/serving.md)). Other models' weights are
  not offloaded. The pipeline on the current context engine has been verified only with stages
  sharing one GPU (`--devices 0,0`); distinct GPUs are unverified on this build.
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
  route exists. It builds from source on Linux; see the [V100 guide](docs/tesla-v100.md) and
  [the Volta port notes](docs/maintainer/volta-port.md).

## Release history

**v0.14.2:** `--host-cache-max-mib` caps the RAM cache on shared machines. This release also
added `--max-prefill-lanes` and a `GET /slots` with session-file fields. The current `GET /slots`
is read-only and reports each lane's progress (see [docs/serving.md](docs/serving.md#slots)). See
the [v0.14.2 release notes](docs/release-notes/RELEASE_NOTES_0.14.2.md).

**v0.14.1:** a stability fix for `ninfer-serve`. A large or unplannable request no longer fails
every running request (`internal error generation`) or clears the context cache; only that request
fails, and a latched engine now exits so a supervisor can restart it. See the
[v0.14.1 release notes](docs/release-notes/RELEASE_NOTES_0.14.1.md).

**v0.14.0: `--auto-host-cache`.** One flag now sizes the RAM tier of the context cache from
the machine, so a server that exists to serve long agent conversations keeps them cached after they
leave the GPU instead of re-reading them from scratch. It replaces four hand-tuned flags and respects
a container's memory limit. Also: vision together with a multi-GPU `--devices` split, a
`download-model` step that fetches the `godmode` graft when you have access, a repetition guard in
the tuned launcher profiles, and a compiler cache that cuts a full rebuild from over ten minutes to
about one and a half. 5 merged PRs — see the [v0.14.0 release notes](docs/release-notes/RELEASE_NOTES_0.14.0.md) for what
each does and what was not verified.

Previous: [v0.13.0](docs/release-notes/RELEASE_NOTES_0.13.0.md) (a smaller, closer-to-Q8 Qwen3.8-27B, per-request
`thinking_budget`), [v0.12.0](docs/release-notes/RELEASE_NOTES_0.12.0.md) (real multi-GPU, structured JSON output, a
self-healing engine), [v0.11.0](docs/release-notes/RELEASE_NOTES_0.11.0.md) (prefill roughly 2x faster, DFlash2 the recommended
decode backend), [v0.10.0](docs/release-notes/RELEASE_NOTES_0.10.0.md) (tensor-core small-T kernels: MTP3 decode 1.5x
at C1 and 1.7x at C8), [v0.9.1](docs/release-notes/RELEASE_NOTES_0.9.1.md), [v0.9.0](docs/release-notes/RELEASE_NOTES_0.9.0.md).

## Upstream

NInfer-3090 is derived from [Neroued/ninfer](https://github.com/Neroued/ninfer). The upstream project
targets RTX 5090/`sm_120a`; this fork carries the Windows and Linux SM86 compatibility layer,
compact 35B artifact support, and RTX 3090-specific schedules and memory planning.

Upstream NInfer is a personal project its author develops out of interest. If you find it useful,
you can [support upstream on Ko-fi](https://ko-fi.com/neroued). Support is entirely voluntary. It is
not a purchase or investment and does not come with financial returns, promised services or
features, or a role in project decisions.

The Qwen3.8-Flash-Next work adapts code from [Infernix](https://github.com/wallawalla47/infernix)
by [wallawalla47](https://github.com/wallawalla47) (Apache-2.0), itself a fork of NInfer: so far the n-gram volume format, the
model's config keys and n-gram hash derivation, the offloaded sparse-MoE Op (its contract,
routing, dispatch, staging, CPU worker team and miss service, and its canonical-arithmetic method),
the model's forward pass, and its Program pieces: the VRAM expert cache (LFRU frames, warm-start
state), the RAM and VRAM ledgers, the elastic VMM KV pool, the VRAM monitor, the Engine instance,
and the image path's RoPE positions and encode window.
Each adapted file says so in its header.

The Tesla V100 (`sm_70`) prompt-processing work for Qwen4-35B-A3B comes from
[volta-revival-35B](https://github.com/ddominet/volta-revival-35B) by [ddominet](https://github.com/ddominet)
(Apache-2.0), a fork of NInfer-3090: the tensor-core expert kernels (Q5_K, Q6_K and Q8_0), the four-query attention
and its index scoring, the FP16 dense and router-projection routes, the chunked gated delta net, the hyper-connection
kernels, and Qwen4's 16K-token prompt calls with expert frames lent to them.

## Contributors

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for the complete, maintained credit list.

- [airtonix](https://github.com/airtonix) added Linux and Docker build and release support in
  [PR #1](https://github.com/Don-Chad/ninfer-3090/pull/1).
- [ColeWheatley](https://github.com/ColeWheatley) contributed SM86 runtime-count/GDN residency
  fixes, ECC diagnostics, and the GeForce-safe Docker fix in
  [PR #7](https://github.com/Don-Chad/ninfer-3090/pull/7).
- [justinlime](https://github.com/justinlime) added NixOS build support in
  [PR #5](https://github.com/Don-Chad/ninfer-3090/pull/5).
- [sry9681](https://github.com/sry9681) contributed the device-wide GPU-memory startup fix in
  [PR #6](https://github.com/Don-Chad/ninfer-3090/pull/6).
- [iamwavecut](https://github.com/iamwavecut) contributed the swscale destination-alignment
  JPEG safety fix in [PR #11](https://github.com/Don-Chad/ninfer-3090/pull/11).
- [nasedkinpv](https://github.com/nasedkinpv) contributed the tool-call parser crash fix in
  [PR #12](https://github.com/Don-Chad/ninfer-3090/pull/12).
- [wmehanna](https://github.com/wmehanna) contributed in-place system-turn rendering for
  Claude Code prefix reuse in [PR #13](https://github.com/Don-Chad/ninfer-3090/pull/13).
- [mgscreativa](https://github.com/mgscreativa) contributed the thinking-budget boundary fix, so a
  request near the end of its output window no longer fails with
  `thinking_budget_capacity_insufficient`, in
  [PR #156](https://github.com/ashalliants/ninfer-3090/pull/156) (continued and finished in this
  PR), and found and fixed the premature KV-loan race behind a `std::bad_alloc` on large
  vision prompts in [PR #138](https://github.com/ashalliants/ninfer-3090/pull/138); its
  KV-lending gate was kept in [PR #145](https://github.com/ashalliants/ninfer-3090/pull/145).
- [jajmangold](https://github.com/jajmangold) contributed Nanbeige4.3-3B support (tokenizer,
  converter, model and engine) in [PR #797](https://github.com/ashalliants/ninfer-3090/pull/797),
  [PR #798](https://github.com/ashalliants/ninfer-3090/pull/798) and
  [PR #800](https://github.com/ashalliants/ninfer-3090/pull/800), and the Tesla V100 speedups for
  Ternary Bonsai in [PR #659](https://github.com/ashalliants/ninfer-3090/pull/659) and
  [PR #660](https://github.com/ashalliants/ninfer-3090/pull/660).

## Support the project

If NInfer-3090 saved you time or got more out of your RTX 3090, please
[star the repository](https://github.com/ashalliants/ninfer-3090). It helps other 3090 owners find a
build that is maintained, benchmarked and released from one place. Bug reports and measurements from
other cards are just as welcome.

## Contributing

Please read the [Pull Request Policy](PR_POLICY.md) before opening an issue or pull request.
It explains how to keep changes focused and how to document correctness, performance, VRAM, and
compatibility evidence.

## License

Apache License 2.0. See [LICENSE](LICENSE).
