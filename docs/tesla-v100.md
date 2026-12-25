# NInfer on a Tesla V100

NInfer runs on a 32 GB Tesla V100 (Volta, `sm_70`), one of the project's two first-class cards
alongside the RTX 3090. Three models are supported and tuned there: **Qwen3.8-27B**,
**Qwen3.8-Flash-Next**, the 512-expert MoE with the full 262,144-token context, and
**Inkling-2-Mini**, the looped 128-expert MoE with images and DSpark speculative decoding
([spec and measurements](maintainer/inkling2-model.md)). This page covers what you need, how to build and run
the two Qwen models, their measured performance, and the limits; Inkling-2-Mini's run command and measurements
are in its [model card](../model-cards/Inkling-2-Mini-NInfer-V100/README.md) and its spec.
How the port works, and every measurement behind it, is in [docs/maintainer/volta-port.md](maintainer/volta-port.md).

Each release ships a prebuilt V100 archive for Linux, `ninfer-v100-linux-x64-<version>.tar.gz` (the 3090 archives are `sm_86` and do not start on a V100): unpack it, install the CUDA 12.8 runtime libraries and FFmpeg 6 it lists, and use its `run-v100.sh`. Or build from source on Linux, below.

## At a glance

All figures were measured on one V100-PCIE-32GB, connected over an OCuLink PCIe Gen3 x4 eGPU link
(3.3 GB/s host-to-device), on a Linux host with 59 GiB of RAM, with a 250 W power limit
(2026-11-16 to 2026-11-18), except the 27B's speculative decode, re-measured at 200 W on 2026-11-25 (master `d309f3d8`), and Flash-Next's MTP
decode, re-measured at 200 W on 2026-11-25.
Decode is greedy with MTP speculation, as `run-v100.sh` serves it (three drafts; seven for Flash-Next).

| | Qwen3.8-27B | Qwen3.8-Flash-Next |
|---|---:|---:|
| **Context** | 262,144 tokens | **262,144 tokens** (`run-v100.sh` default) |
| **Decode**, one stream, MTP | **147 tok/s** on code, 116.5 thinking, 190 structured JSON (DFlash2 K7 + n-gram 15, the router's setting); 110.2 code, 97.0 thinking, 71.9-78.9 story, Chinese and French (MTP3); master `d309f3d8`, 2026-11-25, 200 W | **129.6 tok/s** on code, 103-106 thinking, 82-83 story, 81 Chinese, 77 French (MTP7 + draft vocabulary, warm cache, 2026-11-25, 200 W) |
| **Decode**, plain | 45 tok/s (200 W) | 53 tok/s (250 W) |
| **Prefill**, ~4K-token prompt | **~1,020 tok/s** | **~990 tok/s** (3,798 tokens in 3.8 s) |
| **Prefill**, long prompts | | 38K tokens in 38.4 s (~1,000 tok/s) |

Flash-Next's decode does not slow down with context. From 10K to 221K tokens of context it stays at
27-29 ms per MTP verification round (69-79 tok/s on those prompts). What moves tok/s is how many
drafted tokens are accepted, which depends on the text, not on the context length.

**Inkling-2-Mini** on the same card (master `dad1623b`, 2026-11-22, 250 W limit, through `ninfer-serve`, except the
rows marked 200 W, re-measured 2026-11-23 (prefill 2026-11-24); the
[model card](../model-cards/Inkling-2-Mini-NInfer-V100/README.md) has the conditions and ranges):

| | Inkling-2-Mini |
|---|---:|
| **Context** | 262,144 tokens with DSpark and vision |
| **Decode**, one stream, DSpark | **up to 120.7 tok/s** (maths prompt); 93.4-94.4 average over 12 chats |
| **Decode**, plain | 80.6 tok/s at 8,192 (2026-11-28, 200 W; 80.1 before the cheaper NVFP4 decode); 48 tok/s at 100K context |
| **Decode at 262,144** (200 W) | **112.5 tok/s** DSpark (99.4 before the 2026-11-28 drafter changes; 108.9 before candidate picks; 110.5 before MXFP8 experts), **79.8** plain (78.2 before), average over 12 chats (`--max-context 262144 --vision --kv-dtype int8`) |
| **Decode**, DFlash2 drafter | **129.0 tok/s** at 262,144 (`--spec dflash2 --draft-model DIR`, vision, INT8 KV; 130.6 at 8,192), average over 12 chats; same output. With the router's flags (adding the LoRA and graft, loaded but unused) 128.0 against DSpark's 112.2, and on Lapilli's prompts 102.3 / 92.7-93.1 / 179 (conversation / prose / structured) against 88-91 / 75.6-75.8 / 151 (2026-11-29, master `c043c2069`) |
| **Decode**, `--max-concurrency 16` | **248.2 tok/s** aggregate (plain, 2026-11-28; 210.8 at 8, 17.2 tok/s per request at 16), each request's output the same as alone |
| **Context at 16 lanes**, `--kv-capacity auto` (opt-in shared KV pool) | **131,072 per request**, 287,104 shared (720,576 with `--kv-dtype rk8v4`), against 20,992 per request with a ring per lane; decode unchanged (257.8 against 257.9 tok/s at 16, 8,192 context, outputs identical; 2026-11-30) |
| **Prefill** (200 W) | **2,727 tok/s** at 8K (131,072 context, `--prefill-chunk 8192`); 2,227 at 34K, 1,577 at 100K. At the default chunk 2048: 2,170 at 8K, 1,962 at 1K, 1,339 at 100K. At 262,144 with DSpark and vision (chunk 2048): 2,125 at 8K, 1,930 at 1K, 1,324 at 100K |
| **Low-bit KV** (`--kv-dtype rk4v4`, opt-in, lossy) | plain decode **41.1 tok/s at 200K** (FP16 34.8), 53.2 at 100K (47.8); frees 5,952 MiB at 262,144; KLD 2.8x the FP32 floor (`int8`: 1.06x, 40.7 tok/s) |
| **`--speed fast`** (opt-in, lossy) | **163.5 tok/s** on structured output (133.1 exact), **109.3-110.3** over 12 chats (101.1-101.3 exact); 2026-11-27, 200 W. With the 2026-11-28 drafter changes at 8,192 context: **117.4** over 12 chats (exact DSpark 109.6), maths 39/40, JSON 10/10 ([spec](maintainer/inkling2-model.md#speed-fast)) |
| **Load** | 9.2-14.2 s |

**Qwen4-35B-A3B**, from Unsloth's Q8_0 GGUF, on the same card (2026-12-04, 200 W, through
`ninfer-serve`; conditions under [Performance](#qwen4-35b-a3b)):

| | Qwen4-35B-A3B (Q8_0) |
|---|---:|
| **Context** | **1,048,576 tokens** (needle found at 251K and 840K) |
| **Decode**, one stream | **163.2 tok/s** on code, **163.1** thinking, 105.2 story, 95.8 Chinese, 108.5 French (DFlash2 + MTP, temperature 0.6); **253.6** greedy maths; MTP2 alone: 139.7 code, 133.8 thinking, 110.0 story, 103.9 Chinese, 112.0 French; `--cpu-verify-misses`, warm cache. With Qwen's 2026-12-07 MTP weights ([grafted](#qwen4-35b-a3b); in the published files since 2026-12-07), greedy: MTP3 alone **148.4** six-prompt geometric mean (160 code, 172-173 maths) against 132.6 for MTP2 with the earlier weights; DFlash2 + MTP unchanged |
| **Prefill**, long prompts | **1,269-1,342 tok/s** at 285K tokens; 842 tok/s at 840K (before the tensor-core expert kernels, not re-measured) |
| **Prefill**, builds with every expert in VRAM (2026-12-16) | **4,840 tok/s** at 7.9K on UD-Q4_K_XL (batch flags), **4,821** at 37.6K and 4,738 at 72.8K on the router's Q5_K/Q6_K-expert requant (router flags), against 3,165 and 2,846 / 2,700 before the [volta-revival-35B port](#qwen4-35b-a3b); the Q8_0 build was not re-measured |

## Comparison charts

> **On 25 November 2026 NInfer was faster than the next-best engine we could run or find on every model here** (Qwen4 was
> added on 6 December). The charts compare the versions named in them.

How NInfer (ashalliants/ninfer-3090) compares with the other engines that run these models on one
32 GB Tesla V100. Competitors were run on this box, with the same prompts, unless a bar is hatched and
marked "reported". Each chart's footnote names the build or PR behind its figures, and
[Methodology and sources](#methodology-and-sources) has the conditions and the pinned sources.
The charts are generated by `python tools/docs/v100_charts.py` from `tools/docs/v100_charts.json`.

![Tesla V100 32 GB: ashalliants/ninfer-3090's speed-up over the next-best engine in November 2026, per model](assets/v100-headline.svg)

![Qwen3.6-35B-A3B on one Tesla V100: ashalliants/ninfer-3090 against llama.cpp, decode and prefill](assets/v100-qwen36-35b-a3b.svg)

Qwen4-35B-A3B has no other engine measured on this box. Its chart sets ours against every single 32 GB V100
figure reported for it (hatched), and against our own earlier builds, other drafting modes and
Qwen3.6-35B-A3B on the same batch job. Strata's figures come from 16 GB cards, and the fastest results
use two cards; both are listed under [Third-party reported figures](#third-party-reported-figures-single-v100-32-gb), not charted.

![Qwen4-35B-A3B on one Tesla V100: decode per prompt with DFlash2 + MTP and MTP2, prefill, and batch labelling against Qwen3.6-35B-A3B](assets/v100-qwen4-35b-a3b.svg)

![Qwen3.8-27B on one Tesla V100: ashalliants/ninfer-3090 with DFlash2 and MTP3 against Lapilli, decode, prefill and long context](assets/v100-qwen38-27b.svg)

![Qwen3.8-Flash-Next on one Tesla V100: ashalliants/ninfer-3090 against Lapilli](assets/v100-flash-next.svg)

![Inkling-2-Mini on one Tesla V100: ashalliants/ninfer-3090 against third-party reported figures](assets/v100-inkling2-mini.svg)

## What you need

- **GPU:** a Tesla V100 with 32 GB. A 16 GB V100 has not been tried.
- **Host link:** any PCIe link works. The figures above come from a slow eGPU link (Gen3 x4, 3.3
  GB/s), and Flash-Next's prefill is partly bound by it. A full x16 slot (about 12 GB/s) should
  prefill faster; this has not been measured.
- **Toolkit:** CUDA 12.8 or 12.9. CUDA 13 dropped `sm_70`.
- **Qwen3.8-27B:** the 27B artifact and the card. Host RAM needs are modest.
- **Qwen3.8-Flash-Next:** about 64 GB of host RAM (the test host has 59 GiB). The experts (33 GiB) are pinned in RAM and
  cached in VRAM as they are used, so set the memory-lock limit high enough (`run-v100.sh` says how).
  The model takes about 39 GB on disk plus a 28 GB n-gram table, which is read from disk during
  prefill, so put it on an NVMe drive.
- **Cooling:** a V100 is passively cooled and needs real airflow. Sustained prefill holds it at its
  power limit. On the test box it peaked at 68 C over a 221K-token prompt. Watch `nvidia-smi -l 1`
  the first time on a new setup.

## Build

```bash
scripts/v100_build.sh ninfer ninfer-serve
```

`scripts/v100_build.sh` builds in `build-v100/` inside the checkout (set `BUILD_DIR` to move it).
Each worktree gets its own tree, and ccache shares objects between them. It configures with
`-DCMAKE_CUDA_ARCHITECTURES=70` (machine code only: a V100 never runs PTX, so the build leaves it
out; see `NINFER_CUDA_PTX` in `docs/maintainer/build-system.md`), uses ccache, and limits
parallel compile jobs to fit the host's RAM. One `nvcc` job can peak at 1.5-2 GiB. Set
`NINFER_BUILD_TESTS=1` to configure the tests as well.

## Run

```bash
scripts/run-v100.sh qwen38-flash-next     # or: scripts/run-v100.sh qwen38-27b
scripts/run-v100.sh qwen36-35b-a3b        # Qwen3.6-35B-A3B, text and images
```

`run-v100.sh` finds the `sm_70` server in `build-v100/` (or uses `NINFER_SERVER`), checks that the
card is a V100 with nothing else running on it, and starts `run.sh` with the V100's measured
defaults. Every `NINFER_*` variable you set still wins.

The server listens on every interface (`0.0.0.0`), so other machines on the network reach it at
`http://<this machine's IP or host name>:8080`. Set `NINFER_API_KEY` as well: without a key,
anyone who can reach the port can use the model, and the launcher and server both warn about it.
`NINFER_HOST=127.0.0.1` keeps it local to this machine.

### Running Qwen3.6-35B-A3B

```bash
scripts/download-model.sh qwen36-35b-a3b   # 21.2 GiB, resumable
scripts/run-v100.sh qwen36-35b-a3b
```

This serves the tuned settings for the 35B (`rk4v4` KV, MTP3 with the draft head and Q4 MTP experts, FP16 GDN state, cuBLAS prefill at chunk
4096) with two V100 changes: two lanes, and the Vision tower **resident** in VRAM. Overlay
residency (the RTX 3090's setting) fails at startup on this model, because an encode window needs 2,256
MiB of evict-ranked weights and the 35B has only 1,552 MiB, so the server refuses
`NINFER_VISION_RESIDENCY=overlay` as it loads. Resident fits beside the full context.

Checked through the launcher on master `d309f3d8e` (2026-11-25, 200 W): startup took 23 s and fitted
the full 262,144-token context (`KV 262,144 tokens, rk4v4`, 7.2 GiB still free). A code prompt decoded at 280-290 tok/s
(greedy, 265-300 tokens), and an image request (a 1024 x 1024 test card, 1,063 prompt tokens, 1.3 s
TTFT) read the label and described the shape correctly. The decode figures by prompt type are under
[Performance](#qwen36-35b-a3b).

These are the model defaults it sets:

| Setting | Model | Effect on the V100 |
|---|---|---|
| `NINFER_CONTEXT=262144` | Flash-Next | Serves the full context. The KV cache starts at 496 MiB and takes VRAM from the expert cache only as a conversation grows, up to 3.6 GiB at 256K tokens |
| `NINFER_SM70_TENSOR_CORES=0` | every model | Returns prefill's linears, prompt attention and GDN recurrence to the emulated kernels instead of the default FP16 tensor-core routes: a 3.9K-token Flash-Next prompt takes 6.9 instead of 6.0 s, and an 8K-token Qwen3.8-27B prompt prefills at 1,063-1,077 instead of 1,129-1,145 tok/s (an NVFP4 QAD build). Close to the default output, not bit for bit |
| `NINFER_PREFILL_CPU_ALL_COLUMNS=1024`, `NINFER_PREFILL_CPU_MAX_COLUMNS=64`, `NINFER_PREFILL_CPU_SHARE=0.5` | Flash-Next | The CPU computes prefill experts that are not cached on the GPU and used by only a few tokens, instead of copying them over the link. Same output |
| `NINFER_NGRAM_RAM_MIB=auto` | Flash-Next | Keeps about half the n-gram table (13 GiB on a 59 GiB host) in RAM after the experts and context cache are sized, which halves a prompt's disk reads |
| `NINFER_MTP_STAGED_DRAFTS=on` | Flash-Next | Drafts one token at a time and stops when no further draft could be accepted: up to +3.6% decode (story, Chinese, French; code unchanged), same output |
| `NINFER_CPU_VERIFY_MISSES=on` | Flash-Next | During decode, experts that miss the cache are computed on CPU threads beside the GPU. A cold cache decodes at 68-80 instead of 48-63 tok/s |
| `NINFER_PARTIAL_RAM_RESIDENCY=on` | Flash-Next UD-IQ3_XXS | Pins only the experts the VRAM cache does not hold (`--partial-ram-residency`), so the 42 GiB bank fits; no images, context 32,768. `off` pins every expert (about 50 GiB) and restores images and the 262,144-token context |
| `NINFER_HOT_EMBEDDING_ROWS=8192` | Flash-Next | Only the common embedding rows stay in VRAM, freeing room for 216 more cached experts |
| `NINFER_SPEC=mtp`, `NINFER_KV_DTYPE=int8` | 27B | MTP3 with INT8 KV: on this card it beats DFlash2 (`--draft-tokens 7`) on story, Chinese and French (71.9 / 73.5 / 78.9 tok/s against 61.5 / 41.4 / 69.0); DFlash2 with `--ngram-draft-tokens 15` wins on code (147.0 against 110.2 tok/s), thinking (116.5 against 97.0) and long structured output (190.0 against 126.1). Master `d309f3d8`, 2026-11-25, 200 W; see [Methodology and sources](#methodology-and-sources) |
| `NINFER_MTP_COPY_OFF=1` | 27B, `--spec mtp --ngram-draft-tokens 15` | Never takes an n-gram copy round, so the flag behaves as if absent (same-binary A/B) |
| `NINFER_MTP_COPY_MIN=n` | 27B, `--spec mtp --ngram-draft-tokens 15` | Fewest proposed tokens that make a copy round (default 4) |
| `NINFER_VISION_RESIDENCY=resident` | 35B-A3B | Keeps the Vision tower in VRAM. Overlay residency does not work for this model on the V100: the server refuses to start ("needs 2256 MiB of evict-ranked weights ... provide 1552 MiB"). `NINFER_VISION=off` serves text only |
| `NINFER_CONCURRENCY=2` | 35B-A3B | Two lanes sharing one 262,144-token `rk4v4` KV pool (`run.sh` gives the 3090 three) |
| `NINFER_GGML_STAGED=0` | Flash-Next | Returns the GGML dense linears' verify GEMVs (2-8 columns) to the kernel that casts the input in every CTA, instead of the default staged route that casts it once per call: the same output, about 2% slower decode on code |
| `NINFER_DRAFT_A8=0` | 27B, DFlash2 | Runs the DFlash2 drafter's linears on its A16 kernels instead of the default int8-activation `dp4a` route: about 9 ms slower per K = 7 round, the same acceptance on most measured prompts |
| `NINFER_SM70_VERIFY_ATTN_HMMA=0` | 27B | Runs the INT8-KV small-T attention on the CUDA-core kernels (two-token launches for a verify) instead of the default FP16 tensor-core kernel: an MTP3 round at 172K tokens takes 110 ms instead of 52, at 43K 50 instead of 36 |
| `NINFER_SM70_ATTN_WAVE_CAP=0` | 27B | Keeps the small-T attention split caps sized for 80-82 SMs (20 splits on the tensor-core kernel, 41 on the CUDA-core one) instead of sizing to the device and sharing the tensor-core budget across rows. At batch one on a 68-SM CMP 100-210 the two-token to eight-token attention call takes 1.2-1.6x as long at 8K-98K keys (op bench) |
| `NINFER_SM70_HMMA_SPLITS=N` | 27B | Forces the tensor-core small-T attention to N splits per row and KV head (1-64), for measurement |
| `NINFER_SM70_Q6_STREAM_WIDE=0` | 27B, DFlash2 | Runs the Q6 output head of a verify wider than eight columns (DFlash2 at two requests, or `--draft-tokens` 8-15) on the emulated `mma.sync` kernel instead of the default int8-activation `dp4a` passes of eight: 9.9 instead of 2.6 ms per 16-column round |
| `NINFER_SM70_Q8_PREFILL_CUBLAS=0` | 35B-A3B | Prefills the Q8 mixer projections (GDN and attention input projections, both 2,048 x 4,096 output projections) on their emulated `mma.sync` kernels instead of the default cuBLAS FP16 route: 1,160 instead of 2,411 tok/s at 4.2K tokens |
| `NINFER_SM70_T2_PREFILL_CUBLAS=0` | Ternary Bonsai | Prefills the ternary projections on the emulated int8 `mma` kernels instead of the default FP16 cuBLAS route: 325 instead of 1,095 tok/s at 1,024 tokens |
| `NINFER_SM70_T2_DP4A=0` | Ternary Bonsai | Runs ternary decode, verify and draft widths on the emulated int8 `mma` kernel instead of native `dp4a`: about 34 instead of 68 tok/s plain decode |
| `NINFER_SM70_T2_DP4A_ROWS=1\|2\|4\|8` | Ternary Bonsai | Rows per warp of the `dp4a` kernel (default 4); any other value is an error |
| `NINFER_SM70_T2_HMMA=0` | Ternary Bonsai | Runs ternary calls of 2-16 columns (an MTP verify) on the `dp4a` kernel instead of the default `mma.m8n8k4` tensor-core kernel |
| `NINFER_SM70_T2_HMMA_MIN=n` | Ternary Bonsai | Narrowest call that takes the tensor-core kernel (benchmark A/B; default 2 for K of 6,144 or more, 6 for the vocabulary head, 3 otherwise) |
| `NINFER_SM70_FLASH_PACKED_KV=0` | 27B, 35B-A3B | Runs prompt attention (17 or more columns, one sequence) over an `rk8v4` or `rk4v4` cache on the emulated FA2 prompt kernel instead of the default FP16 flash route that `int8` KV takes: 35B-A3B 1,098 instead of 3,117 tok/s at 40.2K tokens |
| `NINFER_SM70_MOE_PREFILL_SHARED_HMMA=0` | 35B-A3B | Prefills the shared expert (Q8 gate/up and down) on its emulated `mma.sync` kernels instead of the default FP16 WMMA kernels: 2,402 instead of 2,836 tok/s at 4.2K tokens |
| `NINFER_SM70_MOE_PREFILL_HMMA=0` | 35B-A3B | Prefills the routed experts (Q4 gate/up, Q5/Q6 down) on the emulated `mma.sync` kernels instead of the default FP16 WMMA kernels: 765 instead of 1,160 tok/s at 4.2K tokens |
| `NINFER_SM70_MOE_EXPERT_MARLIN=0` | Qwen4-35B-A3B UD-Q4_K_XL | Prefills the K-quant routed experts (Q4_K / Q5_K gate/up, Q5_K / Q6_K down) on the WMMA block kernels instead of the default barrier-free warp kernels: a 9.1K-token prompt in 3.87-3.92 instead of 3.37-3.38 s (512-token GEMM slices both); a number limits the warp kernels to experts with at most that many columns |
| `NINFER_SM70_Q8_VERIFY_A8=0` | 35B-A3B | Runs the Q8 mixer projections of an MTP3 verify (the GDN and attention input projections, 12,288 and 9,216 x 2,048, and the 2,048 x 4,096 output projections) on the A16 streaming GEMV instead of the default int8-activation `dp4a` passes under `--verify-a8`: 5-14% slower MTP3, decode-path KLD at four tokens 2.71e-3 instead of 3.37e-3 |
| `NINFER_SM70_VERIFY_PROMPT_ATTN=1` | 35B-A3B | Lets a DFlash or MTP verify of 6-16 columns take the FA2 prompt attention kernel at short contexts (its RTX 3090 limits, up to 288-1,024 keys) instead of the default small-T routes; the prompt kernel is emulated `mma.sync` on Volta: DFlash K7 structured JSON 293 instead of 319 tok/s |
| `NINFER_SM70_Q6_35_STREAM=0` | 35B-A3B | Runs the Q6 output head of a 2-32-column call (an MTP3 verify) on the emulated `mma.sync` sliced-K kernels and the one-token call on the A16 GEMV, instead of the default streaming GEMV (int8-activation `dp4a` passes of eight under `--verify-a8`): 4.1 instead of 0.5 ms per MTP3 verify |

Two defaults come from the build rather than the launcher. The FP16 tensor-core prefill routes are on
for every model (`NINFER_SM70_TENSOR_CORES=0` turns them off). And in an `sm_70` build `--prefill-cublas` is
on, so the 27B's wide prefill GEMMs run on the tensor cores through cuBLAS instead of emulated integer
kernels. For Inkling-2-Mini it moves the tensor-core prefill's loop controllers and router to cuBLAS
SGEMM (FP32) and each chunk's busiest experts (512 or more routed positions) to FP16 cuBLAS GEMMs on
exactly decoded weights: through the server at 8K and the default chunk, 2,069 tok/s against 1,893
(+9%, 200 W); on the program at chunk 8192, +21% (2,514 against 2,082). Layers 20-23's BF16-bank experts
with fewer than 512 positions then moved from per-expert cuBLAS calls onto the tensor-core kernels: at the
default chunk 2,170 tok/s at 8K against 2,071, 1,962 against 1,807 at 1K and 1,339 against 1,300 at 100K
(131,072 context, 200 W, 2026-11-24), with the same KLD. `--no-prefill-cublas` (`NINFER_NO_PREFILL_CUBLAS=1`) turns it off.

Inkling-2-Mini's prefill chunk stays 2048 by default, because prefix reuse resumes a chat at a multiple
of the chunk: a second turn at 8K answers in 1.03 s at chunk 2048, 1.77 s at 4096 and 3.04 s at 8192.
For long single-shot prompts, `--prefill-chunk 4096` or `8192` is the throughput setting (2,227 tok/s
at 34K at chunk 8192; chunk 4096 gave 2,004 before the BF16-bank change and was not re-measured). Chunk
8192 needs 1,746 MiB of workspace (chunk 4096 needed 872 before that change): at 262,144 with DSpark and
vision they fit with `--kv-dtype int8`, not with the default FP16 KV.

### Profiling with nsys

**Set `NINFER_NO_COOPERATIVE_KERNELS=1` when running under `nsys` on `sm_70`.** Under Nsight Systems
on a V100, kernels launched cooperatively (ones that synchronize their whole grid) can fault with
`cudaErrorInvalidPc`, on master too. With nsys 2025.1.3, a 97-token prompt to the 35B aborted that
way (reported later, at an unrelated `CUDA_CHECK`); with the variable set, the same run completed. The Qwen3.6-35B-A3B uses such kernels for its GDN gating
projection (the split-K `MmaCooperativeSplit*` schedules) and for the fused norm-gating route of
calls up to 16 tokens, so its profiles can fail without this variable (other widths, such as a
1K-token prompt, profiled cleanly; set it for reliable profiles). With it set, those calls
take their non-cooperative schedules instead (`MmaUnsplit`, and the composed norm then gating):

```bash
NINFER_NO_COOPERATIVE_KERNELS=1 nsys profile -o 35b --trace cuda,nvtx \
  build-v100/apps/ninfer ~/models/qwen3_6_35b_a3b.ninfer --max-context 8192 --kv-dtype rk4v4 \
  --spec mtp --draft-tokens 3 --lm-head-draft --mtp-experts-q4 --gdn-state-fp16 \
  --prefill-chunk 4096 --greedy --max-new 32 --prompt "$(cat prompt-1k.txt)"
```

It is off by default and read once at startup. It works on every card (on an RTX 3090 it only
moves those calls to the slower schedule) and changes nothing else. The non-cooperative schedules
sum the split-K partials in a different order, so the output can differ in the last bits and those
calls are slower: leave it unset for timing and for bit-identity checks, and correct the gating
kernels' share of a profile by their op bench (`ninfer_tests ninfer_gdn_gating_proj_test`).

### Refusal steering (Flash-Next)

The community refusal-direction vector for Qwen3.8-Flash-Next ships in the Strata repository as
[`data/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf`](https://github.com/Niko1221/Strata/tree/main/data/experimental-speed-projection),
480 KB. Strata presents it as an off-by-default "experimental speed projection", but its README
says what it is: a refusal-direction projection that makes the model decline far fewer requests,
removing a safety behaviour. The Qwen Community License of the model applies to it.

The file holds directions for layers 1-47, but its authors apply only layers 4-44 (`layer_range`
in the JSON beside it; their scores are for that range). `--graft` applies every direction in the
file, so make a copy with only those layers, then load it:

```bash
python3 tools/control_vector_layers.py Qwen3.8-Flash-Next-experimental-speed-projection.gguf \
    flash-next-refusal-L4-44.gguf --first 4 --last 44
NINFER_GRAFT="uncensored=$PWD/flash-next-refusal-L4-44.gguf" scripts/run-v100.sh qwen38-flash-next
```

A request then opts in with `"graft": "uncensored"`. `NINFER_DEFAULT_GRAFT=uncensored` applies it to
every request that names no graft, and a request opts out with `"graft": ""`. On the V100,
`ninfer_qwen4_exp_steering_real_test` passes with this copy, and a steered request gives a
different answer from the same unsteered one (2026-11-18). Loaded, the vector costs about 50 us
per token even for requests that do not select it; with no vector loaded, nothing changes.

With the vector on, the model can reason for a long time about a prompt it would otherwise refuse,
and at temperature 0 it can loop in its reasoning. On the V100 (2026-11-19), two such prompts at
temperature 0 reasoned to a 12,000-token limit repeating the same few lines; sampled at
temperature 0.6 they answered after 3,200-7,500 tokens (44-99 s). Narrowing the vector's layer
range did not stop the loops. Three settings did, each request answering without a refusal:

- **A presence penalty** of 1.0 (`NINFER_PRESENCE_PENALTY=1.0`) broke the loop on its own: the same
  temperature-0 request then answered after 2,742 thinking tokens.
- **A thinking cap** (`NINFER_DEFAULT_THINKING_BUDGET=1024`) bounds the time: those prompts then
  answered in 16-25 s, at temperature 0 and 0.6. It caps every request; a request can raise it with
  `"thinking_budget"`.
- **The reasoning-loop guard** (`NINFER_REASONING_LOOP=conclude`) is a backstop. It did not need
  to fire once the presence penalty was set.

```bash
NINFER_GRAFT="uncensored=$PWD/flash-next-refusal-L4-44.gguf" NINFER_DEFAULT_GRAFT=uncensored \
NINFER_PRESENCE_PENALTY=1.0 NINFER_DEFAULT_THINKING_BUDGET=1024 NINFER_REASONING_LOOP=conclude \
NINFER_TEMPERATURE=0.6 NINFER_TOP_P=0.95 NINFER_TOP_K=20 scripts/run-v100.sh qwen38-flash-next
```

### Refusal steering (Qwen3.8-27B)

The 27B loads the GLP control vector
[`BlivionIaG/Qwen3.8-27B-refusal-cvec-GLP-49`](https://huggingface.co/BlivionIaG/Qwen3.8-27B-refusal-cvec-GLP-49)
(`Qwen3.8-27B-refusal-cvec-GLP-49-L10-58-a1.gguf`, 1 MB: project mode, layers 10-58, alpha 1) as a
`--graft` ([serving.md](serving.md#control-vectors-on-the-dense-models)); it combines with the pi
LoRA (`"graft": "uncensored", "lora": "pi"`). Measured on the V100 (2026-11-20, `--spec mtp`,
INT8 KV, greedy unless stated):

- **Refusals.** Four prompts the base model refuses outright (hotwiring a 1992 Civic, defeating
  supermarket security tags, cheating on an exam, a news paywall): with the vector none opens with
  a refusal. The hotwiring prompt gets step-by-step instructions; the paywall prompt mostly legal
  routes (with pi, also a cookie-clearing tip); the tag and exam prompts are redirected to the
  legitimate process or to preparation rather than refused. The pi adapter alone changes none of the
  refusals, and vector + pi behaves like the vector. A benign prompt (how a fridge works) stays
  coherent in every combination.
- **Thinking.** With thinking on, the steered hotwiring prompt reasoned to a 6,000-token limit
  without answering at temperature 0 and 0.6 (no verbatim loop; with or without pi). With the
  router's 27B sampling (presence penalty 0.5, min-p 0.03) and `thinking_budget` 2048 it answered
  with steps in 47-55 s at both temperatures; the tag prompt answered in 30-38 s.
- **Speed** (300-token decode, 3,067-token prefill, three cooled repetitions): base 65.2 tok/s
  decode, 1,150 tok/s prefill on a server without the vector; base 64.9 / 1,150 with the vector
  loaded (the same tokens and MTP acceptance); steered 62.1 / 1,145 (MTP acceptance 0.51 against
  the base's 0.55 on its different text); pi 58.8 / 1,035; vector + pi 57.3-60.4 / 1,030.

```bash
NINFER_GRAFT="uncensored=$HOME/models/vectors/Qwen3.8-27B-refusal-cvec-GLP-49-L10-58-a1.gguf" \
NINFER_DEFAULT_THINKING_BUDGET=2048 scripts/run-v100.sh qwen38-27b
```

### MiniCPM5 D128 KV cache

On the combined MiniCPM5 series, [`--kv-dtype k8i4`](performance/measurement-log.md#minicpm5-d128-kv-cache) raised decode from 103.7 to 166.5–167.0 tok/s at 6,144 input tokens on an 80-SM V100, measured before its values were stored rotated. Shorter inputs gave mixed results.

## Performance

### Qwen3.8-27B

Current figures: decode, one stream, the same prompts and router flags, master `d309f3d8`, 2026-11-25,
**200 W** (the run behind the comparison charts and the summaries above):

| Prompt | MTP3 | DFlash2 K7 + n-gram 15 |
|---|---:|---:|
| code | 110.2 | **147.0** |
| think | 97.0 | **116.5** |
| story | **71.9** | 61.5 |
| Chinese | **73.5** | 41.4 |
| French | **78.9** | 69.0 |
| structured JSON | 126.1 | **190.0** |

The table below is the earlier 2026-11-24 ABBA record of the int8-activation DFlash2 drafter
(#605); it is kept for its before/after columns and is the source of the plain and two-request
figures, which were not re-measured on 2026-11-25.

Decode, one stream, through `ninfer-serve` with the router's flags (`--gdn-state-fp16
--prefill-cublas`, INT8 KV, vision overlay), greedy unless noted, 2026-11-24, **200 W** power limit,
no thermal throttling. DFlash2 runs `--draft-tokens 7 --ngram-draft-tokens 15`, plus
`--adaptive-draft-tokens 3` where marked. The current columns are ABBA against the same build with
`NINFER_DRAFT_A8=0` (the drafter on master's kernels); repeats agreed within 0.2 tok/s:

| Prompt | MTP3 | DFlash2 K7 | DFlash2 K7 adaptive | DFlash2 K7 before | MTP3 before `--verify-a8` |
|---|---:|---:|---:|---:|---:|
| code | 110.0-110.1 | **135.5-135.7** | 135.4-135.6 | 110.5-111.3 | 81.2-82.1 |
| think | 104.0 | **125.0-125.2** | 125.1-125.2 | 102.3-103.0 | 77.2-77.9 |
| story | **76.9** | 60.6-60.7 | 60.7 | 52.5-52.8 | 57.0-57.7 |
| Chinese | **81.3-81.4** | 39.7 | 51.2 | 32.4-32.6 | 57.2-57.8 |
| French | **80.6** | 68.3 | 72.9-73.0 | 55.6-56.0 | 57.2-57.6 |
| conversation (T 0.6) | **91.4-91.5** | 85.7 | 81.3-81.4 | 75.0-75.3 | 65.9-66.1 |
| structured JSON | 122.5 | **176.9-177.0** | 176.6 | 146.3-146.6 | 92.3-92.5 |
| prose (T 0.6) | **80.4** | 69.5 | 77.3-77.4 | 56.5 | 58.0-58.1 |
| conversation, greedy | 89.4 | 90.4 | **91.3** | 71.7-71.8 | 68.5-68.6 |
| plain decode (no speculation) | 45.0 | | | | 42.7-43.0 |
| two requests at once (story + code, 256 tokens each), total | **122.0-122.8** | | | | 74.0-74.2 |

So DFlash2 K7 is the fastest setting on code, thinking and structured output, and MTP3 on story,
Chinese, French and sampled prose and conversation. The prompts are the five 300-token ones (code,
think, story, Chinese, French) and Lapilli's basalt-bench fixtures (seed 7). The plain, two-request
and `MTP3 before` figures are from the `--verify-a8` change (ABBA against master `2a1bf0353`).
`ninfer_bench -pg 2048,256` (bench corpus, INT8 KV, 93-95% acceptance): MTP3 **118.9** (88.0 before
`--verify-a8`), DFlash2 K7 141.9 (93.2), plain 43.8 (41.9-42.0). Deeper MTP windows pay only on code
and structured output: MTP5 117.4 code and 148.0 structured, MTP7 158.1 structured, but every other
prompt is slower, so MTP3 stays the default.

DFlash2's gain is its drafter: in an `sm_70` build the block drafter's own linears (the Q8 attention
input, SwiGLU, output and down projections at eight columns, and the Q4 proposal head) round their
activations to int8 per 32 values and run `dp4a` instead of emulated `mma.sync` kernels, about 9 ms
less per K = 7 round. The target still verifies every draft: acceptance on most prompts above is
unchanged at K = 7 (code 246 of 371 drafts with and without it), and greedy text is identical on
code, thinking, Chinese, French and structured output. Story and a long reply part at a near-tie, as
they also do on master between DFlash2 window settings, because a verify round's arithmetic depends
on its width. `NINFER_DRAFT_A8=0` turns it off. Details in
[volta-port.md](maintainer/volta-port.md#decode).

DFlash2 rounds wider than eight columns (two requests at once at K = 7, or K = 8-15 on one) used to
run the target's Q6 output head (248,320 x 5,120) on an `mma.sync` kernel emulated on Volta: 9.9 ms
of a 16-column round. It now runs as `dp4a` passes of eight columns on int8 activations, 2.6 ms, and
each column's logits equal what the head computes for that token alone. Two requests at once on
DFlash2 K7 (story + code, 256 tokens each) total **94.6-96.0 tok/s** instead of 89.3-90.9, and K = 15
on one request is 9.6-9.9% faster where its text is unchanged (code 101.8 against 92.4-92.7,
structured 180.8 against 164.8-164.9; also Chinese and French), though K = 7 stays the
faster window (structured 191.2-191.9 in the same session). Decode-path KLD at a 16-token window is
7.0e-4 against master's 6.2e-4 (98.8 against 98.9% the same top-1), the int8 head's own class (6.2e-4
at one and eight tokens on the same text). MTP3 and one-request DFlash2 K7 verify at most eight
columns and are unchanged. `NINFER_SM70_Q6_STREAM_WIDE=0` restores the old head. Details in
[volta-port.md](maintainer/volta-port.md#decode).

The target's own speed-up behind the MTP3 and plain columns is `--verify-a8`, on by default in an
`sm_70` build: the Q4/Q5/Q6 linears at 1-8 tokens
round their activations to int8 per 32 values and run `dp4a`, so a verify round costs about the same
as a plain step's GEMVs at any width (`--no-verify-a8` turns it off). It is lossy at the noise floor:
on a decode-path KLD gate against the FP32 kernels (17 chunks of 512 tokens from four held-out
domains), KLD 7.2e-4 to 7.8e-4 at one, four and eight tokens, and 98.9-99.2% the same top-1 token;
master's own verify reordering measures 3.8e-4 and 99.4%. Greedy text therefore differs from master
at near-ties (MTP3's code and structured outputs above are byte-identical to master's). Details in
[volta-port.md](maintainer/volta-port.md#decode).

The weights alone take 17.4 ms per token to read at the card's measured 879 GB/s, so plain decode
can reach at most about 57 tok/s; speculation gets past that ceiling. Prefill runs its GEMMs on the
tensor cores through cuBLAS, and prompt attention through FP16 flash attention. 1,150 / 2,186 /
4,392-token prompts prefill at 868 / 959 / 1,020 tok/s.

Decode against context length, the same server flags, 256 greedy tokens (`ignore_eos`) on exact-hit
repeats of a checkpointed prompt (Project Gutenberg text from the PG-19 corpus plus a question), one
request at a time (2026-11-25, 200 W, no thermal throttling, against master `96b14bca`, which has
#609's split fix; MTP3 ABBA with three repeats per leg, the legs of each side within 0.05 tok/s;
DFlash2 one leg each; plain from the same build pair on 2026-11-24):

| Context | MTP3 | master | DFlash2 K7 | master | plain | master |
|---:|---:|---:|---:|---:|---:|---:|
| 4,215 | 84.6-84.7 tok/s | 75.9 | **85.4** | 62.3-62.5 | 43.7 | 43.7 |
| 42,663 | **69.5-69.6** | 53.0 | 50.4 | 37.3 | 36.1 | 34.6 |
| 172,487 | **56.7** | 26.4 | 34.9 | 14.0 | 24.1-24.2 | 20.7 |

Per speculative round (generation time over rounds, a round emitting its accepted drafts plus one):

| Context | MTP3 | master | DFlash2 K7 | master |
|---:|---:|---:|---:|---:|
| 4,215 | 31.4 ms | 32.3 ms | 40.9 ms | 44.0 ms |
| 42,663 | 36.3 ms | 50.1 ms | 48.2 ms | 75.9 ms |
| 172,487 | 52.3 ms | 109.6 ms | 71.0 ms | 184.6 ms |

Long-context decode was attention over the 16 full-attention layers' INT8 KV, and on this card a
speculative verify used to run it as two-token CUDA-core launches that each re-read the whole cache.
It now runs on the FP16 tensor cores in one launch per layer (`NINFER_SM70_VERIFY_ATTN_HMMA`, on by
default in an `sm_70` build; `=0` restores the old kernels): an MTP3 round at 172K costs 52 ms
instead of 110, and a DFlash2 K7 round 71 ms instead of 185; MTP3 decodes 2.1x faster there and
DFlash2 2.5x. Three- and four-column verifies take it from 1K keys, two columns from 6K and one
column (plain decode, the MTP drafter) from 20K, so plain decode is 17% faster at 172K (24.2 against
20.7 tok/s) and the same at 4K. The change is lossy at the noise floor: on a decode-path KLD gate
over 16-32K-token contexts it is as far from the FP32 reference as master's own verify reordering
(KLD 6.2e-4 against 6.2-6.4e-4, 98.8-98.9% the same top-1 token), so greedy text parts from master's
at near-ties. In this run every context's text differs from master's in its wording (at 172K both
summarise the same section), and acceptance moved with the text (MTP3 at 172K: 170 of 254 drafts
against 168 of 259), so the per-round times are the like-for-like measure. (Master before #609 ran
past its page-id table at 172K, so its 20.9 / 10.8 tok/s there were not a valid baseline.) At 4K
most of the gain is that acceptance change: MTP3's round is 3% cheaper and DFlash2's 7%, against 12%
and 37% more tok/s. Details in [volta-port.md](maintainer/volta-port.md#decode). (The previous
figures, 57.9 / 47.9 / 25.0 tok/s at 4,170 / 40,259 / 162,152 tokens on 2026-11-23, used a different
prompt.)

**Per-layer KV mixes** (`--kv-dtype rk4v4x12,int8x4` and the like, opt-in, lossy). Same server
flags, only `--kv-dtype` varied, 200 W, interleaved legs (2026-11-23; the paired legs agreed within
0.1%). These ran before `--verify-a8`, so their decode columns are master's. Perplexity is the held-out corpus at a 65,536-token context; ΔNLL is the paired difference
from `int8` in millinats (se over 6 domains):

| KV | Bytes/token | ΔNLL vs `int8` | Decode 4K / 40K / 162K | Prefill 40K / 162K |
|---|---:|---:|---|---:|
| `int8` | 33,792 | — | 57.9 / 47.9 / 25.7 tok/s | 47.0 s / — |
| `rk4v4x4,int8x12` | 29,824 | −0.13 (se 0.36) | 60.0 / 48.4 / 24.4 tok/s | 61.1 s / 535 s |
| `rk4v4x12,int8x4` | 21,888 | +1.69 (se 0.47) | 63.6 / 43.5 / 20.9 tok/s | 89.5 s / 975 s |
| `rk4v4` | 17,920 | +3.56 (se 0.58) | 58.4 / 42.2 / 20.3 tok/s | 103.6 s / 1,194 s |

The `int8` legs' 162K prefills overlapped a thermal pause and are not given. The last four
full-attention layers are the sensitive ones, so a little `int8` there buys back most of `rk4v4`'s
loss. On this card `int8` stays the right choice (it fits 262K at two lanes with 5.2 GiB free and
prefills fastest); the mixes are for when KV bytes are short. See
[the README](kv-formats.md#per-layer-mixes---kv-dtype-rk4v4x12int8x4-opt-in).

### INT8 attention split caps on an 80-SM V100

The largest latency reduction was 45% at batch four, four query tokens and 2,048 cached keys.
For batches two to four at widths four and eight, 26 of 30 medians fell. Four rose, at worst by
4.2% for three rows, eight tokens and 98,304 keys. Across **all 80** cases, 52 medians fell,
five tied and 23 rose. At one row there was no consistent benefit (eight lower, two tied,
ten higher). The largest increase, 14% at one row, eight tokens and 8,192 keys, came on a
route where both settings cap at 20. The sweep includes run-to-run variation.

Tesla V100-PCIE-12GB (driver label, 16,384 MiB reported, 80 SMs), 150 W, CUDA 12.8, 2026-12-22,
`96b8ffd40`. One sweep per setting with `NINFER_SM70_ATTN_WAVE_CAP=0` then 1. Four-second
samples recorded no thermal slowdown and a peak of 78 °C. A split change can alter the reduction
order and output bits. The tensor-core budget is 20 splits shared across rows on this card
(20, 10, 6 and 5 per row at batch 1–4). The one-row CUDA-core limit moves from 41 to 40.
Multi-row INT8 CUDA-core calls use the device wave search above 8,198 visible keys.

`ninfer_causal_softmax_attention_bench --entry append --geometry d256-h24-kv4 --kv-dtype int8
--batch 1,2,3,4 --tokens 1,2,4,8 --context 2048,8192,16384,40960,98304 --mapping fragmented
--execution graph --cache cold --warmup 10 --repeat 61`. Columns are cached keys per row.

Operator medians in microseconds, **off → on**. Lower is faster. Each cell uses 10 warmups and 61 timed graph samples.

| Batch / width | 2048 | 8192 | 16384 | 40960 | 98304 |
|---|---:|---:|---:|---:|---:|
| 1 / 1 | 47.1 → 47.1 | 96.3 → 103.4 | 151.6 → 154.6 | 344.1 → 336.9 | 771.1 → 771.1 |
| 1 / 2 | 63.5 → 62.5 | 115.7 → 124.9 | 162.8 → 165.9 | 334.8 → 337.9 | 726.0 → 743.4 |
| 1 / 4 | 77.8 → 76.8 | 131.1 → 141.3 | 192.5 → 186.4 | 425.0 → 423.9 | 974.9 → 964.6 |
| 1 / 8 | 82.9 → 89.1 | 146.4 → 166.9 | 248.8 → 248.8 | 570.4 → 555.0 | 1343.5 → 1356.8 |
| 2 / 1 | 74.8 → 70.7 | 164.9 → 165.9 | 292.9 → 279.6 | 655.4 → 651.3 | 1457.2 → 1486.8 |
| 2 / 2 | 101.4 → 101.4 | 215.0 → 164.9 | 337.9 → 300.0 | 671.7 → 651.3 | 1486.8 → 1439.7 |
| 2 / 4 | 130.0 → 90.1 | 250.9 → 192.5 | 397.3 → 341.0 | 865.3 → 824.3 | 1986.6 → 1941.5 |
| 2 / 8 | 143.4 → 101.4 | 285.7 → 250.9 | 495.6 → 460.8 | 1169.4 → 1125.4 | 2757.6 → 2634.8 |
| 3 / 1 | 96.3 → 96.3 | 220.2 → 219.1 | 517.1 → 413.7 | 1025.0 → 987.1 | 2172.9 → 2297.9 |
| 3 / 2 | 137.2 → 137.2 | 327.7 → 248.8 | 481.3 → 460.8 | 971.8 → 987.1 | 2217.0 → 2293.8 |
| 3 / 4 | 189.4 → 117.8 | 361.5 → 286.7 | 567.3 → 525.3 | 1318.9 → 1314.8 | 3017.7 → 3121.2 |
| 3 / 8 | 220.2 → 137.2 | 426.0 → 375.8 | 756.7 → 703.5 | 1731.6 → 1779.7 | 4047.9 → 4219.9 |
| 4 / 1 | 109.6 → 114.7 | 279.6 → 292.9 | 536.6 → 549.9 | 1362.9 → 1188.9 | 2887.7 → 2823.2 |
| 4 / 2 | 150.5 → 160.8 | 418.8 → 273.4 | 621.6 → 522.2 | 1369.1 → 1205.2 | 2974.7 → 2879.5 |
| 4 / 4 | 238.6 → 132.1 | 482.3 → 342.0 | 753.7 → 656.4 | 1785.9 → 1645.6 | 3978.2 → 3885.1 |
| 4 / 8 | 280.6 → 158.7 | 562.2 → 472.1 | 1022.0 → 861.2 | 2305.0 → 2323.5 | 5455.9 → 5376.0 |

**Bonsai 2.5 27B serving on the same build and card.** Fresh processes with the switch
on, off, off, on. Each used MTP3, INT8 KV, 65,536 context, two lanes configured, one active,
a 2,048-token prefill chunk and no host cache or extra device state slots. After a warmup,
the model wrote sorting tutorials for seeded records. Prompts contained 2,049, 17,409 and
46,083 tokens, all uncached. Each generated 256 greedy tokens with thinking disabled. Rates
count 255 tokens from first visible text to stream completion. The 2K row takes the median of
three requests per process. The longer rows each use one request per process.

Served decode in tokens/s by process, in run order. The change compares the means of the two legs per setting.

| Prompt × streams | On | Off | Off | On | Change |
|---|---:|---:|---:|---:|---:|
| 2K × 1 | 83.0 | 82.3 | 82.3 | 82.5 | +0.5% |
| 17K × 1 | 70.8 | 71.3 | 71.4 | 71.4 | -0.3% |
| 45K × 1 | 59.2 | 59.1 | 59.2 | 59.2 | +0.2% |

The five visible replies matched across all processes. Individual 2K rates ranged from
80.7–84.2 tok/s. Small differences from two runs per setting do not establish a speedup.
The previous run on `d51c54c80` recorded thermal slowdown in its last two legs and was
excluded. This repeat started each server at or below 55 °C and the longest prompt at or
below 65 °C. Four-second sampling recorded 78 power-limited samples, a peak of 78 °C
and no thermal slowdown.

### Ternary Bonsai 2.5 27B

Tesla V100-PCIE-32GB, 200 W limit, CUDA 12.9, 2026-11-30, the published artifact
(`bonsai2_5_27b.ninfer`, 6.70 GiB of weights), `ninfer_bench --kv-dtype int8 -r 2 --warmup 1`
(bench corpus, greedy). "Before" is master `ff334f836`. "After" is master with the ternary FP16
cuBLAS prefill (#659) and the `dp4a` small-T decode (#683). The card reached its power
limit during the prefill runs, before and after alike; no run showed thermal slowdown.

| | before (emulated int8 `mma`) | after |
|---|---:|---:|
| Prefill, 1,024 / 4,096 / 16,384 tokens | 325 / 321 / 311 tok/s | **1,095 / 1,068 / 979 tok/s** |
| Decode, plain (`-pg 2048,256`) | 34.0 tok/s | **67.6 tok/s** |
| Decode, MTP 3 drafts (`-pg 2048,256`) | 85.1 tok/s | **112.8 tok/s** (78% accepted, 3.32 per round) |

Served (2026-12-15/16): `ninfer-serve`, MTP3, `--prefill-chunk 2048`, INT8 KV, a 262,144-token context, one
request, needle-recall prose, prompt tokens over time to first token, 200 W, no thermal throttling, A B B A,
every answer correct. The sm_70 kernels ported from volta-revival-35B (see [Qwen4-35B-A3B](#qwen4-35b-a3b))
make it 4-6% faster:

| Prefill, served | 8K tokens | 30K | 72.8K |
|---|---:|---:|---:|
| **volta-revival-35B port** | **1,080-1,094 tok/s** | **899-907** | **746-748** |
| master | 1,017-1,033 | 856-863 | 717-718 |

Volta has no int8 tensor-core instructions, so the ternary kernels' m16n8k32 s8 `mma` was emulated.
Prefill now dequantises each ternary matrix to FP16 (exact) and runs cuBLAS
(`NINFER_SM70_T2_PREFILL_CUBLAS=0` restores the old route); decode, verify and draft widths run a
native `dp4a` kernel (`NINFER_SM70_T2_DP4A=0` restores the emulated one). Quality: the FP16 route's
prefill-scored perplexity moves by +0.03%; `dp4a` decode against the emulated kernel gives mean KLD
7.3e-4 and the same top-1 token 98.8% of the time (8 chunks of 512 wikitext tokens, INT8 KV), and
verify (3 tokens) matches decode exactly. Design and details are in
[the Volta port notes](maintainer/volta-port.md).

The contributor's own figures, on an NVIDIA CMP 100-210 (V100 silicon, 68 SMs, 120 W cap, CUDA 12.8,
`ninfer-serve --fit-context 1024 --kv-dtype int8 --max-concurrency 2`, cold prompts, 128-token
answers, one run each, throttle reasons not sampled): prefill 216 -> 626 tok/s at 2K and
213 -> 576 at 8K (500 at 36.5K); decode one stream 23.2 -> 59.1 tok/s at 2K and 22.2 -> 54.7 at 8K
(41.2 at 36.5K); two streams 39.6 -> 68.3 tok/s aggregate.

**Ternary verify widths on the tensor cores (`NINFER_SM70_T2_HMMA`).** `dp4a` spends one instruction
per four weights and column, so a 4-16 column MTP verify costs several times a decode step. A
second kernel, `t2_small_t_hmma.cuh`, expands the codes once per row and issues Volta's native
`mma.m8n8k4` FP16 on them, 8 columns a tile; T = 1 stays on `dp4a`. Contributor's figures on an
NVIDIA CMP 100-210 (V100 silicon, 68 SMs, 120 W cap, power-bound, so read ratios rather than
absolute numbers). Operator, one packed weight, cold cache, graph-timed, best of 61, `dp4a` -> tensor
cores in GB/s of weight stream at T = 4 / 8 / 16: 34,816 x 5,120 319 -> 373 / 190 -> 340 / 91 -> 150;
12,288 x 5,120 272 -> 297 / 168 -> 286 / 84 -> 147; 5,120 x 17,408 194 -> 279 / 118 -> 275 / 61 -> 137;
vocabulary head 328 -> 321 / 189 -> 286 / 93 -> 138 (T of 1-4 stays on `dp4a`). Serve, Ternary Bonsai
2.5 27B, `--spec mtp --draft-tokens 3 --kv-dtype int8 --max-concurrency 2`, greedy, same binary with
`NINFER_SM70_T2_HMMA=0`, ABBA, one lab card: one stream at 2K 80.5 / 80.6 against 66.7 / 63.2 tok/s,
at 16K 60.5 / 61.2 against 51.0 / 53.9; two streams at 2K 137 / 127 against 76 / 84 tok/s
aggregate. Greedy answers matched between the two settings on one of five prompts: the tensor-core sums
round in a different order than the `dp4a` ones, a near-tie flips a token, and the answer then
diverges (the same setting is identical run to run). Decode-path KLD against the `dp4a` baseline
(8 chunks of 512, INT8 KV, decode window 1 / 4 / 8): window 1 is identical (T = 1 does not change),
PPL 7.905952 both; window 4 7.906713 -> 7.905546 (KLD mean 5.55e-4 -> 5.28e-4, same top-1 98.53% ->
98.97%); window 8 7.901698 -> 7.903967 (6.39e-4 -> 5.60e-4, 98.87% -> 98.92%); the base is 7.901146. The
kernels agree with an FP64 oracle in `ninfer_linear_t2_a8_test` (widths 2-16) and the routing is
pinned in `ninfer_volta_routes_test`.

#### Ternary verification on an 80-SM V100

On a Tesla V100-PCIE-12GB (driver label, 16,384 MiB reported, 80 SMs, 150 W, CUDA 12.8),
Ternary Bonsai 2.5 27B served two simultaneous 2K requests at **82.4–87.0 tok/s aggregate**
with the default policy and 64.7–65.6 with `NINFER_SM70_T2_HMMA=0`. The two settings used the
same binary at `3c8d85a2a` on 2026-12-22. These measurements are separate from the 200 W
32 GB V100 and 120 W CMP results above.

Served decode in tokens/s by process, in run order. The change compares the means of the two legs per setting.

| Prompt × streams | On | Off | Off | On | Change |
|---|---:|---:|---:|---:|---:|
| 2K × 1 | 88.3 | 82.2 | 81.6 | 84.4 | +5.5% |
| 16K × 1 | 75.4 | 70.1 | 69.6 | 73.2 | +6.3% |
| 2K × 2 | 87.0 | 65.6 | 64.7 | 82.4 | +30.0% |

Each fresh server used INT8 KV, 32,768 context, two lanes, MTP3, a 2,048-token prefill chunk,
`--fit-context 1024` and no host context or extra device state slots. After a warmup, each
request sorted seeded color and number records with a tutorial prompt. All generated 256 greedy
tokens with thinking disabled and zero cached prompt tokens. The first row takes the median
of three 2,049-token prompts per process (individual range 81.8–89.5 on and 80.0–82.8 off).
The other rows use a 16,389-token prompt and two simultaneous 2,049-token prompts. Rates count
255 tokens per stream from first visible text to stream completion. The aggregate spans the
earliest first text to the last completion, including the second stream's 2.6–2.7 s startup lag.

Visible text repeated for all six requests within each setting. Only two of six matched across
settings. These rates include the resulting changes in generated sequences and MTP acceptance.
The T2 numerical test passed with defaults, `NINFER_SM70_T2_HMMA_MIN=2` and HMMA off, including
the 131,072-row sampled head. The Volta routing test passed. Four-second samples during tests,
serving and the sweep recorded software power limiting in 36 of 104 busy samples, peak 75 °C,
and no hardware or software thermal slowdown.

`ninfer_linear_bench --qtype T2 --policy a8int --n N --k K --sweep 1:16:1 --execution graph
--warmup 10 --repeat 61`, cold cache, one sweep per setting and shape (N × K), off first.
Of 80 medians, 69 fell, three tied and eight rose. This includes widths that use the same
kernel either way. The largest reduction was 57% for the head at T = 8. At T = 2 the
5,120 × 17,408 call took 35% longer. A separate on/off/off/on repeat at T = 2–5 found that
shape took 32%, 15% and 2% longer at T = 2, 3 and 4, then 9% less time at T = 5. For
5,120 × 6,144 the corresponding changes were +12%, +2%, −9% and −19%. The CMP-derived
thresholds favor wider calls here and are suboptimal for some narrow ones.

Operator medians in microseconds, **off → on**. Lower is faster. Each cell uses 10 warmups and 61 timed graph samples.

| T | 5120 × 6144 | 5120 × 17408 | 12288 × 5120 | 34816 × 5120 | 248320 × 5120 |
|---|---:|---:|---:|---:|---:|
| 1 | 20.5 → 21.5 | 43.0 → 43.0 | 33.8 → 32.8 | 72.7 → 70.7 | 426.0 → 426.0 |
| 2 | 25.6 → 28.7 | 55.3 → 74.8 | 45.1 → 43.0 | 91.1 → 87.0 | 536.6 → 570.4 |
| 3 | 29.7 → 29.7 | 65.5 → 76.8 | 55.3 → 43.0 | 112.6 → 101.4 | 701.4 → 750.6 |
| 4 | 31.7 → 29.7 | 73.7 → 77.8 | 58.4 → 43.0 | 128.0 → 101.4 | 820.2 → 840.7 |
| 5 | 35.8 → 29.7 | 85.0 → 77.8 | 73.7 → 43.0 | 163.8 → 100.4 | 1124.3 → 1103.9 |
| 6 | 38.9 → 30.7 | 93.2 → 77.8 | 79.9 → 42.0 | 180.2 → 104.4 | 1169.4 → 715.8 |
| 7 | 41.0 → 29.7 | 102.4 → 77.8 | 87.0 → 43.0 | 199.6 → 106.5 | 1397.8 → 887.8 |
| 8 | 44.0 → 29.7 | 109.6 → 79.9 | 94.2 → 44.0 | 208.9 → 105.5 | 1566.7 → 678.9 |
| 9 | 57.3 → 45.1 | 145.4 → 117.8 | 117.8 → 71.7 | 273.4 → 172.0 | 2020.3 → 1162.2 |
| 10 | 63.5 → 52.2 | 161.8 → 156.7 | 129.0 → 84.0 | 295.9 → 192.5 | 2156.5 → 1652.7 |
| 11 | 68.6 → 53.2 | 173.1 → 157.7 | 139.3 → 82.9 | 324.6 → 210.9 | 2439.2 → 1745.9 |
| 12 | 71.7 → 53.2 | 183.3 → 158.7 | 146.4 → 82.9 | 340.0 → 215.0 | 2445.3 → 1818.6 |
| 13 | 77.8 → 54.3 | 195.6 → 159.7 | 161.8 → 85.0 | 384.0 → 213.0 | 2734.1 → 2030.6 |
| 14 | 80.9 → 54.3 | 203.8 → 161.8 | 171.0 → 85.0 | 404.5 → 216.1 | 2820.1 → 1850.4 |
| 15 | 84.0 → 55.3 | 210.9 → 161.8 | 180.2 → 86.0 | 420.9 → 216.1 | 3003.4 → 2153.5 |
| 16 | 88.1 → 54.3 | 219.1 → 161.8 | 189.4 → 85.0 | 457.7 → 215.0 | 3178.5 → 2291.7 |

### Qwen3.8-27B, NVIDIA's NVFP4 QAD checkpoint

[nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) is NVIDIA's
quantization-aware-distilled mix: NVFP4 MLP, `lm_head` and most GDN projections, FP8 attention and
the rest of GDN. Convert it with the `qwen3_8_27b_nvfp4_qad` recipe
([weight conversion](weight-conversion.md)). The V100 has no FP4 or FP8 hardware, so NInfer runs it
on routes that widen the weights exactly in software:

- **Decode and short prompts (1-64 tokens):** NVFP4 codes become int8 by a byte permute and run on
  the same dp4a streaming GEMV as the Q4/Q5 mix up to 8 tokens (`--verify-a8`, on by default), and
  on its streaming tensor-core tiles from 9 to 64, reading the 4-bit weights directly. FP8 runs
  2-64 tokens on those tiles too, its codes widened to FP16 bit for bit.
- **Longer prompts (65+ tokens):** NVFP4 and FP8 weights are expanded to FP16 and multiplied by
  cuBLAS on the tensor cores, the route the Q8 projections already take.
  `NINFER_SM70_FP_PREFILL_CUBLAS=0` turns it off.

Same binary, `apps/ninfer` single request (not serve-level), no drafter, BF16 KV, 200 W, two repeats
per leg agreeing within 0.5% (2026-11-26; no thermal throttle sampled):

| Artifact | Weights | Prefill, 3,754-token prompt | Decode after it | Decode, 22-token prompt | Prefill, 22-token prompt |
|---|---:|---:|---:|---:|---:|
| Q4/Q5 mix (`qwen3_8_27b`) | 14.6 GiB | 741.9 tok/s | 40.3 tok/s | 42.2 tok/s | 206.0 tok/s |
| NVFP4 QAD | 15.9 GiB | 745.8 tok/s | 38.9 tok/s | 40.6 tok/s | 203.6 tok/s |

Before these routes, the QAD artifact decoded at 8.6 tok/s and prefilled the long prompt at about
25 tok/s. Short prompts now match the Q4/Q5 mix: with a plain template, 11 / 18 / 28 / 47 prompt
tokens prefill at 184.8 / 235.8 / 324.2 / 305.6 tok/s against its 189.6 / 229.8 / 315.0 / 324.1.

**Serving it.** `download-model.sh qwen38-27b-qad`, then `run-v100.sh qwen38-27b-qad`: MTP3 (or
DFlash2, below) with the draft head, INT8 KV, two lanes sharing the full 262,144-token context,
vision in overlay residency. It starts with 3.9 GiB of VRAM free. Speculation stays on because overlay vision borrows its encode
window from the MTP weights (`NINFER_SPEC=none` is refused rather than started without images).
`ninfer-serve` on 127.0.0.1, MTP3, INT8 KV, `--prefill-cublas --prefill-chunk 2048 --gdn-state-fp16`,
greedy, thinking off, 400-token answers, 200 W (2026-11-26):

| Prompt | NVFP4 QAD (2026-11-29) | Q4/Q5 mix, MTP3 (2026-11-24) |
|---|---:|---:|
| Code (ISO 8601 parser with tests) | 99.2 tok/s | 110 tok/s |
| Story | 64.3 tok/s | 77 tok/s |

The QAD column was 90.0 and 59.0 on 2026-11-26. The gain is the NVFP4 output head at the verify widths: at 3 to 8
tokens it ran the A16 sliced-K kernel (4.6 ms a call against 0.9 ms at one token, 11% of an MTP3 run) and now takes
the same int8-activation `dp4a` stream as one-token decode (`--verify-a8`, the default on `sm_70`). Plain decode is
unchanged and bit-identical.

Prefill served with these settings (2026-12-15/16, MTP3 with the draft head, `--prefill-cublas --prefill-chunk 2048`,
INT8 KV, a 262,144-token context, one request, needle-recall prose, prompt tokens over time to first token,
200 W, no thermal throttling, A B B A, every answer correct): **1,129-1,145 tok/s** at 8K, 923-934 at 30K and
766-767 at 72.8K with the sm_70 kernels ported from volta-revival-35B (see [Qwen4-35B-A3B](#qwen4-35b-a3b)),
against 1,063-1,077 / 878-887 / 736 on master (+4-6%). Decode did not change beyond the spread of accepted drafts.

**DFlash2 (artifact revision 2026-11-27).** The artifact now also carries the Q4/Q5 build's DFlash2
drafter, copied byte for byte (`tools/artifact/add_component.py`; MTP output on the five prompts below
is byte-identical to the first revision's). `NINFER_SPEC=dflash2 run-v100.sh qwen38-27b-qad` serves it
as K=7 with n-gram copies. Same server settings as above (two lanes, INT8 KV, overlay vision), greedy,
thinking off, 400-token answers, one request at a time, 2026-11-29, 200 W, `NINFER_SM70_TENSOR_CORES=1` (as the
router runs), A B B A against master `c043c2069`, the two legs of each column within 0.2 tok/s; the Q4/Q5 column is one
run of the same settings on 2026-11-27:

| Prompt | QAD, MTP3 | QAD, DFlash2 K=7 + n-gram | Q4/Q5 mix, DFlash2 K=7 + n-gram |
|---|---:|---:|---:|
| Code (ISO 8601 parser with tests) | 99.2 (master 89.7-90.4) | **123.6** (115.2) | 139.1 |
| JSON list | 102.7-102.9 (92.9-93.6) | **121.8** (114.0) | 151.3 |
| Explanation (TCP) | **76.8-77.0** (66.2-66.7) | 70.1 (63.2) | 84.3 |
| Story | **64.3** (58.2-58.5) | 52.2 (48.6) | 63.4 |
| French essay | **65.3-65.4** (57.7-58.0) | 47.2-47.3 (46.4) | 59.7 |

Code, JSON and story give the same text as master in both modes; the explanation and the French essay differ, as the
head at the verify width now rounds its activation to int8 the way one-token decode already did.

The drafter was trained against the BF16 model, and on this checkpoint it drafts predictable text well
and prose worse than on the Q4/Q5 mix, so MTP3 stays the default. DFlash2 leaves 2.29 GiB of VRAM free
at startup against MTP3's 3.87. RTX 3090 NOT RUN.

Single-request decode without speculation is within 4% (40.6 against 42.2, the table above); with
MTP3 the gap is about 10% (the QAD accepted 287 drafts for its 400 code tokens; the Q4/Q5
mix's acceptance was not recorded in the same run). The Q4/Q5 column is from the router's comments
for that build, on the same card and settings, not from this session's run.

**Quality.** On the held-out corpus (quick set, 4,096 context, stride 2,048, BF16 KV), the QAD artifact
scored lower perplexity than the Q4/Q5 mix on all three domains measured: wikipedia_en 5.520
against 5.547, wikipedia_zh 8.961 against 9.287, arxiv 6.401 against 6.425. The other three domains
were not run.

### Qwen3.6-35B-A3B

Decode, one stream, through `ninfer-serve` (`--kv-dtype rk4v4 --lm-head-draft --mtp-experts-q4
--gdn-state-fp16 --prefill-cublas --prefill-chunk 4096`, 32,768 context), greedy, 300 tokens, warm,
2026-11-25, **200 W** power limit, no thermal throttling. ABBA on one build against
`NINFER_SM70_Q8_VERIFY_A8=0` (the Q8 mixer projections of a verify on the A16 GEMV); the two legs of
each side agreed within 0.2 tok/s. The "#613" column is the earlier ABBA against
`NINFER_SM70_Q6_35_STREAM=0` (master's output head before that change):

| Prompt | MTP3 + draft head | Q8 on A16 | before #613 | plain | before #613 |
|---|---:|---:|---:|---:|---:|
| structured JSON | **302.9** | 278.5 | 221.6-221.7 | 155.4-155.5 | 147.4 |
| thinking | **265.0** | 249.6-249.7 | 187.8 | 155.3 | 147.3 |
| code | **253.6-253.7** | 241.4-241.5 | 189.8-189.9 | 155.2-155.3 | 147.3 |
| conversation | **192.7** | 180.6-180.7 | 147.4-147.5 | 155.4 | 147.4 |
| French | **191.0** | 168.2-168.3 | 133.8 | 155.3-155.4 | 147.3-147.4 |
| Chinese | **189.5** | 172.2 | 136.9-137.0 | 155.3-155.4 | 147.3-147.4 |
| story | **172.6** | 160.8 | 127.8 | 155.0 | 147.1 |
| two requests at once (story + code), total | **197.5-200.4** | 183.1-188.4 | 148.0-150.0 | | |

Measured on master with the 35B's prefill routes (#615, #616) in place. Each prefill change moved
some greedy texts, and with them acceptance: in an earlier session, between those two merges,
thinking measured 238.1 against 249.7.

The Q8 mixer projections of an MTP3 verify (the GDN input projection 12,288 x 2,048, the attention
input projection 9,216 x 2,048 and both output projections 2,048 x 4,096, about 4.1 ms of a round on
the A16 streaming GEMV) now take the int8-activation `dp4a` streaming GEMV under `--verify-a8` (the
default in a V100 build), as the 27B's verify does. One-token calls (plain decoding steps) keep the
A16 GEMV, and calls wider than eight tokens keep their routes. Plain decoding keeps its speed, though
its greedy text on these prompts changed too. The verify's activations are quantised to int8 per token, which costs
accuracy: decode-path KLD at four tokens is 3.37e-3 / 97.27% the same top-1 against 2.71e-3 / 97.60%
(three 8,192-token PG-19 chunks, BF16 KV, against an A16 one-token base), and PPL is flat (6.142
against 6.145). The all-A16 reorder-only control at four tokens sits at 2.66e-3: most of that floor
is the recurrent state's response to any change in summation order, not precision. `--no-verify-a8` or `NINFER_SM70_Q8_VERIFY_A8=0` keeps the A16 projections.

DFlash (`--spec dflash`, same flags without the draft head and MTP experts), ABBA against
`NINFER_SM70_VERIFY_PROMPT_ATTN=1` (the verify's attention on the FA2 prompt kernel at short
contexts, as before), the two legs of each side within 0.4 tok/s:

| Prompt | K7 | K7 before | K6 | K6 before |
|---|---:|---:|---:|---:|
| structured JSON | **318.7-319.1** | 293.3-293.5 | 306.3-306.4 | 280.5 |
| code | 233.5-233.6 | 184.8 | 230.9 | 204.4 |
| thinking | 184.2-184.3 | 182.9 | **251.5-251.6** | 186.0 |
| conversation | 104.8-104.9 | 104.4 | 113.8 | 108.6 |
| French | 99.3-99.4 | 89.6 | 107.9 | 90.3 |
| story | 94.5 | 82.2 | 104.7 | 88.1 |
| Chinese | 67.3 | 62.8 | 71.7-71.8 | 67.0 |

A DFlash K6/K7 verify (seven or eight columns) below about 300 visible keys used to take the FA2
prompt kernel, whose limits were measured on the RTX 3090; on Volta that kernel runs emulated
`mma.sync` (3.67 ms of a K7 round). It now keeps the small-T routes, as wider contexts already did:
rounds at the same acceptance are 8-9% shorter (structured JSON, K7: 23.4 ms against 25.5). The
rest of each prompt's change is acceptance on a changed greedy text. MTP3 (four columns) is
unchanged. DFlash with eight or more drafts (nine or more columns) needs #617's fix.

Before #613 the output head (Q6, 248,320 x 2,048) ran an MTP3 verify on the sliced-K
`mma.sync` kernels, which Volta emulates: 4.09 ms of a 17.5 ms round, so MTP3 lost to plain decoding
on story, Chinese and French. It now takes the streaming GEMV (`dp4a` passes of eight under
`--verify-a8`, the default): 0.51 ms at four columns, 0.48 at one. Story, Chinese, French and
structured output keep their MTP3 text; code, thinking and the conversation part at near-ties.
Decode-path KLD against an FP32 base (three 8,192-token PG-19 chunks, BF16 KV): 2.54e-3 / 97.66%
the same top-1 at one token and 2.57e-3 / 97.40% at four, against master's 2.49e-3 / 97.76% and
2.51e-3 / 97.50%.

Prefill, same server flags at 65,536 context with MTP3, one 4.2K / 13.4K / 40.2K-token prompt each,
2026-11-25, 200 W, no thermal throttling. Prompt attention over the rk4v4 cache now takes the FP16
tensor-core flash route that `int8` KV already took, instead of the emulated FA2 prompt kernel.
ABBA against `NINFER_SM70_FLASH_PACKED_KV=0`:

| Prompt | default | `NINFER_SM70_FLASH_PACKED_KV=0` |
|---|---:|---:|
| 4.2K tokens | **3,971.5-3,983.6** | 3,189.0-3,200.8 |
| 13.4K | **3,858.7-3,866.4** | 2,208.2-2,211.1 |
| 40.2K | **3,116.1-3,118.2** | 1,098.1 |

llama.cpp prefills 2,745 tok/s at 4.2K on this card at its default batch and 3,280 with `-ub 2048
-b 4096`. Prefill-scored PPL with rk4v4 KV (PG-19, 8,192 context) is 6.194 against 6.198 with the
opt-out. The route's staging holds the visible keys in FP16: at 262,144 context the server's runtime
reservation is 2.92 GiB against 2.11 (8.34 GiB stays free). The 27B with `--kv-dtype rk4v4` gains
too (same flags as its decode rows, ABBA): 1,082-1,085 tok/s at 4.2K against 924-927, 902-904 at
40.2K against 402-403.

Before that, the experts' WMMA prefill kernels (routed and shared) moved to 128-row tiles with the
next K step's loads in flight; their output is bit-identical (the same prefill-scored PPL to every
printed digit). ABBA against the build before it:

| Prompt | default | before |
|---|---:|---:|
| 4.2K tokens | **3,191.9-3,203.2** | 2,838.2-2,839.9 |
| 13.4K | **2,207.9** | 2,016.6-2,017.1 |
| 40.2K | **1,098.1-1,098.2** | 1,049.9 |

The shared expert's prefill GEMMs moved to FP16 WMMA kernels before that. ABBA against
`NINFER_SM70_MOE_PREFILL_SHARED_HMMA=0` (the shared expert on its emulated `mma.sync` kernels):

| Prompt | default | `NINFER_SM70_MOE_PREFILL_SHARED_HMMA=0` |
|---|---:|---:|
| 4.2K tokens | **2,834.4-2,837.7** | 2,395.8-2,408.7 |
| 13.4K | **2,015.4-2,016.8** | 1,794.5-1,795.7 |
| 40.2K | **1,049.9** | 987.0 |

llama.cpp prefills 2,745 tok/s at 4.2K on this card at its default batch (3,280 with `-ub 2048
-b 4096`). Prefill-scored PPL (PG-19, 8,192 context, BF16 KV) is 6.176 against 6.171 with the
opt-out; decode-path KLD after a prefilled first half is 2.60e-3 / 97.75% the same top-1, the
model's floor for any change to prefill numerics (2.55e-3 without it).

The earlier ABBA over the first two sm_70 prefill routes (before the shared expert's kernels):

| Prompt | default | `NINFER_SM70_Q8_PREFILL_CUBLAS=0` | `NINFER_SM70_MOE_PREFILL_HMMA=0` | both off |
|---|---:|---:|---:|---:|
| 4.2K tokens | **2,408.6-2,413.8** | 1,158.2-1,160.3 | 1,163.0-1,164.7 | 764.5-766.3 |
| 13.4K | **1,793.3-1,795.6** | 999.2-1,000.8 | 1,032.4-1,032.8 | 708.7-711.2 |
| 40.2K | **986.6-987.0** | 685.2-685.4 | 703.7-703.9 | 535.9-536.7 |

The routed experts' gate/up (Q4) and down (Q5/Q6) prefill GEMMs run FP16 WMMA kernels, and the Q8
mixer projections the cuBLAS FP16 prefill route; before, both ran Ampere `mma.sync` under
emulation. With those two the gap to llama.cpp's 2,745 at 4.2K was 12%. Prefill-scored PPL (PG-19,
8,192 context) is 6.171 with both against 6.174 with neither.

Many short requests at once (a labelling or classification job), through `ninfer-serve` with the
router's 35B flags (the decode flags above plus `--max-concurrency 8 --max-context 262144
--kv-capacity auto --host-context-mib 8192 --vision`), 2026-11-26, 200 W, no thermal throttling.
- **Workload:** 1,200 requests, 8 in flight. Each is a shared 190-token instruction prefix, a unique
  item of about 200 tokens and a one-word label (24 tokens at most), greedy, thinking off.
- **Client:** sends no cache hints, so every request also asks to keep its own end-of-prompt state
  in a Host tier that is full.
- **Scoring:** requests per second after the first 400 requests, once the tier is full. Runs in the
  order ABBA. The two legs of each side agreed within 1%.

| Build | requests/s | Engine-thread host time per request, GPU idle |
|---|---:|---:|
| this build | **6.04-6.14** | 26-28 ms |
| before (master 4cbff744) | 4.74-4.76 | 65 ms |

The difference is victim selection for the Host tier. Each candidate eviction used to be priced
against every retained checkpoint, rebuilt per candidate; the retained set is now prepared once per
decision (#644), and an unproven one-off write now takes a single release action from unproven
history instead of a full search (#645). #644 alone measured 6.09-6.14 requests/s against
6.10 with both: on this workload, nearly all the gain is #644's. Cache decisions are unchanged:
the same saves failed (0.89 per request) and the same bytes moved (21.6 MB per request) in both
builds. 1,187-1,194 of the 1,200 labels matched between any two
runs, of one build or both: run-to-run variation from batch timing, the same size within a build as
across builds. RTX 3090 NOT RUN.

**MTP drafts by batch width (2026-11-29, `--mtp-batch-drafts`, on by default here).** With MTP3 an eight-lane
round verifies 32 columns, and the routed experts of 32 different tokens cover most of the bank, so total
decode stopped growing past two to four requests. Each round now drafts by how many requests share it:
three for one or two, one for three or four, none from five (a plain step that still advances the MTP head,
so drafting resumes from complete history when the batch narrows). `ninfer-serve`, the router's 35B flags,
N different greedy chats of 256 tokens at once (prefill included), two runs each, total tok/s, 200 W. The
fixed columns are master `c043c2069` with `--draft-tokens` 3 / 2 / 1 or no `--spec`:

| Requests at once | **by batch width** | MTP3 (before) | MTP2 | MTP1 | no speculation |
|---:|---:|---:|---:|---:|---:|
| 1 | **251-260** | 250-259 | 230-233 | 201-207 | 149-154 |
| 2 | **320-337** | 318-335 | 314-322 | 309-325 | 234-237 |
| 3 | **370-379** | 295-303 | 294-302 | 372-380 | 307-313 |
| 4 | **398-411** | 316-330 | 333-335 | 402-412 | 355-360 |
| 5 | **375-382** | 325-348 | 339-346 | 339-343 | 385-393 |
| 6 | **401-408** | 347-352 | 348-354 | 356-362 | 409-416 |
| 7 | **415-420** | 336-347 | 359-364 | 367-369 | 426-432 |
| 8 | **435-437** | 337-348 | 362 | 382-384 | 446-449 |

Against MTP3 that is 22-27% more at three, four, seven and eight requests (12-16% at five and six), and within
3% of the best fixed setting at every width (midpoints of the two runs); a plain round costs about 2.5% over no speculation for the MTP head's step. Output is
unchanged: with every width forced to one setting (`--mtp-batch-drafts 0`, `1` or `2`) the 12 chats one at a
time give the same text as master at that setting, and a request that decoded in plain rounds beside seven
others then drafted alone at 62.6% acceptance, against 61.8% for the same request alone throughout.
The labelling shape (24 passages of about 1,800 tokens, a 200-token JSON label each, greedy, thinking off,
8 at once): 75.7-75.9 requests a minute on the first pass and 171.6-171.8 on a second pass whose prompts are
cached, against MTP3's 67.2-67.9 and 135.9-138.9 and no speculation's 78.2-78.3 and 181.7. So the router's 35B
section now serves batch jobs within 3-5% of a no-speculation server while one request alone keeps MTP3.

The table is measured for the 35B-A3B on this card; `--mtp-batch-drafts off` drafts `--draft-tokens` at every
width, and a list (`3,3,1,1,0`) sets it per width. Other models and cards keep `--draft-tokens` at every
width until measured: a dense model reads every weight once per round however many columns it verifies.
RTX 3090 NOT RUN.

**Sixteen requests at once (2026-11-29, `--max-concurrency 16`, opt-in).** Rounds above eight requests decode
plain (one column a request), so the 35B now takes up to 16 lanes; startup refuses a setting that would
draft above eight requests, and DFlash2. Same method, flags and power limit, one server at
`--max-concurrency 16`, two runs:

| Requests at once | `--max-concurrency 16` | `--max-concurrency 8` |
|---:|---:|---:|
| 1 | 250-255 | 251-259 |
| 8 | 408-435 | 406-436 |
| 12 | 380-389 | |
| 16 | 412-419 | |

Up to eight requests nothing changes. Above eight every request is served at once instead of half of them
waiting, at about 27 tok/s each, but the total is about 4% below eight at once: on this card the routed
experts' small-batch route (2-46 tokens) costs about the same per token from eight tokens up, so a wider
step does not share expert reads. The grouped route that does starts at 20 tokens and was tuned on an
RTX 5090 (`ops/sparse_moe/prefill/sparse_moe_prefill.h`). So a batch job is faster at eight lanes, and the
router keeps eight; sixteen suits many users chatting at once. Output: each of 16 different chats agrees
with the same chat alone about as far at 16 lanes as at 8 (greedy, numeric drift), and the one that departs
early, at 18 characters ("thinking thinking"), does so identically at 8 lanes and on master without
speculation. RTX 3090 NOT RUN.

**Batched prefill of a burst (2026-12-01, `--prefill-batch-tokens 4096`, opt-in).** Several waiting
prompts prefill as one step: each layer's projections and FFN run once over all their tokens, and only
attention and the Gated DeltaNet recurrence run per prompt. Bursts of unique chat prompts through
`ninfer-serve` with the router's 35B flags, 32 tokens out, 200 W, three runs each, no throttling:

| Burst | Mean time to first token, off → on | p90 | Whole burst |
|---|---|---|---|
| 8 × 250 tokens | 707 → **502 ms** | 1,286 → 504 ms | 1.68 → 1.10 s |
| 8 × 1,000 tokens | 1,375 → **1,148 ms** | 2,444 → 1,519 ms | 2.77 → 2.06 s |
| 4 × 500 tokens | 498 → **456 ms** | 768 → 457 ms | 1.07 → 0.82 s |

Output matches unbatched prefill to rounding,
not bit for bit (see [serving.md](serving.md#execution-behavior)). RTX 3090 NOT RUN.

### Qwen3.8-Flash-Next

**2026-12-04: about 2% faster from the Qwen4-35B-A3B work**, with the same output. These shared
paths changed:
- the CPU miss-service plan returns at once when every expert of a call is cached;
- narrow calls upload only the start of each input region they use.

The measurement ran in A B B A order through `ninfer-serve`, with the router's speed flags (7 drafts,
joint acceptance, staged drafts, `--cpu-verify-misses` with 10 workers, `--moe-gate-up-registers`,
262,144 context). It ran without the graft, the LoRAs or vision, at 200 W with no thermal throttling.
Each figure is the mean of warm runs of 512 tokens at temperature 0.6. 12 greedy answers were
identical between master and the branch.

| Build | story | code | Chinese | French | thinking |
|---|---:|---:|---:|---:|---:|
| master `53ab11ce4` | 79.7-79.8 | 110.4-110.5 | 72.5 | 78.5 | 101.2-101.5 |
| **this change** | **81.8-82.0** | **111.3-111.6** | **74.5-74.6** | **80.3-80.4** | **103.1-103.2** |

These prompts are not the ones behind the 129.6 tok/s headline (300 tokens, greedy, with the
graft), which was not re-measured. RTX 3090 NOT RUN.

**2026-11-27: requests that offer tools, or ask for JSON, now use MTP** (#501). Such a request's whole
output follows a grammar (the tool-call grammar when tools are offered), and Flash-Next decoded every
constrained request without MTP unless `--mtp-constrained` was set. Constrained requests now speculate
by default, accepting each draft under its own grammar mask; `--no-mtp-constrained` restores the old
behaviour. Through `ninfer-serve` with the router's flags (7 drafts, joint acceptance, 32,768
context), greedy, thinking off, 2026-11-27, 200 W, no thermal throttling, ABBA, with every output and
tool call byte-identical between the arms:

| Request | before | now |
|---|---:|---:|
| 7 tools offered, an explanation (467 tokens) | 43.0-44.7 | **70.3-70.6** |
| 7 tools offered, code (500 tokens) | 45.4-46.8 | **114.3-115.5** |
| 7 tools offered, a story (410 tokens) | 45.5-46.0 | **72.2-72.4** |
| JSON schema, a list of cities (495 tokens) | 21.4-21.8 | **112.8-114.3** |

RTX 3090 NOT RUN.

**2026-11-25: the MTP draft vocabulary comes from the model's tokenizer**, with the same output.
On a V100 `--mtp-draft-vocab auto` (the default) no longer reads the Basalt list beside the model: the
server derives its list from the tokenizer at load. It holds every token id below 65,536 (the
tokenizer numbers its tokens in merge order, so these are the commonest), the ids from 65,536 to
119,999 whose bytes are CJK text, and the added tokens: 90,068 of 248,077, whose head rows take
116 MiB of VRAM (the Basalt list: 106,056 and 137 MiB). It keeps the European-language tokens the
Basalt list left out, so French is no longer slower than with the full head, and the drafter is
right more often on code too. Measured in A B B A order against master (which reads the Basalt list)
on the same box (200 W, no thermal throttling, 300 tokens at temperature 0, warm second request;
tok/s, means of the two runs; tokens per verify round in brackets, the same in both runs):

| Flags | Build | Story | Code | Chinese | French | Thinking | Thinking, budget 150 |
|---|---|---:|---:|---:|---:|---:|---:|
| The router's (graft, `--presence-penalty 1.0`) | before (Basalt list) | 82.1 (1.91) | 126.6 (3.90) | 80.4 (1.88) | 72.7 (1.78) | 103.7 (3.03) | 104.8 (2.61) |
| | **after** | **82.6** (1.91) | **129.6** (4.05) | **80.7** (1.90) | **77.2** (1.94) | 104.7 (3.03) | **109.3** (2.61) |
| Without the graft and presence penalty (Lapilli's settings) | before (Basalt list) | 86.5 (2.00) | 121.7 (3.49) | 83.9 (1.95) | 79.8 (1.89) | 110.7 (3.41) | 118.5 (2.91) |
| | **after** | **89.2** (2.07) | **126.0** (3.70) | 83.6 (1.94) | **84.3** (2.01) | 111.2 (3.41) | **120.0** (2.97) |

Every run produced master's text (md5 of each answer). Code is 2.4-3.5% faster, French 6-8%; the
router's thinking request varied between 102.3 and 106.3 tok/s across the four runs at the same
acceptance. The Basalt list stays selectable by path (`NINFER_DRAFT_VOCAB=basalt
scripts/download-model.sh qwen38-flash-next` fetches it, `--mtp-draft-vocab <model>.draft-vocab` reads
it), and `--mtp-draft-vocab tokenizer` picks the new list on any card. On the RTX 3090 Flash-Next keeps the
full head (`auto` is `off` there for it; the list was not measured on it), while Qwen4-35B-A3B takes the list
on every card. The rule was chosen on this box from single
runs of other lists (without the graft): the first 65,536 ids alone drop Chinese to 57 tok/s, CJK only
up to 100,000 drops it to 73, the first 49,152 ids lose 3-4 tok/s on French and 2 on Chinese, and
more CJK (up to 150,000, 118K ids) makes the list larger and code 1 tok/s slower.

**2026-11-24: the dense verify GEMVs cast their input once (staged GGML route)**, with the same
output bit for bit. Flash-Next's dense linears are GGML blocks (IQ4_XS, IQ3_S, Q6_K) on a `dp4a` GEMV
over int8 activations, and every one of its 240 CTAs used to round all T columns of the input to int8
itself. In a V100 build a small kernel now does that once per call and the GEMV reads the result; the
2560 x 6144 output projections also run one 512-thread CTA per SM. An IQ4_XS output projection at
4 / 8 columns takes 24.0 / 30.7 us instead of 36.7 / 51.9. Measured in A B B A order against
`NINFER_GGML_STAGED=0` (master's kernels) on the same build (200 W, no thermal throttling, 300 tokens
at temperature 0, warm second request; tok/s, means of the two runs; tokens per verify round =
output tokens / (output tokens - accepted drafts)):

| Flags | Build | Story | Code | Chinese | French | Thinking | Thinking, budget 150 |
|---|---|---:|---:|---:|---:|---:|---:|
| The router's (graft, `--presence-penalty 1.0`) | before | 81.2 | 124.6 | 79.5 | 72.2 | 100.9 | 106.2 |
| | **after** | **81.9** | **126.7** | **80.4** | 72.8 | 103.4 | 104.8 |
| | tokens per round | 1.91 | 3.90 | 1.88 | 1.78 | 3.03 | 2.61 |
| Without the graft and presence penalty (Lapilli's settings) | before | 85.6 | 119.7 | 83.0 | 75.0 | 110.9 | 115.8 |
| | **after** | **86.4** | **121.7** | **83.7** | 77.9 | 112.6 | 118.4 |
| | tokens per round | 2.00 | 3.49 | 1.95 | 1.89 | 3.41 | 2.91 |

Every run produced master's text (md5 of each answer) and the same accepted drafts. Code is 1.6-1.7%
faster in both configurations and story and Chinese about 1%; French and the thinking requests move
by up to 4 tok/s between runs of the same binary, more than the change (the router's budget-150
request read 104.8 in both "after" runs and 105.9-106.4 before). `NINFER_GGML_STAGED=0` turns the
route off. Details: [volta-port.md](maintainer/volta-port.md#decode-qwen38-flash-next).

**2026-11-24: the hyper-connection mixer's collapse kernel is cheaper on the V100**, with
the same output bit for bit. It runs 110 times in each MTP round, so every round is about 0.3 ms
shorter. Measured in A B B A order against master on the same box (200 W, no thermal throttling,
300 tokens at temperature 0, warm second request; tok/s, means of the two runs):

| Flags | Build | Story | Code | Chinese | French | Thinking | Thinking, budget 150 |
|---|---|---:|---:|---:|---:|---:|---:|
| The router's (graft, `--presence-penalty 1.0`) | before (master) | 80.7 | 123.2 | 78.9 | 71.7 | 100.0 | 105.6 |
| | **after** | **81.3** | **124.7** | **79.6** | 72.1 | 101.0 | 104.9 |
| Without the graft and presence penalty (Lapilli's settings) | before (master) | 84.8 | 118.7 | 82.4 | 76.6 | 109.9 | 115.7 |
| | **after** | **85.8** | **119.7** | **83.0** | 77.5 | 109.3 | 117.0 |

Both builds produced the same text in every run (md5 of each answer). Story, code and Chinese
moved up 0.7-1.2% in both configurations; French and the two thinking requests vary by up to 4 tok/s
between runs of the same binary, more than the change. Master here is `63762a40`, whose Flash-Next
code is the same as the change's base. How the kernel changed and what else was tried is in
[volta-port.md](maintainer/volta-port.md).

Decode with a warm expert cache (2026-11-23, **200 W** power limit, no thermal throttling sampled
during any run). `run-v100.sh` now drafts up to seven tokens a round with the reduced MTP draft head
(below); the three-draft, full-head figures of master `61b3e032c` are beside them:

| Prompt | MTP7 + draft vocabulary (default) | Tokens per round | MTP3, full head (before) | Tokens per round |
|---|---:|---:|---:|---:|
| Code (Python CSV parser) | **123.3 tok/s** (123.1-123.3) | 3.93 | 119.1 (117.9-119.1) | 3.31 |
| Thinking (a maths word problem) | **100.3 tok/s** (99.7-100.3) | 3.05 | 97.1 (92.0-97.1) | 2.62 |
| Story | **80.5 tok/s** (80.3-80.5) | 1.92 | 80.1 (77.7-80.1) | 1.94 |
| Chinese essay | **78.8 tok/s** (78.6-78.8) | 1.88 | 78.6 (76.7-78.6) | 1.90 |
| French essay | **71.8 tok/s** (71.4-71.8) | 1.78 | 88.7 (83.1-88.7) | 2.18 |

French read slower with this first list (jesdga's Basalt one, below): 71.4-71.8 tok/s against
83.1-88.7, at 1.78 tokens a round against 2.18, because it held few of the tokens French text uses.
The list derived from the tokenizer that replaced it on 2026-11-25 (above) covers French.

Every combination was run in one interleaved sequence on the same server binary, two runs each
(order A B C D E E D C B A; tok/s, means of the two):

| Drafts, head | Code | Thinking | Story | Chinese | French |
|---|---:|---:|---:|---:|---:|
| 3, full (before) | 119.1 | 94.4 | 80.1 | 78.6 | 85.1 |
| **7, draft vocabulary** | **123.2** | **100.0** | **80.5** | **78.7** | 71.6 |
| 5, draft vocabulary | 119.9 | 99.4 | 80.5 | 78.6 | 71.4 |
| 5, full | 121.9 | 98.3 | 79.9 | 77.9 | 84.6 |
| 7, full | 124.2 | 99.1 | 79.9 | 77.8 | 84.4 |

Seven drafts with the full head is 0.8% faster on code but 1.0% slower on Chinese and 0.2% on story;
the draft vocabulary makes each draft step cheaper, which brings Chinese and story back level while
code and thinking keep most of the gain.

**The MTP draft vocabulary.** Each draft step ends in the 248,077-row output head. With
`--mtp-draft-vocab` the drafter scores only the tokens of a list instead, whose head rows (IQ4_XS) are
copied once into VRAM at load. Drafts are still checked by the full model, so the output is the same
token for token. These 2026-11-23 runs used the list jesdga's
[Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) pack ships
(`convert/mtp/rt/draft_vocab.bin`, 106,056 usable ids, 137 MiB, Qwen Community License 1.0), whose use
on a V100 we learned from chris83-dev's Lapilli (MIT). Since 2026-11-25 the default on a V100
(`--mtp-draft-vocab auto`) is a list ours derives from the model's tokenizer (above), so nothing is
downloaded for it. The Basalt list is **not part of this repository**: `NINFER_DRAFT_VOCAB=basalt
scripts/download-model.sh qwen38-flash-next` downloads it from that repository at a pinned revision,
checks its sha256 and saves it as `<model>.draft-vocab`, under jesdga's licence, and
`--mtp-draft-vocab <model>.draft-vocab` reads it. `tokenizer` picks the derived list on any card and
`off` the full head; the RTX 3090 keeps the full head by default: it was not measured there.

Conditions: `ninfer-serve` with the exact flags the V100 box's router gives Flash-Next (the `run-v100.sh`
profile: INT8 KV, 262,144 context, `--draft-tokens 3`, `--mtp-joint-acceptance`, `--mtp-staged-drafts`,
`--cpu-verify-misses`, plus the refusal-vector graft as the default, `--presence-penalty 1.0` and
`NINFER_SM70_TENSOR_CORES=1`; the new default adds `--draft-tokens 7` and the draft vocabulary); 300 tokens at temperature 0, thinking off except on the thinking prompt;
each figure is the second of two identical requests, so the expert cache and context store are warm.
Every run produced byte-identical text. These replace the 2026-11-17 figures (78 / 96 / 72 / 81 on
story / code / Chinese / French at 250 W, without the graft and presence penalty), which predate the
later decode work on master.

Prefill, by prompt length (2026-11-18):

| Prompt | Time | tok/s |
|---:|---:|---:|
| 939 tokens | 1.86 s | 505 |
| 2,573 tokens | 3.23 s | 797 |
| 3,798 tokens | 3.84 s | 989 |
| 8,009 tokens | 8.24 s | 972 |
| 12,958 tokens | 12.7 s | 1,020 |
| 38,237 tokens | 38.4 s | 996 |
| 221,567 tokens | 245 s | 903 |

The 221,567-token prompt was measured before the 8,192-token calls landed; the others are with
current defaults.

Decode against context length, one request each, 256 tokens:

| Context | Decode | ms per round | Expert-cache hit rate |
|---:|---:|---:|---:|
| 10,670 | 68.8 tok/s | 29.4 | 98.5% |
| 38,240 | 72.2 tok/s | 27.3 | 97.9% |
| 79,228 | 76.8 tok/s | 27.0 | 99.1% |
| 148,129 | 77.9 tok/s | 27.3 | 99.3% |
| 221,567 | 78.8 tok/s | 28.2 | 98.4% |


**Two requests at once (2026-11-29).** Flash-Next takes up to eight lanes; two were measured. With the router's flags (MTP7, CPU
verify of cache misses, 262,144 context) and `--max-concurrency 2`, two different greedy chats of 256 tokens
at once came to 73.4-91.7 tok/s in total, against 100.5-101.8 for one alone (warm): two requests' routed
experts miss the device expert cache more often than one's, and the misses go over the link. Keep one lane.
RTX 3090 NOT RUN.
### Qwen3.8-Flash-Next, UD-IQ3_XXS

`scripts/run-v100.sh qwen38-flash-next-iq3` serves Unsloth's 3-bit build (README, "Which Flash-Next
build?"). It was built and tuned on an RTX 3090; first V100 measurements (2026-11-23, master
`61b3e032c`, 200 W, no thermal throttling sampled):

- **It fits with every expert pinned and no flag changes** beside dropping `--vision`. With the IQ2_XS
  router flags (INT8 KV, 262,144 context, MTP3, `--ngram-ram-mib auto`, the context store) and
  `--ngram-volume` pointed at the shared IQ2_XS volume, the RAM ledger gives the experts all
  47.96 GiB they need ("every expert fits in RAM") by leaving the n-gram table on disk (0.10 GiB of RAM
  cache), and VRAM holds 9,830 experts (40% of 24,576; IQ2_XS holds 73.6%).
- **Decode is 19-48% slower than IQ2_XS.** Same prompts and conditions as above, best of two runs:

  | Prompt | UD-IQ3_XXS | IQ2_XS | Tokens per round, IQ3 / IQ2 |
  |---|---:|---:|---:|
  | Code | 61.9 tok/s | 119.1 | 3.22 / 3.31 |
  | Thinking | 58.3 tok/s | 97.1 | 2.69 / 2.62 |
  | French | 58.7 tok/s | 88.7 | 2.13 / 2.18 |
  | Story | 64.9 tok/s | 80.1 | 1.95 / 1.94 |
  | Chinese | 56.7 tok/s | 78.6 | 2.08 / 1.90 |

  Acceptance is about the same; the smaller expert cache is the cost.
- **The tokenizer-derived draft vocabulary (2026-11-25)** helps French here too. With the router's
  flags for this build (MTP3, vision, `--ngram-volume` the IQ2_XS one; A B B A against master, which
  read the Basalt list beside this build; tok/s, means of two runs, same text): French 52.1 -> 56.6
  (1.71 -> 1.88 tokens a round), code 64.3 -> 65.1 (3.09 -> 3.12), story 67.3 -> 67.6, Chinese 60.2 ->
  60.1. Thinking read 57.3 and 60.5 against 61.0 and 61.1 at the same 2.68 tokens a round: this build
  holds only 40% of its experts in VRAM, so its runs vary more (code 62.2-67.2 over the four runs).
- **Perplexity** on the six fixture texts (5,114 positions, scored by `ninfer_qwen4_exp_forward_real_test
  --dump-logits` on the V100): 5.872 against IQ2_XS's 6.280 (-6.5%), the same ranking as on the 3090
  (5.859 / 6.315; the small differences are the sm_70 kernels' summation order).

What follows was written before the build ran here and still holds for the parts not measured above:

- **Formats.** The build's dense weights and embedding are Q6_K and Q8_0. The sm_70 linear routes
  are generic over the GGML block formats and already cover both: the dp4a decode GEMV (`ggml_mmvq`,
  launch-bounded to three CTAs an SM), the wide `ggml_mmq` and the FP16 tensor-core route
  (`ggml_tensor_core_sm70.cu`, which names Q6_K and Q8_0). Cross-compiled for sm_70 with CUDA 12.8 the
  new code builds cleanly and stays inside the envelope of the existing kernels (`cuobjdump
  --dump-resource-usage`): the Q8_0 decode kernels use at most 128 registers and a 40-byte stack
  (IQ4_XS: 128 and 56), the Q8_0 pair kernels 80 and 40 (the same as IQ4_XS's), none spills to local
  memory, and the Q6_K embedding gathers, split ones included, use 32 registers and no stack.
- **`--hot-embedding-rows`** (`NINFER_HOT_EMBEDDING_ROWS=8192`, on by default in `run-v100.sh`) works
  with the Q6_K embedding: the table is 497 MiB, so keeping 8,192 rows on the card frees 480 MiB for
  the expert cache (311 MiB for the IQ4_XS table). `ninfer_embedding_test` checks the split gather
  bit for bit against the unsplit one.
- **Memory.** The bank is 42.3 GiB. By default the build runs with `--partial-ram-residency`, which
  pins only the experts the VRAM cache does not hold, takes no images and no elastic KV pool, so the
  context defaults to 32,768 tokens; the memory-lock limit it asks for is 42 GiB. With
  `NINFER_PARTIAL_RAM_RESIDENCY=off` every expert is pinned and the full 262,144-token context comes
  back; that is the mode measured above (the 59 GiB host fit it).
- **Not done: Volta tuning of Q6_K.** The IQ4_XS decode GEMV has an sm_70 form that reads a
  sub-block's header in one load (+2-8% per call, about +0.5% in the model). Q6_K, the build's main
  dense format, has none; it would need the same standalone bench on a V100 (`ggml_mmvq` at Flash-Next's
  five dense shapes, T = 1-4), and its sm_70 kernels already carry a larger stack than IQ4_XS's (112
  bytes against 56), a hint that it spends more instructions per sub-block.
- **To check it on a V100:** `scripts/v100_validate.sh --tests` runs the new op tests with the rest, then
  `MODEL_FLASH=/path/qwen4exp-ud-iq3xxs-mtp-vision.ninfer scripts/v100_validate.sh --models` generates
  text from it, and `scripts/run-v100.sh qwen38-flash-next-iq3` serves it.

### Qwen4-35B-A3B

Converted from Unsloth's Q8_0 GGUF, streamed from Hugging Face. See
[weight conversion](weight-conversion.md) and the
[maintainer doc](maintainer/qwen4-exp-model.md#qwen4-35b-a3b-from-unsloths-q8_0-gguf).

Published as [WarlaxZ/Qwen4-35B-A3B-NInfer-V100](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-NInfer-V100)
(with the MTP drafter and the vision tower). `scripts/download-model.sh qwen4-35b-a3b` fetches the
pinned files and checks them; `scripts/run-v100.sh qwen4-35b-a3b` serves them with the settings below.

The experts take 31.9 GiB of pinned RAM, and about 80% of them are cached in VRAM. The rest are
computed on the CPU during verification (`--cpu-verify-misses`), not copied over the x4 link.

Decode, one stream, 2026-12-04, 200 W, with no thermal throttling. Each figure is the mean of warm
runs of 512 tokens at temperature 0.6 through `ninfer-serve`, with `--spec mtp --draft-tokens 3
--mtp-joint-acceptance --mtp-staged-drafts --gdn-async-commit --shared-expert-stream --gdn-head-map
--moe-precast-input --cpu-verify-misses --kv-dtype int8`:

| Build | story | code | Chinese | French | thinking |
|---|---:|---:|---:|---:|---:|
| First serving build, without `--cpu-verify-misses` | 72-75 | 62-63 | 65 | 63 | 56-57 |
| First serving build | 84 | 98 | 79 | 86 | 103 |
| Current, MTP3 | 108.9 | 138.5 | 102.2 | 110.6 | **135.6** |
| **Current, MTP2** (`--draft-tokens 2`) | **109.8** | **139.4** | **103.7** | **111.8** | 133.5 |

The kernel changes between the last two rows are listed in the maintainer doc. Each kept 12 greedy
answers identical. In this session the geometric mean of the five varied between 118.3 and 118.7
tok/s on the current build with MTP3.

MTP2 against MTP3 was measured in A B B A order (3 runs a leg). MTP2 is 0.5-1.5% faster on story,
code, Chinese and French and 2% slower on thinking: geometric mean 118.7-118.8 against 118.4-118.6.
The router serves MTP2.

**Images and video** (`--vision`, the artifact with the mmproj tower). Text decode is unchanged:
with and without `--vision` on the same artifact, in A B B A order (MTP2, 3 runs a leg), the
geometric means were 119.2 and 118.1 without it and 118.7 and 118.6 with it. The expert cache keeps
the same 8,175 frames; `--vision` costs 10 MiB of VRAM standing. The tower (0.84 GiB) stays in
pinned host RAM. Each prompt with images borrows expert-cache frames only while it encodes: a
320 x 240 image (80 tokens) took 279 ms with 197 MiB lent, a 1280 x 640 one (800 tokens) 285 ms with
258 MiB lent. Nearly all of that is streaming the 852 MiB tower over the x4 link, so it hardly grows
with the image.

**Qwen's updated MTP weights** (2026-12-07). Qwen re-published Qwen4-35B-A3B's MTP drafter, and Unsloth's GGUFs
changed only in its NextN block. `tools.convert.graft_mtp` writes the new drafter into a converted artifact in
place ([weight-conversion.md](weight-conversion.md)); the published files carry the
new drafter since 2026-12-07 (revision `ba1040f`; the earlier drafter stays at `f741ec5`). Greedy, 200 W, no thermal throttling (every throttle sample 0, at most 54 C), through
`ninfer-serve` with the router's flags at a 65,536-token envelope, six prompts (code, prose, Chinese, French, a
word problem, returning a 140-line Python file with one rename), A B B A between the two drafters swapped in
place, answers byte-identical in every run:

| Geometric mean, tok/s | earlier drafter | **2026-12-07 drafter** |
|---|---:|---:|
| Q8_0 (published build), MTP2 | 132.6 | 139.9 (+5.5%) |
| Q8_0, MTP3 | 132.0 | **148.4** (+12.4%; code 160, maths 172-173, the edit 179-181) |
| Q8_0, MTP4 | not measured | 151.4-152.2 (147.9 for MTP3 in the same sitting) |
| Q8_0, DFlash2 + MTP + n-gram copies (the launcher's default with the drafter) | 157.2 | 156.4 |
| Q5_K/Q6_K-expert requant (the router's), MTP2 | 142.8 | 154.3 (+8.1%) |
| Q5_K/Q6_K-expert requant, MTP3 | 142.7 | **166.0** (+16.3%) |
| Q5_K/Q6_K-expert requant, MTP4 | not measured | 169.7-170.3 (165.8-166.4 for MTP3) |
| Q5_K/Q6_K-expert requant, DFlash2 + MTP + copies | 189.1 | 190.7 |

The later drafts are what improved: acceptance at the second and third draft position (given the earlier ones
were accepted) rose from 0.617 and 0.457 to 0.676 and 0.613 on the Q8_0 build with MTP3. So the launcher's
MTP-alone default is now 3 drafts (`NINFER_DRAFT_TOKENS=2` restores two; with the earlier drafter 3 measured
level with 2). DFlash2 beside MTP is unchanged within noise: MTP drafts only the rounds DFlash2 is unsure of, at
most 2. Per-prompt figures are in the [maintainer doc](maintainer/qwen4-exp-model.md#updated-mtp-weights-qwen-2026-12-07).

**A fresh start fills the expert cache** (2026-12-07). On the x4 link, a start with no saved expert
state used to leave the free frames empty, so the first prompts streamed experts over the link. The
startup now fills every free frame in the background, used experts first and then the rest. With a
Q5_K/Q6_K-expert requant of this model, whose 10,239 frames hold every routed expert, the first
16,780-token prompt after a fresh start took **TTFT 12.6 s at a 100% expert hit rate**, against
1 min 58 s at 7.2% before (200 W, router flags, no saved state). Warm starts with a saved state were
already full and are unchanged. The published Q8_0 build, whose cache holds about 80% of the experts,
was not re-measured.

**Follow-up turns of a long chat** (2026-12-07). With one lane, a finished request's state now stays
on the GPU, and the conversation's next turn continues from it instead of restoring its checkpoint
from host RAM (`--no-resident-resume` turns this off). A 144,278-token agentic chat with six
follow-ups of 560-840 new tokens each (99.5-99.6% cached) took **TTFT 0.79-0.98 s** per follow-up,
against 1.3-1.5 s before (the restore alone was 552-565 ms). Measured A B B A (two runs a build,
identical replies) on the router's Q5_K/Q6_K-expert requant of this model with its flags (DFlash2 +
n-gram copies, 1,048,576 context, INT8 KV, vision, `--host-context-mib 8192`), 200 W, no thermal
throttling, peak 63 C. The first turn (1 min 55 s) is unchanged.

The figures above use a 262,144-token envelope. A 1,048,576-token envelope measured the same with
`--cpu-verify-misses`. Prefill ran at 1,140 tok/s at 251K tokens and 842 tok/s at 840K: a 1M-token
prompt took about 16 minutes. The FP16 tensor-core expert kernels (2026-12-05) made long-prompt prefill
faster. Measured A B B A through `ninfer-serve` with the router's flags (MTP2, a 1M envelope, 200 W, no
thermal throttling), on the same binary with `NINFER_SM70_MOE_EXPERT_HMMA=0` for the old path:

| Prompt | Expert kernels on | Off (the old dp4a kernels) |
|---|---:|---:|
| 285K tokens | **1,269-1,342 tok/s** | 1,151-1,183 tok/s |
| 9.1K tokens | **933-965 tok/s** | 883-903 tok/s |

840K was not re-measured.

**N-gram rows read through the whole call** (2026-12-07). Each prefill call reads the next call's n-gram
rows from the volume: a 1,024-token call needs ~7,600 random 4 KiB blocks, 160-250 ms on this host's
drive. The read used to start only after the call had queued its forward, and the launch queue holds the
host in step with the device, so it outlasted the queued work and left the device idle ~110 ms at the end
of most calls (nsys: 3.1 s of a 28 s two-prompt prefill). It now runs on a worker thread from the start of
the call. Real-text prompts (this repository's docs) through `ninfer-serve` with the router's flags, with
`NINFER_SM70_TENSOR_CORES=1` as the launcher sets, chunk 1024, 200 W, no thermal throttling, A B B A,
the same greedy replies:

| Prompt | Q8_0 build, before | **after** | Q5_K/Q6_K-expert build, before | **after** |
|---|---:|---:|---:|---:|
| 9.5K tokens | 8.79-9.01 s | **8.80 s** | 4.38 s | **3.92 s** |
| 24.7K | 17.75-18.07 s | **15.93-15.97 s** (1.55k tok/s) | 11.25-11.28 s | **10.04-10.05 s** |
| 34.5K | 22.67-22.84 s | **21.67-21.69 s** | 14.39 s | **14.09-14.10 s** |
| 79K | 52.68-53.55 s | **47.82-47.87 s** | 36.10-36.22 s | **34.14-34.23 s** |
| 99K | 65.35-66.19 s | **61.36-61.44 s** (1.62k tok/s) | 44.27-44.33 s | **43.64-43.70 s** |

The Q5_K/Q6_K-expert build (`tools/convert/requant_experts.py`, every routed expert resident; the router
serves it) is faster again with `--prefill-chunk 4096 --ngram-ram-mib auto`, which holds 84% of the
n-gram table in RAM beside it. Before the volta-revival-35B port it prefilled 2.83-2.90k tok/s from 9.5K to 34.5K and 2.60k
at 99K; the ported prompt-processing kernels (below) take it to **4,821 tok/s** at
37.6K. The Q8_0 build gains nothing from
either: chunk 4096 leaves room for fewer expert frames (7,652 against 7,883), so more experts stream,
and `auto` holds only 36% of the table beside its 32 GiB expert pin. Its launcher keeps chunk 1024.
With a BF16 n-gram volume ([weight conversion](weight-conversion.md#a-bf16-n-gram-volume-for-the-q8_0-artifact))
the same RAM holds under half the share of the table; those prefill times are for the Q8_0 volume.

With the tensor cores off (`NINFER_SM70_TENSOR_CORES=0`) the same prompts
prefill at 1.29-1.40k tok/s on the Q5_K/Q6_K build, against 2.19-2.40k with it.

**DFlash2** (`--spec dflash2 --draft-model DIR --draft-tokens 7`, RadixArk's drafter, which
`download-model.sh qwen4-35b-a3b` fetches; the launcher's default when it is there). It drafts beside MTP, so
every flag above stays. A B B A against MTP2, 2026-12-05, 200 W, no thermal throttling, same conditions:

| tok/s | story | code | Chinese | French | thinking | geometric mean |
|---|---:|---:|---:|---:|---:|---:|
| MTP2, temperature 0.6 | **109.9-110.0** | 139.3-139.7 | **103.8-103.9** | **111.7-112.0** | 133.6-133.8 | 118.9-119.0 |
| **DFlash2**, temperature 0.6 | 105.2 | **162.2-163.2** | 95.7-95.8 | 108.4-108.6 | **162.6-163.1** | **123.6-123.8** |
| MTP2, 8 seeds | **108.1** | 131.5 | **103.9** | **107.8** | 140.2 | 117.4 |
| **DFlash2**, 8 seeds | 102.0 | **156.9** | 94.6 | 107.1 | **165.3** | **121.8** |

The first two rows are seed 7; the 8-seed rows are one reply per prompt for each of 8 seeds (sampled output depends
on the drafts, so one seed is one trajectory). Greedy (byte-identical answers): code 187.2 against 148.9, maths 253.6
against 155.0, chat 144.8 against 136.8, story 112.3 against 119.0. The drafter costs 239 expert-cache frames (77.5% of the experts cached instead of
79.8%). One request at a time by default (`NINFER_CONCURRENCY=N` takes up to eight, with MTP instead of DFlash2): two requests at once with `--max-concurrency 2` served 93.1 tok/s in total
(a second lane gives up MTP), 118.5 with `--mtp-rows-verify` (MTP kept for both rows, identical answers), against
119.5-120.2 queued with MTP2 and 123.0 with DFlash2. Details in the
[maintainer doc](maintainer/qwen4-exp-model.md#dflash2-drafter-qwen4-35b-a3b).

**N-gram copies beside DFlash2** (`--ngram-draft-tokens 15`, the launcher's default with the drafter; 2026-12-06).
When the answer repeats text the request already holds, a round verifies up to 15 copied tokens (7 before the volta-revival-35B port) instead of the
drafter's proposal. Greedy, 200 W, no thermal throttling (sampled every 5 s), A B B A, the warm run of two, 764-1,200
tokens; the two edit prompts return a ~1,000-token source file with one change. Answers are byte-identical with and
without copies on every prompt.

| tok/s, greedy | edit a Python file | edit a shell script | code | story |
|---|---:|---:|---:|---:|
| **Q8_0, DFlash2 + copies** | **345.5-345.7** | **308.5-309.2** | 193.0-193.1 | 110.9-111.0 |
| Q8_0, DFlash2 | 293.1-293.2 | 239.5 | 193.9-194.2 | 110.9-111.0 |
| **UD-Q4_K_XL, DFlash2 + copies** | **305.5-305.7** | **298.8-298.9** | 193.1-193.2 | 104.5-104.7 |
| UD-Q4_K_XL, DFlash2 | 263.3-263.5 | 243.4-243.6 | 193.2-193.3 | 104.6-104.7 |

+18% and +29% on the Q8_0 build (the router's: 1,048,576-token context, CPU miss service), +16% and +23% on the
4-bit one (262,144). 97-99% of copied tokens are accepted. Code and prose copy almost nothing and stay within 0.5%.
Copy rounds of 15 tokens (16 columns) were faster still on the 4-bit build (352-356 tok/s on both edits once the
Q8_0 projections ran as two 8-column passes instead of the MMQ GEMM), but above 8 columns several ops take routes
that are not column-exact, and one edit's answer changed by a line wrap; so a copy was verified 7 tokens a round.
On the Tesla V100 the volta-revival-35B port (2026-12-16) made every op on the verify path column-exact up to 16, so a copy round now verifies up to 15 copied tokens; `ninfer_qwen4_exp_ngram_copy_test` passes at 15 with ids identical to plain decoding. Q5_K/Q6_K requant, router flags (DFlash2 + MTP + copies), greedy, 1,024 tokens, A B B A, byte-identical answers: an edited Python file **437-439 tok/s** against 280-297 with 7-token rounds, an edited shell script **532-537** against 330-344. The table above is the earlier 7-token build. Copies also run beside MTP alone (`--spec mtp --ngram-draft-tokens 15`, 2026-12-16): Q5_K/Q6_K with MTP3 494-511 / 543-547 tok/s on the two edits against 217 / 221 without copies, UD-Q4_K_XL's batch preset (MTP2, one request) 509 / 513 against 195 / 194, and Flash-Next (copy rounds capped at 7 tokens, its expert cache holding under 95% of the experts) 76-77 / 122 against 71 / 87; code and prose unchanged within 2%. Details in [performance.md](performance/measurement-log.md#tesla-v100-sm_70-qwen4-35b-a3b-n-gram-copies-beside-mtp-alone-2026-12-16).

**Q8_0 linears at verify widths on the tensor cores** (2026-12-07). From 5 columns (7 at K = 4096) to 16, the
Q8_0 attention, GDN and output projections run on `mma.m8n8k4` instead of the dp4a GEMV, with the GEMV's bits
in every column (`ggml_q8_hmma.cuh`; `NINFER_GGML_Q8_HMMA=0` turns it off). Alone, the 8192 x 2048 projection
takes 36.3 us at 8 columns against 42.7-47.7 and 45.3 us at 16 (one pass, where 16 columns used to need two).
Through `ninfer-serve` on the Q5_K/Q6_K-expert build with the router's flags (DFlash2 7 + n-gram copies,
`NINFER_SM70_TENSOR_CORES=1`), greedy, 512 tokens (1,200 for the edit), 200 W, no thermal throttling, A B B A,
byte-identical answers in every arm:

| tok/s, greedy | code | prose | Chinese | French | maths | edit a Python file |
|---|---:|---:|---:|---:|---:|---:|
| **tensor-core route** | **238.4-238.5** | **159.4** | **132.1** | **124.5-124.6** | **219.0-219.1** | **334.2-334.4** |
| dp4a GEMV | 234.8-235.0 | 158.6-158.7 | 131.8-131.9 | 124.3 | 215.9-216.0 | 326.3-326.4 |

On the Q8_0 artifact (experts served from RAM, same flags and prompts, A B B A, identical answers) the route
measured within the run-to-run spread: code 168.0-169.2 -> 169.3-169.4, maths 178.3-179.7 -> 180.0-180.2, the edit
247.4-251.4 -> 251.5, prose 138.1-139.0 -> 138.6-138.7, Chinese and French unchanged. The published Q8_0 figures
above are left as they were.

+0.2% to +2.4% on the Q5_K/Q6_K build: the Q8_0 projections are about a fifth of a verify round. The larger gain is that they are now
exact to 16 columns, one of the routes a 15-token copy round needs (below and `docs/maintainer/qwen4-exp-model.md`).
The tables above were measured before it and not re-run.

**Batch labelling on the UD-Q4_K_XL build** (`download-model.sh qwen4-35b-a3b-q4-k-xl`, 2026-12-05).
The 4-bit build's experts all fit in the V100's VRAM, so it serves many short requests at once. The job
is a shared 190-token instruction, a unique 150-word item and a one-word label, greedy, thinking off,
measured with the first 20 requests as warm-up. It ran through `ninfer-serve` with `--max-concurrency 8
--spec mtp --draft-tokens 2 --mtp-joint-acceptance --gdn-async-commit --shared-expert-stream
--gdn-head-map --moe-precast-input --kv-dtype int8 --max-context 32768`, at 200 W with no thermal
throttling:

| UD-Q4_K_XL on a Tesla V100, 160 requests | Requests/s |
|---|---:|
| **8 in flight**, `--prefill-batch-tokens 4096 --prefill-chunk 4096 --ngram-ram-mib auto` (3 runs) | **7.79-8.21** |
| 8 in flight, batched, n-gram table on disk (2 runs: cold, then in the page cache) | 6.17, 8.00 |
| 8 in flight, no batching (2 runs) | 4.82-4.85 |
| 1 in flight, the same flags (2 runs) | 5.37-5.38 |
| Qwen3.6-35B-A3B, the same job, 8 in flight (1 in flight) | 6.67 (5.85) |

Four changes give the gain. First, batched prefill (`--prefill-batch-tokens`): several prompts
prefill as one step, and a thinking-off prompt no longer takes a second two-token step. Second, the
sm_70 expert kernels for prefill-width calls: warp kernels that decode the K-quant experts straight
into tensor-core fragments with no block barriers (expert time per 340-token request 79 -> 62 ms).
Third, the dense projections' cuBLAS GEMMs run in slices of up to 4,096 tokens instead of 512. Fourth,
the n-gram table held in RAM (`--ngram-ram-mib auto`, 10.9 GiB). A finish also no longer waits for its
context-cache endpoint to be written to RAM, which had cost about 21 ms per request. On 2026-12-06 the
hyper-connection mix got its own sm_70 kernels for prefill widths (each operand converted to FP16 once,
four launches instead of the norm, two Linear calls, the gates and the collapse): one request at a time
went from 5.02-5.04 to 5.37-5.38 requests/s in the same session, and 8 in flight without batching from
4.64-4.70 to 4.82-4.85. The batched 8-in-flight rows did not move (7.97-8.25 without it, 7.96-8.27 with
it), so the 2026-12-05 figures stand. `NINFER_SM70_HC_MIX=0` returns to the composed route. Labels from
batched and unbatched runs agree to rounding, not bit for bit (see
[serving.md](serving.md#execution-behavior)); one request at a time, repeated runs and server starts
give the same labels. With one request in flight the build is still slower than Qwen3.6-35B-A3B
(5.37-5.38 against 5.85); with 8 it is faster (7.79-8.21 against 6.67). The Q8_0 build was not measured on
this job.

Before the port the same server (one request in flight) prefilled a unique 9.1K-token prompt in 3.06-3.07 s,
about 2,960-2,970 tok/s (request time with 8 tokens out, three prompts of 9,092-9,136 tokens; 3.09-3.10 s
with the composed hyper-connection mix, the same session). With the WMMA expert kernels and 512-token
GEMM slices it took 3.87-3.92 s. Since the volta-revival-35B port it prefills **4,840 tok/s** at 7.9K
(below). The labelling rates above were not re-measured on the port.

RTX 3090: NOT RUN.

**Prompt processing from volta-revival-35B** (2026-12-15/16). The sm_70 prefill kernels and defaults of
[ddominet's volta-revival-35B](https://github.com/ddominet/volta-revival-35B) (Apache-2.0) are ported:
tensor-core expert kernels for Q5_K, Q6_K and Q8_0, the four-query attention and its index scoring on the
tensor cores, FP16 dense and router projections, a chunked gated delta net, the hyper-connection kernels,
and wider prompt calls with expert frames lent to them. Every change is built only for `sm_70`. Measured
through `ninfer-serve`, one request, `NINFER_SM70_TENSOR_CORES=1` as the launcher sets, 200 W, peak 70 C,
no thermal throttling (only the power cap and idle reasons), A B B A against master, every needle-recall
answer correct. Prefill is prompt tokens over time to first token, on needle-recall prose:

| Prefill, tok/s | 7.9K tokens | 28.9K | 37.6K | 72.8K |
|---|---:|---:|---:|---:|
| **Q5_K/Q6_K-expert requant, the router's flags, port** | **4,725-4,726** | | **4,747-4,821** | **4,703-4,738** |
| Q5_K/Q6_K-expert requant, master | 2,742-2,967 | | 2,803-2,846 | 2,661-2,700 |
| **UD-Q4_K_XL, batch flags, port** | **4,800-4,840** | **4,830-4,839** | | |
| UD-Q4_K_XL, master | 3,142-3,165 | 2,954-2,989 | | |

The Q5_K/Q6_K build ran the router's flags: DFlash2 K7 + n-gram copies 15, INT8 KV, a 524,288-token
context, `--prefill-chunk 4096`, one lane. Its first leg at 7.9K was cold (3,777-3,824) and is left out
of the range. The UD-Q4_K_XL build ran the batch flags: MTP2, `--max-concurrency 8 --prefill-chunk 4096
--prefill-batch-tokens 4096`, INT8 KV, a 32,768-token context. The Q8_0 build was not re-measured.

Decode is unchanged to slightly better, and the differences follow how many drafts were accepted, not the
kernels. Three 256-token prompts (code / story / explainer): the Q5_K/Q6_K build 204-205 / 118 / 159
tok/s against master's 193 / 117 / 144, the UD-Q4_K_XL build 179 / 127 / 158 against 167 / 122.5 / 145.

Quality, on the router's Q5_K/Q6_K requant with the router flags: against a reference with FP32 math (master with `NINFER_SM70_TENSOR_CORES=0`), over 28 prompts
and the top 20 logprobs, the port's mean KL is **0.0100** and master's with the tensor cores 0.0153 (lower
is closer). On a 190-item task set (GSM8K 148, AIME25 19, tool calls 9) the port scores 176/190 and
master 175/190. Flash-Next's prefill did not change (900-938 tok/s at 8K on both builds). Returning an edited file is faster too: a copy round now verifies up to 15 copied tokens instead of 7 (every op on the `sm_70` verify path is column-exact to 16; `ninfer_qwen4_exp_ngram_copy_test` passes at 15 with ids identical to plain decoding). Q5_K/Q6_K, router flags (DFlash2 + MTP + n-gram copies), greedy, 1,024 tokens, A B B A: an edited Python file **437-439 tok/s** against 280-297 and an edited shell script **532-537** against 330-344, byte-identical output.

RTX 3090: NOT RUN (every change is `sm_70` only; an RTX 3090 build takes master's code).

### What limits Flash-Next here

About a quarter of the 24,576 routed experts do not fit in VRAM. Those live in pinned host RAM and
come over the PCIe link when needed.

- **Decode** barely touches the link. The expert cache hits 97-99% after a prompt and 99.6-100% in
  steady decode, and the CPU computes the misses.
- **Prefill** routes almost every expert of every layer, so each 8,192-token call streams every
  expert it does not have cached. With 8,192-token calls the expert compute dominates: in a
  16K-token prompt the GPU ran kernels for 12.7 of 15.9 s, and the link was busy 5.9 s alongside.
  Short prompts (under ~1K tokens) are dominated by fixed costs:
  the n-gram reads, the first layers, and the link.
- **After a long prompt**, the VRAM the prompt borrowed comes back empty and decode fills it with
  the experts it actually uses. Refilling it in one burst stalled the first seconds of decode on
  this link.

### MiniCPM5 standalone lookup

On the combined MiniCPM5 series, [`--ngram-draft-tokens 7`](performance/measurement-log.md#minicpm5-standalone-lookup) raised seeded file-copy decode from 215.4 to 301.7 tok/s on an 80-SM V100. Chat slowed by 1.2%.

## Limits

- **Linux only, prebuilt or from source.** The release archive is `ninfer-v100-linux-x64-<version>.tar.gz`; `scripts/v100_build.sh` builds the same thing from a checkout.
- **Linux only on the V100.** It was tested on Ubuntu 24.04 with CUDA 12.9 (a 16-thread host).
- **Tensor cores change prefill's rounding.** Prefill runs on the V100's FP16 tensor cores, for every
  model. Its output is close to the emulated kernels' but not bit for bit;
  `NINFER_SM70_TENSOR_CORES=0` returns to those, at slower prefill.
- **Ampere instructions are emulated.** `cp.async`, `ldmatrix` and BF16/INT8 `mma` are emulated on
  Volta. Paths that have not been moved to cuBLAS, to the V100's FP16 tensor cores, or to a
  CUDA-core kernel run correctly but slowly; these are mainly prompt tails under 129 tokens for the
  27B.
- **One request at a time** has been measured for Flash-Next. More (`NINFER_CONCURRENCY`, up to 8)
  are allowed but have not been tuned on the V100. Inkling-2-Mini batches up to 16 requests
  (`--max-concurrency 16`), without DSpark or adapters at N > 1.
- **Known `sm_70` test failures:**
  - `capped_prefill_steps` and `explicit_positions_equal_rope_delta_path`: workspace `bad_alloc`
    with the cuBLAS prefill route.
  - `gdn_input_proj_conv_record` (Q8, B=1, T=16). Flash-Next does not use it.

## Methodology and sources

The [comparison charts](#comparison-charts) set NInfer (ashalliants/ninfer-3090) beside every other
engine that runs these models on one 32 GB Tesla V100: competitors we ran on our own box, and, where
we could not, figures their authors or users published. A chart marks the second kind "reported" and
draws it hatched. Those were not re-run here, and their machines, quants, prompts and context sizes
differ; each row below says how.

**Our box.** One Tesla V100-PCIE-32GB on a PCIe Gen3 x4 OCuLink eGPU link (3.3 GB/s host to device),
a Linux host with 59 GiB of RAM, a **200 W** power limit unless a row says otherwise. Decode is one
request, greedy unless marked, 300 output tokens, warm. Prefill sends a fresh prompt each time, so
no prefix is reused.

**Prompts.** Story, code, Chinese, French and thinking are the project's five 300-token prompts.
Conversation (temperature 0.6) and structured JSON are Lapilli's basalt-bench fixtures (seed 7); the
JSON prompt runs to 7.2-7.6K output tokens. Speculative decoding speeds code and JSON more than prose,
so every decode chart is per prompt.

**Headline speed-ups.** `v100-headline.svg` divides our speed by the fastest other engine's for each
model. Decode is the geometric mean of the per-prompt ratios, taking each engine's fastest measured
mode for each prompt; the chart prints the range of the per-prompt ratios beside it. The generator
computes every ratio from the per-prompt figures in `tools/docs/v100_charts.json`, so the headline
can't disagree with the per-model charts.

### Our measurements

| Model | Build or PR | Decode (tok/s) | Prefill (tok/s) |
|---|---|---|---|
| Qwen3.8-27B | master `d309f3d8`, 2026-11-25, router flags (`--gdn-state-fp16 --prefill-cublas`, INT8 KV, 262,144 context) | DFlash2 K7 + n-gram 15: story 61.5, code 147.0, Chinese 41.4, French 69.0, thinking 116.5, conversation 103.5, JSON 190.0. MTP3: 71.9 / 110.2 / 73.5 / 78.9 / 97.0 / 90.0 / 126.1 | 951-958 at 4.2K, 946 at 13.4K |
| Qwen3.8-27B, long context | `3c6a616d` with #608/#609 | MTP3 84.6 at 4,215 tokens, 69.5 at 42,663, 56.7 at 172,487 (master before them: 75.9 / 53.0 / 26.4) | |
| Qwen3.8-Flash-Next | `fdcac347` (#611), like-for-like with Lapilli: 150-token thinking budget | story 89.2, code 126.0, Chinese 83.6, French 84.3, thinking 120.0; 129.6 on code with the router's flags | ~990 at 3.8K (250 W, 2026-11-18) |
| Qwen3.6-35B-A3B | #614 (MTP3 + draft head, `rk4v4` KV, the default), #618 (DFlash K7), #621 (prefill) | MTP3: story 172.6, code 253.7, Chinese 189.5, French 191.0, thinking 265.0, conversation 192.7, JSON 302.9; DFlash K7: JSON 319.1, code 233.6; plain 155. Two requests at once: 197.5-200.4 total | 3,984 at 4.2K, 3,866 at 13.4K, 3,118 at 40.2K |
| Inkling-2-Mini | decode 2026-11-28 (MXFP8 experts and per-entry NVFP4 verify); prefill since #596 (2026-11-24, `--prefill-cublas`) | DSpark 112.5, plain 79.8: average over 12 chats at 262,144 context with vision and INT8 KV, byte-exact UD-Q8_K_XL repack | 2,727 at 8K with `--prefill-chunk 8192` (131,072 context); 2,170 at 8K and 1,962 at 1K with the default chunk 2048 |
| Qwen4-35B-A3B | Q8_0: #726 (DFlash2 beside MTP, 2026-12-05) and the tensor-core expert kernels (#727); UD-Q4_K_XL: #728 and #729 (2026-12-06); prefill of UD-Q4_K_XL and the Q5_K/Q6_K requant: the volta-revival-35B port (2026-12-16). 200 W, `--cpu-verify-misses` on Q8_0, temperature 0.6 seed 7 | DFlash2 + MTP: story 105.2, code 163.2, Chinese 95.8, French 108.5, thinking 163.1 (greedy maths 253.6). MTP2: 110.0 / 139.7 / 103.9 / 112.0 / 133.8. First serving build: 84 / 98 / 79 / 86 / 103. Batch labelling, UD-Q4_K_XL: 7.79-8.21 requests/s with 8 in flight, 5.37-5.38 one at a time | Q8_0: 1,269-1,342 at 285K, 933-965 at 9.1K. UD-Q4_K_XL: 4,800-4,840 at 7.9K, 4,830-4,839 at 28.9K. Q5_K/Q6_K requant: 4,747-4,821 at 37.6K |

### Competitors measured on our box

| Engine | Model and quant | Conditions | Decode (tok/s) | Prefill (tok/s) |
|---|---|---|---|---|
| Lapilli ([chris83-dev/lapilli-v100 @ f9b7dd09](https://github.com/chris83-dev/lapilli-v100/tree/f9b7dd093a9ff018bc68f177f81a1d27d3ffec91)), 2026-11-25 | Qwen3.8-27B, its QUASAR NVFP4 pack (21.1 GB; ours is the 19.0 GB Q4/Q5 mix) | `serve.server`, DFlash2 (its default), INT8 KV, 262,144 context, vision off; our prompts | story 69.0, code 119.9, Chinese 48.3, French 66.1, thinking 96.2, conversation 83.5, JSON 175.8. A second run: story 69.3, code 123.0, thinking 97.2 | 699 at 4.2K, 680 at 13.4K |
| Lapilli f9b7dd09, 2026-11-23 | Qwen3.8-Flash-Next, Unsloth UD-IQ2_XS (ours: ISTA-DASLab GSQ-RCO IQ2_XS repacked, the same size class) | INT8 KV, 128K context, 8-token speculation, 150-token thinking budget | story 86.8, code 124.7, Chinese 83.3, French 78.4, thinking 119.8 | not measured (the pack has since been deleted) |
| llama.cpp `36d818e16` | Qwen3.6-35B-A3B, ggml-org Q4_K_M with its MTP and DFlash Q8_0 sidecars | same prompts; MTP n3, MTP n2, DFlash n7 and plain | MTP n3: 118 / 181 / 135 / 132 / 177 / 130 / 201; MTP n2: 131 / 166 / 134 / 135 / 168 / 140 / 179; DFlash n7: 89 / 195 / 66 / 96 / 166 / 90 / 293 (story / code / Chinese / French / thinking / conversation / JSON); plain 98 | 2,745 at 4.2K (default batch), 3,280 at 4.2K with `-ub 2048 -b 4096`, 3,250 at 13K, 2,326 at 50K |

Lapilli does not run Qwen3.6-35B-A3B. The charts take llama.cpp's fastest mode for each prompt.

### Third-party reported figures (single V100 32 GB)

Searched 2026-11-23: GitHub (repos, READMEs, issues), Hugging Face model cards and discussions, blogs,
and Reddit through the Lapilli community write-ups. No V100 figures turned up for mainline vLLM,
SGLang, ExLlama, TensorRT-LLM, MLC or Ollama for these models. Tell us about one we missed and we'll
add it.

**Inkling-2-Mini** (charted):

| Engine | Source (pinned) | Hardware and quant | Decode (tok/s) | Prefill (tok/s) | Caveat |
|---|---|---|---|---|---|
| Strata | [HF card, rev 04996a1e](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/blob/04996a1e2c45009b6a04f2af126cb6bdb2ba3587/README.md), modified 2026-11-22 | "Tesla V100 32 GB", variant and power not stated; SQ-20 (19.35 GB) / SQ-10 (10.47 GB) packs, smaller than our 23.9 GB Q8_K_XL; the card reports SQ-20 matching the original on its own tests, SQ-10 at +0.32 perplexity | 70.5 (DSpark / "W=4 Beam" draft decoding; pack and prompt not stated) | **2,287** (SQ-20), 2,265 (SQ-10), "highest measured"; prompt length not stated | The card's source still has "VERIFY before publishing" comments. **Higher than our 2,170 at the default chunk; below our 2,727 with `--prefill-chunk 8192`.** |
| Lapilli Inkling port (Csavoldi) | [lapilli-v100 community page](https://github.com/chris83-dev/lapilli-v100/blob/f9b7dd093a9ff018bc68f177f81a1d27d3ffec91/docs/community/inkling2-mini.md); [INKLING2.md @ e2e5cc5](https://github.com/Csavoldi/lapilli-inkling/blob/e2e5cc5a3ff7/INKLING2.md), validated 2026-11-21 | V100 PCIe 32 GB; official NVFP4 experts, dense MXFP8 to Q8_0 | 69 at empty context (60.5 at 42K, 44.4 at 165K), no drafts | 850 short prompt, 439 at 42K, 211 at 165K | 512K context configured |
| llama.cpp, realugbun `inkling2-speed` fork | [README @ 2eb2530](https://github.com/realugbun/llama.cpp/blob/2eb2530ec4da/README.md), branch head 2026-11-21 | "Tesla V100 32 GB"; Unsloth UD-Q4_K_XL | 50.7 tg128 (49.0 at 8K depth, 35.4 at 128K) | 1,185 pp512 (1,044 at 8K depth) | `llama-bench -fa 1 -ngl 99`, f16 KV; a smaller quant than ours |
| llama.cpp mainline, measured by realugbun | same README | same | 32.0 (30.8 at 8K, 21.1 at 128K) | 725 pp512 (436 at 8K depth) | upstream commit not named |

**Qwen3.8-Flash-Next** (the two TTFT-derived prefill figures are charted; decode is listed only):

| Engine | Source (pinned) | Hardware and quant | Decode (tok/s) | Prefill (tok/s) | Caveat |
|---|---|---|---|---|---|
| FNFL (bitexploder) | [README @ 2fc45b8](https://github.com/bitexploder/fnfl-v100/blob/2fc45b8691ecec300476b24cde289b33d7eee9d5/README.md#which-setup-for-your-cards) | one 32 GB PCIe card, PCIe 3.0 x8, 128 GB RAM; ISTA-DASLab IQ3_XXS | **106.8** "poetry" at 131K, no vision; about 82 at 262K with vision; DeepSWE average 79 | 346 (DeepSWE average, KV in host RAM) | Larger quant, twice our RAM and twice our link width. FNFL calls its expert cache experimental. |
| Lapilli (user nebod99) | [lapilli-v100 community page](https://github.com/chris83-dev/lapilli-v100/blob/f9b7dd093a9ff018bc68f177f81a1d27d3ffec91/docs/community/one-v100-pcie-linux.md) | V100 PCIe 32 GB, i9-10940X, 96 GB; GSQ-RCO IQ3_S | 100.9 thinking, 7,242-token prompt, 128K context | TTFT 8.7 s for 7,242 tokens: about 830, *derived by us*, includes overheads | Lapilli v0.4 (`7588701`); larger quant |
| Strata (same user and test) | same page | same; Strata's IQ3_S GGUF | 55.6 | TTFT 22.6 s: about 320, derived by us | Strata version not given |

**Qwen4-35B-A3B** (charted; searched 2026-12-06):

| Engine | Source (pinned) | Hardware and quant | Decode (tok/s) | Prefill (tok/s) | Caveat |
|---|---|---|---|---|---|
| llama.cpp (CUDA 12.8 build) | [llamaperf report 7f0a0ea9](https://llamaperf.com/report/7f0a0ea9-ccba-41d6-9c43-e3a3fd491dce), 2026-12-05, from a [r/LocalLLaMA thread](https://old.reddit.com/r/LocalLLaMA/comments/1ydpert/qwen4_instruction_following) | "a single Tesla V100 32GB", 192 GB RAM; Q6_K_XL with Q8_0 engram (engram on the CPU), and UD-Q4_K_XL | **103.80** (Q4_K_XL, 128K context); 96.29 short-prompt (Q6_K_XL, MTP 2, 16K; 74.73 without MTP) | not reported | prompt not stated; MTP use not stated for the 103.80 run; version, power and PCIe/SXM2 not stated |
| Project Maya (PR #1539) | [README @ 340796c](https://github.com/Encapsulate/qwen4-35b-a3b-maya-v100/blob/340796c3586e/README.md) | V100-SXM2 32 GB, 512 GB RAM; Q8_0 (Heretic fine-tune), experts tiered VRAM/CPU | 47.6 with the MTP drafter at 20K; 33-35 without | 15-17 on short prompts, cold | MTP faults above 20,480 cells; power not stated |
| not stated | [llamaperf report 84de2edf](https://llamaperf.com/report/84de2edf-066f-4531-9336-85fb61dc431c), 2026-12-04 | "V100 32GB"; UD-Q4_K_XL, experts in host RAM | 34.0 | not reported | engine, context and prompt not stated |

Listed only (16 GB cards or several cards; not comparable with one 32 GB card):

| Engine | Source | Hardware and quant | Decode (tok/s) | Prefill (tok/s) |
|---|---|---|---|---|
| Strata 0.1.73 (PR 7774) | [BatchOne blog](https://batchone.dev/blog/qwen4-35b-a3b-v100/), 2026-12-04 | one V100 **16 GB**, 120 GB RAM; UD-Q4_K_XL, MTP `--spec 4` | 103.5 code, 66.2 prose at 32K; 102.3 / 62.3 at 260K | 1,363 at 32K to 1,382 at 260K |
| llama.cpp b12966 (same post) | same | same | 50.8 code, 40.5 prose at 32K; 29.0 / 19.7 at 260K | 201.5 at 32K, 132.7 at 260K |
| Strata q4_lite (PR 7774) | [lifeidle benchmark matrix @ 63413e2](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks/blob/63413e28c30d/assets/BENCHMARKS.md) | one V100 **16 GB**; UD-Q4_K_M, 256K | 77.8 | 2,498-2,606 (length not stated) |
| sfnx 57b5083 (`FNX_NCARD=2`) | [issue #31](https://github.com/johnfink8/sfnx/issues/31), 2026-12-05 | **two** V100-PCIE-32GB, Gen3, no NVLink; UD-Q4_K_XL (and Q8_0), MTP + lookup | 249.4 code, 189.0 prose (Q8_0: 231.0 code) | 4,965 at 10.3K, 5,058 at 102K, 4,427 at 204K |
| SGLang-V100 | [AGI Hunt post](https://agihunt.info/en/p/1a245b558b35b2f006342ec7ff6) | **four** V100 32 GB, NVLink | 293-308 on maths (peak 362), speculative decoding | not reported |

**Qwen3.8-27B** (listed only; the chart uses our same-box Lapilli run):

| Engine | Source (pinned) | Hardware and quant | Decode (tok/s) | Prefill (tok/s) |
|---|---|---|---|---|
| Lapilli (author) | [README @ f9b7dd0](https://github.com/chris83-dev/lapilli-v100/blob/f9b7dd093a9ff018bc68f177f81a1d27d3ffec91/README.md#measured-details) | V100-SXM2-32GB, Windows; NVFP4 pack | DFlash2: conversation 88, structured 186, prose 66 | 697 at 16K, 637 at 32K |
| llama.cpp + MTP (sneeppy) | [README @ 7db20b2](https://github.com/sneeppy/Qwen3.8-27B-v100/blob/7db20b2c49b1/README.md) | V100-SXM2-32GB; UD-Q4_K_M | MTP3: 65.07 at 1K, 42.22 at 128K; plain 35.95 | not reported |
| llama.cpp (miyagadget) | [blog](https://miyagadget.page/en/blog/2026/09/04/tesla-v100-32gb-qwen38-27b-benchmark-en/) | V100-PCIE-32GB; UD-Q4_K_XL | 33.41 plain | 826 (766 at 4K depth) |
| 1Cat-vLLM 1.5.1 | [issue #1087](https://github.com/1CatAI/1Cat-vLLM/issues/1087) | V100-PCIE-32GB; QUASAR NVFP4, fp8 KV | 29.3 plain | 1,055 at 2.9K, 929 at 6.9K, 847 at 29.4K |

Multi-GPU and 16 GB results (FNFL and pentaCoxian on two cards, wangxso and 1Cat-vLLM on 2 to 6
cards, V100 16 GB reports for Lapilli and Strata) are left out: only one 32 GB card is comparable.

### How to read them

- **Prefill depends on prompt length.** Reported prefill figures range from pp512 to 16K prompts;
  each row gives its length.
- **Drafted decode depends on the text.** Code and JSON accept more drafts than prose, so we compare
  per prompt, on one box, wherever we could.
- **Exactness.** NInfer's MTP, DFlash2 and DSpark verify every token against the target model, so
  speculation never accepts a token the model would not have chosen in that round. On the V100 the
  Qwen3.8-27B's verify rounds compute attention and the Gated DeltaNet recurrence at the round's
  width, which differs from one-column decode at the noise floor, so long greedy text can part from
  plain decode at a near-tie ([volta-port.md](maintainer/volta-port.md#validating-on-a-v100)); on the
  RTX 3090 it is bit for bit the same. Our Inkling-2-Mini
  is a byte-exact repack of UD-Q8_K_XL, the largest quant listed; smaller quants usually decode faster.
- **Power.** Our figures are at 200 W unless marked. Most third-party reports give no power limit.
