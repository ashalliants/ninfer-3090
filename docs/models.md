# Supported models

What each model is, where its files come from and how to run it. For speeds, see [performance](performance.md).

## At a glance

`download-model NAME` fetches a pinned, checked file. Where the "Start" column has a tick, `run NAME` starts it. A dash means
not supported or never run.

| Model | NAME | Disk | RTX 3090 | Tesla V100 | Images | Start |
|---|---|---:|:---:|:---:|:---:|:---:|
| **Qwen3.8-27B** (recommended) | `qwen38-27b` | 18 GiB | ✓ | ✓ | ✓ | ✓ |
| Qwen3.8-27B, NVIDIA QAD: more accurate, slower | `qwen38-27b-qad` | 19 GiB | not measured | ✓ | ✓ | ✓ |
| Qwen3.6-35B-A3B | `qwen36-35b-a3b` | 21 GiB | ✓ | ✓ | ✓ | ✓ |
| Qwen4-35B-A3B, UD-IQ4_XS: fastest on a 3090 | `qwen4-35b-a3b-iq4-xs` | 30 GiB | ✓ | — | — | [command](../model-cards/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/README.md#run-it) |
| Qwen4-35B-A3B, UD-Q4_K_XL | `qwen4-35b-a3b-q4-k-xl` | 34 GiB | ✓ | ✓ | — | [command](../model-cards/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/README.md#run-it) |
| Qwen4-35B-A3B, Q8_0: most precise | `qwen4-35b-a3b` | 58 GiB | not measured | ✓ | ✓ | ✓ on the V100 |
| Muse Glimmer 1.5 30B | `glimmer15` | 22 GiB | ✓ | — | ✓ | ✓ |
| Inkling-2-Mini 26B | `inkling2-mini` | 23 GiB | ✓ | ✓ | ✓ | [command](#inkling-2-mini-new-v100-and-rtx-3090) |
| Qwen3.8-Flash-Next, 2-bit | `qwen38-flash-next` | 65 GiB | ✓ | ✓ | ✓ | ✓ |
| Qwen3.8-Flash-Next, 3-bit | `qwen38-flash-next-iq3` | 80 GiB | ✓ | ✓ | — | ✓ |
| NemoChonk-Nano-95B | `nemochonk` | 56 GiB | ✓ | — | — | ✓ |
| Ternary Bonsai 2.5 27B | `bonsai2-27b` | 9 GiB | ran as Bonsai 2 | ✓ | ✓ | [command](../model-cards/Ternary-Bonsai-2-27B-NInfer-3090/README.md) |
| Qwen3.6-27B | `qwen36-27b` | 16 GiB | ✓ | — | ✓ | run `ninfer-serve` directly |

Flash-Next's and NemoChonk's files belong on an NVMe drive, and both want 64 GB of RAM.
Glimmer's images need v0.28.1 or newer.

## Models

The same models with their pinned files, sources and caveats.

| Model | Artifact | Size | Notes |
|---|---|---:|---|
| **Qwen3.8-27B** | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen3.8-27B-NInfer-3090/tree/349987303604180bef448d0accbb838b4465d862) | 17.68 GiB | **Recommended.** Validated at C1–C8 with ReplaySSM. This fork's [3090 conversion](../model-cards/Qwen3.8-27B-NInfer-3090/README.md): imatrix-weighted encoder, 4-bit embedding, 6-bit head. Carries vision, MTP and the DFlash2 bundle for `--spec dflash2` |
| **Qwen3.8-27B, NVIDIA NVFP4 QAD** (new) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100/tree/ca21fddeb4077f717f23505144005901f7339a5f) | 18.99 GiB | **Higher accuracy, slower.** NVIDIA's [quantization-aware-distilled NVFP4/FP8 checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) imported exactly ([model card](../model-cards/Qwen3.8-27B-NVFP4-QAD-NInfer-V100/README.md)), with vision, MTP and the row above's DFlash2 drafter. Lower perplexity than the row above on every domain measured; on a V100 MTP3 decodes 99 tok/s on code against its 110 (DFlash2, `NINFER_SPEC=dflash2`: 124 on code, slower than MTP3 on prose). Measured on the Tesla V100; not yet on the RTX 3090 |
| Ternary Bonsai 2.5 27B | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Ternary-Bonsai-2-27B-NInfer-3090/tree/31c41bc865cfbb6e32ec8d99708994c0061ae92b) | 8.87 GiB | Prism ML's ternary Qwen3.8-27B (2.125 bits per weight), Bonsai 2's successor, this fork's [conversion](../model-cards/Ternary-Bonsai-2-27B-NInfer-3090/README.md) with vision, ProCreations' Bonsai 2 MTP and DFlash2 heads and a proposal head. 6.7 GiB of weights. On a Tesla V100: 34.0 tok/s plain, 85.1 with MTP3. The RTX 3090 figures elsewhere in this README were measured on [Bonsai 2](https://huggingface.co/WarlaxZ/Ternary-Bonsai-2-27B-NInfer-3090/tree/983a9be22f3623f3a2799655741d2a92db86d37d) (2.5: NOT RUN on the 3090). Run it with `ninfer` or `ninfer-serve` directly: it has no `run.bat` profile yet |
| Qwen3.6-35B-A3B | [pinned v3 artifact](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer/tree/ee4495803bc4f8015b8a7e22d4cf9b67de8e27c6) | 21.23 GiB | Carries the DFlash bundle for `--spec dflash` |
| Qwen3.6-27B | [pinned v3 artifact](https://huggingface.co/neroued/Qwen3.6-27B-NInfer/tree/3e3d9a3951c452c1ca80bd7a2860c7f3bfc5a829) | 16.29 GiB | Supported with more runtime headroom |
| Qwen3.8-Flash-Next (preview) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen3.8-Flash-Next-NInfer-3090/tree/c7dfb9694fc3cb3d40298afbfe2e3a8c172241fa) | 38.20 GiB in two files + 27.13 GiB n-gram volume | Windows, one request at a time (up to eight opt-in), 64 GB RAM. This fork's [exact conversion](../model-cards/Qwen3.8-Flash-Next-NInfer-3090/README.md) of the GSQ-RCO IQ2_XS GGUF with the MTP drafter and vision tower. Keep the n-gram volume on NVMe |
| **Inkling-2-Mini** (new, V100 and RTX 3090) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Inkling-2-Mini-NInfer-V100/tree/e348ad671599db1db110447b9d9ebfb898070f67) | 22.27 GiB with DSpark and vision | Tesla V100 32 GB (Linux, up to 16 requests at once) or RTX 3090 (measured under WSL and on Windows). This fork's [exact conversion](../model-cards/Inkling-2-Mini-NInfer-V100/README.md) of Unsloth's UD-Q8_K_XL GGUF: lossless, unpacking the expert records reproduces every source tensor byte for byte. See [Inkling-2-Mini](#inkling-2-mini-new-v100-and-rtx-3090) |
| Qwen3.8-Flash-Next, UD-IQ3_XXS (preview) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-3090/tree/196f11834dfe4fc21342f0255bcee034a5120ae7) | 53.17 GiB in two files + the 27.13 GiB n-gram volume of the row above | Windows, one request at a time (up to eight opt-in, not measured), 64 GB RAM (about 42 GiB available), text only. This fork's [conversion](../model-cards/Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-3090/README.md) of Unsloth's Dynamic v3.1 UD-IQ3_XXS GGUF with the MTP drafter: lower perplexity than the row above, about half the speed |
| **Qwen4-35B-A3B, UD-Q4_K_XL** (new, RTX 3090) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/tree/32968213d0d64711b23333074e4a13ed751fc937) | 23.58 GiB + a 10.90 GiB n-gram volume | Unsloth's Dynamic UD-Q4_K_XL GGUF (Q4_K/Q5_K/Q6_K experts) with the MTP drafter (Qwen's 2026-12-07 update since that day; re-download an older copy), text only, measured under WSL with 32 GB of RAM with the earlier drafter (NOT RE-MEASURED with the update). See the [model card](../model-cards/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/README.md); `download-model qwen4-35b-a3b-q4-k-xl` fetches it |
| **Qwen4-35B-A3B, UD-IQ4_XS** (new, RTX 3090) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/tree/e5aed9bde549e1bcf980d2ac4f7ca9fefc703494) | 19.47 GiB + a 10.90 GiB n-gram volume | Unsloth's Dynamic UD-IQ4_XS GGUF (IQ4_XS/Q4_K experts, all resident in VRAM) with the MTP drafter (Qwen's 2026-12-07 update since that day; re-download an older copy), text only, measured under WSL with 32 GB of RAM: **269.3 tok/s** with DFlash2 beside MTP, 248.6 with MTP2, 171.4 with no drafts (five-prompt greedy mean, 315 W, the earlier drafter; NOT RE-MEASURED with the update). See the [model card](../model-cards/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/README.md); `download-model qwen4-35b-a3b-iq4-xs` fetches it. |
| **Qwen4-35B-A3B** (new, Tesla V100) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-NInfer-V100/tree/ba1040f43473854ca29ca16da799b73b05ca73fe) | 39.5 GB in two files + a 21.8 GB n-gram volume + RadixArk's 0.8 GB DFlash2 drafter | Qwen's 35B-A3B MoE from Unsloth's Q8_0 GGUF, streamed from Hugging Face during conversion, with the MTP drafter (Qwen's 2026-12-07 update since that day: MTP3 alone +12% on the V100; re-download an older copy) and the vision tower (images and video, `--vision`); the download adds RadixArk's DFlash2 drafter (from their repository), which the launcher drafts with beside MTP. Linux, one request at a time (up to eight opt-in; two were measured), 1,048,576 context, 31.9 GiB of pinned host RAM for the experts. RTX 3090: NOT RUN. See the [maintainer doc](maintainer/qwen4-exp-model.md#qwen4-35b-a3b-from-unsloths-q8_0-gguf) |
| **Muse Glimmer 1.5** (new, RTX 3090) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090/tree/4100f4710509a898dd6334d93e4192b214dd37da) | 21.83 GiB with Meta's DFlash2 drafter and vision tower | Meta's 30B dense model (2026-12-18) from its INT4 QAT weights, re-encoded as Q4_K without re-rounding a code, so the artifact holds the weights as trained. With Meta's DFlash2 drafter for `--spec dflash2` (3.3x on chat), its wide projections at Q4_K. Text and images, the vision tower kept in RAM between images. `k8i4` KV (the launcher's default) or BF16, one or several requests at once. Tree verification works with both. KL divergence 0.0008 against an FP32 reference of the same weights. See the [maintainer doc](maintainer/glimmer-model.md) |
| **NemoChonk-Nano-95B-A7B** (preview, RTX 3090) | [pinned v3 artifact](https://huggingface.co/WarlaxZ/NemoChonk-Nano-95B-A7B-NInfer-3090/tree/cf8e8183b97d1158ed2d73a0025a08dcf0506689) | 55.69 GiB in two files | Mistral 5 Nano Preview (95.2B total, 6.7B active) from Mistral's official MXFP4 checkpoint, converted losslessly: the routed experts byte for byte, the MXFP8 linears as their coded values. About 6.1 GB of dense weights on the card (coded in fewer bytes at load, every value kept); the 44.6 GiB of routed experts pinned in RAM with the most-used cached in VRAM (with less RAM, each in one of the two, or partly read from the artifact). Four requests at once, text only; 62 tok/s for one stream and 105 in total for four on Windows with 64 GB of RAM, or 71 tok/s when set to serve one request at a time. See the [model card](../model-cards/NemoChonk-Nano-95B-A7B-NInfer-3090/README.md) |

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
byte, and installs the maintained chat template ([weight conversion](weight-conversion.md#upgrade-an-existing-v2-artifact)).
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
([figures](performance/measurement-log.md#rtx-3090-sm_86-nemochonk-nano-95b-a7b-2026-12-22)). The model's architecture and the state of its
support are in the [maintainer doc](maintainer/nemochonk-model.md); its license is Mistral's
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

That decodes 3.3x faster than without the drafter: 162.5 tok/s over eight chats and 253.1 on code
(measured with the `bf16` cache). It is this command, which fits the context to the card:
593,920 tokens on a Windows desktop with 2 GB of the card in use.

```
ninfer-serve glimmer15-vision.ninfer --kv-dtype k8i4 --max-context 1048576 --fit-context 32768 --vram-headroom-mib 1024 --prefill-chunk 4096 \
    --spec dflash2 --draft-tokens 15 --adaptive-draft-tokens 7 --ngram-draft-tokens 15 \
    --vision --vision-residency overlay
```

The KV cache is `k8i4`, which holds 2.5 times the tokens of the exact `bf16` one and decodes as fast. It is slightly lossy:
over 18,423 tokens of text its top choice matched the exact cache's 97.4% of the time. `NINFER_KV_DTYPE=bf16` goes back,
with 214,016 tokens on that desktop ([measurements](performance/measurement-log.md#muse-glimmer-15-the-k8i4-cache-by-default-and-draft-trees-for-it-and-for-sampled-requests-rtx-3090-2026-12-30)).

It reads images in messages and tool results. The vision tower waits in pinned RAM (3.6 GiB) and borrows VRAM
only while it encodes. A new 1280x720 image takes 0.48 s to encode, a
4000x3000 one 1.8 s ([measurements](performance/measurement-log.md#muse-glimmer-15-images-encode-in-40-less-time-rtx-3090-2026-12-30)). It takes no
video. A `glimmer15.ninfer` downloaded before 2026-12-24 is text only and still runs; download again for images.

`NINFER_SPEC=none scripts/run.sh glimmer15` serves the longest context instead: the model's full 1,048,576 tokens, at 49.2
tok/s (with `bf16`), reading prompts at 2.9k tok/s. Very long prompts are slower: a 1,040,319-token one took 27 minutes to read, then decoded at 27 tok/s
([measurements](performance/measurement-log.md#muse-glimmer-15-up-to-1048576-tokens-rtx-3090-2026-12-30)). The launcher keeps 1 GiB of the card free, which matters under WSL
and Windows, where the default lets the KV pool spill into system RAM. To build the artifact yourself,
convert Meta's checkpoint ([steps](maintainer/glimmer-model.md#weights)).

`NINFER_CONCURRENCY=4 scripts/run.sh glimmer15` serves four requests at once from one shared KV pool,
prefill and decode batched together: 446 tok/s in all with DFlash2 (140 each), 486 at eight lanes, and
2.78k tok/s of prefill across four prompts arriving together. From three lanes the launcher drafts 7
tokens a round, and from five it prefills in 1,024-token chunks so DFlash2 fits beside the extra lanes
on a 24 GB card ([measurements](performance/measurement-log.md#rtx-3090-sm_86-muse-glimmer-15-several-requests-at-once-2026-12-20)).

`glimmer15-uncensored` in place of `glimmer15`, in both scripts, serves the same model with an 8 MB LoRA
adapter made to remove its refusals
([grumd0's](https://huggingface.co/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA), Apache-2.0,
downloaded from their repository). A request that sends `"lora": ""` gets the original model
([measurements](serving.md#lora-on-muse-glimmer-15)).

The target verifies every token. Its verify linears read each weight once for all 16 columns on the
int8 tensor cores, which halves a verify layer's time (up to 64 columns, so several requests verify in one batch); the drafter's wide projections run on the same
kernel, and the engine switches between 15 and 7 drafts by recent acceptance. Tool calls, reasoning effort (`low` to `xhigh`) and the full
chat template work as Meta's reference does ([maintainer doc](maintainer/glimmer-model.md)).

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
  their values ([KV value centring](maintainer/kv-value-centring.md#inkling-2), on by default with them), which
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

The [model card](../model-cards/Inkling-2-Mini-NInfer-V100/README.md) has the file hashes and sources. To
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
[docs/maintainer/inkling2-model.md](maintainer/inkling2-model.md).

### MiniCPM5 D128 KV cache

On the combined MiniCPM5 series, [`--kv-dtype k8i4`](performance/measurement-log.md#minicpm5-d128-kv-cache) raised decode from 103.7 to 166.5–167.0 tok/s at 6,144 input tokens on an 80-SM V100, measured before its values were stored rotated. Shorter inputs gave mixed results.

### MiniCPM5 standalone lookup

On the combined MiniCPM5 series, [`--ngram-draft-tokens 7`](performance/measurement-log.md#minicpm5-standalone-lookup) raised seeded file-copy decode from 215.4 to 301.7 tok/s on an 80-SM V100. Chat slowed by 1.2%.
