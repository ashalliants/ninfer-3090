---
library_name: ninfer
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
tags:
  - ninfer
  - qwen4
  - moe
  - multimodal
  - conversational
  - speculative-decoding
  - long-context
  - cuda
  - tesla-v100
  - gguf-derived
---

# Qwen4-35B-A3B for NInfer on the Tesla V100

[![GitHub: ashalliants/ninfer-3090](https://img.shields.io/badge/GitHub-ashalliants%2Fninfer--3090-2a78d6?logo=github)](https://github.com/ashalliants/ninfer-3090)
[![Stars](https://img.shields.io/github/stars/ashalliants/ninfer-3090?style=flat&color=2a78d6)](https://github.com/ashalliants/ninfer-3090/stargazers)
[![Release](https://img.shields.io/github/v/release/ashalliants/ninfer-3090?label=release&color=2a78d6)](https://github.com/ashalliants/ninfer-3090/releases/latest)
[![License](https://img.shields.io/github/license/ashalliants/ninfer-3090?color=2a78d6)](https://github.com/ashalliants/ninfer-3090/blob/master/LICENSE)

> **Maintained at [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090)**: the engine, converter and builds this artifact is made and tested with. Releases, issues and updates live there, and a star helps others find it.

![Qwen4-35B-A3B on one Tesla V100 32 GB: decode against the other engines' reported single-card figures, decode per prompt, prefill, and batch labelling](assets/v100-qwen4-35b-a3b.svg)

This model card is the version-controlled source for
[WarlaxZ/Qwen4-35B-A3B-NInfer-V100](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-NInfer-V100).

The repository holds [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Qwen's 35B-parameter
mixture-of-experts model (about 3B active per token), for NInfer
([ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090)). It is Unsloth's
[Q8_0 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) rewritten into NInfer's `.ninfer`
container, with the model's MTP drafter and its vision tower. It is not a Transformers checkpoint,
Safetensors distribution or GGUF file, and it needs NInfer's executables. It runs on one **Tesla V100
32 GB** (`sm_70`, Linux, built from source) with about 32 GiB of free host RAM. It takes text, images
and video. The RTX 3090 has not been run with it.

## Why this build

- **Fast on a V100.** At 200 W, one stream with RadixArk's DFlash2 drafter beside MTP: **163.2 tok/s** on
  code and **163.1** while thinking (temperature 0.6), **253.6** on greedy maths; 105.2 on a story, 95.8 in
  Chinese and 108.5 in French. With MTP alone: 139.7 on code, 110.0 on a story. Over the five prompts, DFlash2 + MTP
  averages 1.19x the fastest single-card figure we could find for this model on a V100 32 GB on 2026-12-06 (llama.cpp, 103.8 tok/s).
  When the answer repeats text the request holds, such as returning an edited file, n-gram copies take it to
  **345.6 tok/s** (greedy).
- **The whole 1M context.** 1,048,576 tokens on one 32 GB card, with the needle found at 251K and 840K
  tokens. Prefill runs at 1,269-1,342 tok/s at 285K tokens (842 tok/s at 840K, measured on an earlier build).
- **Images and video at no cost to text.** The vision tower stays in host RAM and borrows a few hundred
  MiB of GPU memory only while it encodes (about 0.3 s an image); text decode measured the same with
  and without it.

## Get NInfer

This artifact runs only on **[NInfer-3090](https://github.com/ashalliants/ninfer-3090)**, a
from-scratch C++/CUDA inference engine built for and tuned on exactly two cards: the **RTX 3090** and
the **Tesla V100 32 GB**. It provides drop-in OpenAI and Anthropic APIs, so Claude Code, Codex, Cursor,
Cline and other tools can point at your own GPU.

- **[Source, build guides and docs](https://github.com/ashalliants/ninfer-3090)**. The
  [V100 guide](https://github.com/ashalliants/ninfer-3090/blob/master/docs/tesla-v100.md) covers this model's build.
- **[Issues](https://github.com/ashalliants/ninfer-3090/issues)**: bug reports, model requests and questions.
- **[Star the repo](https://github.com/ashalliants/ninfer-3090/stargazers)** if this is useful. It's
  how other 3090 and V100 owners find it.

## The model

- 35B parameters in total, about 3B active per token; hidden size 2048; vocabulary of 248,320 tokens.
- 40 blocks: three Gated DeltaNet (linear attention) blocks to every QSA block (sparse attention that
  reads 2,048 tokens' worth of selected KV blocks), with four hyper-connection streams.
- 256 routed experts (intermediate 512), top 8, plus a shared expert.
- One per-layer-embedding (engram) layer, whose n-gram table is the separate 21.8 GB volume below.
- A one-layer MTP (NextN) drafter, and a Qwen3.5-family vision tower (27 blocks of width 1152, a 2 x 2
  merger to 2048).

## What the conversion does

- **Text weights** (from `Qwen4-35B-A3B-Q8_0-0000{1,2}-of-00002.gguf`): the routed experts, the
  attention and GDN projections, the shared experts, the token embedding and the output head keep their
  Q8_0 blocks byte for byte. Each layer's experts become one bank of per-expert records
  (`ggml_rec_q8_0_q8_0`), so an expert is one contiguous byte range. The small tensors the engine reads
  as BF16 (the hyper-connection mixers, the GDN alpha and beta projections, the routers, the engram key
  and value projections and the QSA indexer; 354M values, about 1% of the model) are rounded once from
  Q8_0 to BF16.
- **MTP drafter** (component `mtp`): the GGUF's NextN block. Its experts keep their Q8_0 records; its
  matrices are read as BF16 (49M values rounded once).
- **Vision tower** (component `vision`, from `mmproj-BF16.gguf`): every value kept exactly as BF16.
- **Engram table**: written as the n-gram volume, bound to this artifact by a volume id.
- **Tokenizer and chat template** come from the GGUF; the tokenizer was checked against Qwen's
  `tokenizer.json` and the two were identical.

## Files

| File | Bytes | SHA-256 | Read |
|---|---:|---|---|
| `qwen4_35b_a3b_q8_0_vision.ninfer` (the model, with MTP and vision) | 32,000,000,000 | `dbbadbb297eaca01ef66692ce2518e6fed0fa9e3ad4176a6fc1cf8d46e328df9` | once, at load |
| `qwen4_35b_a3b_q8_0_vision.ninfer.part-0001` (its continuation) | 7,476,022,016 | `e21a1e768b56452b95f377ee7cc16d51e1049e6a5000aaa53a8530efb68fc5b6` | once, at load |
| `qwen4_35b_a3b_q8_0.ngram` (the n-gram volume) | 21,845,827,584 | `5909bab3535d295ae392c6122a0e225afe3dce608db67c3725df9c8a7cdfb6b3` | on every prompt: keep it on NVMe |

Artifact id `c9674fc1d0ad40b898339739fa419530`, components `text`, `mtp` and `vision`, 1,198 objects.

**Updated 2026-12-07 with Qwen's new MTP drafter.** Qwen re-published Qwen4-35B-A3B's MTP (drafter) weights on
2026-12-07, and Unsloth's GGUFs changed only in their NextN block (`blk.40.*`). The drafter in these files is now
that update, converted from Unsloth's revision `400b9113d44de8dfb8541a690aebbeaf8f597d3b` and written in place
with NInfer's `tools.convert.graft_mtp`. Only `.part-0001` changed (its SHA-256 above); the main file, the
n-gram volume and the artifact id are as before. If you downloaded before 2026-12-07, update by downloading
again: `scripts/download-model.sh qwen4-35b-a3b` finds that the old `.part-0001` no longer matches and fetches
the new one (7.5 GB), keeping the other files. The earlier files stay at revision
`f741ec51ec0d7c872243e5daee677dedbb08ab59`.

Sources (Unsloth's `unsloth/Qwen4-35B-A3B-GGUF`, revision `85a51187d937d87d799be9a10fa30732ee31432c`):

| Source | Bytes | SHA-256 |
|---|---:|---|
| `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` | 38,232,743,776 | `f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8` |
| `Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `mmproj-BF16.gguf` | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |
| MTP drafter (2026-12-07 update): `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` @ `400b9113d44de8dfb8541a690aebbeaf8f597d3b` | 38,232,743,776 | `6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04` |

### Optional: the n-gram table in BF16

The n-gram volume holds Unsloth's Q8_0 rows of a table that is BF16 in the checkpoint. A community
measurement on llama.cpp ([issue #771](https://github.com/ashalliants/ninfer-3090/issues/771)) found the
Q8_0 rows change 2.48% of top-1 tokens against BF16 (KLD mean 0.0081). To serve the BF16 rows instead,
write a second volume from a BF16 copy of the table (`BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf` in
Unsloth's repository, 41.0 GB) and point the server at it; the model file is unchanged:

```bash
python -m tools.convert.ngram_reencode qwen4_35b_a3b_q8_0.ngram Qwen4-35B-A3B-BF16-00003-of-00003.gguf \
  qwen4_35b_a3b_bf16.ngram
ninfer-serve qwen4_35b_a3b_q8_0_vision.ninfer --ngram-volume qwen4_35b_a3b_bf16.ngram ...
```

The tool checks every row against the Q8_0 volume and refuses another table. The BF16 volume takes 41.0 GB
of disk instead of 21.8 GB and 120 MiB more host RAM; no speed change was measured
([weight conversion](https://github.com/ashalliants/ninfer-3090/blob/master/docs/weight-conversion.md#a-bf16-n-gram-volume-for-the-q8_0-artifact)).

## Running it

Get [NInfer-3090](https://github.com/ashalliants/ninfer-3090) and build it for the V100 from source on
Linux ([V100 guide](https://github.com/ashalliants/ninfer-3090/blob/master/docs/tesla-v100.md)), then:

```bash
git clone https://github.com/ashalliants/ninfer-3090 && cd ninfer-3090
BUILD_DIR=$HOME/build-v100 scripts/v100_build.sh ninfer ninfer-serve
scripts/download-model.sh qwen4-35b-a3b     # the three files above and the DFlash2 drafter, pinned and checksummed
scripts/run-v100.sh qwen4-35b-a3b           # serves on port 8080 with DFlash2 + MTP, 1M context and vision
```

The download also fetches RadixArk's DFlash2 drafter
([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), 754 MiB, pinned
at `cb9d9b21`) from its own repository into `qwen4-35b-a3b-dflash2/` beside the model
(`NINFER_DFLASH2=off` skips it). With it there, the launcher passes `--spec dflash2 --draft-model
<that folder> --draft-tokens 7 --ngram-draft-tokens 15 --cpu-verify-misses --vision --max-context 1048576 --kv-dtype int8` and
the n-gram volume, with the rest of the measured settings; without it, `--spec mtp --draft-tokens 3`
(`NINFER_SPEC=mtp` chooses MTP alone either way). DFlash2 drafts beside MTP: a round takes its drafts
while their joint probability stays at least 0.5, and MTP's otherwise, so the output is the same as
MTP's. About 80% of the
routed experts stay cached in VRAM; the rest live in 31.9 GiB of pinned host RAM, and during MTP
verification the CPU computes the ones that miss the cache instead of copying them over PCIe
(`--cpu-verify-misses`).

`ninfer-serve` serves the OpenAI chat, Anthropic messages and Responses routes, with streaming, tool
calls, reasoning and thinking budgets (the template's rungs are off, low, high and xhigh), stop
strings, and images and video as `image_url` and `video_url` parts. One request runs at a time.

## Performance (one Tesla V100-PCIE-32GB, 2026-12-05)

200 W, PCIe x4, no thermal throttling. Decode is the mean of warm runs of 512 tokens at temperature
0.6 through `ninfer-serve`:

| | story | code | Chinese | French | thinking |
|---|---:|---:|---:|---:|---:|
| **DFlash2 + MTP** (the launcher's default with the drafter) | 105.2 | **163.2** | 95.8 | 108.5 | **163.1** |
| MTP2 (same session, A B B A) | **110.0** | 139.7 | **103.9** | **112.0** | 133.8 |
| MTP3 (earlier session) | 108.9 | 138.5 | 102.2 | 110.6 | 135.6 |

- **Greedy** (DFlash2 against MTP2, byte-identical answers): code 187.2 against 148.9 tok/s, maths 253.6
  against 155.0, chat 144.8 against 136.8, story 112.3 against 119.0.
- **Qwen's updated MTP weights** (2026-12-07, greedy, six prompts, A B B A, byte-identical answers): grafted
  into this build in place with NInfer's `tools.convert.graft_mtp`, MTP3 alone averages **148.4 tok/s** against
  132.0 with the earlier drafter (+12.4%; code 160, maths 172-173), MTP2 139.9 against 132.6, and DFlash2 + MTP
  156.4 against 157.2 (unchanged). The files here carry the new drafter since 2026-12-07 (see
  [Files](#files)); the launcher's MTP-alone default is now 3 drafts. The other figures on this card were measured
  with the earlier drafter.
- **N-gram copies** (`--ngram-draft-tokens 15`, on with the drafter, and since 2026-12-16 beside MTP alone; `NINFER_NGRAM=off` drops them): when the
  text being written already appears in the request, a round verifies up to 15 copied tokens instead of the
  drafter's guess (7 before the 2026-12-16 build; on the router's Q5_K/Q6_K requant an edited Python file now decodes at
  437-439 tok/s and a shell script at 532-537, against 280-297 and 330-344 with 7-token rounds). Greedy, A B B A (2026-12-06): returning a ~1,000-token Python file with one edit 345.6 tok/s
  against 293.2 (+18%), a shell script 308.9 against 239.5 (+29%); code 193.1 against 194.1 and story 111.0
  against 110.9. Answers byte-identical with and without copies. Beside MTP alone (`--spec mtp --draft-tokens 3
  --ngram-draft-tokens 15`, Q5_K/Q6_K requant, 2026-12-16): edited Python file 494-511 tok/s and shell script 543-547
  against 217 and 221 with MTP3 alone; code 195-197 against 201, story 121 both ways.
- **Over 8 sampling seeds** (the same five prompts, one reply each per seed): geometric mean 121.8 against
  117.4 tok/s (+3.7%); code +19%, thinking +18%, story -6%, Chinese -9%.

- **Prefill**, real text (2026-12-07): 1.55k tok/s at 24.7K tokens and 1.62k at 99K (24.7K in 15.9 s, 99K in 61.4 s,
  `NINFER_SM70_TENSOR_CORES=1` as the launcher sets); 1,269-1,342 tok/s at 285K tokens (2026-12-05); 842 tok/s at 840K, measured on an earlier build.
  Builds whose experts all fit in VRAM prefill faster with the prompt kernels ported from
  [volta-revival-35B](https://github.com/ddominet/volta-revival-35B) (2026-12-16, 200 W, A B B A): a Q5_K/Q6_K-expert
  requant of this build (`tools/convert/requant_experts.py`) **4,821 tok/s** at 37.6K and 4,738 at 72.8K, against
  2,846 and 2,700 before; Unsloth's UD-Q4_K_XL 4,840 at 7.9K. This Q8_0 build was not re-measured on the port.
- **Follow-up turns** (2026-12-07): with one lane the next turn of a conversation continues from the state
  left on the GPU instead of restoring it from RAM. On a 144K-token agentic chat each follow-up reached its
  first token in 0.79-0.98 s, against 1.3-1.5 s with the restore (A B B A, identical replies, measured on a
  Q5_K/Q6_K-expert requant of this model with the same flags).
- **Vision**: a 320 x 240 image (80 tokens) encodes in 279 ms and a 1280 x 640 one (800 tokens) in
  285 ms, borrowing 197 and 258 MiB of the expert cache for that time. With `--vision` the decode
  geometric mean was 118.7 and 118.6 tok/s against 119.2 and 118.1 without it (A B B A).

The RTX 3090 has not been run with this model.

## Accuracy

No perplexity or KL-divergence measurements exist for this build yet. The conversion keeps Unsloth's
Q8_0 bytes for every large tensor, MTP never changes greedy output, and images, a video and a chart
with text and numbers were all described correctly on the V100.

## License and credits

Apache 2.0, as the base model. Model by the [Qwen team](https://huggingface.co/Qwen); GGUF conversion
and the vision tower's mmproj by [Unsloth](https://huggingface.co/unsloth); this `.ninfer` conversion
and the V100 engine by the [NInfer-3090](https://github.com/ashalliants/ninfer-3090) project. The DFlash2
drafter is [RadixArk's](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), fetched from their
repository and not redistributed here.

---

**Running a 3090 or a V100?** [NInfer-3090 on GitHub](https://github.com/ashalliants/ninfer-3090) has
every model this project supports, measured figures for each card, and the launchers to serve them.
Issues and PRs are welcome, and a ⭐ helps others find it.
