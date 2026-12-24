---
library_name: ninfer
pipeline_tag: text-generation
inference: false
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
tags:
  - ninfer
  - qwen4
  - moe
  - conversational
  - cuda
  - rtx-3090
  - gguf-derived
  - unsloth
---

# Qwen4-35B-A3B, Unsloth UD-IQ4_XS, for NInfer on the RTX 3090

> **Maintained at [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090)**: the engine, converter and release builds these artifacts are made and tested with. Releases, issues and updates live there, and a star helps others find it.

This is Unsloth's [Dynamic `UD-IQ4_XS` GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (40 layers, 256 routed experts, 8 active)
rewritten into NInfer's `.ninfer` container for the RTX 3090 fork,
[ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090), with the model's own MTP drafter.
The routed experts average 4.3 bits per weight and the whole model is 20.9 GB, so **every routed expert fits
in a 24 GB card's VRAM** (10,239 frames; 9,974 beside the DFlash2 drafter) and decoding never reads an expert
from host RAM. It is the smaller, faster sibling of the
[UD-Q4_K_XL build](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090), which is higher
precision but only 73% resident. It is not a Transformers checkpoint, Safetensors distribution or GGUF file,
and it needs this fork's executables, **built after v0.24.0** (see Run it).

**Speed on one RTX 3090** (five-prompt greedy mean, 600 tokens, 315 W): **269.3 tok/s** with RadixArk's DFlash2
drafter beside MTP (276.6 over six prompts), **248.6** with MTP alone and **171.4** with no drafts.
Per prompt and the comparison with other engines' reported figures are below and in the
[comparison](https://github.com/ashalliants/ninfer-3090/blob/master/docs/performance/measurement-log.md#qwen4-35b-a3b-against-other-engines-reported-rtx-3090-figures-2026-12-06);
their figures are their own, from other machines and prompts, and were not re-run.

## What the conversion does

Every value is stored as the source holds it, with the one exception below.

- **Text weights** (from `UD-IQ4_XS`): block tensors keep their GGML blocks byte for byte. The routed experts'
  gate and up are IQ4_XS and their down Q4_K in all 40 layers. Each layer's 256 experts become one bank in
  `ggml_expert_record_v1`, one record per expert holding its gate, up and down blocks unchanged, so an expert
  moves between host RAM and the GPU as one byte range. The dense projections and shared experts keep
  the Q8_0, Q6_K or Q5_K blocks Unsloth chose for this mix (or are read as BF16, below); the token embedding is
  Q5_K and the output head Q6_K. The engine computes the K-quant dot products in exact integer arithmetic, on
  the GPU and the CPU alike.
- **Exception: values rounded to BF16.** The model reads some tensors as BF16 (the drafter's dense matrices
  among them). Where Unsloth stores such a tensor as Q8_0, Q6_K or Q5_K it is decoded exactly to FP32 and
  rounded once to nearest even: 302 text tensors and 15 drafter tensors. Each value changes by at most half a
  BF16 step (a relative error of at most 2^-8). Nothing else is rounded. This file rounds more of its values
  from Q6_K than the UD-Q4_K_XL build does from Q8_0; the effect on output was not measured.
- **MTP drafter** (component `mtp`): the NextN block that Unsloth's GGUF carries (layer 40), with its experts as
  one more record bank (Q5_K gate, up and down); its dense matrices are read as BF16.
- **N-gram volume**: the model's per-layer-embedding ("engram") n-gram table, 160,003,584 IQ4_NL rows from
  the same GGUF. The artifact is bound to this volume's id and the server refuses any other. It is a
  separate 11.7 GB file, read on every prompt.
- **No vision tower.** This conversion was run without Unsloth's `mmproj`, so the file takes text only.
  To add images, graft Unsloth's `mmproj-BF16.gguf` onto it with `python -m tools.convert.add_mmproj BASE
  MMPROJ OUT` (it writes a new 21.8 GB file; give its n-gram volume the new name, `OUT.ngram`) and serve
  it with `--vision`. With `--partial-ram-residency` images encode in a 512 MiB VRAM buffer taken from the
  expert cache, and photos above about 6.8 megapixels are downscaled to fit it (run on an RTX 3090 under
  WSL, from the first release after v0.25.0).

## Files

| File | Bytes | SHA-256 | Read |
|---|---:|---|---|
| `qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer` (the model) | 20,906,075,904 | `a9fa65b62cffeaf3f5e69f2436adb21767e49ca0530e4cbcb95d9c482e0d237e` | once, at load |
| `qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer.ngram` (n-gram volume) | 11,703,123,968 | `49ed1369d7c8222e6718e1fad046d42a81b4a5e7e3f2a62947bacee9184fb017` | on every prompt |

The model is one artifact (id `b5488024212e41089b95943e7a0db7c1`, components `text` and `mtp`, 863 objects).
`artifact-manifest.json` lists the same files and the sources.

**Updated 2026-12-07 with Qwen's new MTP drafter.** Qwen re-published Qwen4-35B-A3B's MTP (drafter) weights on
2026-12-07, and Unsloth's GGUFs changed only in their NextN block (`blk.40.*`). The drafter in the model file is
now that update, converted from Unsloth's revision `400b9113d44de8dfb8541a690aebbeaf8f597d3b` and written in place
with NInfer's `tools.convert.graft_mtp`; the rest of the file, the artifact id and the n-gram volume are as
before. If you downloaded before 2026-12-07, update by downloading the model file again
(`scripts/download-model.sh qwen4-35b-a3b-iq4-xs` finds that the old file no longer matches and fetches the new one, 20.9 GB;
the n-gram volume is kept). The earlier files stay at revision `c4a9e5e06fd93c8802c24879b4460f4a8704fa71`.

```bash
sha256sum --check SHA256SUMS
```

## Hardware

- **GPU:** RTX 3090 (24 GB). With the 32,768-token INT8 KV cache and 3.21 GiB of dense weights, the expert
  cache held 10,239 expert frames with MTP and 9,974 (97.4% of the 10,240 routed experts, 15.8 GiB) beside the
  DFlash2 drafter.
- **RAM:** a 4 GiB prefix cache and about 2 GiB of pinned expert slots (`--partial-ram-residency`). Started on a
  32 GB machine with 25.7 GiB free.
- **Locked memory (Linux and WSL):** the server pins that RAM, and its refusal at startup names the limit. A
  default `ulimit -l` (64 MB) is far too low: raise it for the server's process (`ulimit -l unlimited`, or
  `LimitMEMLOCK=infinity` for a service).
- **Disk:** 32.6 GB: the model and the n-gram volume (keep the volume on an SSD).

## Measurements

**MTP weights:** these figures were measured with the files' original MTP drafter. Since 2026-12-07 the files
carry Qwen's updated drafter (see [Files](#files)); on a Tesla V100 it makes MTP3 alone 12-16% faster (greedy).
The RTX 3090 is NOT RE-MEASURED with the new drafter.

One RTX 3090 (315 W power limit), WSL2 Ubuntu, one request at a time, 32,768-token context, INT8 KV,
`--partial-ram-residency`, the n-gram volume from this repository, greedy decoding with thinking on, 600
generated tokens, a short prompt. Speeds are the server's own `predicted_per_second`. Every arm ran in A B B A
order (two server starts per arm), each cell the median of three runs, then the mean of the two passes. The GPU's
throttle reasons were sampled every 5 s through the runs and showed only the software power cap (and idle
between server starts), never a thermal one. Measured on 2026-12-07 with the fork's build after v0.24.0
(PR #742); the output of the three modes is identical.

| tok/s | code | story | word problem | maths | Chinese | French | mean of code, story, word problem, Chinese, French |
|---|---:|---:|---:|---:|---:|---:|---:|
| DFlash2 + MTP | 244.8 | 200.2 | **368.0** | **313.0** | 227.4 | **306.2** | **269.3** (six prompts: 276.6) |
| MTP, 2 drafts | **246.1** | **222.7** | 278.7 | 272.6 | **234.2** | 261.4 | 248.6 |
| No drafts | 172.1 | 171.8 | 171.3 | 171.6 | 170.8 | 171.2 | 171.4 |

DFlash2 helps most where the answer is predictable (the word problem +32%, maths +15%, French +17% over MTP) and
**gives up 1-10% on code, the story and Chinese**, so MTP alone is the better choice for prose-heavy or
code-heavy work. To use it, add `--spec dflash2 --draft-model DIR --draft-tokens 7 --draft-min-p 0.5` in place of
`--spec mtp --draft-tokens 2`, with RadixArk's
[Qwen4-35B-A3B DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (754 MiB) downloaded to
`DIR`; it holds about 0.75 GiB of VRAM and needs `--max-concurrency 1`.

Not measured: quality (perplexity, KL divergence, task benchmarks) and how it compares with the UD-Q4_K_XL
build or the full-precision model; prefill speed; long contexts; two lanes; the Tesla V100.

## Run it

```bash
sha256sum --check SHA256SUMS

ulimit -l unlimited        # needs a raised hard limit (see Hardware)
ninfer-serve qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer \
  --ngram-volume qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer.ngram --partial-ram-residency \
  --max-concurrency 1 --max-context 32768 --kv-capacity 32768 --kv-dtype int8 --prefill-chunk 1024 \
  --spec mtp --draft-tokens 2 --mtp-joint-acceptance --gdn-async-commit \
  --shared-expert-stream --gdn-head-map --prefill-cpu-share 0.4
```

The speeds above come from the fork's build after v0.24.0, which turns on by default the int8
hyper-connection mixers and the register gate/up kernel for this model (both measured to help it; `--no-hc-int8`
turns the first off). **v0.24.0 itself reads this file but was not measured on it**, and is expected to be slower.
In the fork, `scripts/download-model.sh qwen4-35b-a3b-iq4-xs` (`.bat` on Windows) fetches both files at a pinned
revision and checks each one's size and SHA-256; that key is in the first release after v0.24.0.

## Provenance

| Field | Value |
|---|---|
| Base model | `Qwen/Qwen4-35B-A3B` (Apache-2.0) |
| Text weights (and the original drafter) | `unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187d937d87d799be9a10fa30732ee31432c`: `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (20,516,282,464 bytes, `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`) and `...-00002-of-00002.gguf` (11,520,258,240 bytes, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`, byte-identical to the UD-Q4_K_XL build's second shard) |
| MTP drafter (2026-12-07 update) | `unsloth/Qwen4-35B-A3B-GGUF` @ `400b9113d44de8dfb8541a690aebbeaf8f597d3b`: `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (20,516,282,464 bytes, `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`), grafted with `python -m tools.convert.graft_mtp` (`--base-model` at the revision above checked that the replaced drafter was its conversion) |
| Recipe | `qwen4_exp_gguf` |
| Converter | `python -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B --device cpu --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer --ngram-out qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer.ngram` |

The GGUF hashes are those Hugging Face reports for that revision, and the local copies that were converted have
the same SHA-256 values. The quantization is Unsloth's own; this conversion re-quantizes nothing.

## Limits

- **A preview.** It loads, serves and answers coherently on the RTX 3090, and the speeds above are measured.
  There is **no perplexity, no task benchmark and no comparison with the full-precision model or with another
  quantization** here, and the independent checker used for the fork's other builds
  (`tests/convert/qwen4_exp_verify.py`) has **not** been run on this file. inference.rs reports a KL divergence
  of 0.0652 for UD-IQ4_XS; we have no figure of our own.
- **Text only, one request at a time by default**, INT8 KV only, as for the fork's other Qwen4 builds.
- **Tested on WSL2 with 32 GB of RAM and an RTX 3090.** Windows, other Linux hosts, other GPUs, and machines
  with less RAM were not tried.
- **Only the speeds above are measured**; nothing here is extrapolated from another card or build.

## License

The weights are Qwen's. Qwen4-35B-A3B is released under the **Apache License 2.0**, included here as
`LICENSE`, and this conversion is distributed under the same license. A quantization does not change the
license of the weights it encodes.

---

Built and maintained by [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090). Development is sponsored by [NeverMetered](https://nevermetered.com/?ref=ninfer-3090-hf), hosted Qwen3.8-27B for coding agents.
