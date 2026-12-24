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

# Qwen4-35B-A3B, Unsloth UD-Q4_K_XL, for NInfer on the RTX 3090

> **Maintained at [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090)**: the engine, converter and release builds these artifacts are made and tested with. Releases, issues and updates live there, and a star helps others find it.

This is Unsloth's [Dynamic `UD-Q4_K_XL` GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (40 layers, 256 routed experts, 8 active)
rewritten into NInfer's `.ninfer` container for the RTX 3090 fork,
[ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090), with the model's own MTP drafter.
It averages about 5.3 bits per routed weight and the whole model is 25 GB, so it fits a 24 GB card with
most of its experts resident and runs with 32 GB of RAM. It is not a Transformers checkpoint,
Safetensors distribution or GGUF file, and it needs this fork's executables.

![Qwen4-35B-A3B on one RTX 3090: ashalliants/ninfer-3090 against other engines' reported figures](assets/rtx3090-qwen4-35b-a3b.svg)

**Against what others report for this model on one RTX 3090:** this build averages 223.6 tok/s with
DFlash2 beside MTP (206.2 with MTP alone). On Unsloth's smaller UD-IQ4_XS, the quant most other reports use
(converted with the same recipe and [published separately](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090)), the fork's build after v0.24.0 averages 269.3 with
DFlash2 beside MTP, 248.6 with MTP2 and 171.4 without drafts. That is above every MTP and llama.cpp figure
(FreeToken's 198 on code, llama.cpp's 147.6-158.6), inference.rs's 141 without drafts and Strata's DFlash2
259 (276.6 over six prompts, 1.07x), and **below inference.rs's DFlash2 265 on code** (244.8, 0.92x). Their
figures are their own, from other machines and prompts, not re-run here; every source and condition is in the
[comparison](https://github.com/ashalliants/ninfer-3090/blob/master/docs/performance/measurement-log.md#qwen4-35b-a3b-against-other-engines-reported-rtx-3090-figures-2026-12-06).

## What the conversion does

Every value is stored as the source holds it, with the two exceptions below.

- **Text weights** (from `UD-Q4_K_XL`): block tensors keep their GGML blocks byte for byte. The routed
  experts' gate and up are Q4_K or Q5_K and their down Q5_K or Q6_K, chosen per layer by Unsloth (16 layers
  Q4_K+Q5_K, 16 Q5_K+Q6_K, 8 Q4_K+Q6_K). Each layer's 256 experts become one bank in `ggml_expert_record_v1`,
  one record per expert holding its gate, up and down blocks unchanged, so an expert moves between host RAM
  and the GPU as one byte range. The dense projections and shared experts of the text layers are Q8_0 and the
  output head is Q6_K.
- **Q4_K and Q5_K are read exactly.** The engine computes their dot products in the same integer arithmetic on
  the GPU and the CPU (each 32-value sub-block's scale and minimum are applied as an exact integer sum
  and one fused multiply-add), so a CPU-served expert matches a GPU-served one bit for bit. The GPU test
  (`ninfer_offloaded_moe_qwen4_test`) checks this for every record pair in this file.
- **Exception 1: the token embedding.** Unsloth stores it as IQ4_NL, which the engine cannot gather. It is
  stored as Q8_0 blocks holding exactly the same values (an IQ4_NL value is the block scale times a
  codebook entry, and a Q8_0 value is the block scale times an int8, so the codebook entries become the int8
  values; no value changes). The file grows by 0.25 GB for it.
- **Exception 2: values rounded to BF16.** The model reads some tensors as BF16 (the drafter's dense
  matrices among them). Where Unsloth stores such a tensor as Q8_0 or Q5_K it is decoded exactly to FP32 and rounded once to nearest even: 333,515,091 values in 302
  text tensors, and 50,111,709 values in the drafter. Each changes by at most half a BF16 step (a relative
  error of at most 2^-8). Nothing else is rounded.
- **MTP drafter** (component `mtp`): the NextN block that Unsloth's GGUF carries (layer 40), with its experts as
  one more record bank (Q5_K gate and up, Q5_K down); its dense matrices, Q5_K in the GGUF, are read as BF16.
- **N-gram volume**: the model's per-layer-embedding ("engram") n-gram table, 160,003,584 IQ4_NL rows from
  the same GGUF. The artifact is bound to this volume's id and the server refuses any other. It is a
  separate 11.7 GB file, read on every prompt.
- **No vision tower.** This conversion was run without Unsloth's `mmproj`, so the file takes text only.

## Files

| File | Bytes | SHA-256 | Read |
|---|---:|---|---|
| `qwen4-35b-a3b-ud-q4_k_xl-mtp.ninfer` (the model) | 25,322,546,944 | `a7ad858b55596addfc21f12e8d565c92be6500a73c68331a9588f1636f2ab219` | once, at load |
| `qwen4-35b-a3b-ud-q4_k_xl-mtp.ninfer.ngram` (n-gram volume) | 11,703,123,968 | `6164d00324488b456590710910dea3cf4a9b379140406fe50b0fd6b4a44b1102` | on every prompt |

The model is one artifact (id `e2e55da7f1c646778a979357ef69e6ba`, components `text` and `mtp`, 863 objects).
`artifact-manifest.json` lists the same files and the sources.

**Updated 2026-12-07 with Qwen's new MTP drafter.** Qwen re-published Qwen4-35B-A3B's MTP (drafter) weights on
2026-12-07, and Unsloth's GGUFs changed only in their NextN block (`blk.40.*`). The drafter in the model file is
now that update, converted from Unsloth's revision `400b9113d44de8dfb8541a690aebbeaf8f597d3b` and written in place
with NInfer's `tools.convert.graft_mtp`; the rest of the file, the artifact id and the n-gram volume are as
before. If you downloaded before 2026-12-07, update by downloading the model file again
(`scripts/download-model.sh qwen4-35b-a3b-q4-k-xl` finds that the old file no longer matches and fetches the new one, 25.3 GB;
the n-gram volume is kept). The earlier files stay at revision `0c189f42c57f8e98d11dc801a76a3f6fd58b4e3b`.

```bash
sha256sum --check SHA256SUMS
```

## Hardware

- **GPU:** RTX 3090 (24 GB). In the runs below, with MTP and a 32,768-token INT8 KV cache, 8,117 of the
  10,240 routed experts were resident in VRAM (79.3%, 17.4 GiB) beside 3.65 GiB of dense weights; a
  plain run at 8,192 tokens held 8,545 (83.4%).
- **RAM:** the rest of the experts (about 5.0 GiB) are pinned in host RAM, plus a 4 GiB prefix cache that
  the server shrinks if it cannot spare it. Started on a 32 GB machine with 27.8 GiB available.
- **Locked memory (Linux and WSL):** the server pins that RAM, and its refusal at startup names the limit. A default
  `ulimit -l` (64 MB) is far too low: raise it for the server's process (`ulimit -l unlimited`, or
  `LimitMEMLOCK=infinity` for a service) rather than use `--allow-unlocked-host-memory`, which the server
  warns is likely to be very slow at that shortfall (not tried here).
- **Disk:** 37.0 GB: the model and the n-gram volume (keep the volume on an SSD).

## Measurements

**MTP weights:** these figures were measured with the files' original MTP drafter. Since 2026-12-07 the files
carry Qwen's updated drafter (see [Files](#files)); on a Tesla V100 it makes MTP3 alone 12-16% faster (greedy).
The RTX 3090 is NOT RE-MEASURED with the new drafter.

One RTX 3090 (315 W power limit), WSL2 Ubuntu, one request at a time, 32,768-token context, INT8 KV,
`--partial-ram-residency`, the n-gram volume from this repository, greedy decoding with thinking on,
600 generated tokens, a short prompt. Speeds are the server's own `predicted_per_second`; each cell
is the median of three runs (the first run of a prompt is the slowest while the expert cache fills). The
GPU's throttle reasons, sampled at the end of a run, showed only the software power cap, not temperature.
**Not yet validated as thermal-clean:** the throttle reasons were not sampled during the runs, so a brief
thermal slowdown inside a run cannot be ruled out. A re-measurement with in-run sampling is pending.

| Prompt | no MTP* | MTP, 2 drafts | MTP, 3 drafts | MTP, 4 drafts | MTP, 5 drafts | MTP, 7 drafts |
|---|---:|---:|---:|---:|---:|---:|
| code | | 220.3 | 209.6 | 202.7 | | |
| story | | 199.7 | 190.0 | 181.2 | | |
| thinking (a word problem) | | 236.6 | 232.4 | 223.7 | | |
| Chinese | | 203.0 | 193.0 | 184.1 | | |
| French | | 194.5 | 185.0 | 176.4 | | |
| **mean of the five** | | **210.8** | 202.0 | 193.6 | | |

The drafter scores a 90,068-token list derived from the tokenizer (`--mtp-draft-vocab`, the default for this model; it costs 144 MiB of VRAM), not the whole 248,077-row head; the target still verifies every draft. With the full head the same run gave 200.3 (2 drafts), 187.7 (3), 174.3 (4), 162.6 (5) and 143.8 (7). 5 and 7 drafts were not re-measured with the list (blank cells).

\* Without MTP the model was run once, for a 300-token story: **129 tok/s** (measured before the in-place expert decode), not a median and not the same
prompts, so it is not in the table. Two drafts is the best of the counts tried here, on every prompt; one draft
was not tried.

Start-up: the engine is ready in 20-26 s from a warm disk cache. Prefill: 34-39 token prompts only, so none
is a prefill speed (about 330-400 tok/s on those). Not measured on the RTX 3090: long prompts, long outputs,
two lanes, perplexity or any task benchmark.

### DFlash2 drafter beside MTP

RadixArk's [Qwen4-35B-A3B DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (754 MiB,
pinned at `cb9d9b21`) can draft beside MTP on the RTX 3090: add `--spec dflash2 --draft-model DIR
--draft-tokens 7 --draft-min-p 0.5` in place of `--spec mtp --draft-tokens 2`, keeping every other flag.
`download-model.sh qwen4-35b-a3b-q4-k-xl` does not fetch it yet (the `qwen4-35b-a3b` key does, but that is the
39.5 GB V100 build): download `config.json` (2,072 bytes, SHA-256 `62812584...a0801f`) and `model.safetensors`
(790,326,352 bytes, SHA-256 `50dd263e...ad3dc9d`) from the pinned revision into one folder and pass it as
`--draft-model`. Verification is
MTP's, so **greedy output is identical**: all six prompts below gave byte-identical answers in all four
passes.

Measured on 2026-12-06, same setup as above, in one sitting in A B B A order (two server starts per arm,
three runs a cell), 600 tokens, one request, 32,768 context, 315 W. Speeds are the server's
`predicted_per_second`. Throttle reasons were sampled every 5 s through the whole run and showed only the
software power cap (and idle between server starts), never a thermal one. The prompts are new ones (a coding
task, a story, a train word problem, a maths sum, Chinese and French explanations), not the ones in the table
above, so compare columns within one table only. Median of three runs, then the mean of the two passes:

| tok/s | code | story | thinking | maths | Chinese | French | mean of code, story, thinking, Chinese, French |
|---|---:|---:|---:|---:|---:|---:|---:|
| MTP, 2 drafts, greedy | **206.6** | **187.5** | 234.3 | 224.3 | **193.0** | 209.6 | 206.2 |
| DFlash2 + MTP, greedy | 202.7 | 178.5 | **312.9** | **271.7** | 192.8 | **231.2** | **223.6** (+8.4%) |
| MTP, 2 drafts, temperature 0.6, seed 7 | **199.1** | **182.4** | 232.8 | 219.1 | 188.5 | 195.2 | 199.6 |
| DFlash2 + MTP, temperature 0.6, seed 7 | 189.7 | 174.5 | **313.9** | **300.7** | **208.1** | **203.8** | **218.0** (+9.2%) |

It helps most where the answer is predictable: the word problem +34%, the maths sum +21% (greedy) to +37%
(sampled), French +4-10%. **It is slower on code (2-5%) and on the story (4-5%)**, where its drafts are
rejected more often and a draft costs time, so MTP alone is the better choice for prose-heavy or code-heavy
work. Chinese was level when greedy and 10% faster when sampled. Cells repeat within about 4% (8% on the sampled maths cell).

Costs: the drafter holds about 0.75 GiB of VRAM, so the server cached 7,324 experts (71.5%) beside MTP's 7,671
(74.9%) in this sitting, with about 17.4 GiB free on the card with the desktop attached. DFlash2 needs
`--max-concurrency 1`, and batched prefill is off beside it. Not measured: long contexts, prefill, quality
(perplexity, benchmarks), and other draft counts than 7.

### Tesla V100: batch labelling

The same artifact also runs on a Tesla V100 32 GB under Linux, where every expert fits in VRAM. This
was measured on 2026-12-05 at 200 W with no thermal throttling, through `ninfer-serve`. The job was 160
labelling requests, each a shared 190-token instruction plus a unique 150-word item, answered with a
one-word label (greedy, thinking off). The flags were MTP2 (`--spec mtp --draft-tokens 2
--mtp-joint-acceptance`), `--max-concurrency 8 --prefill-batch-tokens 4096 --prefill-chunk 4096
--ngram-ram-mib auto`, int8 KV and a 32K context. With 8 requests in flight it ran at **7.79-8.21
requests/s** over three runs, against 4.82-4.85 without batched prefill. With 1 in flight it ran at
5.37-5.38. The 1-in-flight and unbatched figures were re-measured on 2026-12-06. With the V100 prompt
kernels ported from [volta-revival-35B](https://github.com/ddominet/volta-revival-35B) (2026-12-16, the same
flags, one request, 200 W, no thermal throttling, A B B A), the V100 prefills **4,840 tok/s** at 7.9K tokens
and 4,839 at 28.9K (4,800-4,840 and 4,830-4,839), against 3,142-3,165 and 2,954-2,989 before; the labelling
rates were not re-measured on that build. These are Tesla V100 figures only: the RTX 3090 takes none of it.
[Conditions](https://github.com/ashalliants/ninfer-3090/blob/master/docs/tesla-v100.md#qwen4-35b-a3b).

## Run it

```bash
sha256sum --check SHA256SUMS

ulimit -l unlimited        # needs a raised hard limit (see Hardware)
ninfer-serve qwen4-35b-a3b-ud-q4_k_xl-mtp.ninfer \
  --ngram-volume qwen4-35b-a3b-ud-q4_k_xl-mtp.ninfer.ngram --partial-ram-residency \
  --max-concurrency 1 --max-context 32768 --kv-capacity 32768 --kv-dtype int8 --prefill-chunk 1024 \
  --spec mtp --draft-tokens 2 --mtp-joint-acceptance --gdn-async-commit \
  --shared-expert-stream --gdn-head-map --moe-precast-input --prefill-cpu-share 0.4
```

`scripts/download-model.sh qwen4-35b-a3b-q4-k-xl` in the fork fetches both files at a pinned revision and
checks each one's size and SHA-256. `--moe-gate-up-registers` is refused by v0.24.0 for this model; from the build
after v0.24.0 it is on by default (bit for bit the same output; neutral on this file, 0 to +1%), so there
is nothing to add. From the build after v0.24.0 the server prints `int8 hyper-connection mixers off:
...` at startup with this file on a 24 GB card: it makes int8 copies of the mixers by default only when the
expert cache still holds 95% of the experts beside them, and here it holds about 73% (the copies would cost
expert frames and gained nothing in an A/B). That line is expected; nothing to change.

## Provenance

| Field | Value |
|---|---|
| Base model | `Qwen/Qwen4-35B-A3B` (Apache-2.0) |
| Text weights (and the original drafter) | `unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187d937d87d799be9a10fa30732ee31432c`: `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (24,719,106,144 bytes, `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8`) and `...-00002-of-00002.gguf` (11,520,258,240 bytes, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`) |
| MTP drafter (2026-12-07 update) | `unsloth/Qwen4-35B-A3B-GGUF` @ `400b9113d44de8dfb8541a690aebbeaf8f597d3b`: `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (24,719,106,144 bytes, `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6`), grafted with `python -m tools.convert.graft_mtp` (`--base-model` at the revision above checked that the replaced drafter was its conversion) |
| Recipe | `qwen4_exp_gguf` |
| Converter | `python -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B --device cpu --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out qwen4-35b-a3b-ud-q4_k_xl-mtp.ninfer --ngram-out qwen4-35b-a3b-ud-q4_k_xl-mtp.ninfer.ngram` |

The GGUF hashes are those Hugging Face reports for that revision, and the local copies that were converted
have the same SHA-256 values. Unsloth's repository also holds an importance matrix; this conversion does
not use it, because it re-quantizes nothing: the quantization is Unsloth's own.

## Limits

- **A preview.** It loads, serves and answers coherently on the RTX 3090, and that is what has been
  checked. There is **no perplexity, no task benchmark and no comparison with the full-precision model or
  with another quantization** here, and the independent checker used for the fork's other builds
  (`tests/convert/qwen4_exp_verify.py`) has **not** been run on this file.
- **Text only, one request at a time by default**, INT8 KV only, as for the fork's other Qwen4 builds.
- **Tested on WSL2 with 32 GB of RAM and an RTX 3090.** Windows, other Linux hosts, other GPUs, and
  machines with less RAM were not tried.
- **Rounded tensors.** Part of the BF16-read tensors were rounded once from Q8_0 (above); their effect on
  output was not measured separately.
- **Only the speeds above are measured**; nothing here is extrapolated from another card or build.

## License

The weights are Qwen's. Qwen4-35B-A3B is released under the **Apache License 2.0**, included here as
`LICENSE`, and this conversion is distributed under the same license. A quantization does not change the
license of the weights it encodes.

---

Built and maintained by [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090). Development is sponsored by [NeverMetered](https://nevermetered.com/?ref=ninfer-3090-hf), hosted Qwen3.8-27B for coding agents.
