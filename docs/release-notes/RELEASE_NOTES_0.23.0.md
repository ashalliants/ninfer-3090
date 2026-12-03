# NInfer-3090 v0.23.0

**The 4-bit and 8-bit-value KV caches (`rk4v4`, `rk8v4`) lose about a third to a half of their quality gap to `int8` on Qwen3.8-27B, Qwen3.6-35B-A3B and Inkling-2-Mini at the same size (Qwen is still 0.08-0.24% perplexity behind `int8`), a burst of chats can be read as one batch (35B-A3B on a V100: first word 707 -> 502 ms for eight 250-token chats), Flash-Next agent loops stop re-reading the whole loop on every tool turn, and the engine now loads the expected Qwen4-27B and Qwen4-35B-A3B (no public checkpoint exists yet).** If you run one chat at a time on a 3090 with an `int8` or FP16 cache, your speed and output are unchanged; what moved is listed under "Breaking changes".

## What this means for you

- **You squeeze a long context into 24 GB with `--kv-dtype rk4v4` or `rk8v4`.** The cache keeps the same size and now stores its values around a calibrated per-channel mean. Perplexity against `int8` on Qwen3.8-27B `rk4v4`: +0.207% -> +0.134%, so the 31% smaller `rk4v4` cache now matches what `rk8v4` used to give. It is on by default (`--kv-value-means auto`); nothing to do.
- **You serve several people or subagents at once on a Qwen3.5-family model.** `--prefill-batch-tokens 4096` reads a burst of waiting prompts as one batch. It is opt-in and was measured on a V100 only.
- **You run Flash-Next agent loops** (a long coding session that makes a tool call every turn). A full host cache no longer stops the loop's own checkpoint from being saved, so the next turn resumes where the last one ended instead of re-reading the loop. This is verified in unit tests and compiles on the 3090; it has **not** yet been run against a real long loop (see "Verification").
- **You use a LoRA adapter on Qwen3.6-35B-A3B** (for example the Heretic uncensoring adapter). It now loads. Measured on a V100.
- **You want Qwen4.** The engine loads the Qwen4-27B and Qwen4-35B-A3B layouts as expected from GGUF metadata. No checkpoint is public yet, so this is untested on real weights.
- **You do nothing and nothing changes** if you run Qwen3.8-27B or Qwen3.6-35B-A3B with the default launcher and an `int8` cache: no flag was removed, no launcher variable was dropped, no endpoint changed.

## Breaking changes

A diff of every `ninfer-serve` and `ninfer` flag between v0.22.0 and this release shows two flags added (`--kv-value-means`, `--prefill-batch-tokens`) and none removed. No endpoint, request-log field or existing `/metrics` name changed; two counters were added (`ninfer_batched_prefill_steps_total`, `ninfer_batched_prefill_members_total`). These defaults and behaviours moved:

- **KV value centring is on by default** (#706, #709). With `--kv-dtype rk8v4` or `rk4v4` on Qwen3.8-27B, Qwen3.6-35B-A3B and Inkling-2-Mini, the cache now stores centred values. The result is exact apart from rounding, so answers can differ in the last digits of a log-probability and, rarely, in a greedy token. Use `--kv-value-means off` to get the old cache. Other models, other cache formats (FP16, `int8`) and multi-GPU runs are untouched.
- **Saved context images for those caches are misses once.** The context store records which means a cache used, so images written by v0.22.0 with `rk4v4` or `rk8v4` on those models are not reused; they are read again and re-saved. Images with the other cache formats are unchanged.
- **A warm Qwen3.5-family server admits waiting prompts faster** (#704). When the state pool was full, an admission freed a slot and the resident took it back in its next cycle, so a warm server admitted one prompt per prefill step and queue times climbed by about 170 ms per request. This is fixed for every server, with or without `--prefill-batch-tokens`.

## Better quality from the same KV cache (RTX 3090)

`rk8v4` and `rk4v4` store attention values in 4 bits. Qwen3.5-family values carry a large fixed offset per channel (on the 27B's last two attention layers, 33% and 77% of the value energy), and most of the rounding error went into storing that offset. The cache now stores `v - mean` and adds the mean back to the attention output (#706). Softmax rows sum to one, so this is exact apart from rounding.

RTX 3090, `ninfer-perplexity`, context 4,096, stride 2,048, 261,167 tokens, means calibrated on a different held-out text. Perplexity against an `int8` cache:

| Model and cache | v0.22.0 | This release |
|---|---:|---:|
| Qwen3.8-27B `rk4v4` | +0.207% | **+0.134%** |
| Qwen3.8-27B `rk8v4` | +0.148% | **+0.076%** |
| Qwen3.6-35B-A3B `rk4v4` | +0.366% | **+0.236%** |
| Qwen3.6-35B-A3B `rk8v4` | +0.203% | **+0.089%** |

**How far off `int8` it still is.** Centring narrows the gap; it does not close it. After this release `rk4v4` is still 0.134% (27B) and 0.236% (35B-A3B) worse in perplexity than an `int8` cache, and `rk8v4` is still 0.076% and 0.089% worse. On the 27B the gap fell by about a third for `rk4v4` and about a half for `rk8v4`, but a cache that must match `int8` exactly should stay on `int8`. On Inkling-2-Mini the comparison is against FP16 rings, not `int8`: the centred `rk8v4` ring still has a KL divergence of 4.020e-3 and `rk4v4` 6.052e-3, and their top-1 agreement with FP16 is 97.7% and 97.1-97.3%. The `rk4v4` cache is the smaller one: on the 27B it is 31% smaller than `rk8v4`, and now sits only 0.058 percentage points behind it.

The cache has the same size. Decode speed shows no measurable cost (27B `rk4v4`, three off/auto pairs: 48.3/49.3, 49.8/49.9, 50.0/49.9 tokens per second).

Inkling-2-Mini's `rk8v4` and `rk4v4` global rings centre too (#709). Its attention has a learned sink, so the mean is added in proportion to the keys' weight instead. KL divergence against FP16 rings on two held-out texts: `rk8v4` 4.670e-3 -> 4.020e-3 (ratio 0.861, 95% interval 0.791-0.920); `rk4v4` 6.181e-3 -> 6.052e-3 (ratio 0.979, interval 0.943-1.019, so `rk4v4`'s gain is small and not clearly separated from zero; most of its error is in its 4-bit keys). Decode of `rk4v4` at 102,400 tokens: 70.57 -> 70.66 tokens per second; at 204,800: 56.00 -> 55.86.

The README's per-layer-mix table for the cache formats was measured before centring and has not been re-measured.

## Several prompts, one pass

A prefill step pays a fixed cost for reading the layers' weights, so a burst of short prompts read one at a time reads every weight once per prompt, and the last prompt waits for all the others. `--prefill-batch-tokens N` (Qwen3.5/3.6 text models, opt-in, #704) runs the waiting prompts' projections and feed-forward layers once over all of them; attention and the recurrent layers still run per prompt. While prompts are still being admitted, the first step is held for at most 50 ms so they start together. A lone request is never held.

Tesla V100, 200 W, Qwen3.6-35B-A3B with MTP3, `--prefill-batch-tokens 4096`, bursts of unique chat prompts, 32 tokens out, three runs each, no throttling:

| Burst | Mean time to first word, off -> on | p90 | Whole burst |
|---|---:|---:|---:|
| 8 x 250 tokens | 707 -> **502 ms** | 1,286 -> 504 ms | 1.68 -> 1.10 s |
| 8 x 1,000 tokens | 1,375 -> **1,148 ms** | 2,444 -> 1,519 ms | 2.77 -> 2.06 s |
| 4 x 500 tokens | 498 -> **456 ms** | 768 -> 457 ms | 1.07 -> 0.82 s |

Costs and limits: the output matches unbatched prefill to rounding, not bit for bit (first tokens matched exactly in the test; one near-tie token's log-probability moved 0.25-0.50 against 0.43 from prefix reuse alone). It is refused beside `--prefill-stall-budget-ms`, `--prefill-decode-share` and `--prefill-layer-slices`. Images, log-probabilities, grammars, LoRA, control vectors, lossy prefill, DFlash and pipeline splits prefill alone. **Not run on an RTX 3090.**

## Flash-Next agent loops reuse their checkpoint

On Qwen3.8-Flash-Next, a 110K-token agent session on a V100 router resumed at token 12,089 on every tool turn and re-read about 98K tokens each time, roughly 3.5 minutes to the first word, with 10,937 `context cache: no Host room for this request's endpoint` log lines (#710). When the pinned host tier was full of conversations restored from the context store, the loop's own end-of-turn checkpoint never asked for room. It now evicts for it, pricing history that the store already holds as a read, and a second bug that made each endpoint copy 1-1.6 GiB instead of the new output pages is fixed. Qwen3.8-27B, Qwen3.6-35B-A3B, Bonsai and Inkling-2 are not affected.

A 245K-token session needs about 3.5 GiB for its endpoint, close to the whole default 4 GiB tier, so past roughly 200K tokens the tier size is still the limit.

## LoRA on Qwen3.6-35B-A3B

`--lora NAME=DIR` now loads on the 35B-A3B (#701): attention `q/k/v/o_proj`, the Gated DeltaNet `linear_attn.out_proj` (dense models too) and the shared expert's `down_proj`. [nchapman/Qwen3.6-35B-A3B-Heretic-LoRA](https://huggingface.co/nchapman/Qwen3.6-35B-A3B-Heretic-LoRA) loads as published. Adapters that edit routed experts (such as huihui's abliteration) are refused with a named error.

Tesla V100, MTP3, `--kv-dtype rk4v4`: refusals on 100 harmful prompts fall from 99 to 13 (the adapter's card says 11); on 100 harmless prompts 2 -> 1. Cost: decode of a 400-token code answer 238 -> 208 tokens per second, prefill of 3,750 tokens 4.17k -> 3.72k. Requests without an adapter on a server that holds one run at the base speed, bit for bit. **Not run on an RTX 3090.**

## Qwen4 (experimental, no public checkpoint yet)

The `qwen4exp` architecture (Flash-Next's) now also loads Qwen4-27B (dense) and Qwen4-35B-A3B (routed) (#707). Their geometry is read from GGUF metadata and is a pre-release assumption. Every GPU result comes from synthetic full-geometry checkpoints with random weights: the engine computes them correctly (top-1 12/12 and 11/12 against an FP64 reference, MTP bit-exact), but nothing is known about how fast or how well the real models run. Flash-Next is unchanged: its logits are bit-identical to v0.22.0 and its served speed is the same within noise (88.0 / 122.7 / 79.7 / 84.3 against 88.3 / 123.0 / 79.7 / 84.3 tokens per second). Run on a V100; **compiles but not run on an RTX 3090.**

## Tooling

- **GPU spill warning** (#708, for people who run the repository's scripts): a script that holds the GPU lock now warns when a process spills out of video memory into system RAM, which makes every timing wrong without failing.

## Under the hood

Mixers are split into three stages (inputs, core, output) so the batched step can share the projections; Qwen4's quantised decode kernels got a column split at K 14336 and a chunked sub-block walk that stops register spills, and a generic BF16 route covers shapes without a tuned table (bit-identical for the shapes Flash-Next already used). Per-model figures and sources are in `docs/performance.md` and `docs/tesla-v100.md`.

## The Tesla V100 archive

- `ninfer-v100-linux-x64-0.23.0-rtx3090.tar.gz` with `SHA256SUMS-v0.23.0-linux-v100.txt`, Linux only, `sm_70` only: it does not start on an RTX 3090, and the 3090 archives do not start on a V100.
- Server and `ninfer_bench`; `ninfer` is a link to `ninfer-serve`, as before.

## Verification

Tests: this release builds only the three products (`ninfer`, `ninfer-serve`, `ninfer_bench`); neither the full test suite nor the real-model tests were run for the release itself. Each change was tested in its own PR (named above; several record the RTX 3090 or the V100 as "not run").

What was checked, on the build machine (Windows 11, and Ubuntu 24.04 under WSL with CUDA 12.8), before publishing:

- **Windows zip:** every file matches its inner `SHA256SUMS.txt`, and the zip matches `SHA256SUMS-v0.23.0-windows.txt`. `ninfer.exe`, `ninfer-serve.exe` and `ninfer_bench.exe` start from an extracted copy with only Windows on `PATH` (the cuBLAS DLLs ship in the zip). **Not run on the card:** the default launcher (`run.bat qwen38-27b`) was started from the extracted zip but could not load the model, because another program on the build machine was holding about 8.6 GB of video memory; no chat completion was served from this archive before publishing.
- **Linux RTX 3090 archive:** inner and outer checksums match, `./ninfer-serve --help` and `./run.sh --help` run from a fresh unpack, `ninfer` is a link to `ninfer-serve` and reports the same version, the server holds `sm_86` code and no `sm_70` code, and no dynamic library is missing. Its `ldd` list is identical to v0.22.0's. **Not run on the card:** `./run.sh qwen38-27b` was not started from this archive, for the same reason.
- **Linux Tesla V100 archive: built and checked, not run on a V100.** Inner and outer checksums match, the server holds `sm_70` code and no PTX or `sm_86` code, `--version` and `--help` run, `run-v100.sh --help` runs, and its `ldd` list is identical to the 3090 archive's. Serving a model on a V100 from this archive was **not** done before publishing; the V100 figures above come from source builds of master on a V100. If `./run-v100.sh qwen38-27b` from the archive does not start on your card, please open an issue.
- **Not run on an RTX 3090:** `--prefill-batch-tokens`, the Qwen3.6-35B-A3B LoRA, the Qwen4 models, and the Flash-Next endpoint-checkpoint fix. The Flash-Next fix has a unit test of its eviction policy and compiles for the 3090, but it was not run against a real long agent loop on any card. The value-centring perplexity and KL figures are RTX 3090 measurements.
- **The version string:** the Windows executables report `0.23.0-rtx3090+729e69b1d` (a clean tree, built from the version-bump commit before the notes commit); the Linux ones, built from a clean `git archive` export, report `0.23.0-rtx3090`.

## Install and upgrade

- Windows: unzip `ninfer-rtx3090-windows-x64-0.23.0-rtx3090.zip`, then `.\run.bat qwen38-27b`.
- Linux RTX 3090: `ninfer-rtx3090-linux-x64-0.23.0-rtx3090.tar.gz`, then `./run.sh qwen38-27b`.
- Linux Tesla V100: `ninfer-v100-linux-x64-0.23.0-rtx3090.tar.gz`, then `./run-v100.sh qwen38-27b`. It does not start on an RTX 3090, and the 3090 archives do not start on a V100.
- Upgrading: replace the folder. Your `models/` are unchanged; nothing needs converting.

Checksums are in the three `SHA256SUMS-v0.23.0-*.txt` files.
