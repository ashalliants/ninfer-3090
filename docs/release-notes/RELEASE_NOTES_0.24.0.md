# NInfer-3090 v0.24.0

**Qwen4-35B-A3B now runs on the RTX 3090 (about 211 tokens/s averaged over five prompt types with Unsloth's UD-Q4_K_XL build) and on the Tesla V100 (about 119 tokens/s, with images, video and a 1,048,576-token context), a V100 labelling job runs about 1.7 times faster when batched than when not, and several crashes and stalls are fixed.** No flag, endpoint or launcher variable was removed, so if you run Qwen3.8-27B or Qwen3.6-35B-A3B nothing changes for you.

## What this means for you

- **You have an RTX 3090 and want a fast, large model.** `download-model qwen4-35b-a3b-q4-k-xl` fetches Unsloth's UD-Q4_K_XL build of Qwen4-35B-A3B (about 24 GiB plus an 11 GiB n-gram file). On a 3090 at 315 W with MTP and two drafts it averaged 210.8 tokens/s over five prompts (code, thinking, story, Chinese, French; one request, 600 tokens, 32,768 context). Plain decoding without drafts was 129 tokens/s on one story. There is **no launcher profile for it yet**: start it with the command in the [model card](../../model-cards/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/README.md).
- **You have a Tesla V100.** `scripts/run-v100.sh qwen4-35b-a3b` serves the Q8_0 build with images and video and a 1,048,576-token context at about 119 tokens/s (geometric mean over five prompts; 139 on code). If the DFlash2 drafter was downloaded it drafts beside MTP and code and thinking get faster (below).
- **You run batch jobs** (labelling or classifying many short items). On a V100 with UD-Q4_K_XL, 8 requests in flight, `--prefill-batch-tokens 4096 --prefill-chunk 4096 --ngram-ram-mib auto`: 7.79-8.21 requests/s, against 3.33 before this release's work. One request at a time: 4.02 -> 5.38 requests/s.
- **You use `--vision-residency overlay` with images.** A server crash right after the image set changed is fixed.
- **You run Qwen3.5-family models with the context store and a busy host cache.** A conversation that could no longer be saved is saved again.
- **You do nothing and nothing changes** if you run Qwen3.8-27B or Qwen3.6-35B-A3B with the default launcher.

## Breaking changes

None. A diff of every `ninfer-serve` and `ninfer` flag between v0.23.0 and this release shows no flag added and none removed. No launcher variable was removed (`NINFER_NGRAM_VOLUME` now also applies to `qwen4-35b-a3b`). No endpoint or `/metrics` name changed. The Windows launcher `run.bat` refuses `qwen4-35b-a3b` with a message, because that model has only been run on a V100 under Linux.

## Qwen4-35B-A3B on the RTX 3090 (#724, #725)

Unsloth's UD-Q4_K_XL stores the experts as Q4_K, Q5_K and Q6_K. The converter and engine now read them, the converted build is published (`WarlaxZ/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090`), and the 3090 reads those expert rows where they sit instead of staging them in shared memory.

RTX 3090 under WSL, 315 W, one request, 600 greedy tokens, median of three runs, MTP with 2 drafts, mean over code, story, thinking, Chinese and French:

| Step | tokens/s |
|---|---:|
| First serving build (#724) | 190.4 |
| Experts read in place (#725) | 200.3 |
| Plus the shorter drafter vocabulary, on by default for this model (#725) | **210.8** |

Two drafts won against 3, 4, 5 and 7 on every prompt. Per prompt at the end: code 220.3, thinking 236.6, story 199.7, Chinese 203.0, French 194.5.

Caveats: throttle reasons were sampled only at the end of each run, so these runs are not validated as thermally clean. Perplexity and task quality were **not measured** for this quantization. Only text works on the 3090 build (no images). Prefill speed, long contexts, two requests at once, Windows and the V100 were not measured for this file. The shorter drafter vocabulary costs 144 MiB of VRAM.

## Qwen4-35B-A3B on the Tesla V100 (#721, #723, #726)

- **Speed.** Q8_0 build, V100 at 200 W, no throttling, through `ninfer-serve`: 139.4 tokens/s on code and 133.5 thinking with MTP and 2 drafts (the first serving build did 62 and 56). Prefill 1,269-1,342 tokens/s at 285K tokens.
- **1,048,576-token context** in INT8 KV; a needle was found at 251K and 840K tokens.
- **Images and video** (#723). Text decode is unchanged by `--vision` (geometric mean 118.7 with it, 118.1-119.2 without). An image costs about 0.28 s to encode and briefly borrows 200-260 MiB from the expert cache.
- **DFlash2 drafter beside MTP** (#726, `--spec dflash2 --draft-model DIR --draft-tokens 7`, fetched by `download-model qwen4-35b-a3b` and used by default when present). Greedy answers are byte-identical to MTP's.

  | tokens/s, V100, temperature 0.6 | story | code | Chinese | French | thinking |
  |---|---:|---:|---:|---:|---:|
  | MTP, 2 drafts | **110.0** | 139.7 | **103.9** | **112.0** | 133.8 |
  | DFlash2 + MTP | 105.2 | **163.2** | 95.8 | 108.5 | **163.1** |

  Greedy maths was 253.6 against 155.0. **Prose gets 3-8% slower** (story, Chinese, French), so use `NINFER_SPEC=mtp` for prose-heavy work. DFlash2 needs `--max-concurrency 1`. The drafter is RadixArk's `Qwen4-35B-A3B-Dflash2`; it states no licence, so it is downloaded from their repository, not re-hosted.
- **The Q8_0 build was not run on an RTX 3090, and `run.bat` refuses it.**

## Batch labelling on the V100 (#727, #728, #729)

Qwen4-35B-A3B gets the batch features Qwen3.6 has: up to 8 lanes, batched prefill and faster tensor-core expert and hyper-connection kernels for prefill widths. The job is 160 requests of a shared 190-token instruction plus a unique 150-word item, one-word greedy answer, thinking off, UD-Q4_K_XL, MTP 2 drafts, 200 W, no throttling:

| | requests/s |
|---|---:|
| 8 in flight, batched (`--prefill-batch-tokens 4096 --prefill-chunk 4096 --ngram-ram-mib auto`) | **7.79-8.21** |
| 8 in flight, not batched | 4.64-4.85 (3.33 before) |
| 1 in flight | **5.38** (4.02 before) |
| Qwen3.6-35B-A3B, same job, 8 in flight | 6.67 |

A 9.1K-token prompt now prefills in about 3.1 s (about 2,930 tokens/s), from 3.9 s. With the n-gram table read from disk instead of held in RAM the batched job ran at 5.58-6.17 requests/s, so keep `--ngram-ram-mib auto`. These are V100 figures; none of this was measured on a 3090.

## Also fixed

- **A server abort when images changed under `--vision-residency overlay`.** A copy of the KV cache to the host crashed with `cudaErrorInvalidValue` (since v0.17.2) (#735).
- **Requests failed with HTTP 500 under `--mtp-rows-verify`** on Qwen4-35B-A3B when fewer requests were in flight than lanes (#732).
- **A conversation stopped being saved to the context cache** when the host tier was fragmented and its state pool full (#733).
- **Garbage output on Qwen4-35B-A3B with several lanes.** A CUDA graph was replayed for a different set of lanes and read stale logits (#727).
- **Converting a GGUF that stores some Qwen4 tensors as BF16** failed at load with `representation does not match its mathematical value type` (#734).
- **The converter and engine accept Unsloth's other Qwen4-35B-A3B quants** (IQ2, IQ3, IQ4_XS, Q4_K_S/M, Q6_K and others). The UD-IQ1 and UD-IQ2_XXS/XS mixes are still refused with the tensor named. Only UD-Q4_K_XL (3090) and Q8_0 (V100) were run (#736).

## Install and upgrade

- **Windows, RTX 3090:** `ninfer-rtx3090-windows-x64-0.24.0-rtx3090.zip`; unzip and run `.\run.bat`. Checksums: `SHA256SUMS-v0.24.0-windows.txt`.
- **Linux, RTX 3090:** `ninfer-rtx3090-linux-x64-0.24.0-rtx3090.tar.gz`; unpack and run `./run.sh`. Checksums: `SHA256SUMS-v0.24.0-linux.txt`.
- **Linux, Tesla V100:** `ninfer-v100-linux-x64-0.24.0-rtx3090.tar.gz`; unpack and run `./run-v100.sh`. Checksums: `SHA256SUMS-v0.24.0-linux-v100.txt`. The 3090 archives do not start on a V100, and the V100 archive does not start on a 3090.

Models are not in the archives; `download-model` fetches them.

## Verification

All three archives were built from the same commit with the CUDA 12.8 toolkit, and each archive's files match its inner `SHA256SUMS.txt` and its outer checksum file. Sizes: the Windows zip is about 1.2 GB, the Linux 3090 archive about 430 MB and the V100 archive about 350 MB.

- **Windows zip, on an RTX 3090.** All three executables start with only the Windows folders on `PATH`. The default launcher (`.\run.bat qwen38-27b`) served one chat request ("Say hello in five words."): `/health` reported this version and the answer was "Hello there, how are you?". Only that one request was sent; no test suite was run on the archive.
- **Linux 3090 archive, run under WSL on the same RTX 3090.** `./ninfer-serve --help` and `./run.sh --help` work from a fresh unpack, and the server holds `sm_86` code only. The default launcher served the same request and answered "Hello, how are you today" (the server lowered its context to about 163K tokens because the desktop was holding GPU memory). Its dynamic libraries are identical to v0.23.0's.
- **Linux V100 archive: built and dependency-checked only. It was not served on a V100** (none was available). `./ninfer-serve --help` works, the server holds `sm_70` code only (no PTX), and its dynamic libraries are identical to v0.23.0's. Every V100 figure above is from the pull requests' measurements on a physical Tesla V100, not from this archive.
- The launcher script checks (`scripts/check-linux-scripts.sh`) pass.

Not run: the full test suite and the real-model tests (a release only builds `ninfer`, `ninfer-serve` and `ninfer_bench`; the pull requests list the tests each change ran).

## Under the hood

PRs: #721, #723-#729, #732-#737. #730 (a test criterion for sm_70 tensor-core checks) and #737 (building chosen tests as their own executables) change tests and the build only.
