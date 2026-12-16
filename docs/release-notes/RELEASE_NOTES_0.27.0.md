# NInfer-3090 v0.27.0

**On a Tesla V100, Qwen4-35B-A3B now reads long prompts about 1.7 times faster (about 2.8-3.2K to 4.8K tokens/s), writes edits to an existing file 2.3-2.6 times faster with MTP alone, and answers a second question about a long document in 0.3 s instead of 13 s. Qwen4 also returns token logprobs now.** No flag was removed or renamed and no default you set moved. Most of the speed figures were measured on a Tesla V100; RTX 3090 users get the follow-up-question and logprobs changes, and the 3090's prompt and decode kernels are the same as in v0.26.0 (see "What this means for you").

## What this means for you

- **You run Qwen4-35B-A3B or Qwen3.8-27B on a Tesla V100.** The V100 archive has new prompt kernels (ported from ddominet's [volta-revival-35B](https://github.com/ddominet/volta-revival-35B), Apache-2.0). Reading a prompt (prefill) on Qwen4 goes from about 2.8-3.2K to about 4.8K tokens/s, and the answer quality is slightly better, not worse (below). Upgrade; no setting is needed.
- **You send several different questions about the same long document or conversation, on any card.** The server now keeps a restart point just before your last message. The second and later questions resume from it instead of reading the whole history again: 42.6 s to 0.12 s on Qwen3.8-27B and 13.4 s to 0.3 s on Qwen4 (measured on a V100; not measured on an RTX 3090). The same applies to a regenerated or edited last message. On by default.
- **You use a coding agent that edits files it has already read, on Qwen4-35B-A3B.** n-gram copy drafting (`--ngram-draft-tokens 15`) now works beside plain MTP, not only beside DFlash2. An edited Python file went from 217 to about 500 tokens/s on a V100. It is still opt-in, and the launcher scripts did not change, so a launcher profile that runs Qwen4 on MTP does not turn it on for you.
- **You need token logprobs from Qwen4-35B-A3B** (an evaluation harness, a confidence check). `logprobs` and `top_logprobs` now work on every decode route. Before, the request was refused.
- **You run an always-on server with `--context-store`.** Two crash-recovery fixes for the store, and a stricter rule for a pause that must keep its snapshot (see "Also fixed").
- **You run an RTX 3090 and only chat with short prompts.** Apart from the follow-up-question change and the fixes below, you do nothing and nothing changes. The 3090 keeps the previous prompt kernels, and its copy rounds stay at 7 tokens.

## Breaking changes

None found. A comparison of every `"--flag"` string in the `ninfer` and `ninfer-serve` parsers between v0.26.0 and this release shows no flag added or removed. The launcher scripts (`run.sh`, `run.bat`, `run-v100.sh`) did not change. One new `/metrics` series was added (`ninfer_prefill_yield_snapshot_losses_total`); none was renamed. What moved:

- **`--spec mtp` with `--ngram-draft-tokens` is accepted on Qwen4-35B-A3B.** It was refused before. The Qwen3.5 family (Qwen3.8-27B and the others) still requires DFlash2 for copies and still refuses it with its own message.
- **Tesla V100 builds only:** `--prefill-cpu-max-columns` accepts up to 256 (it stays 1-64 elsewhere), the n-gram table borrows free expert RAM slots by default under `--partial-ram-residency` (`NINFER_NGRAM_BORROW=0` turns it off), and a copy round verifies up to 15 tokens instead of 7. A slot goes back to its expert the moment a long context or a wide prefill needs it, and the rows it held are read from the drive again.
- **On a partial expert cache (Flash-Next), a copy round takes at most 7 tokens.** `NINFER_MAX_COPY_DRAFTS` overrides it. Wider rounds were slower there because most experts are in RAM and a wide round routes to several times as many.
- **A suspend of an already-suspended model now answers `409 model_busy` while a request is waiting to resume it** (before, the request could fail with "model is suspended").
- **A real copy or event failure while suspending or resuming a model now rolls back the suspend** instead of killing the process (#788).

## Tesla V100: prompts read about 1.7 times faster (#794)

Qwen4-35B-A3B prefill on a Tesla V100 32 GB (x4 eGPU, 200 W, served, A B B A against v0.26.0's code, peak 70 C, no thermal throttling, every recall answer correct). Prefill is prompt tokens divided by time to first word.

| Model and setup | Prompt | v0.27.0 | v0.26.0 |
|---|---|---:|---:|
| Qwen4-35B-A3B Q5_K/Q6_K (router flags, DFlash2 + n-gram, chunk 4096) | 7.9K | 4,725-4,726 | 2,742-2,967 |
| | 37.6K | 4,747-4,821 | 2,803-2,846 |
| | 72.8K | 4,703-4,738 | 2,661-2,700 |
| Qwen4-35B-A3B UD-Q4_K_XL (MTP2 batch preset, chunk 4096) | 7.9K | 4,800-4,840 | 3,142-3,165 |
| | 28.9K | 4,830-4,839 | 2,954-2,989 |
| Qwen3.8-27B NVFP4 QAD (MTP3, cuBLAS prefill, chunk 2048) | 8K / 30K / 72.8K | 1,129-1,145 / 923-934 / 766-767 | 1,063-1,077 / 878-887 / 736 |
| Ternary Bonsai 2.5 27B (MTP3, chunk 2048) | 8K / 30K / 72.8K | 1,080-1,094 / 899-907 / 746-748 | 1,017-1,033 / 856-863 / 717-718 |
| Flash-Next (IQ3_XXS, router flags) | 8K | 900-938 | 900-933 (unchanged) |

Numbers are tokens/s. The 27B models gain 4-7%; the large gain is on Qwen4.

- **Decode is unchanged or slightly better** on Qwen4 Q5_K/Q6_K: 204-205 / 118 / 159 tokens/s against 193 / 117 / 144 (the differences follow draft acceptance).
- **Quality.** KL divergence against an FP32-math reference (28 prompts, top-20 logprobs): 0.0100 now, 0.0153 before. On a 190-item task set (GSM8K, AIME25, tool calls) the new code scored 176 of 190 and the old 175 of 190. An early version of the port used faster approximate math and measured 0.0155, so the shipped kernels use exact `expf` and true division, at no measurable speed cost.
- **Edited-file decode** (Q5_K/Q6_K, router flags, greedy, 1,024 tokens): an edited Python file 437-439 tokens/s against 280-297, and an edited shell script 532-537 against 330-344, because a copy round now verifies up to 15 copied tokens instead of 7. Output is byte-identical.
- **RTX 3090 builds are not changed.** Every new route sits behind the sm_70 build. A 3090 build of the same source was compiled to check that it still links, but **no 3090 speed was measured for this change**.

## Edits to existing files with MTP alone (#795)

n-gram copy drafting used to run only beside DFlash2. It now also runs beside MTP on Qwen4-35B-A3B, which covers setups with no DFlash2 drafter (the batch preset, the 3090 card config and Flash-Next). Tesla V100, 200 W, greedy, 1,024 tokens, no thermal throttling, answers byte-identical with and without copies:

| tokens/s | edited Python file | edited shell script | code | story |
|---|---:|---:|---:|---:|
| Qwen4 Q5_K/Q6_K, MTP3 + copies | 494-511 | 543-547 | 195-197 | 121 |
| Qwen4 Q5_K/Q6_K, MTP3 | 217 | 221 | 201 | 121 |
| Qwen4 UD-Q4_K_XL, MTP2 + copies (batch preset, one request) | 509 | 513 | 180 | 126 |
| Qwen4 UD-Q4_K_XL, MTP2 (batch preset, one request) | 195 | 194 | 180 | 126 |
| Flash-Next, MTP3 + copies (rounds capped at 7) | 76-77 | 122 | 61-62 | 49 |
| Flash-Next, MTP3 | 71 | 87 | 62 | 49 |

- **Text that is not a copy gets no faster, and costs a little on some:** code on Q5_K/Q6_K went from 201 to 195-197 tokens/s, and on UD-Q4_K_XL code and story are unchanged. Edits are where the gain is.
- **Flash-Next gains 7% to 40%** on edits, and is capped at 7-token rounds because wider ones were slower (copy window sweep on two edits: 15 tokens gave 55 and 88 tokens/s, 7 gave 76 and 122, 3 gave 79 and 99).
- **With two requests decoding together** the batch preset's rounds copy nothing; speed and answers were unchanged.
- **Right after a start** the n-gram table is still loading into RAM and decode reads rows from the drive meanwhile; wait for the load before timing.
- **Not run:** RTX 3090. Copy rounds there stay at 7 tokens, so the result should carry over, but it was not measured.

## Follow-up questions about the same history (#793)

Different questions about the same document, a regenerated or edited last message, and parallel requests over one conversation all share the history before the final user message, but none could resume there, so each re-read the whole history. The server now offers that point as a cache boundary (Qwen3.5 family, Qwen4-35B-A3B and Flash-Next). Tesla V100, Qwen3.8-27B NVFP4 QAD, router preset, 200 W, A B B A: a 37.7K-token document, then three different final questions, time to first word:

| | 1st question | 2nd | 3rd |
|---|---|---|---|
| v0.26.0 | 57.3 / 54.3 s | 42.6 / 42.6 s | 42.7 / 42.7 s |
| v0.27.0 | 55.9 / 57.1 s | 0.122 / 0.121 s | 0.123 / 0.121 s |

On Qwen4-35B-A3B (Q5_K/Q6_K, router flags) follow-up questions took 0.27-0.33 s against 13.3-13.4 s. All answers were correct.

- **The first question costs the same** as before (taking the extra checkpoint cost nothing measurable).
- **An ordinary multi-turn chat keeps its speed:** a 5-turn chat on a 23K-token document on Qwen4 was 0.11-0.14 s to first word against 0.10-0.12 s. A checkpoint that would save fewer than 512 tokens is skipped, because without that rule the time grew by turn (0.30 / 0.39 / 0.49 s).
- **The 27B figures were taken with a CPU-heavy compile running**, so the absolute times are a little high, but both builds ran under the same load.
- **Not run:** RTX 3090.

## Token logprobs on Qwen4-35B-A3B (#792)

`logprobs` and `top_logprobs` now work on plain rounds, several plain lanes, MTP, MTP with n-gram copies, MTP batched over lanes (`--mtp-rows-verify`) and DFlash2. They are the model's own distribution before temperature, penalties and filters, exactly as on the other models. The request must be non-streaming with thinking disabled. Requests that do not ask for them take the same path as before and their output is unchanged. Checked on a V100 with the UD-Q4_K_XL MTP artifact: one entry per generated token on every route, the top entry is the generated token, and asking for logprobs does not change the tokens.
## Also fixed

- **A stored session could come back after a restart.** If the server died before it finished uploading a replacement, the old version was neither fenced nor deleted and was registered again on the next start. The list of versions to retire is now saved beside the manifest and survives a restart; a failed manifest upload no longer removes fences another engine may have written (#786).
- **A failed suspend or resume could free memory a copy was still reading.** A failed snapshot transfer now waits for in-flight copies before anything is freed, a half-mapped piece of GPU memory is tracked and released, and a real copy failure rolls the suspend back instead of killing the server (#788). A suspend of an already-suspended model is refused while a request is reserved (#787).
- **`--yield-long-prefill-ms` could pause a prefill without its snapshot** on DFlash when the draft context had no GPU page. That case is now refused before anything changes, and any pause that still loses its snapshot recomputes (output unaffected), logs a warning and is counted in `ninfer_prefill_yield_snapshot_losses_total`. It should stay at zero (#791).
- **The context store could pick the wrong source for a stored session.** It priced restoring a stored image as one copy of the whole image instead of the checkpoint it would resume from, so a multi-checkpoint image was overpriced and a fragmented one underpriced (#790).
- **Images are cheaper to accept.** The size is read from the file header for PNG, JPEG, WebP, GIF and PGM/PPM instead of decoding every image twice. Measured per image: a 1920x1080 PNG screenshot 25.0 ms to under 0.001 ms, a 1920x1080 JPEG 4.7 ms to 0.013 ms, a 4032x3024 JPEG 111.3 ms to 0.17 ms. One difference: a file with a complete structure but corrupt compressed data is now refused when the request is prepared rather than when it is probed (still `InvalidInput`) (#789).

## Install and upgrade

- **Windows, RTX 3090:** `ninfer-rtx3090-windows-x64-0.27.0-rtx3090.zip`; unzip and run `.\run.bat`. Checksums: `SHA256SUMS-v0.27.0-windows.txt`.
- **Linux, RTX 3090:** `ninfer-rtx3090-linux-x64-0.27.0-rtx3090.tar.gz`; unpack and run `./run.sh`. Checksums: `SHA256SUMS-v0.27.0-linux.txt`.
- **Linux, Tesla V100:** `ninfer-v100-linux-x64-0.27.0-rtx3090.tar.gz`; unpack and run `./run-v100.sh`. Checksums: `SHA256SUMS-v0.27.0-linux-v100.txt`. The 3090 archives do not start on a V100, and the V100 archive does not start on a 3090.

Models are not in the archives; `download-model` fetches them. The Windows launcher `run.bat` still refuses `qwen4-35b-a3b`.

## Verification

All three archives were built on one machine from the same source with the CUDA 12.8 toolkit (Windows with MSVC 2022; Linux and V100 under WSL), and each archive's files match its inner `SHA256SUMS.txt` and its outer checksum file. Sizes: the Windows zip is about 1.2 GB, the Linux 3090 archive about 457 MB and the V100 archive about 369 MB. The release trees are built without `-lineinfo`, and the V100 tree without PTX.

- **Windows zip, on an RTX 3090.** All three executables start with only the Windows folders on `PATH`. The default launcher (`.\run.bat qwen38-27b`) served one chat request ("Say hello in five words."): the answer was "Hello there, how are you". Only that one request was sent; no test suite was run on the archive.
- **Linux 3090 archive, run under WSL on the same RTX 3090.** `./ninfer-serve --help` and `./run.sh --help` work from a fresh unpack, and the server holds `sm_86` code and PTX only. The default launcher served the same request and gave the same answer. Its dynamic libraries are identical to v0.26.0's.
- **Linux V100 archive: built and dependency-checked; this archive was not served.** `./ninfer-serve --help` and `./run-v100.sh --help` work from a fresh unpack, the server holds `sm_70` code only (no PTX), and its dynamic libraries are identical to v0.26.0's. The maintainer ran this release's code on a real Tesla V100 before it was cut, but the packaged V100 archive itself was not started on one. The V100 figures above come from the pull requests' own runs on a Tesla V100.
- The launcher script checks (`scripts/check-linux-scripts.sh`) pass.

Not run: the full test suite and the real-model tests (a release only builds `ninfer`, `ninfer-serve` and `ninfer_bench`; the pull requests list the tests each change ran). **No RTX 3090 speed measurement was made for #793, #794 or #795**; the 3090's prompt kernels and 7-token copy rounds are the same as in v0.26.0, and the follow-up-question figures are from a V100.

## Under the hood

PRs: #786-#795 (#794 carries #795). #794 and #793 take their ideas and sm_70 kernels from ddominet's volta-revival-35B (Apache-2.0); credit is in the README and CONTRIBUTORS.md.
