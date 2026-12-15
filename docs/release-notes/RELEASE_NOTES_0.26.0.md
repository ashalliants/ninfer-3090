# NInfer-3090 v0.26.0

**A Qwen4-35B-A3B or Flash-Next server that works all day on an agent chat full of screenshots no longer gets killed for running out of RAM, and now loads `lm_head` LoRA adapters, runs images with `--partial-ram-residency`, and keeps its memory pool small for short requests.** No flag was removed or renamed and no default you set moved. Two flags were added, and one launcher-visible behaviour changed for Qwen4 (see Breaking changes). If you run Qwen3.8-27B or Qwen3.6-35B-A3B and do not use `--context-store`, the only change you will notice is better follow-up turns from the context-cache fix.

## What this means for you

- **You run an always-on Qwen4-35B-A3B or Flash-Next server with `--context-store` and long agent chats.** One router server was killed by the Linux out-of-memory killer eight times in five days (2026-12-04 to 12-08) while one agent re-sent a 295-369K-token conversation with 62-81 screenshots every few seconds. The cause was the background writer holding copies of 4 GiB checkpoints in ordinary RAM, which no memory plan counted. The writer now has a RAM budget, and when the server is idle it streams checkpoints to the store 32 MiB at a time instead of copying them whole. Upgrade; no setting is needed.
- **You run Qwen4-35B-A3B with `--max-concurrency 1` (the default) and leave `max_tokens` out.** A request used to take memory for the whole `--max-context` before its first word, even for a 53-token prompt. At `--max-context 1048576` that was 12 GiB of VRAM taken from the expert cache, on a V100 and on a 3090 (default residency). Now the KV pool grows 4,096 tokens at a time as the answer is written, and the expert cache keeps all its frames for short requests.
- **You have a 32 GB machine and want images on Qwen4-35B-A3B.** `--partial-ram-residency --vision` now works. Images are encoded in a 512 MiB buffer of their own, and larger images are downscaled to fit it instead of refused.
- **You use a LoRA that targets `lm_head`**, such as the Multilingual-Fix adapter for Qwen4-35B-A3B. `--lora NAME=DIR` now loads it on Qwen4-35B-A3B and Qwen3.8-Flash-Next.
- **You run many conversations through a small Host cache tier.** Follow-up turns resume from the end of the previous prompt instead of re-reading everything back to turn 1 (the figures are below).
- **You run Qwen4-35B-A3B on a V100 and want the n-gram table at full precision.** A BF16 n-gram volume is now accepted, and a converter step makes one from the Q8_0 volume's table.
- **You do nothing and nothing changes** if you run Qwen3.8-27B or Qwen3.6-35B-A3B without `--context-store` and your conversations are short.

## Breaking changes

No `ninfer-serve` or `ninfer` flag was removed or renamed. A comparison of every flag between v0.25.0 and this release found two added (`--context-store-buffer-mib` and `--context-store-quiet-seconds`). No launcher variable was removed and no endpoint changed. Three new `/metrics` series were added; none was renamed. What moved:

- **The context store's background writer is bounded (#762).** `--context-store-buffer-mib` caps the RAM that images waiting for the writer may take. On Qwen4-35B-A3B and Flash-Next the startup memory plan reserves it (up to 2,048 MiB, the amount is logged at startup) before the n-gram table takes what is left, so a server near its RAM limit holds a little less of the n-gram table than before. An image that does not fit the budget is not copied out; an idle session is streamed once the server is idle, and an evicted session is recomputed if it comes back. Other models keep the copy-out path, now inside the 2,048 MiB budget.
- **Qwen4 images with `--partial-ram-residency` are downscaled to fit the 512 MiB buffer (#775).** One image above about 6,640 merged tokens (about 6.8 megapixels) is downscaled, and a prompt whose images together do not fit gets HTTP 400 `media_budget_exceeded`. Before, the combination was refused at startup.
- **A full-residency pin that Windows refuses now stops with a message (#775)** naming `--partial-ram-residency`, instead of failing deeper in the loader.
- **One lane on an elastic pool admits less memory (#774).** A request now takes its prompt plus 4,096 tokens at admission and grows at round boundaries. If the growth finds no VRAM (another program took it), that one request fails with a message naming the extent, where before it would have failed at admission. Servers with `--max-concurrency` above 1 keep whole-request admission.

## Context store: a bounded writer (#762)

- **The kill.** The pinned memory stayed flat; the heap grew about 17 GB past the plan because the writer queued, wrote and kept a spare copy of images of about 4 GiB each. `--context-store-max-gib` did not help: it caps the disk, not RAM.
- **Streamed writes.** When nothing is running, idle sessions, shared prefixes and the flushes at shutdown or router unload are read straight from the context cache and written in 32 MiB pieces. An arriving request stops the write; nothing of it stays on disk, it is not counted as a failure and the session is written again later.
- **`--context-store-quiet-seconds N`.** Nothing is written in the background until the server has had no request for N seconds, and then sessions are streamed. Nothing is copied out for the writer while requests run, and no RAM is reserved for it. Shutdown and unloads still write everything. For a router box, `900` means write after 15 quiet minutes. Default `0` (off).
- **New metrics:** `ninfer_context_store_streamed_writes_total`, `ninfer_context_store_streams_abandoned_total`, `ninfer_context_store_buffer_refusals_total`.
- **How it was checked.** On the V100 box, with the GPU hidden because the live router was using the card: the store, context-cache, scheduler (86 tests, three runs) and option tests, and the 99 host-only tests. **The fix was not run against the original 300K-token, 60-screenshot conversation**, so the RAM figures after the change are not measured; the cause was shown by the heap growth and the code.

## Qwen4-35B-A3B: memory and images

- **Short requests no longer back the whole context (#774, fixes #765).** Measured on an RTX 3090 (UD-IQ4_XS, `--max-context 1048576`, default residency), tiny request with no `max_tokens`: master grew the KV pool to 16,384 pages (12,322 MiB) and the expert cache fell from 10,239 to 2,993 frames; with this change the pool stays at its 512-page base and the cache keeps all 10,239. A 29,677-token prompt with a 60,000-character answer was admitted at 576 pages and grew three times, 4,096 tokens each, without losing an expert frame, and the output matched the source text for all 60,001 characters, as did the same request capped at 9,000 tokens over the 31,843 characters they share. `--partial-ram-residency` never had this problem (it maps the KV at startup). Credit: the cause was found in #765 and prototyped in #772 by @jxyzn.
- **Images with `--partial-ram-residency` (#775, fixes #764).** On the 3090 under WSL with 32 GB (UD-IQ4_XS plus Unsloth's `mmproj-BF16.gguf` grafted on): startup prints the bound, real photos were described correctly (a 768 x 1024 cat in 102 ms, a 1795 x 2397 cat in 1.1 s, a 5388 x 3368 bridge downscaled to 6,592 tokens in 2.36 s, two images in one request in 1.67 s), and two or three large photos together were refused with the clear message, after which a text request still worked. The memory plan also stopped dropping the 0.84 GiB vision tower from the partial plan, and every RAM message names the model it is about (three said "Qwen3.8-Flash-Next" for every model).
- **The n-gram table as BF16 rows (#773, fixes #771).** Opt-in by file: nothing changes unless the server is pointed at a BF16 volume. `python -m tools.convert.ngram_reencode OLD.ngram TABLE-BF16.gguf OUT.ngram` writes the volume under the old volume's id after checking every row against the Q8_0 volume. Design and measurements are by @dongioia (#771) on their Tesla V100: Q8_0 changes 2.48% of top-1 tokens against BF16 (mean KLD 0.0081, over 16 x 4,096 tokens), and decode is 104.1 tokens/s for BF16 against 103.6-104.9 for Q8_0, so no speed change. **Not reproduced here:** those figures are theirs, and no end-to-end Qwen4 run was done on this machine for this change. **Cost:** `--ngram-ram-mib` holds about half as many rows in the same RAM, because a BF16 row takes twice the room. Only Q8_0 volumes can be re-encoded; the RTX 3090 artifacts (UD-IQ4_XS, UD-Q4_K_XL) have IQ4_NL volumes and the tool refuses them.

## LoRA on the output head (#776, fixes #766)

`--lora NAME=DIR` loads adapters whose only target is `lm_head` on Qwen4-35B-A3B and Qwen3.8-Flash-Next (for example LPFchan's Multilingual-Fix adapter, rank 37, as published). The adapter shifts the final logits and applies only to requests that select it; a request that selects none keeps its logits bit for bit, and a mix of adapted and plain requests in one round works, including with MTP and DFlash2 verification. The draft models stay unadapted. An adapted request has its own context-cache identity, so it does not share cached prompts with the base model. Embedding, vision and MTP targets are still refused, and the dense models and Qwen3.6-35B-A3B (a different loader) still refuse `lm_head`.

- **Checked** on an RTX 3090 with the real Multilingual-Fix adapter and a Vietnamese question: a zero adapter is bitwise the base model, the real adapter changes the output, adapted and base requests in the same rounds each repeat their solo output, and an unknown name is refused, with and without MTP. With an English prompt this adapter changes nothing, as expected for an adapter that leaves English alone.
- **Not run:** the long-prompt checks and a V100 build. Speed with an adapter was not measured.

## Follow-up turns in many conversations (#777, fixes #769)

With many conversations and a small Host tier, a conversation's own earlier prompt used to outrank its newest turns, so every turn after the second re-read the prompt from turn 1 on. On by default, no setting. RTX 3090, Qwen3.8-27B, 18 conversations over three 5,934-token system prompts, 8,222-token first prompt, `--host-context-mib 4096`, ABBA:

| | master | this release |
|---|---:|---:|
| Turn 3, uncached tokens (median / max) | 461 / 471 | **23 / 46** |
| Turn 3 resumed from the newest turn | 2 of 18 | **18 of 18** |
| Turn 2, uncached tokens (median) | 421.5 | 421.5 |
| Turn 3 first word (median, provisional) | 0.72-0.73 s | 0.12 s |

Turn 2 is unchanged on purpose: when the tier is full a turn's endpoint is dropped before its input point, because a client re-renders the previous reply to exactly the generated tokens in only 5 of 18 conversations. **The first-word times are provisional**: the card was shared (no thermal throttling, power cap only). The token counts are exact and identical in both runs of each build; the verdict rests on those.

## Install and upgrade

- **Windows, RTX 3090:** `ninfer-rtx3090-windows-x64-0.26.0-rtx3090.zip`; unzip and run `.\run.bat`. Checksums: `SHA256SUMS-v0.26.0-windows.txt`.
- **Linux, RTX 3090:** `ninfer-rtx3090-linux-x64-0.26.0-rtx3090.tar.gz`; unpack and run `./run.sh`. Checksums: `SHA256SUMS-v0.26.0-linux.txt`.
- **Linux, Tesla V100:** `ninfer-v100-linux-x64-0.26.0-rtx3090.tar.gz`; unpack and run `./run-v100.sh`. Checksums: `SHA256SUMS-v0.26.0-linux-v100.txt`. The 3090 archives do not start on a V100, and the V100 archive does not start on a 3090.

Models are not in the archives; `download-model` fetches them. The Windows launcher `run.bat` still refuses `qwen4-35b-a3b`.

## Verification

All three archives were built on one machine from the same source commit with the CUDA 12.8 toolkit (Windows with MSVC 2022; Linux and V100 under WSL), and each archive's files match its inner `SHA256SUMS.txt` and its outer checksum file. Sizes: the Windows zip is about 1.2 GB, the Linux 3090 archive about 455 MB and the V100 archive about 367 MB.

- **Windows zip, on an RTX 3090.** All three executables start with only the Windows folders on `PATH`. The default launcher (`.\run.bat qwen38-27b`) served one chat request ("Say hello in five words."): the answer was "Hello there, how are you?". Only that one request was sent; no test suite was run on the archive.
- **Linux 3090 archive, run under WSL on the same RTX 3090.** `./ninfer-serve --help` and `./run.sh --help` work from a fresh unpack, and the server holds `sm_86` code only. The default launcher served the same request and gave the same answer (the server lowered its context to 241,664 tokens because the desktop was holding GPU memory). Its dynamic libraries are identical to v0.25.0's.
- **Linux V100 archive: built and dependency-checked only. This archive was not served.** `./ninfer-serve --help` works from a fresh unpack, the server holds `sm_70` code only (no PTX), and its dynamic libraries are identical to v0.25.0's. The V100 results above come from the pull requests' own runs, not from this archive.
- The launcher script checks (`scripts/check-linux-scripts.sh`) pass.

Not run: the full test suite and the real-model tests (a release only builds `ninfer`, `ninfer-serve` and `ninfer_bench`; the pull requests list the tests each change ran). Several changes were checked with the GPU hidden or on a different card than the one they target (#762 on a V100 box with the GPU hidden, #776 with no V100 build), and none of the Qwen4 changes was re-run end to end on the packaged archives.

## Under the hood

PRs: #762, #773-#777. #760 and #761 are the v0.25.0 release and its notes.
