# NInfer-3090 v0.28.0

**An RTX 3090 now runs Meta's Muse Glimmer 1.5 (30B) at up to 253 tokens/s and Mistral's NemoChonk-Nano 95B (preview), the 27B serves three or four requests at once 17-37% faster, and long conversations on a `--context-store` server resume instead of being read again.** The server also now picks each model's tuned settings itself, which changes what a bare `ninfer-serve model.ninfer` does (see "Breaking changes").

## What this means for you

- **You run several agents or subagents against Qwen3.8-27B on an RTX 3090.** From three requests at once, the 27B drafts with MTP instead of DFlash2. Total throughput at four requests goes from 200.6 to 248.9 tokens/s on short prompts and from 206.6 to 283.2 on 6.9K-token prompts (3 requests: +17% and +31%). The shared cache also holds more: 328,128 tokens at four requests, up from 72,704. One and two requests are unchanged. Cost: each request is capped at 131,072 tokens at three or more requests, and four requests that all rewrite code from their own prompt can be slower (410 against 502 tokens/s in an earlier test); `NINFER_SPEC=dflash2` goes back.
- **You keep long conversations on a server with `--context-store`.** Since v0.26.0 a server with several long conversations could read some of them again from scratch although they were on its disk. That is fixed: four clients taking turns over more long conversations than fit in memory, Qwen3.8-27B, RTX 3090. v0.26.0 read 390K prompt tokens again and took a median 36.8 s to the first word; this release read 17.6K and took 7.9 s (v0.25.0: 150K and 25.0 s). Total output went from 20.1 to 67.2 tokens/s. The store now also stops at a memory limit (`--context-store-memory-mib`, default 16,384; set it from your share in a container that shows more memory than you own).
- **You want Meta's Muse Glimmer 1.5 (30B, text only).** `run glimmer15` serves it from Meta's own INT4 weights with its DFlash2 drafter: 162.5 tokens/s over eight chats and 253.1 on code at 65,536 tokens of context, one request, RTX 3090 at 315 W (49.2 plain). With `NINFER_CONCURRENCY=4`, 446 tokens/s in all; 486 at eight. Prompts are read at 2.61K tokens/s. Quality against an FP32 reference: KL divergence 0.0008, 97.85% same top choice. `glimmer15-uncensored` serves the same model with a community LoRA that removes its refusals (a request that sends `"lora": ""` gets the original).
- **You have 64 GB of RAM and want the biggest model a 3090 can serve.** `run nemochonk` (preview) serves Mistral 5 NemoChonk-Nano-95B-A7B from Mistral's own MXFP4 weights: 62 tokens/s for one stream and 105 in total for four at once (Windows, 64 GB). With one request at a time (`NINFER_CONCURRENCY=1`) it drafts with its own MTP layer: 71 tokens/s on average, same text. It needs about 50 GiB of free RAM at startup, and Mistral's licence asks for a commercial licence from Mistral before you serve it to third parties as a service.
- **You run Flash-Next or Qwen4-35B-A3B and want more than one lane.** `NINFER_CONCURRENCY` now takes 1 to 8 for both (Flash-Next was limited to 2, Qwen4 on Linux to 1). One request stays the default. Qwen4-35B (UD-IQ4_XS, MTP, 3090): 225 tokens/s with one request, 307 in total with four. Flash-Next with more than two lanes was not measured (no model file on the test machine).
- **You store contexts with the quantised KV formats.** The values in `k8i4`, `rk4v4` and `rk8v4` are now stored rotated, which spreads outliers out: KL divergence from the BF16 cache falls 24-38% at the same cache size (27B `rk4v4` 0.00363 to 0.00276, `rk8v4` 0.00258 to 0.00160; Glimmer `k8i4` 0.01314 to 0.00945). Speed is unchanged within noise (Glimmer prefill about 1% slower). Contexts saved by an earlier version in these formats are misses once, never misread.
- **You run a Windows server over SSH or as a scheduled task.** Models that read the VRAM budget (Qwen4-35B-A3B) never finished starting in Windows Session 0; fixed (#823, reported by chernandez7).
- **You run a Tesla V100.** Nothing was run on a real V100 for this release (the card is away for repair). It includes sm_70 changes from jajmangold, measured on a CMP 100-210, which is V100 silicon with 68 SMs and a 120 W cap: tensor-core ternary verify (one stream 80.5 tokens/s against 66.7), attention split sizes that follow the card's SM count, and MiniCPM5 support. See "The Tesla V100 archive" below.
- **You run an RTX 3090 on Qwen4 or Flash-Next and only chat.** Apart from the changes under "Breaking changes", you do nothing and nothing about your speed changes.

## Breaking changes

No flag and no launcher variable was removed. A comparison of every `"--flag"` string in the `ninfer` and `ninfer-serve` parsers between v0.27.0 and this release found five flags added and none removed, and every `NINFER_*` variable the launchers accepted still works (they now come from one list, `scripts/profiles/launcher-flags.txt`). What did change:

- **A bare `ninfer-serve model.ninfer` now serves that model's tuned settings.** It used to serve plain defaults (8K context, no speculation). The server reads which model the file holds and which card the build is for, and applies the settings measured for it; the startup log lists them. This applies only when none of your options shape the engine, so a written-out command line means what it did before. `--profile none` restores the old behaviour; `--profile tuned` fills in around your options. `--no-<option>` leaves one tuned setting out, and `--print-settings` prints the result as a `--config` file without loading the model. Qwen4-35B-A3B's 4-bit builds get their model cards' commands on the 3090 (the launchers never served that model there).
- **The request log's `kv_cache` field has new values.** `int8-group64` is now `int8`, `fp8-e4m3-row256` is `fp8`, `rotated-k8g64-v4g32` is `rk8v4` and `rotated-lloyd4g64-v4g32` is `rk4v4` (the names `--kv-dtype` takes). `schema_version` stayed at 32, so a parser that matches the old strings fails without warning.
- **Qwen3.8-27B on the 3090 at three or more requests uses MTP3, and each request is capped at 131,072 tokens** (see above). Asking for `--ngram-draft-tokens` or `--adaptive-draft-tokens` keeps DFlash2 there.
- **`NINFER_SPEC` naming a drafter the model file lacks no longer stops the launch.** The setting is left out and the log says so (`left out spec=mtp: this model file has no mtp drafter`). Launcher variables that used to be ignored without a word now apply, for example `NINFER_PREFIX_CACHE=off` on every model. Six settings now work on Windows that `run.bat` silently ignored (`NINFER_CPU_VERIFY_WORKERS`, `NINFER_MTP_STAGED_DRAFTS`, `NINFER_NGRAM_RAM_MIB`, `NINFER_PREFILL_CPU_ALL_COLUMNS`, `NINFER_PREFILL_CPU_MAX_COLUMNS`, `NINFER_PREFILL_CPU_SHARE`).
- **Some bad option combinations are now refused by the server**, sometimes after the model has loaded, where the launchers used to refuse them up front.
- **`top_k` accepts up to 64** (it refused above 20), and `top_k: 0` now means the best 64. Glimmer defaults to Meta's sampler (temperature 1.0, top_p 0.95, top_k 64); every other model keeps 20.
- **A build for the wrong card stops at startup** and names the right build, instead of loading weights and failing at the first kernel (for example the V100 build on a 3090).
- **`--context-store` without `--context-store-buffer-mib` is bounded by the new 16 GiB limit**, not by the old 2 GiB writer budget. Images over 2 GiB are now stored.
- **Saved contexts in `k8i4`, centred `rk4v4` and `rk8v4` are misses after upgrading** (see above).
- **New flags:** `--profile`, `--print-settings` (`NINFER_PRINT_SETTINGS=on`), `--prefer OPTION[=VALUE]` (the model gets the option if it can use it, otherwise it starts without it), `--draft-tree auto|on|off` and `--context-store-memory-mib`. `--spec none` is accepted for every model.

## Muse Glimmer 1.5 on the RTX 3090

Meta's Muse Glimmer 1.5 (2026-12-18) runs from Meta's INT4 quantization-aware weights; every 4-bit code is stored unchanged. Download with `scripts/download-model.sh glimmer15` (or the `.bat`), serve with `run glimmer15`. All figures: RTX 3090, 315 W, WSL, greedy unless said.

| | Plain | With DFlash2 (Meta's drafter) |
|---|---:|---:|
| One request, chat (8 prompts, 1,024 tokens) | 49.2 tokens/s | 162.5 |
| One request, code | | 253.1 |
| Four requests at once, total | | 446 (140 each) |
| Eight requests at once, total | 292 (sampled) | 486 |
| Reading a 4.5K or 17K prompt | 2.61K tokens/s | 2.52K |
| Longest context | 134,144 tokens | 65,536 |

- **Where the speed comes from:** DFlash2 with n-gram copies, a verify that reads each weight once for all 16 columns on the int8 tensor cores, and tree verification (#813: a greedy round verifies the best tree of the drafter's candidates, +11% chat, +12% code, +16% prose against the chain, output the same).
- **Costs:** DFlash2 halves the context the card holds (65,536 instead of 134,144). Several requests at once can word greedy answers differently from a single request (the batched kernels sum in a different order). Text only for now. The `glimmer15` profile keeps 1 GiB of VRAM free, which matters on Windows and WSL.
- **LoRA adapters now work on Glimmer.** Before, `o_proj` and `down_proj` adapters loaded but were never applied, so the server answered as the original model with no warning (#853). `gate_proj` and `up_proj` adapters are refused at startup with a message.

## NemoChonk-Nano-95B-A7B (preview)

Mistral's 95.2B mixture-of-experts model (6.7B active per token), converted from Mistral's MXFP4 weights without re-quantising. About 6.1 GB of dense weights stay on the card and the 44.6 GiB of routed experts are pinned in RAM with the most-used cached in leftover VRAM, so it needs about 50 GiB of free RAM at startup. With less than about 45 GiB, experts are read from the model file when needed: slower, so keep the model on NVMe. On Windows, the OS does not always let the process pin the memory it has free; of five default starts with 51-54 GB free, four drafted and one fell back to no drafting at 63.6 tokens/s.

- Windows, 64 GB: one stream 62 tokens/s, four different questions at once 105 tokens/s in total. One request at a time with MTP: 71 tokens/s on average (64.6-86 by text) against 64.1 without.
- Windows now reads artifacts with several threads at once (#821), which the expert reads rely on.
- This is a preview: only the `nemochonk` profile is tuned, and no Linux GPU serving run was made.

## Also in this release

- **Nanbeige4.3-3B support** from jajmangold (#797, #798, #800): tokenizer, converter and engine, with CUDA-graph decode and n-gram copy drafting, measured on a V100 12 GB (decode 20.6 to 59.0 tokens/s through the series). There is no launcher profile and no published RTX 3090 figure yet.
- **MiniCPM5-15B-A2.5B** from jajmangold (#828-#831), Tesla V100 only: text conversion, sparse inference, a `k8i4` KV cache (103.7 to 166.5 tokens/s at 6,144 input tokens on an 80-SM V100, measured before the value rotation above) and standalone n-gram lookup (215.4 to 301.7 on seeded file copies).
- **`scripts\build.bat`** builds on Windows from `cmd` or a double-click, with the right VS 2022 toolchain.

## Also fixed

- A refused GPU allocation made the next kernel launch fail with `launch failed: out of memory` (#815).
- Sampled DFlash2/MTP rounds could never draw the correction token from candidates 33-64 once `top_k` went up to 64 (#814).
- `--no-thinking` in the CLI now says when a model cannot turn thinking off (#816).
- `NINFER_SPEC=none` with `run-v100.sh qwen38-flash-next` never started.
- `run.bat` starts the server in about 1.1 s instead of 7.1 s after the launcher settings move.
- A context-store writer buffer was never freed after idle, so the server held a session's worth of RAM until its next write.

## Install and upgrade

- **Windows (RTX 3090):** unpack `ninfer-rtx3090-windows-x64-0.28.0-rtx3090.zip`, run `.\run.bat`.
- **Linux (RTX 3090):** unpack `ninfer-rtx3090-linux-x64-0.28.0-rtx3090.tar.gz`, run `./run.sh`.
- **Linux (Tesla V100):** unpack `ninfer-v100-linux-x64-0.28.0-rtx3090.tar.gz`, run `./run-v100.sh`. The 3090 archives do not start on a V100, and the V100 archive does not start on a 3090.
- Checksums: `SHA256SUMS-v0.28.0-{windows,linux,linux-v100}.txt`.
- Upgrading: read "Breaking changes" first. If you parse the request log, update the `kv_cache` values; if you start `ninfer-serve` by hand with no engine options, add `--profile none` to keep the old behaviour.

## The Tesla V100 archive

Built for sm_70 with CUDA 12.8, without PTX. `ninfer-serve` holds sm_70 code only (339 images) and the 3090 archive's holds sm_86 only (337), so the two cannot be swapped by accident. The tarball is about 380 MB (`ninfer-serve` and `ninfer_bench` are each about 590 MB unpacked, `ninfer` is a link to `ninfer-serve`). **It was not served on a real V100 for this release.** It was built, checksummed and unpacked, and `./ninfer-serve --version` and `--help` ran on the 3090 PC (the launcher warns there that the card is not a V100). The 3090 archives do not start on a V100 and this one does not start on a 3090.

## Verification

- **Windows zip** (about 1.3 GB): built from the release commit with VS 2022 and CUDA 12.8. The packager's check passed, and from an unpacked copy `ninfer.exe` and `ninfer-serve.exe` start and report `0.28.0-rtx3090+<commit>` with only Windows on `PATH`. Every file matches the inner `SHA256SUMS.txt`, the outer checksum file verifies, and the embedded notes match the committed ones.
- **Linux RTX 3090 tarball** (about 480 MB): built under WSL from a `git archive` of the release commit (sm_86). A fresh unpack passes its inner and outer checksums; `./ninfer-serve --version` reports `0.28.0-rtx3090`; `./ninfer-serve --help` and `./run.sh --help` run; `ldd` shows nothing missing and matches v0.27.0's list. `scripts/check-linux-scripts.sh` passes.
- **Linux Tesla V100 tarball** (about 380 MB): the same checks, run on the 3090 PC. Not run on a V100.
- **Not run on a card:** none of the three archives was served on a GPU before publishing (the RTX 3090 was busy), so the default launcher profile has not been seen answering a chat request from these archives. The release builds only `ninfer`, `ninfer-serve` and `ninfer_bench`; the test suite and all real-model tests were not run for the release itself. Each feature's PR lists the tests that ran for it.

## What was not measured

- Nothing ran on a Tesla V100 for this release. Every V100 figure above is from an earlier or other card (a CMP 100-210, a V100 16 GB or 12 GB, or v0.27.0's) and is labelled as such.
- Flash-Next with more than two lanes, Qwen3.6-35B-A3B after the value rotation, and NemoChonk on Linux were not measured.

## Pull requests

#715, #717, #719, #792-#876 since v0.27.0 (full list: `gh pr list -R ashalliants/ninfer-3090 --state merged --search "merged:>=2026-12-16"`).
