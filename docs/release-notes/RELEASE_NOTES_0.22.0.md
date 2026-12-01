# NInfer-3090 v0.22.0

**Inkling-2-Mini keeps its conversation cache when other requests run in between (five users with a title request after every turn: 89 s -> 33 s on an RTX 3090), the first request with a set of strict tools no longer waits a minute for its grammar (58.5 s -> 2.7 s for 19 tools on Qwen3.8-27B), and the Tesla V100 gets a long list of speed-ups: Inkling-2 at 262K tokens 110.5 -> 129.0 tokens per second with Inco's new drafter, the 35B-A3B at eight requests +26%, and ternary Bonsai 2.5 27B prefill 325 -> 1,095 tokens per second.** If you run one model on a 3090 with the default launcher and no Inkling-2, your speed is unchanged and your model files still load; what moved is listed under "Breaking changes".

## What this means for you

- **You run Inkling-2-Mini behind a chat front end or several users (RTX 3090 or V100).** Title tasks, other users and subagents no longer force the next turn of every conversation to be read from scratch. The server keeps the conversation caches in pinned system RAM (`--host-context-mib`, default 8 GiB). A system prompt that many users share is held once.
- **You send strict tool sets (coding agents).** The first request that offers strict tools used to wait 25-60 s while the server built its grammar; it now takes about 1-3 s. Several clients with their own tool tables no longer queue behind each other's compiles.
- **You run a router with several models, or more than one GPU.** A burst of requests for a model that is not loaded now shares one load; before, with `--models-max 1`, all but the first waited 10 minutes and failed. On a second GPU, Inkling-2 no longer fails warm-up with `launch failed: invalid argument`.
- **You run a long agent conversation on a Qwen3.5-family model.** A conversation extended turn after turn no longer ends in HTTP 500 `prefill state split has too many boundaries`.
- **You run Flash-Next on Windows with a tight RAM budget.** When Windows refuses to pin the 4 GiB host tier, the server now retries at half the size, down to two checkpoints, instead of switching prefix reuse off.
- **You use LoRA adapters.** Flash-Next takes per-request adapters (`--lora NAME=DIR`, `"lora": "NAME"`), and Inkling-2's `--lora` now covers every linear module, so ccore's 3D Coder runs.
- **You run a Tesla V100.** See "Tesla V100" below. Everything there was measured on a V100 only; the 3090 sections say which figures are 3090.
- **You do nothing and nothing changes** if you run one chat at a time on a 3090 with a model that already works: no flag was removed and no launcher variable was dropped.

## Breaking changes

A diff of every `ninfer-serve` and `ninfer` flag between v0.21.0 and this release shows three flags added (`--speed`, `--draft-model`, `--mtp-batch-drafts`) and none removed. No `NINFER_*` launcher variable was dropped, and no endpoint, `/metrics` name or request-log field changed. These defaults and behaviours moved:

- **Inkling-2 now pins host memory for its prefix cache** (#688). `--host-context-mib` sizes a pool of conversation caches; the default is 8 GiB, lowered to the free host memory less 1 GiB. Before, it pinned about 236 MiB. Use `--host-context-mib 0` or `--no-prefix-reuse` to turn it off, or a smaller number to cap it.
- **Tesla V100 only: the DSpark draft count defaults to 7** (it was 3), and `--mxfp8-experts auto` always holds Inkling-2's layer 20-23 experts as MXFP8 (#661, #662). The output is bit-for-bit the same. On an RTX 3090 the defaults are unchanged (3 drafts; MXFP8 only when memory is short).
- **Tesla V100 only: the merged capture split is now opt-in** (#697). A short prompt's last prefill call no longer runs through its checkpoint frontier by default, because it made greedy output differ between a cold request and one after a cache hit. `NINFER_MERGE_CAPTURE_SPLIT=1` turns it back on for lower first-word latency (a 20-token message about 158 -> 104 ms on a V100, MTP3, served).
- **`--max-concurrency` accepts 1 to 16** (it was 1 to 8). Above 8 it only works for Inkling-2 and for Qwen3.5-family models whose rounds above eight requests draft nothing (`--spec` unset, or an `--mtp-batch-drafts` list that ends in 0); anything else is refused at startup. Nothing that started before is refused now.
- **A preset's `on` / `off` values are passed through** (#651). `dspark-adaptive = off` and `mxfp8-experts = on` in a router preset used to be dropped or turned into a bare flag, so adaptive drafting stayed on. If your preset relied on that, it now does what it says.
- **`--kv-dtype int8`, `rk8v4` and `rk4v4` accept `--max-concurrency` above 1 on Inkling-2** (#695).

## Inkling-2 keeps its cache between turns (RTX 3090)

Before this release Inkling-2 kept one cache per slot and left the global-attention K/V rows in video memory, so any other request in the same slot (a front end's title task, another user, a subagent) rewrote them and the next turn of every conversation was read from scratch (#666). The cache is now a pool in pinned host memory: the global rows are kept in shared pages, a conversation's next turn adds only its new pages, and a prompt prefix that two users share is held once.

Windows, RTX 3090 at 315 W, no thermal throttling: five conversations that share a system prompt of over 6,000 tokens, each with its own document (prompts of about 9,000 tokens), four turns each in round robin, and a short title request after every turn, as Open WebUI sends. Greedy, 48 tokens per answer, `--max-context 65536`, one request at a time:

| | v0.21.0 build | This release |
|---|---:|---:|
| Whole workload (20 turns, 20 title requests) | 89.0 s | **32.9 s** |
| Turns 2-4: prefill per request | 3.7 s | **0.4 s** |
| First turns of users 3-5 (they resume at the shared prompt) | 3.7 s | 2.3 s |
| Prompt tokens reused | 0 of 180,110 | 141,312 |

With `--max-concurrency 4` the same workload went from 166.9 s to 39.2 s, and the 20 answers were identical on both builds. On the final release commit the same workload (a second, differently-built script) took 86-87 s on the v0.21.0 build and 31-33 s on this one, and the hash of all replies was identical.

Cost: the first two users' first turns prefill about 4% slower (3.95-3.99 s against 3.80-3.81 s) because a cold prompt's new pages are copied to the host. A prompt repeated after 110 s with no other traffic reused 6,144 tokens on both builds. Restarting the server still loses the cache; the context store is not available for Inkling-2.

## Strict tool sets compile in seconds

RTX 3090, Qwen3.8-27B, request wall time for the first request that carries the tool set (#674):

| Tool set | v0.21.0 | This release |
|---|---:|---:|
| 1 strict tool, 4 string arguments | 8.3 s | **0.7 s** |
| 8 strict tools, 2 string arguments each | 25.4 s | **1.3 s** |
| the same 8 tools with their descriptions changed | 25.1 s | **1.3 s** |
| 19 strict tools | 58.5 s | **2.7 s** |

The same tool set again still takes 0.02 s. The first strict request after a server starts still costs about 0.6 s, once. The grammars accept and reject the same text as before (host tests compare the masks byte for byte).

## The context cache under pressure (RTX 3090)

With a full host tier, every request asks the cache to make room, and that decision runs on the engine thread, so every lane waits through it. Measured on Qwen3.8-27B, 4 lanes, an 8 GiB host tier holding 120-190 entries (#679, #684, #675):

- One release plan per reclaim step instead of one per candidate cuts reclaim time by about 20% (11.6 / 13.4 s -> 9.7 / 11.2 s over six minutes) and halves the steps over 10 ms. Client time to first word did not change within noise; reclaim is about 3% of wall time at this tier size, and the share grows with the number of entries.
- A blocked placement is retried from the entries that help the most, so a fragmented host tier loses fewer entries.
- Before a full tier releases a proven conversation's history, its demotion is priced again with a larger budget. In a replay of four 108-142K-token sessions on a 64 GiB tier, ten session switches went from about 1 s to 63-85 s with the old rule.

On the release build, a 100 s churn of ten clients through a 2 GiB host tier on Qwen3.8-27B served 204 requests with no errors (201 on the v0.21.0 build), prefill median 235 ms against 246 ms.

## More requests at once

- **Qwen3.5-family models: up to 16 requests** (`--max-concurrency 16`, #671). Opt-in. Rounds above eight requests decode plain, one token each, so this is not a throughput gain: on the 35B-A3B (V100) sixteen chats total 412-419 tokens per second against 408-435 at eight, about 27 each. DeepSeek-V4.1-Flash stays at 8 and Flash-Next at 2. Measured on a V100 only.
- **Inkling-2: up to 16 requests** (V100: 248.2 tokens per second total at 16, 210.8 at 8, each request's tokens identical to running alone; #664). Requests beyond one decode without DSpark. Measured on a V100 only; the RTX 3090 figure at 8 is unchanged (277).
- **A shared KV page pool for Inkling-2 batched decode** (`--kv-capacity N|auto`, #695). Opt-in: without it, N slots split the card into N equal contexts however short most requests are. With `--kv-capacity` above `--max-context` (or `auto`), the global K and V live in one pool of 64-token pages, a finished slot keeps its pages as a cache, and under pressure the youngest running request is paused and recomputed. A request that is never paused gives its solo output bit for bit; a paused request's later tokens can differ. Tested on a V100 only.
- **A runaway-reasoning guard for Inkling-2** (`--reasoning-loop stop|conclude`, #693; off by default). `conclude` closes the thinking and lets the model write its answer; `stop` ends the request with `finish_reason` `length`. In six greedy and sampled Three.js scene runs with ccore's 3D Coder, every run that previously ran to 32,768 tokens with no answer concluded and finished with a complete page (V100). The thresholds were measured on Qwen models and not re-tuned for Inkling-2.

## LoRA adapters

- **Qwen3.8-Flash-Next** (#677): `--lora NAME=DIR` loads a PEFT adapter on the three residual writers outside the routed experts, selected per request with `"lora": "NAME"`, in the same decode rounds as the base model. Abliteration adapters' expert edit is applied exactly as a projection of each routed expert's output (`tools/flash_next/lora_to_peft.py` converts huihui's and Heretic's adapters). On a V100, IQ2_XS: refusals on 100 harmful prompts 99 stock, 9 with huihui, 6 with Heretic, decode within run-to-run spread. **Not run on an RTX 3090.**
- **Inkling-2** (#686): `--lora` now takes a PEFT LoRA on any linear module (attention, routed experts, output head), as PEFT or Tinker names it. ccore's [3D Coder](https://huggingface.co/ccore/Inkling-2-Mini-3D-Coder) (Three.js scenes) serves. Cost: an adapter on the experts makes prefill about 3x slower (V100, 10,860 tokens: 5.9 s -> 18.7 s), and decode is 8-31% slower. **Not run on an RTX 3090.**

## Smaller server changes

- **`append_system_prompt` request field** on Chat Completions (#692): text added to the end of the leading system or developer message, or as a system message of its own when there is none. For clients such as Pi that cannot change their system prompt per model but can add a field to every request. `""` and `null` add nothing; any other type is refused with the parameter named.
- **Inkling-2's `--speed fast`** (opt-in, lossy, #655): drafts up to 7 tokens a round, keeps a greedy draft the model gives at least a tenth of its top token's probability, verifies prompt-lookup copies, and reads an 8-bit head. **It changes the output.** Tesla V100: structured output 163.5 vs 133.1 tokens per second, twelve chats +8.5%. Needs `--max-concurrency 1`. **Not run on an RTX 3090.**
- **Inkling-2's DFlash2 drafter** (`--spec dflash2 --draft-model DIR`, #663): drafts with Inco's `incoai/Inkling-2-Mini-DFlash2` in DSpark's place; the output is the plain decode's. Tesla V100, 262,144-token context with vision and INT8 KV: 129.0 tokens per second against 112.5 with DSpark. `scripts/download-model.sh inkling2-mini` now also fetches the drafter. **Not run on an RTX 3090.**
- **Flash-Next host tier** (#672): see "What this means for you".
- **Model-card and converter:** Ternary Bonsai 2.5 27B replaces Bonsai 2 as the published ternary artifact (#682); the old one stays at its pinned revision.

## Tesla V100

All figures: one Tesla V100 32 GB, 200 W, greedy, same output as before unless stated. None of this changes an RTX 3090.

| Model and mode | Before | Now |
|---|---:|---:|
| Inkling-2, 12 chats at 262,144 with vision, DSpark | 94.3 | **112.5** (#658, #661, #662) |
| Inkling-2, same, plain | 78.0 | **79.8** |
| Inkling-2 structured output, 8,192 context | 131.8 | **172.7** |
| Inkling-2, same, DFlash2 drafter | | **129.0** (#663) |
| Inkling-2, 16 requests at once, total | refused | **248.2** (#664) |
| Qwen3.6-35B-A3B, 8 requests at once, total (MTP drafts by batch width, #670) | 337-348 | **435-437** |
| Qwen3.6-35B-A3B, 4 requests at once, total | 316-330 | **398-411** |
| Qwen3.8-27B NVFP4 QAD, code, MTP3 (#667) | 90 | **99** |
| Ternary Bonsai 2.5 27B, prefill at 1K / 4K / 16K (#659) | 325 / 321 / 311 | **1,095 / 1,068 / 979** |
| Ternary Bonsai 2.5 27B, plain decode (#683) | 34.0 | **67.6** |
| Ternary Bonsai 2.5 27B, MTP3 | 85.1 | **112.8** |

`--mtp-batch-drafts auto|off|N,N,...` (#670) sets the MTP drafts per round by how many requests decode together; `auto` takes the measured table on a V100 mixture-of-experts model (3,3,1,1,0,0,0,0) and `--draft-tokens` everywhere else, so an RTX 3090 is unchanged. It is refused off MTP, with pipeline stages, on Inkling-2 and on Flash-Next. Ternary Bonsai's V100 speedups are contributions from jajmangold.

## Also fixed

- A burst of requests for a cold model with `--models-max 1` all failed after the 600 s room timeout except the first (#681).
- A second GPU's Inkling-2 failed warm-up with `moe_situ_experts: launch failed: invalid argument` because kernel attributes were set once per process, not per device (#680).
- A long conversation or a large `--prefill-chunk` on a Qwen3.5-family model failed with `prefill state split has too many boundaries` (#676).
- A 1,024-token context dropped its only image (#698).
- Flash-Next on a V100 planned too little workspace for three routes (#696), and the sm_70 merged capture split broke repeatability (#697, above).
- Inkling-2's attention split each column where a one-column call would not (DSpark exactness, #652).

## The Tesla V100 archive

- `ninfer-v100-linux-x64-0.22.0-rtx3090.tar.gz` with `SHA256SUMS-v0.22.0-linux-v100.txt`, Linux only, `sm_70` only: it does not start on an RTX 3090, and the 3090 archives do not start on a V100.
- Server and `ninfer_bench`; `ninfer` is a link to `ninfer-serve`, as in v0.21.0.

## Under the hood

New in this release: an FP16 cuBLAS prefill route and native `dp4a` decode for ternary weights below sm_80 (V100), the paged-KV stores moved from the Qwen3.5 program into `src/core` (#694), a host prefix pool for Inkling-2 (`inkling2_prefix_pool.h`), tensor-core-free DSpark candidate picks and an int8-activation drafter (V100), a per-device cache for kernel launch attributes, and a shared string rule in the Qwen tool grammar. Per-model figures and sources are in `docs/performance.md` and `docs/tesla-v100.md`.

## Verification

Tests: this release builds only the three products (`ninfer`, `ninfer-serve`, `ninfer_bench`); neither the full test suite nor the real-model tests were run for the release itself. The full suite was run on a Tesla V100 host shortly before the release was cut, and each change was tested in its own PR. Several PRs record the RTX 3090 as "not run" (named above).

What was checked, on the build machine (Windows 11, and Ubuntu 24.04 under WSL), before publishing:

- **Windows zip:** every file matches its inner `SHA256SUMS.txt`, and the zip matches `SHA256SUMS-v0.22.0-windows.txt`. `ninfer.exe` and `ninfer-serve.exe` start from an extracted copy with only Windows on `PATH` (the cuBLAS DLLs ship in the zip), and `ninfer_bench.exe` starts too (it has no `--version`). Its default launcher, `run.bat qwen38-27b`, loaded Qwen3.8-27B and answered a chat completion on the RTX 3090 (prompt read in 188 ms, decode 114 tok/s on a 77-token answer, MTP accepted 53 of 78 drafts).
- **Linux RTX 3090 archive:** inner and outer checksums match, `./ninfer-serve --help` and `./run.sh --help` run from a fresh unpack, `ninfer` is a link to `ninfer-serve` and reports the same version, and `run.sh qwen38-27b` loaded the model under WSL and answered a chat completion on the RTX 3090 (prompt read in 171 ms, decode 175.6 tok/s on a short answer, MTP accepted 61 of 112 drafts; the context was lowered to 241,664 tokens because the Windows desktop held video memory). The server holds `sm_86` code and no `sm_70` code. No dynamic library is missing, and its `ldd` list is identical to v0.21.0's.
- **Linux Tesla V100 archive: built and checked, not run on a V100 before this release was published.** Inner and outer checksums match, the server holds `sm_70` code and no PTX or `sm_86` code, `--version` and `--help` run, `run-v100.sh --help` runs, and its `ldd` list is identical to the 3090 archive's. Serving a model on a V100 from this archive was **not** done before publishing; the V100 figures above come from source builds of master on a V100. If `./run-v100.sh qwen38-27b` from the archive does not start on your card, please open an issue.
- **Prefix cache and context-cache changes on the release build (RTX 3090):** the Inkling-2 five-user workload and a 100 s ten-client churn on Qwen3.8-27B are described above; both ran on a build of this release's code with identical replies and no errors. The host-only unit tests for the context-cache changes were not rebuilt for the release.
- **Not run on an RTX 3090:** `--speed fast`, the Inkling-2 DFlash2 drafter, `--mtp-batch-drafts`, 16 requests at once, the shared KV page pool (`--kv-capacity`), the reasoning-loop guard, and the LoRA adapters. Ternary Bonsai 2.5 27B was measured on a V100 only.
- **The version string:** the Windows executables report `0.22.0-rtx3090+fa0bd8f3a` (a clean tree, built from the version-bump commit before the notes commit); the Linux ones, built from a clean `git archive` export, report `0.22.0-rtx3090`.

## Install and upgrade

- Windows: unzip `ninfer-rtx3090-windows-x64-0.22.0-rtx3090.zip`, then `.\run.bat qwen38-27b`.
- Linux RTX 3090: `ninfer-rtx3090-linux-x64-0.22.0-rtx3090.tar.gz`, then `./run.sh qwen38-27b`.
- Linux Tesla V100: `ninfer-v100-linux-x64-0.22.0-rtx3090.tar.gz`, then `./run-v100.sh qwen38-27b`. It does not start on an RTX 3090, and the 3090 archives do not start on a V100.
- Upgrading: replace the folder. Your `models/` are unchanged; nothing needs converting. Ternary Bonsai 2.5 27B and the Inkling-2 DFlash2 drafter are new downloads (`download-model.sh`).

Checksums are in the three `SHA256SUMS-v0.22.0-*.txt` files.
