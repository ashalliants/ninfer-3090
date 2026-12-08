# NInfer-3090 v0.25.0

**Qwen4-35B-A3B gets faster on both cards (RTX 3090 with UD-IQ4_XS: 248.6 tokens/s with MTP, 276.6 with DFlash2 beside it; V100: file edits 18-29% faster, follow-up turns of a 144K-token chat reach the first word in 0.8-1.0 s instead of 1.3-1.5 s, a fresh start's first prompt 1 min 58 s down to 12.6 s), long agent chats with many screenshots stop re-reading the whole conversation, and the dashboard now helps you connect a client.** Nothing was removed, but three defaults moved and one image rule changed (see Breaking changes). If you run Qwen3.8-27B or Qwen3.6-35B-A3B with the default launcher, the only change you will notice is the dashboard.

## What this means for you

- **You run Qwen4-35B-A3B on an RTX 3090.** A new download, `download-model qwen4-35b-a3b-iq4-xs`, fetches Unsloth's UD-IQ4_XS build (20.9 GB plus an 11.7 GB n-gram file). On a 3090 at 315 W, one request, 600 greedy tokens, it averaged 248.6 tokens/s with MTP and 2 drafts (five prompts) and 276.6 with DFlash2 beside MTP (six prompts). Two speed-ups apply to every Qwen4 3090 setup and are on by default: int8 mixers (only where all experts still fit in VRAM, so the UD-IQ4_XS build gets them and UD-Q4_K_XL does not) and the register gate/up kernel. Table below.
- **You run Qwen4-35B-A3B on a Tesla V100.** Copying text the request already holds (returning an edited file, quoting a tool result) is 16-29% faster. Follow-up turns in a long chat resume from the GPU instead of copying 1.4 GB back, a fresh server fills its expert cache at startup instead of streaming experts over a slow link, and a 99K-token prompt prefills about 6% faster. A new converter step (`tools.convert.requant_experts`, below) shrinks the experts so they all fit in 32 GB.
- **You use agents that send screenshots all day.** A long session no longer re-reads the conversation when a screenshot is added: in one real session (56 screenshots) each turn was re-prefilling about 228K tokens, four minutes. Images now stay at full detail as long as the prompt fits the context, and a prompt that does not fit is refused with HTTP 400 `context_length_exceeded`. Compacting the conversation is the client's job.
- **You point several clients at one server or router.** The `/dashboard` page lists the server's models, gives copy-paste settings for curl, Python, Claude Code, Open WebUI, Continue, Cursor and others, can send a test message, and (on a router) loads, sleeps and unloads models. A router alias can now stand for a LoRA or graft, so clients that can only choose a model name still get the adapter.
- **You do nothing and nothing changes** if you run Qwen3.8-27B or Qwen3.6-35B-A3B and do not use the dashboard or images.

## Breaking changes

No `ninfer-serve` or `ninfer` flag was removed or renamed. A comparison of every flag between v0.24.0 and this release found two added (`--no-hc-int8` and `--no-resident-resume`, both opt-outs of new defaults). No launcher variable was removed, and no endpoint or `/metrics` name changed. What moved:

- **Images are never shrunk any more (#756, #758), on every model that uses the Qwen3.5-family frontend** (Qwen4-35B-A3B, Flash-Next, Qwen3.8-27B). Before, a prompt's images were capped at 32,768 tokens and the oldest were shrunk past that. Now images go in at full detail as long as the prompt fits the context, and a prompt past the context gets HTTP 400 `context_length_exceeded` with the image and text token counts in the message. A client that relied on the server shrinking images to fit must compact the conversation itself. One image may still be at most 16,384 tokens; larger ones are downscaled as before.
- **`--media-live-mib` is stricter (#758).** It must now hold one largest item (up to 192 MiB), or the server refuses to start. Each request reserves the memory for all its images up front (12 KiB per image token); a request that needs more than the whole budget gets `media_budget_exceeded` immediately instead of waiting. At the default 2 GiB that is about 170K image tokens, roughly 150 screenshots. On Qwen4-35B-A3B the startup memory ledger counts up to the whole live budget for images, which can leave less RAM for other caches at a 1M context.
- **Launcher defaults for Qwen4-35B-A3B** (`run.sh`, `run-v100.sh`): MTP alone now drafts 3 tokens instead of 2 (`NINFER_DRAFT_TOKENS` still overrides), and n-gram copies are on whenever the DFlash2 drafter is present (`NINFER_NGRAM=off` turns them off). See the caveat on the draft count below.
- **Engine defaults for Qwen4-35B-A3B and Flash-Next on the RTX 3090:** the register gate/up kernel is on (output bit-identical), and int8 mixers are on when the expert cache keeps at least 95% of the experts. Int8 mixers are not bit-identical to BF16: `--no-hc-int8` gives the old output exactly.
- `GET /v1/models` gains an `alias_fields` entry for router aliases that carry a LoRA or graft.

## Qwen4-35B-A3B on the RTX 3090 (#742, #741, #752)

RTX 3090 under WSL, 315 W, 32K context, INT8 KV, one request, 600 greedy tokens, median of three, every comparison ABBA with throttle reasons sampled every 5 s (power cap and idle only, no thermal):

| UD-IQ4_XS, tokens/s | now |
|---|---:|
| No drafts, code | **172.1** |
| MTP, 2 drafts, code | **246.1** |
| MTP, 2 drafts, mean of five prompts | **248.6** |
| DFlash2 + MTP, code | **244.8** |
| DFlash2 + MTP, mean of six prompts | **276.6** |

Where the gain comes from (same build with and without the change, ABBA, five-prompt means): int8 mixers took no drafts from 145.0 to 159.9 (+10%), MTP from 208.9 to 231.0 (+11%) and DFlash2 from 229.6 to 241.5 (+5%); the register gate/up kernel then added +1.3 to +3.3% with DFlash2 and +1.3 to +2.6% with MTP; routing by warp reductions and a leaner int8 kernel add a further +0.4 to +1.8%. Output is identical except for the int8 mixers.

- **UD-Q4_K_XL is unchanged by int8 mixers.** About 73% of its experts are resident, so the server switches them off (and prints a startup line saying so); with DFlash2 beside MTP it averaged 223.6 tokens/s with DFlash2 beside MTP against 206.2 with MTP alone (#741, +8.4% on a five-prompt mean), at 0.75 GiB more VRAM and 4-5% slower on code and story.
- **Other engines.** Their own published figures, not re-run here: on UD-IQ4_XS ours is 1.24x the best other report for code with MTP and 1.07x the best DFlash2 figure overall, but **0.92x on code with DFlash2** (inference.rs reports 265). Sources are in `docs/performance.md`.
- **Caveats.** Int8 mixers: relative RMS error against BF16 is 2.2e-3 (BF16's own rounding is about 1.1e-3); perplexity and task quality were not measured. Only the 3090 under WSL was measured, with 32K context; no Windows run and no other card for this build. One overnight run was discarded after the machine slept.

## Qwen4-35B-A3B on the Tesla V100

All numbers: V100 at 200 W, no thermal throttling, ABBA, `ninfer-serve` with the launcher's settings, greedy answers identical unless stated.

- **Copying from the prompt beside DFlash2 (#744).** Tokens per second on a Q8_0 build, with copies against DFlash2 alone: editing a Python file 345.6 against 293.2 (+18%), editing a shell script 308.9 against 239.5 (+29%). On UD-Q4_K_XL: 305.6 against 263.4 (+16%) and 298.9 against 243.5 (+23%). Code and story prose do not change. 97-99% of copied tokens were accepted. A copy round is capped at 7 tokens because above 8 columns some operations are no longer bit-identical to plain decoding.
- **Q8_0 linears at verify widths on the tensor cores (#754).** Bit-identical to before. On the requantised build decode is +0.2 to +2.4% faster; on the published Q8_0 build the change is within the run-to-run spread, so no published figure moved. `NINFER_GGML_Q8_HMMA=0` turns it off.
- **Follow-up turns resume from the GPU (#747).** A 144,278-token agent chat, six follow-ups of 560-840 new tokens: first word in 0.79-0.98 s, against 1.3-1.5 s. Separately, when the host cache was full a turn could not save its endpoint (64 of 151 turns in one router session), so the next turn re-read the previous reply (9.18 s against 1.56 s); that is fixed. `--no-resident-resume` restores the old behaviour. These runs used the server directly, without the launcher's tensor-core prefill, so absolute times are slower than the launcher's.
- **A fresh start no longer streams every expert (#748).** On a slow link (under half of x16 Gen3, such as a V100 in an x4 eGPU box), the first 16,780-token prompt took 1 min 58 s at a 7.2% expert hit rate; it now takes 12.6 s at 100%. This measurement used the requantised build below. Warm starts already behaved this way, and the published Q8_0 build (about 80% of experts fit) was not re-measured.
- **Prefill of long prompts (#751).** The next call's n-gram rows are now read during the whole call instead of at its end, which left the GPU idle about 110 ms per call. Real text, launcher settings: 99K tokens in 61.4 s against 65.4-66.2 s on the published Q8_0 build (1.62K tokens/s); 79K in 47.8-47.9 s against 52.7-53.6 s. The requantised build: 99K in 43.6-43.7 s against 44.3 s.
- **Requantising the experts so all of them fit (#750).** `python -m tools.convert.requant_experts BASE OUT --gate-up q5_k --down q6_k` re-encodes only the expert banks of a converted artifact (22.0 GiB against 32.7 GiB for Q8_0), so every expert stays resident on a 32 GB V100. Against Q8_0 on the router's settings: a fresh 16.8K-token prompt 12.5 s against 15.5 s, a follow-up 1.4 s against 3.7 s, decode after 18K tokens 106-113 against 97 tokens/s, code 169 against 162. **Quality was not measured** (there is no perplexity run for this model yet); the weight error is 3.6% (gate) and 1.8% (down) relative RMS, against 3.8% and 1.9% for Unsloth's own UD-Q5_K_XL experts. The published Q8_0 artifact is unchanged.
- **Qwen's updated MTP drafter (#757).** Qwen re-published the drafter on 2026-12-07 and Unsloth re-released every GGUF. `python -m tools.convert.graft_mtp` writes the new drafter into a converted artifact in place (it refuses any mismatch, saves the old bytes and `--restore` puts them back; the artifact id is kept, so your expert-state and n-gram files still apply). Geometric mean over six prompts, greedy: Q8_0 MTP3 132.0 -> **148.4** (+12.4%), MTP2 132.6 -> 139.9; Q5_K/Q6_K experts MTP3 142.7 -> **166.0** (+16.3%), MTP2 142.8 -> 154.3. The launcher now drafts 3 for that reason. **The files on Hugging Face still carry the earlier drafter, where MTP3 measured level with MTP2.** Until they are republished, run the graft tool to get the gain. DFlash2 + MTP + copies is unchanged (157.2 -> 156.4 on Q8_0).
- **Not measured:** none of the V100 figures above were run on an RTX 3090 (the 3090 numbers above are separate work), and the Q8_0 build still has no Windows or 3090 launcher support.

## The dashboard and routers (#743, #745, #746, #755)

- The page was redesigned and is shorter (the tile strip is 180 px tall against 273 px). **Models and client setup** lists each model with its context length and input types, shows base URL, model and key with Copy buttons, and gives snippets for nine clients. **Try it** sends one real chat request. On a router there are Load, Sleep, Wake and Unload buttons (Unload needs a second click). A reload keeps up to an hour of charts, and a per-lane Activity timeline and the last ten requests are new.
- **LoRA and graft picker (#745).** Each model row shows a chip per LoRA or graft, and *Connect a client* gains dropdowns that put the choice into the snippet. Clients that cannot send a per-request field get a note saying so. The setup panel no longer folds away under you on the first request.
- **Router aliases (#746).** In a router preset: `lora = heretic=/models/loras/heretic` then `alias-lora = qwen4-heretic=heretic`. A request for `qwen4-heretic` gets `"lora": "heretic"` unless it sets `lora` itself. `alias-graft` works the same way. The router refuses to start if the alias names something the section does not load, is malformed, is in `[*]` or is not unique.
- **The prefill chart is steady (#755).** It used to jump between 400 and 2,800 tokens/s during a prompt that was really being read at about 1,000, because it showed one chunk's speed. It now shows tokens over the last 10 seconds of prefill. On a recorded 169K-token prompt the poll-to-poll range went from 404-2,800 to 703-1,641.
- **Verification gaps.** The dashboard was rendered at desktop and phone width in Chrome against a mock server, not against a real `ninfer-serve` or router; desktop alerts and fullscreen mode need a real browser window. The Pi snippet was not loaded into a Pi. The dashboard tests (#745, #755) ran in CI only.

## Also fixed and smaller

- **Long chats prepare faster (#749).** Host-side preparation of a 112K-token, 118-message agent chat with 16 screenshots: 87-137 ms down to 38-45 ms (tokenisation 23-37 ms down to 2-4 ms). On a real 144K-token text chat the first word did not change measurably.
- **Images and the context cache (#756, #758).** Adding a screenshot no longer changes earlier images, so a turn resumes near the end of the prompt. Still to be checked on a real long session: the new turn should log `vision: 1 image(s)` and resume near the end. The frontend still decodes every image on every turn; only the new ones are encoded.
- **`download-model qwen4-35b-a3b-iq4-xs`** (Linux and Windows; menu entry `A` on Windows) fetches and checks the UD-IQ4_XS files (#752). A full 32 GB download was not run.
- **The V100 comparison with other engines (#740).** Reported figures only: one V100 32 GB, llama.cpp 103.8 tokens/s on UD-Q4_K_XL; ours 1.19x on a five-prompt mean (0.92x on Chinese, 1.57x on code). Two V100s on another engine (sfnx, 249 on code) are still faster than our one.

## Install and upgrade

- **Windows, RTX 3090:** `ninfer-rtx3090-windows-x64-0.25.0-rtx3090.zip`; unzip and run `.\run.bat`. Checksums: `SHA256SUMS-v0.25.0-windows.txt`.
- **Linux, RTX 3090:** `ninfer-rtx3090-linux-x64-0.25.0-rtx3090.tar.gz`; unpack and run `./run.sh`. Checksums: `SHA256SUMS-v0.25.0-linux.txt`.
- **Linux, Tesla V100:** `ninfer-v100-linux-x64-0.25.0-rtx3090.tar.gz`; unpack and run `./run-v100.sh`. Checksums: `SHA256SUMS-v0.25.0-linux-v100.txt`. The 3090 archives do not start on a V100, and the V100 archive does not start on a 3090.

Models are not in the archives; `download-model` fetches them. The Windows launcher `run.bat` still refuses `qwen4-35b-a3b`.

## Verification

All three archives were built on one machine from the same source commit with the CUDA 12.8 toolkit (Windows with MSVC 2022; Linux and V100 under WSL), and each archive's files match its inner `SHA256SUMS.txt` and its outer checksum file. Sizes: the Windows zip is about 1.2 GB, the Linux 3090 archive about 450 MB and the V100 archive about 370 MB.

- **Windows zip, on an RTX 3090.** All three executables start with only the Windows folders on `PATH`. The default launcher (`.\run.bat qwen38-27b`) loaded in about 10 seconds and served one chat request ("Say hello in five words."): the answer was "Hello there, how are you". Only that one request was sent; no test suite was run on the archive.
- **Linux 3090 archive, run under WSL on the same RTX 3090.** `./ninfer-serve --help` and `./run.sh --help` work from a fresh unpack, and the server holds `sm_86` code only. The default launcher served the same request and gave the same answer (the server lowered its context to 241,664 tokens because the desktop was holding GPU memory). Its dynamic libraries are identical to v0.24.0's.
- **Linux V100 archive: built and dependency-checked only. This archive was not served.** `./ninfer-serve --help` works from a fresh unpack, the server holds `sm_70` code only (no PTX), and its dynamic libraries are identical to v0.24.0's. The maintainer ran the same release code (not this archive) on a real Tesla V100 and found it working; the V100 figures above come from the pull requests' measurements on a physical Tesla V100.
- The launcher script checks (`scripts/check-linux-scripts.sh`) pass.

Not run: the full test suite and the real-model tests (a release only builds `ninfer`, `ninfer-serve` and `ninfer_bench`; the pull requests list the tests each change ran). Several pull requests ran no GPU tests because the card was in production use (#758, #743, #755).

## Under the hood

PRs: #738, #740-#758. #737 and #730 were already in v0.24.0. #740, #741 and #738 are documentation and charts only. #754 and #751 change kernels and host reads without changing output.
