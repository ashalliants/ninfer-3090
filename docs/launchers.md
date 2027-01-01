# Launchers and profiles

The full reference for `run.bat` and `run.sh`: what each profile does, the settings behind it, and how to change them.
New here? The [quick start](../README.md#quick-start) is all you need to get going.

## Choose a profile

| Command (`run.bat` / `run.sh`) | Best for |
|---|---|
| `run qwen38-27b` | **Recommended.** Qwen3.8-27B, one user, DFlash2, cuBLAS prefill; 188K on Windows, 262K headless |
| `NINFER_SPEC=mtp` + `run qwen38-27b` | Qwen3.8-27B at the full 262K with two lanes, MTP3 instead of DFlash2 |
| `NINFER_CONCURRENCY=4` + `run qwen38-27b` | Several users at once: from three lanes the 27B drafts with MTP3 by itself, up to 131K each from a pool of about 330K tokens; [24-37% faster at four users](performance/measurement-log.md#qwen38-27b-mtp-by-default-from-three-lanes-2026-12-24) than DFlash2 |
| `run qwen38-27b-qad` | NVIDIA's NVFP4 QAD build of Qwen3.8-27B: closer to full precision, slower decode; MTP3, two lanes, 262K (preview: measured on the V100, not yet on the RTX 3090) |
| `run qwen36-35b-a3b` | Qwen3.6-35B-A3B, MTP3, cuBLAS prefill, vision; 213K with two lanes on Windows, 262K with three on Linux |
| `run glimmer15` | Meta's Muse Glimmer 1.5 30B: DFlash2 15/7 with n-gram copies, as much context as the card fits (772K on a Windows desktop); text and images; `NINFER_CONCURRENCY=N` serves N requests at once (`NINFER_SPEC=none`: 1M, slower decode) |
| `run glimmer15-uncensored` | The same model and settings with an [uncensoring LoRA](https://huggingface.co/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA) on every request; `"lora": ""` in a request gets the original model |
| `run nemochonk` | **Preview.** Mistral 5 NemoChonk-Nano-95B-A7B from the official MXFP4 weights: four requests at once, 32K context each, text only, routed experts resident in VRAM and pinned RAM (keep the model on NVMe). See [NemoChonk](models.md#nemochonk-nano-95b-a7b-mistral-5-nano-preview-rtx-3090) |
| `run qwen38-27b int8` | Reference profile: one user, INT8 KV (the quality default), 64K context |
| `run qwen38-27b c8` | Reference profile: eight lanes at 8K, highest aggregate throughput |
| `run.bat qwen38-flash-next` | **Preview, Windows.** Qwen3.8-Flash-Next from the IQ2_XS GGUF: one user, 32K, MTP speculation with the drafter artifact, images with the vision artifact; needs ~38 GiB of free host RAM (~40 with images). See [Qwen3.8-Flash-Next](#qwen38-flash-next-preview) |
| `run.bat qwen38-flash-next-iq3` | **Preview, Windows.** The same model from Unsloth's UD-IQ3_XXS GGUF: better text quality, about half the speed, text only; needs ~42 GiB of available host RAM and runs with `--partial-ram-residency`. See [which build](#which-flash-next-build) |

The defaults are the server's own: `ninfer-serve models/qwen3_8_27b.ninfer` alone uses the same settings, which it picks
for the model and the card. `--print-settings` shows them, and once you give an option that shapes the engine (lanes,
context, KV, speculation) it does as you say; add `--profile tuned` to keep the rest. The launchers find the files, turn
your `NINFER_` variables into options, and explain a failed start ([serving](serving.md#tuned-settings)).

Every default profile but Flash-Next's serves images when its model file has a vision tower (vision in overlay residency, which costs about 10 MiB of
device reservation), uses `rk4v4` KV, and backs the context cache with 8 GiB of pinned host RAM
(`--host-context-mib 8192`): one budget that retained conversation state, KV pages and the snapshots
of paused requests share once they leave the card. It is host memory, not GPU memory, and Windows
now pins all of it too (earlier releases clamped it there to about 4.6 GiB).

**Overrides**, from the environment: `NINFER_HOST`, `NINFER_PORT`, `NINFER_MODEL`, `NINFER_SERVER`,
`NINFER_CHAT_TEMPLATE`, `NINFER_ALLOWED_HOST` (more names the server answers to, such as
`gpubox.lan`; see [Host and Origin checks](serving.md#host-and-origin-checks)) for every profile, plus `NINFER_CONTEXT`, `NINFER_CONCURRENCY`,
`NINFER_KV_CAPACITY`, `NINFER_KV_DTYPE`, `NINFER_SPEC`, `NINFER_DRAFT_TOKENS`, `NINFER_PREFILL_CHUNK`,
`NINFER_VISION`, `NINFER_HOST_CONTEXT_MIB` (8192), `NINFER_MIN_P` (0.03) and `NINFER_PRESENCE_PENALTY` (0.5) for the
default ones; the last two are the loop guard, and `default` leaves the registered sampling preset in force. On Qwen3.8-Flash-Next those two are passed only when set, so its registered presets stay in force by default, and `NINFER_REASONING_LOOP` applies there too. Other serving flags are opt-in overrides too: `NINFER_AUTO_HOST_CACHE=on`, `NINFER_MAX_OUTPUT_TOKENS`, `NINFER_MLP_A8_DECODE=on`, `NINFER_CONTEXT_STORE` and `NINFER_REASONING_LOOP=stop|conclude`. Any other `ninfer-serve` flag works the same way as `NINFER_<FLAG>` (`--cors` is `NINFER_CORS=on`, `--prefill-stall-budget-ms 40` is `NINFER_PREFILL_STALL_BUDGET_MS=40`). The reasoning-loop guard stays off unless set: it has not yet fired on a real Qwen3.8 run, and its thresholds were measured on other models ([serving](serving.md#openai-chat-completions), under `--reasoning-loop`). The launchers bind `127.0.0.1`;
`NINFER_HOST=0.0.0.0` exposes the server to the LAN, **unauthenticated**. On Windows,
`set NINFER_SPEC=mtp && run.bat qwen38-27b`; on Linux, `NINFER_SPEC=mtp ./run.sh qwen38-27b`.

**Browser pages.** The launcher prints a link to the [chat page](serving.md#chat-page) and one to the
[dashboard](serving.md#dashboard), already signed in when you set `NINFER_API_KEY`. Once the model is ready it also opens the chat
page in your browser, when you started it from a terminal on a machine with a screen. `NINFER_OPEN_CHAT=off` stops that.

**Custom chat templates.** `NINFER_CHAT_TEMPLATE` points the launcher at a local Jinja file, which
overrides the artifact's built-in template for that run — handy for a model-specific fixed template
instead of the maintained one. It maps straight to `ninfer-serve`'s own `--chat-template FILE`
(`docs/serving.md`), so it works the same way if you drive the server binary directly, e.g. from an
unpacked release archive without the launcher:

```bash
# Linux, release archive root (add whatever other serving flags you'd normally pass)
./ninfer-serve models/qwen3_8_27b.ninfer --host 127.0.0.1 --port 8080 \
  --chat-template my-template.jinja
```

```powershell
# Windows, release archive root (add whatever other serving flags you'd normally pass)
ninfer-serve.exe models\qwen3_8_27b.ninfer --host 127.0.0.1 --port 8080 `
  --chat-template my-template.jinja
```

The template engine (`third_party/llama-jinja`) is from the same family llama.cpp uses, so templates
written for llama.cpp — including third-party "fixed" chat templates distributed for specific
models — generally work unmodified. Changes to the file take effect on the next restart.

**Lanes share one KV pool.** `--kv-capacity` is the pool and `--max-context` the per-request cap,
and the launchers set both to the profile's context. Any one request can use the full context, but
the lanes' requests together hold at most that many tokens at a time, so two users can't each keep a
200K conversation resident. Requests take KV pages as they advance rather than reserving them up
front; when the pool runs short the server first drops retained cache entries, then pauses the
younger request (saving a snapshot to host memory, or replaying its tokens later) and resumes it
once there is room. A lane adds only its fixed state, not a second pool.

**If the GPU is busy** (a desktop, a browser or a game holding VRAM), the default profiles still
start: their context is a ceiling, and the server starts at the largest context that fits the
memory free at launch, keeping 256 MiB spare, and prints one line saying what it chose
(`context lowered to 172,032 tokens (asked for 188,416) ...`). Closing what holds the GPU and
restarting gets the full context back. If not even 32,768 tokens fit, it stops and says how much
memory is missing. An explicit `NINFER_CONTEXT` (or `NINFER_KV_CAPACITY`) is honoured as given and
fails loudly; `NINFER_FALLBACK=off` makes the profile's context exact. Directly,
`ninfer-serve --max-context N --fit-context MIN` does the same. By hand, drop a lane first, then
speculation (worth 992 MiB on the 35B-A3B), and vision last.

**To size a profile that is not listed, [open the fit calculator](https://ashalliants.github.io/ninfer-3090/config-calculator.html).** It
takes a model, a KV format and a context length and tells you whether it fits in 24 GiB, the
largest context you could run instead, and what the choice costs in decode speed and perplexity.
Every constant in it is measured on an RTX 3090 against this fork. It is a single self-contained
file with no network access, so [`docs/config-calculator.html`](config-calculator.html) also
works opened straight from a checkout.

<a href="https://ashalliants.github.io/ninfer-3090/config-calculator.html">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/config-calculator-dark.png">
    <img alt="The fit calculator: Qwen3.8-27B with an int8 KV cache at 32,768 tokens fits in 17.27 of 22.50 GiB, with a memory budget bar and the largest context that fits. Click to open the live page." src="assets/config-calculator-light.png" width="840">
  </picture>
</a>

The measurement history behind every default is in
[launcher profiles](maintainer/launcher-profiles.md).

## Qwen3.8-27B

The recommended model. A dense model rather than an MoE, so slower per token but more predictable:

```powershell
.\download-model.bat qwen38-27b          # downloads qwen3_8_27b.ninfer (~19 GB, resumable)
.\run.bat qwen38-27b                      # one user, up to 188,416 tokens, DFlash2, cuBLAS prefill, rk4v4, vision
```

```bash
./download-model.sh qwen38-27b
./run.sh qwen38-27b                       # one user, 262,144 tokens (headless), same flags
```

The default is the fast profile — about 1.7x the previous prefill and 1.39x the decode:

```
--spec dflash2 --draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15
--prefill-cublas --prefill-chunk 4096 --kv-dtype rk4v4 --gdn-state-fp16 --vision --vision-residency overlay
```

`--ngram-draft-tokens 15` copies text the conversation already contains (a file it read, a tool
result) instead of drafting it: agent turns that write back a file decode 53-76% faster. It stays on
with `NINFER_CONCURRENCY=2`, where the other lane is slowed by at most about 3% when it isn't
copying. Set `NINFER_NGRAM=off` to turn it off.

`--adaptive-draft-tokens 3` is an opt-in extra (not in any profile): it captures a second, narrower
DFlash2 round and runs it while a request's drafts are mostly rejected. See
[the CLI guide](cli.md#adaptive-draft-window).

`NINFER_SPEC=mtp` swaps to `--spec mtp --draft-tokens 3` and `--prefill-chunk 2048`, which runs
the full 262,144 tokens with two lanes sharing the pool. From three lanes (`NINFER_CONCURRENCY=3` or
more) MTP is the default on the RTX 3090, being faster there than DFlash2 (`NINFER_SPEC=dflash2` goes
back; so does asking for n-gram copies or an adaptive window, which need it). It caps each request at 131,072 tokens instead and sizes the lanes' shared pool to the card
(`--kv-capacity auto --device-state-slots 0`): four long agent sessions then run at once rather than
two: 119.9 tok/s aggregate against 98.7 (+21%), and the worst first-token wait 13 s instead of 41 s.

Every `qwen38-27b` profile except `none` (not `qwen38-27b-qad`, whose token embedding is Q8) keeps only the token embedding's first 8,192 rows in VRAM
(`--hot-embedding-rows 8192`; the rest is read from pinned RAM): the same output bit for bit, no
measured speed change, and 622 MiB more for the KV cache. `NINFER_HOT_EMBEDDING_ROWS=0` turns it
off. Measurements are in [performance](performance/measurement-log.md#qwen38-27b-hot-embedding-rows-and-a-shared-kv-pool-for-long-agent-sessions-2026-11-26).

| Profile | lanes | context | KV | measured beside a desktop |
|---|---|---|---|---|
| **`tuned`** (default, DFlash2), Windows | 1 | 188,416 | rk4v4 | starts with 1.48-1.61 GiB spare (2026-11-26, desktop holding 1.5 GiB); without the hot embedding rows it fitted to 182,272 that day; 196,608 started once in two tries |
| `tuned` (default, DFlash2), Linux | 1 | 262,144 | rk4v4 | headless extrapolation; fitted to the free memory if it does not fit |
| `NINFER_SPEC=mtp` | 2 | 262,144 | rk4v4 | starts with 1.90 GiB free on Windows (1.17 GiB without the hot embedding rows, 2026-11-26) |
| `NINFER_CONCURRENCY=4` (MTP3 from three lanes) | 4 | 131,072 each, pool sized to the card | rk4v4 | pool 330,240 tokens on Windows, 932 MiB free (2026-11-26): four conversations of about 80K tokens all run at once and write 226 tok/s together ([2027-01-01](performance/measurement-log.md#qwen38-27b-four-long-conversations-rtx-3090-2027-01-01)) |
| `int8` | 1 | 65,536 | int8 | 2.85 GiB left unused |

**Accuracy vs context: the profiles keep plain `rk4v4` on purpose.** It is the smallest KV format,
which is what lets them reach the full context (at a 32K cache `rk8v4` decodes faster; see below),
but it is also the 27B's lossiest (+3.56 mnat NLL against `int8`). If you would rather trade some
context for accuracy, add a [per-layer mix](kv-formats.md#per-layer-mixes---kv-dtype-rk4v4x12int8x4-opt-in) yourself:

| `--kv-dtype` | ΔNLL vs `int8` | KV bytes/token | Trade on a 24 GB card (not yet measured on a 3090) |
|---|---:|---:|---|
| **`rk4v4`** (profile default) | +3.56 | 17,920 | smallest, most context |
| `rk4v4x12,int8x4` | +1.69 | 21,888 | half the loss; 22% more KV per token plus an INT8 attention workspace (2.26 GiB more than `rk4v4` at 262,144 on the V100), so the fitted context comes down |
| `rk4v4x4,int8x12` | −0.13 | 29,824 | `int8`-level accuracy; 66% more KV per token, so expect a clearly shorter context |

The launchers fit the context to the free memory, so a mix runs; it just holds fewer tokens. On the
V100, `rk4v4x12,int8x4` was no slower than `rk4v4` (decode +3%, 162K prefill +18%).

DFlash2 takes one lane because its advantage is largest at one stream (+38.6% decode at C1, +31.6%
at C2), and its draft weights use most of the ~1.45 GB that the full context needs beside a
desktop. The 27B is tighter than the 35B-A3B because of the model, not the
tuning: 16 full-attention layers × 4 KV heads × 256 head_dim is **3.2× the KV per token** of the
35B-A3B's 10 × 2 × 256. The linear memory model behind these contexts is in
[launcher profiles](maintainer/launcher-profiles.md#qwen38-27b-tuned).

**Fast prefill costs context.** The `tuned` profile's cuBLAS prefill at chunk 4096 is part of every
context figure above. Its runtime reservation against leaner settings, measured 2026-10-02
(`ninfer_bench`, DFlash2 K=7, `rk4v4`, 4K prompt; about 17 KiB of KV per token):

| Prefill setting | runtime reservation | prefill | context it costs |
|---|---:|---:|---:|
| **cuBLAS, chunk 4096 (launcher default)** | **1,536 MiB** | **3,246 tok/s** | — |
| default route, chunk 4096 | 1,285 MiB | 1,900 tok/s | cuBLAS itself: ~250 MiB, ~15K tokens |
| cuBLAS, chunk 2048 | 1,298 MiB | 2,975 tok/s | ~240 MiB, ~14K tokens |
| default route, chunk 1024 | 797 MiB | 1,773 tok/s | whole setup: ~740 MiB, ~44K tokens |

On the 27B the speed comes from the cuBLAS route itself — a larger chunk on the default route barely
helps — so the launcher trades about 44K tokens of context for 83% faster prefill, which pays for
itself in agent sessions that ingest long prompts. `NINFER_PREFILL_CHUNK=2048` keeps 92% of the
speed for ~14K tokens back. (The 35B-A3B makes the same trade differently: there the chunk size,
not the route, carries most of the gain; see [its section](#qwen36-35b-a3b).)

The default Qwen3.8-27B artifact stores its token embedding as Q4 and its head as Q6, so the
`--embedding-q4` and `--lm-head-q6` load-time transcodes the upstream file needed are not passed.
`--gdn-state-fp16` (FP16 recurrent state, -72 MiB per device state slot) is measured free on
quality. The 27B's StateImage is
74.5 MiB with the FP16 state; retained ones beyond the card's slots, KV pages and paused requests'
snapshots share the **8 GiB of pinned host RAM** that `--host-context-mib 8192` sets aside — host,
not device. Lower it with `NINFER_HOST_CONTEXT_MIB` if the box is short on RAM (`0` keeps the cache
on the card).

## Qwen3.6-35B-A3B

The MoE alternative, for more lanes. The launchers run `rk4v4` KV (twice INT8's context per GiB for
+0.24% perplexity, with [KV value centring](maintainer/kv-value-centring.md)), MTP3 speculation plus the draft head, vision, and since 2026-10-02 the cuBLAS
prefill route at chunk 4096 (8,848 tok/s on a 4K prompt, against 5,470 on the old default route at
chunk 512). That route's larger runtime reservation costs context beside a desktop:

| Profile (`rk4v4`, MTP3 + draft, vision) | lanes | context | starts beside a desktop |
|---|---|---|---|
| **Linux — default** | 3 | 262,144 | not re-measured with the cuBLAS route; fitted to the free memory if it does not fit |
| **Windows — default** | 2 | 212,992 | yes, 220 MiB free (229,376 refused, 27 MB short) |
| `NINFER_PREFILL_CHUNK=1024` on Windows | 2 | 262,144 | yes, 138 MiB free; 7,140 tok/s prefill, default route |
| `NINFER_CONCURRENCY=4` | 4 | 262,144 | no, 48 MB short; a headless card should fit |

Measured 2026-09-24. With `rk8v4` the same profile needed the ~1.5 GiB a desktop holds, so Windows
ran one user at 147,456 tokens; `rk4v4` stores the same context in 31% less memory.

## Qwen3.8-Flash-Next (preview)

The 48-layer, 512-expert Qwen3.8-Flash-Next runs in two builds that you choose between (below). The
first is the ISTA DASLab GSQ-RCO IQ2_XS GGUF,
converted exactly (no re-quantization) into a 39.2 GB `.ninfer` plus a 29.1 GB n-gram volume
beside it (`tools/convert/qwen4_exp.py`; [plan](maintainer/flash-next-plan.md)). It also runs
on a 32 GB Tesla V100 under Linux with its full 262,144-token context
([V100 guide](tesla-v100.md)). Start it with:

```bat
set NINFER_MODEL=K:\ninfer-models\qwen4exp\qwen4exp-iq2xs-mtp-vision.ninfer
run.bat qwen38-flash-next
```

The `-mtp` artifact is the same conversion with Strata's MTP drafter added (`--mtp-gguf`,
[weight conversion](weight-conversion.md)); with it the launcher turns on MTP speculation (up
to 3 drafts per round), which gives the same output as plain decoding. The `-mtp-vision` artifact
also carries the vision tower from the model's `mmproj` GGUF (`--mmproj`); with it the launcher
passes `--vision`, and the server answers OpenAI and Anthropic requests with images (a 768 x 512
image is 384 tokens and encodes in about 0.1 s; the tower waits in host RAM and borrows VRAM from
the expert cache only while it encodes). A plain `qwen4exp-iq2xs.ninfer` runs without speculation.

It pins all 33 GiB of routed experts in host RAM (startup refuses, saying how much is missing, when
Windows cannot keep 2 GiB free beside them), keeps the most-used ~11,000-12,500 experts in a VRAM
cache whose state is saved beside the model so the next start is warm, and serves one request at a
time at up to 32K tokens with INT8 KV. Repeated and continued prompts reuse their prefix from a
4 GiB pinned host-RAM cache (`NINFER_PREFIX_CACHE=off` turns it off): a repeated 28K-token prompt
starts answering in 0.1 s instead of 11.7 s, and the next turn of that conversation in 0.95 s
([measurements](maintainer/flash-next-context-cache.md#measurements)). Checkpoints can also
live on local disk (`--context-nvme-mib`, with RAM as their cache, or alone with
`--host-context-mib 0`) and survive a restart (`--context-store DIR`, `NINFER_CONTEXT_STORE` in the
launcher). One lane is the default; `NINFER_CONCURRENCY=N` opts into up to eight (only two have been measured). Measured on this RTX 3090 with a warm expert cache: decode
after 1K / 8K / 32K prompts is 108-109 / 111 / 112-113 tok/s with MTP and 81 / 80 / 78 without
(Strata with MTP 105 / 112 / 107, plain 71 / 70 / 66); prefill is 2,345 / 2,422 / 2,372 tok/s at
4K / 32K / 128K with the volume on NVMe (Strata 1,912 / 2,397 / 2,184). Re-run on 2026-10-13 on this
release's binary with the model and volume on the C: NVMe drive, plain decode and prefill reproduced
(82 / 83 / 81 tok/s, 2,350-2,450 tok/s at 8K-30K); MTP decode on that run's own prompts (document
summaries rather than the earlier prompt set) was 96-98 tok/s, 1.16-1.22x plain, because
speculation pays off less on text that is harder to predict. Decode speed and its breakdown are in
[the plan](maintainer/flash-next-plan.md#pr-13-measurements); the server reference is
[docs/serving.md](serving.md#qwen38-flash-next-preview).

### Which Flash-Next build?

`run.bat qwen38-flash-next-iq3` serves the same model from Unsloth's Dynamic v3.1 `UD-IQ3_XXS` GGUF
(about 3.0 bits per routed weight against 2.35 for the IQ2_XS build). It reads better and runs
slower, and it cannot take images. Measured on this RTX 3090 with a warm expert cache, the model and the
n-gram volume on one SATA SSD, 512 generated tokens, medians of 5 requests after a 1K / 8K / 30K prompt
([model card](../model-cards/Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-3090/README.md) has the ranges):

| | IQ2_XS (`qwen38-flash-next`) | UD-IQ3_XXS (`qwen38-flash-next-iq3`) |
|---|---:|---:|
| Perplexity, six fixed texts, 5,114 positions (lower is better) | 6.315 | **5.859** (-7.2%; paired -0.075 +- 0.012 nats) |
| Decode with MTP, tok/s | **115 / 111 / 106** | 61 / 62 / 64 |
| Decode without MTP, tok/s | **84 / 86 / 83** | 46 / 55 / 56 |
| Prefill, tok/s | **1,142 / 2,225 / 2,293** | 650 / 894 / 905 |
| Images | yes | no |
| Available RAM needed to start | about 40 GiB | about 42 GiB |

Pick IQ2_XS for speed and images, UD-IQ3_XXS for the best text quality. The UD-IQ3_XXS build keeps its
experts partly in VRAM and partly in pinned host RAM (`--partial-ram-residency`, on in the launcher),
which is why it takes no images and prefills slower. Both read one n-gram volume, downloaded once by
`download-model`. The quality figures compare the two builds with each other on short fixed texts, not
with the unquantized model. How its files are made, including the one place the converter rounds, is in
[weight conversion](weight-conversion.md#convert-a-gguf).

A later session measured a batch of opt-in speed options from #383 ("Basalt learnings") against
off, each on an RTX 3090, ABBA A/B, 12 repetitions: `--prefill-cpu-share 0.4` is the clear win on
prefill (+15.47% median, every repetition faster); `--moe-gate-up-registers` the best decode-side
gain (+2.49%). The tuned settings (`--profile tuned`, which the launchers use) turns on every option that
measured as a confirmed win or wash; the full per-option table, including the regressions left off
(`--ngram-prefetch`, `--cpu-verify-misses`, `--hc-int8`, `--ggml-decode-mma`), is in
[docs/performance.md](performance/measurement-log.md#basalt-learnings-options-measured-relative-to-off-rtx-3090-2026-11-11)
and [docs/serving.md](serving.md#qwen38-flash-next-preview). These are per-option deltas
against off, not a combined number: no run measured every winning option stacked together.

A later session built a genuinely batched draft-and-verify across both lanes of `NINFER_CONCURRENCY=2`
(today's two-lane mode otherwise always falls back to plain, non-speculative decoding the moment a
second request joins a round). It works and is bitwise-exact, but ships **off by default** behind
a new flag, `--mtp-rows-verify`: a reproducible bug leaves one of the two lanes' acceptance near
zero every round once they genuinely speculate together, which currently makes 2-lane decode
*slower* than the plain fallback it would replace. Correctness is unaffected either way. Details,
the six other bugs found and fixed getting there, and what the flag needs
(`--mtp-joint-acceptance`) are in
[docs/maintainer/mtp-multi-row-lanes-design.md](maintainer/mtp-multi-row-lanes-design.md#finished-built-and-tested----but-shipped-off-by-default-2026-11-11-same-session)
and [docs/performance.md](performance/measurement-log.md#batched-multi-row-mtp-verification-implemented-but-gated-off-by-default-rtx-3090-2026-11-11).

**Keep the n-gram volume on your fastest drive.** The 29 GB `.ngram` file is read on every prompt,
the 40 GB model only once at load. If the model sits on a SATA SSD or a hard disk, copy just the
`.ngram` file to an NVMe drive and point the launcher at it; the model can stay where it is:

```bat
set NINFER_NGRAM_VOLUME=C:\ninfer-models\qwen4exp\qwen4exp-iq2xs.ninfer.ngram
run.bat qwen38-flash-next
```

With the plain model on a SATA SSD, that made prefill 1.37x / 1.11x / 1.13x faster at 4K / 32K /
128K prompts and steadier from one prompt to the next; plain decode barely moved (+0.8%). The plain
and `-mtp` artifacts share one volume (the `-mtp` conversion reuses it), so one copy serves both.
The launcher stops with a message if the file is missing, and the server refuses a volume that
belongs to another conversion.
