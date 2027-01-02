# HTTP serving

`build/apps/ninfer-serve` loads one v3 `.ninfer` artifact and exposes OpenAI- and
Anthropic-compatible HTTP endpoints over one resident NInfer Engine.

## Start the server

See [CUDA synchronization](cli.md#cuda-synchronization) for the shared `NINFER_CUDA_SYNC` setting.

```bash
./build/apps/ninfer-serve models/qwen3_8_27b_nvfp4.ninfer \
  --host 127.0.0.1 \
  --port 8080 \
  --max-context 240000 \
  --kv-capacity 240000 \
  --max-concurrency 2 \
  --kv-dtype int8 \
  --device-state-slots 2 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft \
  --preserve-thinking
```

The command uses Qwen3.8-27B NVFP4. Each request has a 240,000-token logical ceiling. A shared
240,000-token Main Text KV pool serves admitted requests; either request may use the full capacity
when running alone. Requests acquire KV pages as execution advances; if concurrent growth exhausts
the pool, the scheduler can pause a request and restore it later.

With `C=2` and two extra Device slots, the process owns four Device StateImages. The default shared
pinned Host budget is 8 GiB plus eight model StateImages. It holds retained state, KV and pause
snapshots, including in-flight destinations; `--host-context-mib` sets an explicit total instead.

Other artifacts use the same command shape with their own path. For 35B-A3B DFlash, replace the MTP
selection with `--spec dflash --draft-tokens 7 --lm-head-draft`. Qwen3.8-27B
artifacts with DFlash2 companion weights also support `--spec dflash2 --draft-tokens 7`. DFlash2 accepts draft counts 1..15 and supports the same sampling,
concurrency, prefix reuse, and image/video request surfaces. It may remain combined with
`--vision`.

When `--model-id` is omitted, the server advertises and accepts the artifact's `metadata.name`,
falling back to its architecture name when no name is stored. An explicit `--model-id` is a public
HTTP alias override and does not select or alter model execution.

Vision is disabled by default: its weights and Vision-specific unified-workspace extent are not
allocated, and media requests and token-count requests fail with HTTP 400 `vision_disabled`. Add
`--vision` when the server must accept image or video input. Speculative residency is likewise
frozen by `--spec mtp|dflash|dflash2|dspark` and `--draft-tokens`; `--spec none`, or omitting `--spec`, loads no speculative backend.
The one exception is NemoChonk at `--max-concurrency 1`: without `--spec` it drafts up to two tokens a round with its MTP
layer, which is faster and gives the same output, unless memory is too short for it (the startup log says which); `--spec none` turns that off.
Any `--spec` also loads the optimized proposal head (`--lm-head-draft` is implied). DFlash on 35B-A3B and DFlash2 on Qwen3.8-27B can be combined
with `--vision`; each accelerates generated-text decode after multimodal prefill, while Vision encode
and prefill remain outside speculative acceleration. A later request cannot enable a capability
omitted at startup. The artifact need only contain the Text backbone and the optional components
selected for this process.

### Tuned settings

For the models this fork has measured, the server knows good settings: lanes, context, KV format, speculation, vision,
host cache and sampling, for the card the build is for. With only a model file they are on:

```bash
./build/apps/ninfer-serve models/qwen3_8_27b.ninfer
```

- `--print-settings` prints what would be used, as a `--config` file, and exits without loading the model.
- An option you give wins over a tuned one, and `--no-<option>` leaves a tuned one out (`--no-vision`, `--no-min-p`,
  `--no-ngram-draft-tokens`): the server's plain default applies.
- `--profile auto`, the default, uses them only when none of your options shapes the engine, such as `--max-concurrency`,
  `--max-context`, `--kv-dtype`, `--spec` or `--vision`: a command line written out in full keeps meaning what it
  says. Addresses, keys, templates, grafts, LoRAs, sampling and the context store leave them on. When they are off for
  this reason, the startup log names the option that did it. They are also off for a model on a card its settings were
  not measured on, and the log says so.
- `--profile tuned` keeps them beside your options: `--profile tuned --max-concurrency 4` picks the rest to suit four
  lanes (on an RTX 3090 the 27B then drafts with MTP instead of DFlash2, as it does from three). The launchers pass it. It also uses them on a card they were not measured on. A model without measured
  settings is refused.
- `--profile none` turns them off.
- `--prefer OPTION[=VALUE]` is for settings shared by several models: `--prefer spec=mtp`, `--prefer draft-tokens=2`,
  `--prefer model-suspend`, `--prefer sleep-idle-seconds=600`. A model that can use one gets it; any other starts without
  it, on its own settings, and the log says what was left out and why. The option given outright wins, and is still
  refused where the model cannot use it. It does not turn the tuned settings off. The launchers pass these four variables this way.
- A [router](#several-models-router) that may hold several models at once starts each without them, since the settings
  give one model the whole card. Set `profile` in a model's preset to choose.

The models are Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Muse Glimmer 1.5 and NemoChonk;
[launcher profiles](maintainer/launcher-profiles.md) has the values and the measurements. Measured on one card only:
Glimmer, NemoChonk (RTX 3090), the 27B's NVFP4 QAD build and Qwen4-35B-A3B's Q8_0 build (Tesla V100). Qwen4-35B-A3B's
4-bit builds get their model cards' commands on the RTX 3090, with DFlash2 when its drafter is in
`qwen4-35b-a3b-dflash2/` beside the model.

### Options from a file

`--config FILE` reads serve options from a JSON object whose keys are the flag names without their
leading dashes, so a setup can be kept in a file and started the same way each time:

```json
{
  "max-context": 65536,
  "kv-capacity": 65536,
  "kv-dtype": "int8",
  "spec": "mtp",
  "draft-tokens": 3,
  "lm-head-draft": true,
  "preserve-thinking": true,
  "cors": false,
  "allowed-host": ["gpubox.lan"]
}
```

```bash
./build/apps/ninfer-serve models/qwen3_8_27b_nvfp4.ninfer --config serve.json --max-context 32768
```

- A string or a number is the flag's value. `true` is a bare flag (`"lm-head-draft": true` is
  `--lm-head-draft`) and `false` leaves the option at its default. An array repeats the flag, and
  only the options that collect their occurrences take one (`graft`, `allowed-host`,
  `context-store-peer`).
- The command line wins over the file wherever `--config` stands, and the file over the defaults.
  A repeatable option given in both keeps the file's entries and adds the command line's.
- The file is the command line written down: a relative path in it is read against the working
  directory, as the same word on the command line would be, not against the file's own directory.
- A key no option has fails at startup with `FILE: unknown key "KEY"`; so do a value an option
  refuses (`FILE: "port": invalid port: eighty`), a value for a switch, `true` or `false` for an
  option that takes a value, a nested object and `null`.
- `api-key` and `admin-key` are refused in the file: a secret belongs on the command line or in the launcher's
  environment, not in a file that is copied and shared. A file cannot name another (`config`), and
  one `--config` is accepted per command line.
- The launchers' `int8` and `c8` sets are such files, in `scripts/profiles/` (`profiles/` in a release archive).
- A switch the file turns on can be turned off from the command line only where its `no-` flag
  exists (`--no-models-autoload` against `"models-autoload": true`, `--no-vision` against `"vision": true`). Where none
  exists, the attempt fails rather than leaving the switch on: `--no-cors` against `"cors": true` stops startup with
  `FILE: "cors" is set and has no command-line override`. Edit the file, or use another one.
- In router mode the file's options are part of the command line passed on to every model, so they
  win over a preset's sections as the command line does, and the router's own options
  (`models-dir`, `models-max`, ...) may be given in it too.

At startup the server logs where each option came from, the defaults left out:

```text
INFO  settings | command line: --config, --max-context | serve.json: --allowed-host, --draft-tokens, --kv-capacity, --kv-dtype, --lm-head-draft, --preserve-thinking, --spec
```

The `server_start` record of `--request-log-jsonl` carries the same as `setting_sources` (each
option given: `cli`, the file's path, or `default` for a key the file set to `false`) beside
`effective_argv`, the words the options were parsed from.

### Qwen3.8-Flash-Next (preview)

The one command:

```bat
set NINFER_MODEL=K:\ninfer-models\qwen4exp\qwen4exp-iq2xs-mtp-vision.ninfer
scripts\run.bat qwen38-flash-next
```

That launcher profile runs `ninfer-serve <model> --max-concurrency 1 (N with NINFER_CONCURRENCY=N) --max-context 32768
--kv-capacity 32768 --kv-dtype int8 --prefill-chunk 1024`, the only serving shape this release
has been measured with, adding `--spec mtp --draft-tokens 3` when the model is `qwen4exp-iq2xs-mtp.ninfer` or
`qwen4exp-iq2xs-mtp-vision.ninfer` (the artifacts with the MTP drafter) and `--vision` when it is a
`-vision` artifact (converted with the vision tower, `--mmproj`). Without `NINFER_MODEL` the launcher
prefers `-mtp-vision`, then `-mtp`, when they sit beside the plain one; `NINFER_SPEC=none` turns
speculation off and `NINFER_VISION=off` image input. `NINFER_CONTEXT` changes the context (up to the
model's positions; KV above 32,768 tokens is borrowed from the expert cache).

`scripts\run.bat qwen38-flash-next-iq3` serves the second build, Unsloth's UD-IQ3_XXS
(`qwen4exp-ud-iq3xxs-mtp-vision.ninfer`), with the same profile plus `--partial-ram-residency` (its
experts do not all fit in RAM beside Windows), `--ngram-volume` naming the IQ2_XS build's volume when it
sits beside the model, and no `--vision` (images with `--partial-ram-residency` have not been measured on
this build, so the launcher keeps them off and `NINFER_VISION=on` is an error there).
[Which build to choose](launchers.md#which-flash-next-build) has the measured differences. What is
different from the Qwen3.5 models:

- **One request at a time by default; up to eight opt-in** (`--max-concurrency N`, `NINFER_CONCURRENCY=N` in the launcher; only two have been measured on Flash-Next). `--max-concurrency` above 8, `--kv-dtype` other than `int8`, `rk8v4` or `rk4v4`
  ([4-bit KV on the Qwen4 models](kv-formats.md#qwen4-models)),
  `--spec dflash|dflash2`, `--ngram-draft-tokens`, `--draft-context-rows`, `--graft`, `--auto-host-cache` and the load-time
  weight flags are refused at startup with the flag to change.
- **Images** (`--vision`, an artifact converted with `--mmproj`; otherwise startup refuses with that
  instruction): OpenAI `image_url` parts (data URIs, local files) and Anthropic image blocks, through
  the same media handling and processor as the Qwen3.5 models. The vision tower (0.84 GiB) stays
  pinned in host RAM and costs no VRAM between images; for each prompt with images the expert cache
  lends about 130 MiB plus the images' workspace while they are encoded, and a few MiB for their
  embeddings until the prompt has been read. A 768 x 512 image is 384 tokens and encodes in about
  50-100 ms; a 1920 x 1200 one, 2,280 tokens, in about 0.4 s. Startup encodes one blank image (about
  2 s) so the first real image does not pay the tower's one-time setup. `--vision-residency` has no
  effect for this model. Video (`video_url` parts) goes through the same tower. Qwen4-35B-A3B takes
  images and video the same way, from an artifact with its own mmproj (its tower's merger projects to
  2048); see [weight conversion](weight-conversion.md) for adding it to an artifact already converted.
  With `--partial-ram-residency` the expert cache lends nothing, so images encode in a 512 MiB device
  buffer of their own instead, taken from the expert cache at startup (up to about 300 of
  Qwen4-35B-A3B's experts, which then get RAM slots; fewer when the card had room to spare). An image
  too large for it is downscaled to fit: startup prints the largest size it keeps, 6,641 image tokens
  (about 6.8 megapixels) for Qwen4-35B-A3B, so a 4000 x 3000 or 5388 x 3368 photo is read at about that
  size (measured on an RTX 3090: about 2.4 s to encode). A request whose images together do not fit is
  refused with HTTP 400 (`media_budget_exceeded`, "send fewer or smaller images in one request"): a
  768 x 1024 photo with a 2418 x 2192 one fit, a 4000 x 3000 photo with a 1795 x 2397 one did not. This is the mode for a 32 GB Windows machine: full
  residency pins every expert in one allocation (about 17 GiB for Qwen4-35B-A3B with its tower), which
  Windows can refuse even with more RAM free; startup then stops naming `--partial-ram-residency` (#764).
- **MiniCPM5 prompt lookup** (Tesla V100 only) uses `--max-concurrency 1 --kv-dtype k8i4 --max-context 8192
  --ngram-draft-tokens 3` without `--spec`. Greedy requests with a matching passage
  can copy from their own history. See [lookup conditions](cli.md#n-gram-copy-drafting).
- **DSpark speculation** (Inkling-2, `--spec dspark [--draft-tokens N] [--draft-min-p P] [--dspark-adaptive on|off]`):
  greedy and sampled requests, output unchanged token for token (a sampled request draws the tokens plain sampling
  draws under the same seed); see [cli.md](cli.md#speculative-decoding). `N` (1 to 7, default 7 on V100 builds, 3 elsewhere) is the most drafts
  a round verifies; by default each round picks its count from the request's recent acceptance and measured round
  costs (`--dspark-adaptive on`) and drops the drafts from the first one the drafter gives under 0.5 probability on
  (`--draft-min-p 0.5`; `0` keeps them all). On a Tesla V100 (master `dad1623b`, 2026-11-22), up to 120.7 tok/s on
  a maths prompt; over 12 chat requests of 300 tokens, 93.4-94.4 tok/s greedy against 78.5-78.8 plain, and 83.4-83.5
  sampled at temperature 0.8 against 74.9 plain (the same tokens). The defaults beat a fixed 3 drafts by 8.4%
  (88.8 against 81.9 tok/s, 2026-11-21) ([measurements](maintainer/inkling2-model.md#draft-floor-and-adaptive-width)).
  With `--max-concurrency` above 1 requests decode without DSpark. Inkling-2 takes `--max-concurrency` up to 16
  (248.2 tok/s aggregate at 16 on a V100, 210.8 at 8), and so does Qwen3.6-35B-A3B (mixture-of-experts Qwen3.5-family
  models) when rounds above eight requests draft nothing (no `--spec`, or `--spec mtp` with `--mtp-batch-drafts` ending in 0, the default for
  Qwen3.6-35B-A3B on a Tesla V100: [measurements](tesla-v100.md#qwen36-35b-a3b)); a quantised KV cache (`--kv-dtype int8`) is required above 8 (the BF16 cache takes up to 8); other models up to 8.
- **DFlash2 drafter** (Inkling-2, `--spec dflash2 --draft-model DIR`): Inco's DFlash2 drafter, read from its
  Hugging Face release directory (`incoai/Inkling-2-Mini-DFlash2`), drafts in DSpark's place with the same options
  and defaults; output unchanged token for token. See [cli.md](cli.md#speculative-decoding).
- **DFlash2 drafter** (Qwen4-35B-A3B, `--spec dflash2 --draft-model DIR --draft-tokens 7`): RadixArk's DFlash2
  drafter drafts beside MTP, one request at a time, with every MTP option; output unchanged token for token
  (the same as MTP's). See [cli.md](cli.md#speculative-decoding).
- **Speed fast** (Inkling-2, `--speed fast`; **lossy**, opt-in, one request at a time): sets `--spec dspark`,
  `--draft-tokens 7` and `--dense-q8 head` unless given, keeps a greedy round's draft the target gives at least a
  tenth of its top token's probability, and extends a round with text copied from earlier in the request (copied
  tokens are verified exactly). Output can differ from the default's and from run to run; `--max-concurrency` above 1
  is refused. Tesla V100: 163.5 against 133.1 tok/s structured, 109.8 against 101.2 over 12 chats; see
  [the Inkling-2 notes](maintainer/inkling2-model.md#speed-fast).
- **MTP speculation** (`--spec mtp --draft-tokens N`, N from 1 to 7) needs an artifact converted
  with the drafter (`--mtp-gguf`, [weight-conversion.md](weight-conversion.md)); a plain artifact
  refuses with that instruction. The output is the same as without it, token for token (greedy).
  The drafter keeps its 512 experts in VRAM (about 0.9 GiB, taken from the expert cache). `N` is a
  ceiling: each round drafts as many tokens as the recent acceptance pays for, mostly two on prose;
  a ceiling of 3 measured best or tied against 2 and against deeper fixed drafts (the
  [plan's PR 13 measurements](maintainer/flash-next-plan.md#pr-13-measurements)), about 1.4x plain decode.
  [Relaxed drafting](#relaxed-drafting) (`--relaxed-drafting`) applies to its verification rounds
  as to the Qwen3.5 models' and changes the output distribution the same way.
- **Prefix reuse** through the same context cache as the other models, with checkpoints in pinned
  host RAM or on local disk ([design](maintainer/flash-next-context-cache.md)). A conversation's next turn
  (or an agent's next tool round) restores the previous turn's state and prefills only the new
  tokens; repeating a prompt exactly samples its first token from the stored logits. A checkpoint is
  about 111 MiB of recurrent state plus 0.89 MiB per 64 tokens of KV (a 32K-token one 567 MiB), and
  checkpoints of one conversation share their KV pages. The host tier is 4 GiB unless
  `--host-context-mib N` says otherwise; it is planned in the RAM ledger beside the experts, so on a
  machine with less RAM to spare it shrinks to what fits (one startup line says so) and is off below
  512 MiB. `--host-context-mib 0` or `--no-prefix-reuse` turn reuse off; in the launcher,
  `NINFER_PREFIX_CACHE=off` (and `NINFER_HOST_CONTEXT_MIB` for the size). Restores and captures are
  copies between the GPU and host memory; no checkpoint is kept in VRAM, so the expert cache keeps
  every frame. With one lane (`--max-concurrency 1`), a finished request's state stays on the GPU
  until the next request, and when that is the conversation's next turn it continues from it
  without the restore (about 1.4 GB, ~430 ms over a PCIe x4 link, at 112K tokens). Any other request
  in between, or two lanes, restores as before; `--no-resident-resume` always restores. The output
  is the same either way.
- **Checkpoints on disk** (`--context-nvme-mib N`): a scratch file of up to N MiB holds the
  checkpoints, in `--context-nvme-dir DIR` or beside the model (put it on NVMe). It is created at
  startup, grows only with what is written, is capped at half the drive's free space, and is
  deleted when the server exits (also when it is killed). A tier under 512 MiB, or on a drive whose
  free space cannot be read, is not opened and checkpoints stay in RAM. The host tier above becomes its RAM cache:
  recent checkpoints restore from RAM, older ones from the file. With `--host-context-mib 0` every
  checkpoint lives on disk (disk-only reuse, for a machine with no RAM to spare). A full or failing
  disk turns the affected checkpoints into cache misses, never into wrong output.
- **Across restarts** (`--context-store DIR`): conversations are written to the context store when
  idle and at shutdown and restored at startup (or when a request for them arrives), exactly as for
  the other models; it needs the host tier or the disk tier. Images are tied to the model file, the
  MTP setting and `--vision`; a session written under another configuration is not restored. The
  RAM ledger settles this before any weight is read, using the same checkpoint layout the cache
  opens its tiers with (a tier must hold two checkpoints), and it creates the disk tier's file there
  and then. With no cache configured at all (`--host-context-mib 0` and no `--context-nvme-mib`) a
  store is refused at once. When a cache was asked for but cannot be had this time, the model still
  starts, with the store off for this run, and one warning names the cause and its remedy:

  | Cause | Remedy the warning gives |
  |---|---|
  | the RAM ledger cannot spare the Host tier's 512 MiB minimum beside the experts | free RAM, a lower `--ram-headroom-mib`, or a disk tier (`--context-nvme-mib`) |
  | `--host-context-mib` is set under the 512 MiB minimum, or the tier it gives cannot hold two checkpoints | raise `--host-context-mib` |
  | the memory-lock limit (`RLIMIT_MEMLOCK`) cannot pin the minimum though RAM could | raise the lock limit (`ulimit -l`), or a disk tier |
  | only a disk tier is configured and it cannot be used: its drive's free space cannot be read, it is under the tier minimum once capped at half the free space, it cannot hold two checkpoints, or its file cannot be created | fix the disk tier (`--context-nvme-mib`, `--context-nvme-dir`), or a Host budget |
  | a disk tier beside a Host cause cannot be used either | its reason is added to that cause's line |

  A disk tier that cannot be used is dropped before the ledger, so it never charges the RAM ledger
  for its bounce buffer. A tier that still fails to open after the ledger (pinning it fails, say) is
  handled the same way rather than failing the start. The saved sessions stay on disk for the next
  start, output is unchanged (each prompt is prefilled in full), and the startup line repeats the
  cause in a few words (here a RAM shortfall; a lock-limit one says "the memory-lock limit cannot
  pin the context cache", and so on):

  ```text
  WARN  context store: off for this run: it restores sessions into the context cache, and the RAM ledger could spare only 300 MiB for that cache beside the experts, 212 MiB short of its 512 MiB minimum. ...
  INFO  context store | /home/me/.cache/ninfer/context-store/router/... | off for this run: no RAM for the context cache it restores into (see the warning above); saved sessions stay on disk
  ```
- **Host RAM.** All 33 GiB of routed experts are pinned in host RAM at startup (with `--vision` also
  the 0.84 GiB tower, and the ledger counts up to 1.4 GiB of decoded media: about 2.2 GiB more in
  all). Before anything is pinned, a RAM ledger checks that the experts, every other planned allocation and a reserve for
  the system (`--ram-headroom-mib`, default 2048: the OS and other programs) fit in the memory
  available now; if not, startup refuses with the shortfall ("... keeps 2.0 GiB free for the
  system: 2.9 GiB short. Close other programs ..."). The programs it names fit the OS: WSL, Docker
  and browsers on Windows; other model servers, Docker containers and browsers on Linux. In a
  router, the RAM a model that unloaded freed is given back first (see [Several models
  (router)](#several-models-router)). Loading takes about
  two minutes from a SATA SSD, less when the files are in the page cache. With
  `--partial-ram-residency` RAM holds only the experts the VRAM cache does not (see the table
  below), so a pack whose experts exceed RAM can still load.
- **The VRAM expert cache.** Whatever VRAM the dense weights, the KV and the workspace leave, less
  a headroom for the desktop, holds the most-used experts (about 11,000-12,500 of the 24,576). Its
  state is saved beside the model (`<model>.expert-state`) at shutdown and every ten minutes
  between requests, and loaded at the next start, so the second start is warm. A cold cache fills
  at one promotion per layer per decoded token; decode speeds up as it fills. A model release may also ship a
  default state (`<model>.expert-state.default`) for the first start: it is read only when the
  saved state is missing or belongs to another artifact, it is never written, and
  `--no-expert-state` skips it too. No such file ships yet; see [A default expert
  state](#a-default-expert-state). Each finished
  request logs one line with its expert hit rate, promotions and decode speed.
- **Prefill.** A prompt of 512 tokens or more prefills in calls of 4,096 tokens (independent of
  `--prefill-chunk`, which sizes shorter prompts and forced tokens). For the prompt, the expert cache
  lends up to about 2,250 of its frames (3.2 GiB): the calls' workspace, sized to the prompt's
  widest call (a shorter prompt lends less), and a ring into which each layer's non-resident experts
  are copied two layers ahead while the GPU computes. The cache promotes nothing while the frames are
  lent. When the prompt is done the frames come back and the experts they displaced are restored
  first (the set decode had before the prompt), then any remaining free frames are filled with the
  experts the prompt used most, so the first decode tokens find them resident. A cache too small to
  lend what the prompt needs prefills in
  `--prefill-chunk` calls instead (slower, same output). The next call's n-gram rows are read while
  the GPU runs the current one; a prompt's first call waits for its own rows, so the volume's disk
  speed shows in time to first token.
- **The n-gram volume** `<model>.ngram` (29 GB) is read unbuffered per token, with a 2^20-row host
  cache, so its drive sets prefill speed; the 40 GB artifact is read only once, at load. Put the
  volume on the fastest drive, even when the model cannot go there: `--ngram-volume FILE` (in the
  launcher, `NINFER_NGRAM_VOLUME`) reads a copy anywhere, and the server refuses a volume that does
  not belong to the model. A volume of the model's table in another row format, such as Qwen4-35B-A3B's
  BF16 volume ([weight conversion](weight-conversion.md)), is served in its own format. To use another quant's
  volume, such as the Q8_0 table with Q4 weights, [give a copy your model's volume id](weight-conversion.md#another-quants-n-gram-volume). The plain and `-mtp` artifacts converted with `--ngram-reuse` share one
  volume, so one copy serves both. Measured 2026-10-12 on this RTX 3090 with the plain artifact
  (no speculation) on a SATA SSD, moving only the volume to an NVMe drive (warm requests,
  n = 12 / 12 / 6 per drive; prefill medians and the mean of the per-prompt ratios; prefill with
  MTP on was not measured):

  | Prompt | Volume on SATA | Volume on NVMe | NVMe / SATA, per prompt |
  |---|---:|---:|---:|
  | 4K | 1,825 tok/s | 2,345 tok/s | 1.37x |
  | 32K | 2,332 tok/s | 2,422 tok/s | 1.11x |
  | 128K | 2,135 tok/s | 2,372 tok/s | 1.13x |

  Plain decode at 8K moved +0.8% (it reads few rows). The SATA arm also varies more from prompt to
  prompt (4K: 1,334-2,128 tok/s against 2,320-2,393), and its first request in a process pays
  0.86 s of reads where NVMe pays 0.07 s.

  ```bat
  set NINFER_MODEL_DIR=K:\ninfer-models\qwen4exp
  set NINFER_NGRAM_VOLUME=C:\ninfer-models\qwen4exp\qwen4exp-iq2xs.ninfer.ngram
  scripts\run.bat qwen38-flash-next
  ```

These options belong to Flash-Next. A Qwen3.5, 3.6 or 3.8 dense model refuses any of them that is set, naming the flag, instead of ignoring it (`--vram-headroom-mib` is also read by the dense context fit; see `--fit-context`).

| Flash-Next option | Meaning | Default |
|---|---|---|
| `--ngram-volume FILE` | the per-layer n-gram embedding volume | `<model>.ngram` |
| `--ngram-keepalive-ms N` | read one block of the n-gram volume after N ms idle so the drive does not sleep (SSDs sleep after about 100 ms); `0` turns it off; N is at most 60000 because keep-alive reads run only during the minute after a request; changes timing only | `40` (was a fixed 100) |
| `--expert-state FILE` | where the expert cache's state is saved and read | `<model>.expert-state` |
| `--no-expert-state` | start the expert cache empty and save nothing | off |
| `--default-expert-state FILE` | a default expert state for a fresh install, read only when the saved state does not load (missing, from another copy of the model, damaged, or of another expert count) and never written; it is matched by artifact id, so it fits every copy of the model; absent file: nothing changes; `--no-expert-state` does not read it either | `<model>.expert-state.default` |
| `--vram-headroom-mib N` | VRAM left free for the desktop and other programs: what the Flash-Next expert cache leaves, or on Qwen3.8 dense models (with `--fit-context`) what the fitted context leaves. On Windows the expert cache also stays inside the budget the OS gives the process, which on a 24 GB card is about 1 GiB below the card's size; `nvidia-smi` shows that GiB as free even at `0`, and going past it would let Windows page VRAM out to RAM. The startup line `VRAM sizing: ... limited by the OS budget` says when that applies | Flash-Next: 512 with a display, 256 without; `--fit-context`: 256 |
| `--ram-headroom-mib N` | host RAM left free for the system (the OS, other programs) once every expert is pinned; startup refuses when it cannot be kept | `2048` |
| `--allow-unlocked-host-memory` | Linux only. Every expert is pinned with `cudaHostAlloc`, and startup normally refuses up front when the process's `RLIMIT_MEMLOCK` is below the pinned total, rather than hitting a raw allocator failure part-way through loading. Some containers (confirmed on a Vast.ai rental) cap it far below what any load needs and give no way to raise it, even as root. This flag skips that refusal and lets the real `cudaHostAlloc` calls decide, the same way the Windows WDDM page-lock cap above is already only a warning: a pin that genuinely cannot be made still fails loudly where it is made, never silently on unlocked memory, since `cudaHostAlloc` has no partial-success return | off (refuses) |
| `--partial-ram-residency` | keep in host RAM only the routed experts the VRAM expert cache does not hold, plus 16 spare slots per layer, instead of pinning all 24,576: at startup the hottest experts (by the saved expert state, else an equal share of every layer) are read from the model file straight into VRAM and live only there, and every other expert gets a pinned RAM slot. A promoted expert keeps its RAM copy; an expert that lives only in VRAM is copied back into a RAM slot before its VRAM frame is reused. The output is designed to stay bit for bit unchanged. The cost: the expert cache keeps its startup size (it no longer shrinks when the desktop needs VRAM, so the default `--vram-headroom-mib` with a display is 1 GiB instead of 512 MiB), the whole KV of `--max-context` is mapped at startup (fewer frames for short prompts), prompts prefill through static calls without the expert stream (long prompts are slower), and the cache admits experts one victim at a time even when a round could admit every miss (an expert held only in VRAM leaves only when its layer has a RAM slot for it). Designed to work with two lanes, MTP, `--hot-embedding-rows`, `--cpu-verify-misses` and `--prefill-cpu-share` (the CPU computes only experts that are not in VRAM, and each of those has a RAM copy). With `--vision`, images encode in a 512 MiB device buffer of their own (the pool lends no frames), taken from the expert cache at startup; larger images are downscaled to fit it, and the tower (0.84 GiB) is pinned beside the RAM slots. RAM needed for the experts, estimated from the packs' expert sizes with about 15 GiB of VRAM frames (not measured): the IQ2_XS pack about 20 GiB (33 GiB whole), the IQ3_XXS pack about 30 GiB (40 GiB), the IQ3_S pack about 37 GiB (46.8 GiB); the context cache, the n-gram row cache and `--ram-headroom-mib` come on top. So the IQ3_XXS pack and probably the IQ3_S pack fit a 64 GB Linux machine, and the IQ2_XS pack a 32 GB one with the context cache shrunk. On Windows, when everything pinned exceeds half the RAM less 8 GiB (24 GiB on 64 GB, 8 GiB on 32 GB), startup prints a warning naming the `--vram-headroom-mib` or `--expert-cache-mib` that would stay under it: Basalt reports WDDM capping page-lock registration (`cudaHostRegister`) there, but NInfer pins with `cudaHostAlloc`, which may still succeed (full mode pins about 35 GiB on a 64 GB Windows machine). If the pin fails, startup stops with an error naming `--vram-headroom-mib` and `--partial-ram-residency`. Startup also refuses when the expert cache comes out smaller than planned. Measured on an RTX 3090 (2026-11-11), `fn-decode-mtp`: bit for bit unchanged, B/A median +1.44%, 6 of 12 positive, range -3.77%..+35.86% -- a wash, with one outlier rep pulling the top of the range; its actual value on this card is sizing headroom for a 64 GB-plus pack, not a decode speedup | off (every expert pinned) |
| `--expert-cache-mib N` | cap the expert cache (measurement) | what fits |
| `--shared-expert-stream` | run each MoE block's shared expert on a second CUDA stream beside the routed experts (high priority in eager calls only; CUDA graph replays ignore stream priority). Designed to leave the output bit for bit unchanged and to work with two lanes, MTP and vision; confirmed bit for bit unchanged on an RTX 3090 (2026-11-10). Decode speed on a two-job sweep was a wash: median +0.37%, 7 of 12 repetitions faster (range -6.46%..+7.68%) | off |
| `--mtp-constrained`, `--no-mtp-constrained` | constrained requests (JSON schema, grammar, and every request that offers tools, whose whole output follows the tool-call grammar) speculate under `--spec mtp` like any other: the verification accepts each draft under the grammar mask of its own position, as the Qwen3.5 models do, so greedy requests get the ids plain constrained decoding gives and sampled ones the same masked distribution. That holds for requests that finish: when the grammar reaches a dead end, the request fails with `constraint_failed` as before, but the round that finds it commits none of its tokens, so the output streamed before the error can be shorter. `--no-mtp-constrained` decodes constrained requests without MTP; `--mtp-constrained` is the default and needs `--spec mtp` (refused otherwise). Works with two lanes (a constrained request speculates while it decodes alone, like any request) and with vision. Measured on a Tesla V100 (2026-11-27, router flags, 7 drafts, 200 W, greedy, ABBA): with tools offered, an explanation 43.0-44.7 -> 70.3-70.6 tok/s, code 45.4-46.8 -> 114.3-115.5, a story 45.5-46.0 -> 72.2-72.4; a JSON-schema list 21.4-21.8 -> 112.8-114.3; every output and tool call byte-identical. Before 2026-11-27 it was off by default, so any request with tools decoded without MTP (#501). RTX 3090 NOT RUN | on with `--spec mtp` |
| `--mtp-joint-acceptance` | choose how many MTP drafts a round verifies by Basalt's joint-acceptance rule instead of the acceptance estimate: each round drafts `--draft-tokens` (fewer near the request's end) and the drafter also returns each draft's probability; the round verifies the longest prefix whose estimated chance of being accepted whole stays above a threshold that adapts per request, and always at least the first draft. Only what is proposed changes, so the output is designed to stay what MTP gives without it. Needs `--spec mtp` (refused otherwise). Works with two lanes (while a request decodes alone, like any MTP round), vision and `--mtp-constrained` (the grammar masks cover the verified drafts). Every round pays for the full draft chain. Confirmed bit for bit unchanged on an RTX 3090 (2026-11-10); decode speed was a wash (median +0.31%, range -8.39%..+9.65%). The broader speed sweep's per-round MTP statistics (draft/round/acceptance counts) varied between repetitions, but the dedicated on/off identity check and every repetition's greedy ids matched, so that variation reads as ordinary run-to-run noise rather than a correctness issue | off (the acceptance estimate picks the draft count before drafting) |
| `--mtp-rows-verify` | batch a genuine draft-and-verify across every eligible row when two or more lanes decode together (one combined forward call over both rows' drafted columns), instead of always falling back to a plain round the moment a second request joins. Needs `--mtp-joint-acceptance` (refused otherwise). Confirmed bit for bit unchanged on an RTX 3090 (2026-11-11, exactness test forced on): correctness holds regardless of acceptance, since every draft is independently verified against the real model. But a known, unresolved bug (`docs/maintainer/mtp-multi-row-lanes-design.md`) leaves one of the two rows' acceptance near zero every round once they genuinely speculate together, which made 2-lane decode on that measurement *slower* than the plain fallback (~61 tok/s aggregate against ~120 for the fallback) -- leave off until that is root-caused | off (a round with more than one active row always takes the plain, non-speculative path) |
| `--mtp-draft-vocab PATH\|auto\|tokenizer\|off` | the token list the MTP drafter scores instead of the whole 248,077-row output head; drafts are still verified by the full model, so the output is unchanged and only speed moves. `tokenizer`: a list derived from the model's tokenizer (every id below 65,536, the ids below 120,000 whose bytes are CJK text, and the added tokens; 90,068 ids, 116 MiB of IQ4_XS head rows); `PATH`: a file of int32 ids, such as the Basalt list `scripts/download-model.sh` fetches with `NINFER_DRAFT_VOCAB=basalt` (`<model>.draft-vocab`; startup refuses a file that does not load); `off`: the full head. `tools/flash_next/draft_vocab.py` writes the tokenizer list as a file. Needs `--spec mtp` to matter | `auto`: `tokenizer` for Qwen4-35B-A3B on every card and for the other models on a Tesla V100; `off` elsewhere (Flash-Next is not measured on the RTX 3090) |
| `--ngram-prefetch` | read the anchor column's n-gram rows into the volume's host cache while the MTP draft graph runs, so verification's row read finds them cached instead of waiting on the drive; the drafts' own rows are unknown until drafting ends and are read as before. Only when the host reads them moves, so the output is unchanged. The prefetch reads go through the volume's cache, so they count in its row and hit counters: with the option on, the volume's hit rate is inflated by the prefetch. Needs `--spec mtp` (refused otherwise); works with two lanes, vision, `--mtp-constrained` and `--mtp-joint-acceptance`. A round whose rows are already cached gains nothing. Measured on an RTX 3090 (2026-11-10): bit for bit unchanged, but consistently slower -- median -16.57%, every one of 12 repetitions slower (range -20.07%..-6.28%). Leave off | off (verification reads every row) |
| `--hot-embedding-rows N` | keep only the token embedding's first N rows (the lowest ids, which the tokenizer gives the most frequent tokens) in VRAM, as Basalt does with 8192: the whole table (322 MiB) moves to pinned RAM, the GPU reads the other rows from it over PCIe, and the VRAM saved goes to the expert cache (at 8192, 311 MiB, about 220 more experts). Designed to give the same embedding values, bit for bit, and to work with two lanes, MTP (the drafter takes the same route) and vision. Startup refuses N above the vocabulary (248,320), and any N with a token embedding that is not IQ4_XS or Q6_K (the GSQ-RCO IQ3_XXS pack's is IQ3_S; Unsloth's UD-IQ3_XXS has a Q6_K one, whose whole table is 497 MiB, so N = 8192 keeps 16 MiB of it on the card and frees about 480 MiB for the expert cache; Q6_K support is checked bit for bit against the unsplit gather in `ninfer_embedding_test`, and not yet run through a server). Confirmed bit for bit unchanged on an RTX 3090 (2026-11-10, N=8192); decode speed on its own was a wash (median +0.46%, 7 of 12 repetitions faster, range -5.49%..+16.91%). Its real value is the VRAM it frees for the expert cache (about 311 MiB at N=8192, roughly 220 more cached experts), worth considering on a card as VRAM-constrained as a single 3090, where every MiB of expert cache helps decode hit rate more directly than this option's own speed delta does. **Qwen3.8-27B** (one GPU, a Q4_G64_FP16 token embedding as the published artifact stores it) takes it too: the whole table (644 MiB) moves to pinned RAM, N = 8192 keeps 21 MiB of it on the card, and the 622 MiB freed goes to the KV cache, which `--kv-capacity auto` and `--fit-context` size from the memory free after loading. Measured on an RTX 3090 (2026-11-26, `--kv-dtype rk4v4 --spec mtp --draft-tokens 3 --max-concurrency 4 --max-context 131072 --kv-capacity auto`): KV 277,760 tokens without it, 312,000 with N = 8192, and a greedy chat answer byte-identical between the two. The 27B launcher profiles pass N = 8192, all but `none`, whose overlay Vision window would not fit without the embedding (`NINFER_HOT_EMBEDDING_ROWS=0` turns it off). Startup refuses it for a 27B table in another format (a rotated T2 one included), with `--embedding-q4`/`--embedding-q6`, and with more than one device; with `--vision-residency overlay` the pinned table is left out of the weights an encode window borrows | `0` (the whole table in VRAM) |
| `--gdn-head-map` | read each GatedDeltaNet layer's 16 key heads for its 48 value heads in place, through the GGUF's tiled head map (value head h reads key head h mod 16), instead of first copying them to one key head per value head (216 copy nodes a decode token); MTP's GDN replay records then hold 16 key heads instead of 48. The same values reach the same arithmetic, so the output is designed to stay bit for bit unchanged; works with two lanes, MTP and vision. Confirmed bit for bit unchanged on an RTX 3090 (2026-11-10); decode speed median +0.83% (9 of 12 repetitions faster, range -7.66%..+9.05%), a mild gain | off (the copies) |
| `--moe-gate-up-registers` | compute the routed experts' gate/up rows in a grid that stays resident on the GPU, each warp loading one gate and one up row straight into registers instead of staging 16 rows per thread block in shared memory, with the last sub-blocks of the two rows split across the warp's halves (Basalt's gate/up kernel). The same arithmetic in the same order, so the output is designed to stay bit for bit unchanged. Needs `--moe-precast-input` (refused without it); works with two lanes, MTP and vision. Confirmed bit for bit unchanged on an RTX 3090 (2026-11-10); decode speed, measured together with `--moe-precast-input`, median +2.49% (9 of 12 repetitions faster, range -1.20%..+12.16%) -- the best decode-side gain measured among the Basalt options so far. Qwen4-35B-A3B too (its 2048-wide rows take two whole passes, no split): bit for bit unchanged on an RTX 3090 (2026-12-07); A B B A beside the same build without it, greedy over six prompts, +1.3% to +3.3% with DFlash2 + MTP and +1.3% to +2.6% with MTP2 on UD-IQ4_XS, neutral (0 to +1%) on UD-Q4_K_XL Since 2026-12-07 it is on by default (with `--moe-precast-input`) for Qwen4-35B-A3B and Qwen3.8-Flash-Next on every card; the Tesla V100 measured it neutral on Flash-Next and has not been measured on Qwen4 | on for Qwen4-35B-A3B and Qwen3.8-Flash-Next; off for other models (rows staged in shared memory) |
| `--moe-precast-input` | cast each routed-expert call's input to A8 once (into the call's workspace, about 2.8 KiB a column) instead of in each of the 40 gate/up thread blocks per expert that read it. The same codes, so the output is designed to stay bit for bit unchanged; works with two lanes, MTP (the drafter's and the verification's calls too) and vision. The wide route of a prefill call casts its own copy as before. Confirmed bit for bit unchanged on an RTX 3090 (2026-11-10); on its own, decode speed was a wash (median +0.15%, range -4.88%..+19.91%) -- its real value is as the prerequisite for `--moe-gate-up-registers`' gain | on for Qwen4-35B-A3B and Qwen3.8-Flash-Next (`--moe-gate-up-registers` reads it); off for other models (each block casts its columns) |
| `--moe-fused-route` | route and dispatch the routed experts of each call of at most 8 columns (decode steps, MTP drafting and verification) in one kernel launch instead of two (one thread block picks each column's top 10 of 512 experts with the same code as before, then groups the entries by expert), with each expert's columns in ascending order rather than the order atomics happen to give. The same routing and the same arithmetic, so the output is designed to stay bit for bit unchanged; wider calls (prefill chunks) take the two launches as before. Works with two lanes, MTP and vision. Confirmed bit for bit unchanged on an RTX 3090 (2026-11-10); decode speed median -0.38% (6 of 12 repetitions faster, range -2.95%..+9.31%), a wash to mild loss on this workload | off (two launches) |
| `--cpu-verify-misses` | in each MTP verification round, compute some of every layer's routed experts that are not in the VRAM cache on the CPU instead of reading them over PCIe: per layer up to 4 of them, the ones with the fewest columns, with a third of the misses left on the GPU, computed by a team of CPU threads while the GPU runs the other experts and the shared expert. The CPU's arithmetic is the GPU's bit for bit, so the output is designed to stay unchanged. Plain decode and prefill are unchanged (a CPU leg cannot win at one column). Needs `--spec mtp` (refused otherwise); works with two lanes (while a request decodes alone, like any MTP round) and vision. The GPU waits for the CPU by spinning on a host flag inside the round; on Windows with a display attached a long wait could trip the driver's 2 s watchdog (TDR). A CPU that stops answering for 1 s ends the request with an error (nothing from that round is committed); later requests use the CPU again unless the CPU service itself has failed, in which case MTP is off for the rest of the run. The CPU threads spin while decoding, and after an idle gap the first answer can be late by the operating system's sleep granularity (on Windows up to about 15 ms). Measured on an RTX 3090 (2026-11-10) with `--cpu-verify-workers` at its default of 6: bit for bit unchanged, but consistently slower -- median -16.70%, every one of 12 repetitions slower (range -25.84%..-7.43%). Raising `--cpu-verify-workers` to 12 recovered much of that (median +11.99% over the 6-worker case, 11 of 12 faster), but combining the two measurements puts the 12-worker case at roughly -6% net against the option being off altogether (not directly measured) -- still a net loss, not a win, on this card's PCIe link (measured at 12.4 GB/s here). A host with a narrower PCIe link may see a different balance; re-measure before enabling. On a Tesla V100 over a PCIe x4 link (2026-12-04, 200 W; 6 and 10 workers measured the same) it is a large win for Qwen4-35B-A3B. Code rose from 62-63 to 98 tok/s and thinking from 56-57 to 103. Story, Chinese and French rose 12-37%, in the same ABAB run, with the same output | off (misses are read over PCIe) |
| `--prefill-cpu-share F` | in prefill (and forced-token) calls, compute the share F of every layer's routed experts that are not in the VRAM cache on the CPU while the GPU copies the rest over PCIe and runs them: of a layer's n such experts, F × n rounded (halves up), the ones routed the fewest tokens first and none routed more than 8, on the same CPU threads as `--cpu-verify-misses` (`--cpu-verify-workers`). This reaches every prompt: one under 512 tokens (or the tail of one) is staged per call after routing, and one of 512 or more (a 1K-4K prompt is one 4,096-token call) copies its experts to the GPU ahead of time, so it leaves out the share F of each layer's experts that the cache has seen used least, and the CPU computes every one of those the prompt routes to at most 8 tokens (the GPU copies the others during the call). F is a decimal in [0, 1] with at most two places (Basalt uses 0.6); more places are refused rather than rounded; 0 is off. The CPU's arithmetic is the GPU's bit for bit, so the output is designed to stay unchanged. Needs no MTP; works with two lanes and vision, and beside `--cpu-verify-misses` (one CPU service serves both). Its channel pins about 40 MiB of RAM; with `--partial-ram-residency` (no streamed calls, every prompt goes through static calls) it is sized for `--prefill-chunk` columns instead of at least 4,096, so it pins less. The GPU waits for the CPU by spinning on a host flag inside each layer; on Windows with a display attached a long wait could trip the driver's 2 s watchdog (TDR). A CPU that stops answering for 1 s ends the request with an error; if the CPU service itself has failed, prefill stays on the GPU for the rest of the run. Calls wider than 4,096 tokens (`--prefill-chunk` above 4096) stay on the GPU. Measured on an RTX 3090 (2026-11-10), a 2K-token prompt, `--cpu-verify-workers` at its default of 6: bit for bit unchanged, and a clear, consistent gain at every F tried -- every repetition faster at every point. F=0.2 median +10.28% (12 of 12), **F=0.4 median +15.47% (12 of 12, the best of the three)**, F=0.6 median +8.77% (12 of 12). F=0.4 is the tuned default (`scripts/profiles/qwen38-flash-next-tuned.json`) | `0` (off); `0.4` in the tuned profile |
| `--cpu-verify-workers N` | the CPU threads of `--cpu-verify-misses` and `--prefill-cpu-share`, the service thread included (1..64; needs one of them). PR 11 measured one expert alone (GPU idle) at 119 / 98 / 146 µs on 6 threads and 67 / 70 / 84 µs on 16 (IQ2_S / IQ2_XXS / IQ1_M); not measured inside a round | `6` |
| `--gdn-async-commit` | fold each MTP verification's accepted columns into the GDN recurrent state (the commit) on a CUDA stream of its own instead of the main one, so it runs beside the drafter's catch-up, the next round's drafts and the host's work between rounds; the next round's forward, and anything else that reads or writes the state (a prefill, a two-lane round, a context-cache capture or restore, the end of a request), waits for it first. A commit that ends the request folds on the main stream before the round is reported. The same fold in the same order, so the state is designed to stay bit for bit unchanged. Needs `--spec mtp` (refused otherwise); works with two lanes (while a request decodes alone, like any MTP round) and vision. No memory. Confirmed bit for bit unchanged on an RTX 3090 (2026-11-10); decode speed median +0.63% (8 of 12 repetitions faster, range -4.95%..+11.72%), a wash to mild gain | off (the commit folds on the main stream) |
| `--hc-int8` | read the hyper-connection mixers' weights (the 97 mixers that combine the residual streams before each block and at the end, 100 with the MTP drafter) from int8 copies with one scale per 32 weights instead of BF16: about 0.53 times the bytes each mixer reads per decode step, where the mixers are the largest single cost (about 2.8 ms of a ~12.5 ms token, from PR 6's per-call measurement of the BF16 mixer). Every mixer call of up to 16 columns reads the copies: decode steps, MTP drafts and verification, and prefill calls that short (the tail of a prompt, for example); calls of more than 16 columns keep reading the BF16 weights, unchanged bit for bit. The copies are made at startup from the BF16 weights, which stay loaded, so it takes about 0.68 GB more VRAM (that much less expert cache). **Changes the numerics**: each weight is rounded to its int8 step, so the output is not bit for bit the same; activations stay in FP32. Judge it with the decode-path KLD gate (`--hc-int8` in the forward harness's `--kld-base` mode, [flash-next-plan.md](maintainer/flash-next-plan.md#decode-path-kld-gate)) before relying on it. Works with two lanes, MTP and vision. Measured on an RTX 3090 (2026-11-10): decode speed was consistently *slower*, not faster -- median -26.42%, every one of 12 repetitions slower (range -32.80%..-1.29%), so the usual quality-for-speed trade this option is meant to offer did not hold on this card and workload. Its decode-path KLD gate (the actual quality check) could not be run this session (needs a llama.cpp KLD base file); only its prefill path was confirmed bit for bit unchanged. Being a clear speed loss here as well as a quality-unverified change, leave it off on Flash-Next. **Qwen4-35B-A3B** (hidden size 2048, 84 mixers with the drafter's, about 0.38 GB) is different: on an sm_80 or newer card the server makes the copies **by default** whenever the expert cache still holds at least 95% of the experts beside them, and otherwise leaves them off with a startup line (`int8 hyper-connection mixers off: ...`); `--hc-int8` makes them regardless, `--no-hc-int8` never. RTX 3090, UD-IQ4_XS (every expert in VRAM), A B B A, means of five prompts: 145.0 -> 159.9 tok/s without drafts, 208.9 -> 231.0 with MTP2, 229.6 -> 241.5 with DFlash2 beside MTP. On UD-Q4_K_XL (about 73% of the experts in VRAM) the 165 expert frames the copies cost cancelled the gain, so the default leaves them off there. Weight-level error of the copies over the whole UD-Q4_K_XL artifact: relative RMS 2.2e-3 (BF16's own rounding is about 1.1e-3), the worst value off by half an int8 step, 97% of values identical to the stored BF16 after rounding back; no perplexity or task score measured | off (BF16 weights); Qwen4-35B-A3B on sm_80+: on when the expert cache keeps 95% |
| `--hc-fused-read` | with `--hc-int8`: read each MoE block's input in one fused step on decode steps, MTP drafts and verification (up to 16 columns per call): the attention block's injection into the residual is applied as the int8 mixer reads it, and the router logits, the top-10 routing, the dispatch of the routed experts and the A8 cast the routed experts read are written by one kernel after the mixer's two. That is three launches per block instead of six (five with `--moe-fused-route`, one more with `--moe-precast-input`), and one pass fewer over the residual. The mixer kernels themselves are unchanged: a single persistent mixer kernel was measured slower on the RTX 3090 (PR 11). The same output as `--hc-int8` alone, bit for bit (dispatched experts in ascending entry order, as with `--moe-fused-route`); prefill is unchanged. With `--shared-expert-stream` the shared expert starts once the mixer's output is written. The shared expert's own input cast is not shared. Refused without `--hc-int8`. Works with two lanes, MTP and vision. Confirmed bit for bit the same as `--hc-int8` alone on an RTX 3090 (2026-11-10); since `--hc-int8` itself measured as a net speed loss on this card with Flash-Next, `--hc-fused-read` (which requires it) gains nothing there either. On Qwen4-35B-A3B it is on with the default int8 copies; at 1-8 columns it measured level with the separate kernels there (A B B A beside DFlash2: 228.8/227.9 against 228.5/228.2 tok/s) | off; on with Qwen4-35B-A3B's default int8 copies |
| `--no-hc-int8` | keep the BF16 mixers where the model makes int8 copies by default (Qwen4-35B-A3B on sm_80+): the output then matches a build without them bit for bit. Refused beside `--hc-int8` or `--hc-fused-read` | off |
| `--ngram-flag-wait` | run each decode round of a request decoding alone (and each MTP verification) as one CUDA graph instead of two. Today the layers before the first n-gram (PLE) layer run as one graph while the CPU reads the round's n-gram rows from the volume, then the CPU uploads them and launches the rest as a second graph. With this flag the whole round is launched at once: a one-thread kernel before the PLE layer waits on the GPU until the CPU has read the rows into pinned memory and set a flag, then the graph copies them in and runs the rest. The same kernels on the same data, so the output is designed to stay bit for bit unchanged. The first plain round and the first verification of each width on each lane, once per server run, still run as before (they set the kernels up). Two-lane rounds (two requests decoding together), `--no-cuda-graph` and `CUDA_LAUNCH_BLOCKING=1` keep the two parts (with launches serialized, as also under compute-sanitizer, a round waiting for the CPU would always time out: do not combine this flag with compute-sanitizer). The GPU waits by spinning on a host flag inside the round; on Windows with a display attached a long wait could trip the driver's 2 s watchdog (TDR). If the CPU does not set the flag within 1 s the request ends with an error (nothing from that round is committed). PR 11 measured +1.2% for the two-graph split this replaces. Measured on an RTX 3090 (2026-11-11), `fn-decode-mtp`: bit for bit unchanged (greedy ids and MTP rounds/drafts/acceptances identical in every run), B/A median +1.53%, 7 of 12 positive, range -11.84%..+18.85% -- a wash on this card, same order as the pre-existing noise band, not a clear win or loss | off (two graphs around the row read) |
| `--ggml-decode-mma` | run the dense GGML layers (attention and GDN projections, the shared expert) of every call of at most 8 columns (decode steps, MTP drafts and verification, two-lane rounds) on the int8 tensor cores: 16 weight rows by 8 columns per `mma.sync` instruction, the weights streamed through shared memory with `cp.async` (IQ3_S decoded from shared memory), instead of the dp4a GEMV. The same A8 cast of the activations and the same exact integer products, but the scale terms are summed in a different fixed order, so the output changes slightly (FP32 rounding only; a column still does not depend on the batch width). The shared-expert gate/up and the attention key/value pairs run as two projections instead of one paired launch. Prefill, the output head and the routed experts are unchanged. Covers every dense format of the packs (IQ4_XS, IQ3_S, Q6_K, Q5_K, Q4_K, IQ4_NL, Q8_0, Q2_0). Every GGML projection it moves must be 16-byte aligned: startup refuses a misaligned artifact, naming the flag. The hyper-connection mixers, FP8 and NVFP4 GDN layers and NVFP4 SwiGLU refuse the policy outright. Designed to work with two lanes, MTP, vision (the vision tower runs its own code, which the option does not touch) and `--partial-ram-residency` (it touches only the dense layers). Measured on an RTX 3090 (2026-11-11): the served decode path runs `ggml_mma_decode_kernel` with the flag on and not off (confirmed by `nsys`), as designed. Per-shape timing at T = 1, 2, 4, 8 across 164 (problem, T) combinations found the tensor-core route slower than dp4a on 41 of them, every one a shape with 2560 on one side (IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K at [512,2560]/[640,2560]/[2560,6144]/[6144,2560]/[10240,2560]/[12288,2560], plus IQ4_NL, Q2_0 and Q8_0 at [2560,640]) -- so this option is a mixed bag on this card rather than a clean win, and picking it needs a per-shape policy, not a blanket flag. The engine-bench decode A/B on `fn-decode-mtp` (every call, not per-shape) confirms the net effect is a loss there too: B/A median -5.46%, 1 of 12 positive, range -19.63%..+0.61%, and (expected for a numerics change) greedy ids and MTP stats both differ run to run; quality (KLD) is still unmeasured this session, no llama.cpp base file | off (dp4a) |
| `--max-concurrency 1..8` | requests that decode in the same rounds (two lanes: see below) | 1 |

Two lanes (`set NINFER_CONCURRENCY=2`, opt-in): a second request no longer waits for the first. Two requests
decode in the same rounds (plain, without MTP: speculation runs only while one request is decoding), and a lane's
prefill calls run between the other lane's decode rounds, so it pauses for up to one call (about 1.7 s per
4,096-token call). On the spike's eight-conversation agent burst it finished 6.5% sooner and cut the mean time to
first token by 19%, which is less than the 1.15x aggregate decode the design aimed for
([measurements](maintainer/flash-next-plan.md#pr-16-two-lanes)). One lane stays the default; three to eight are accepted but have not been measured on this model.

### A default expert state

The saved state (`<model>.expert-state`) is tied to the copy of the model that wrote it (its path,
size and modification time), so a fresh install, or a re-downloaded model, starts with an empty
cache. A default state is tied to the artifact id instead, which every copy of one conversion
shares, so it can ship with the model and warm the first start. The server loads files in this
order: the saved state, when it loads (it exists, belongs to this copy of the model, is intact and
has this model's expert count); else, whatever kept the saved state from loading, the default
(`<model>.expert-state.default`, or `--default-expert-state FILE`), when it exists and its artifact id
matches; else it starts empty. The default is only ever read: the server saves to the saved state
beside it, which takes over from the next start. A default of another model, another expert count
or a damaged one is skipped with a line in the log. `--no-expert-state` starts empty and does not
read the default. No default ships with any model yet, so nothing changes until one is present.

On a slow PCIe link (under half of x16 Gen3, such as a V100 eGPU) the startup then fills every
frame still free in the background: experts the state has seen first, most-used first, then the
others. A card whose frames hold every expert (Qwen4-35B-A3B with Q5_K/Q6_K experts on a 32 GB V100)
then has them all resident before the first long prompt, even with no state. Before, a fresh start
left those frames empty and the first prompts streamed experts over the link.

To make one for a release, run a representative session so the saved state fills, stop the server,
and rewrite the saved state with the artifact's identity (the tool is built with the apps, in
`build/tools/`):

```
ninfer-qwen4-exp-expert-state-export <model>.expert-state <model>.expert-state.default <model>.ninfer
```

It reads the artifact id from the model and refuses a saved state written for another copy; pass
`--artifact-id <32 hex digits>` in place of the model path to skip that check. Not yet measured on a
GPU: how much a default warms the first start.

### Vision residency

`--vision` keeps the Vision tower, its encode workspace and the item handoff resident for the
process lifetime. `--vision-residency overlay` removes that cost on memory-tight cards: the tower
lives in pinned host memory, the sequence plan reserves nothing for Vision, and each image is
encoded inside a bounded window whose device memory is borrowed for the duration of the encode.

A window is funded from free KV pages when they cover it. Those pages hold nothing, so nothing is
copied, the text weights stay mapped, and the encode runs on its own stream while other lanes keep
decoding: the window is opened as soon as the image's prefill unit is licensed, after every other
lane's unit for that round, and the lane yields its prefill turn until the encode completes. When
free pages fall short, cached context is reclaimed (demoted or released) to make room; the window
never revokes a paused request's snapshot or pauses another request. The pages are out of
circulation while the loan is open, and any request that then finds itself short of KV pages first
waits for the encode to finish and the pages to return, so a loan never causes an eviction or a
preemption of its own.

When free pages cannot cover the window, it falls back to the evict-ranked tail of the text weights
(lm_head, token embedding, draft head, MTP head), restored from a pinned mirror before the prefill
unit ends. That window is exclusive: the borrowed weights are unmapped, so nothing else runs until
it closes. The fallback is always available, so a vision request never fails for lack of memory,
and a KV cache smaller than one window simply uses it for every image.

Either way the window streams the tower through two layer slots, lands the embeddings in pinned
memory, and the prefill then uploads only each chunk's embedding columns. A follow-up turn over the
same image reuses the prefix and opens no window. Embeddings are produced by the same kernels on the
same bytes, so completions are identical between residencies. `--vision-max-merged N` bounds one
item's merged tokens (media above it is downscaled at preprocessing) and sizes the window. The
request log line reports `overlay=<windows>x<conc|excl|mixed>[+ahead] <ms> (evict <MiB> <ms>,
restore <ms>, staged <MiB>)`, where `+ahead` marks windows that encoded beside other lanes' work,
and the JSON record carries `vision_overlay`, including `exclusive_windows` and `ahead_windows`.

Muse Glimmer 1.5 takes images the same way, from an artifact with
[its vision tower](weight-conversion.md#muse-glimmer-15-images), in user messages and tool results. An image
takes up to 4,096 tokens (3.2 megapixels); larger ones are scaled down. It takes no video: send frames as images.
Its tower is 3.6 GiB, so use overlay residency on a 24 GB card, as the tuned settings do. A 1280x720 image adds
about 0.5 s of encoding before the first token ([measurements](performance/measurement-log.md#muse-glimmer-15-images-encode-in-40-less-time-rtx-3090-2026-12-30));
`--vision-max-merged` makes images smaller and faster.

## Endpoints

| Method and path | Behavior |
|---|---|
| `GET /health` | process health and build version (see [Server version](#server-version)) |
| `GET /v1/load` | serving capacity, current load, and monotonic token counters (see [Load](#load)) |
| `GET /slots` | each execution lane's state and progress, in llama.cpp's array shape (see [Slots](#slots)) |
| `GET /metrics` | Prometheus counters, gauges and latency histograms, plus llama.cpp-compatible series (see [Metrics](#metrics)) |
| `GET /dashboard` | a live dashboard page for a browser, drawn from `/metrics`, `/v1/load`, `/slots` and `/v1/models`, with copyable model names and client settings (see [Dashboard](#dashboard)) |
| `GET /chat` | a browser page to chat with the served models (see [Chat page](#chat-page)) |
| `GET /dashboard/history` | a browser page over the saved history (see [History](#history)) |
| `GET /v1/history`, `/v1/history/timeline`, `/v1/history/requests`, `POST /v1/history/clear` | the saved history as JSON (see [History](#history)); 404 `history_disabled` without `--history` |
| `GET /v1/models` | configured OpenAI model alias, effective context limit (`max_model_len`/`context_window`/`context_length`) and input modalities (see [Model discovery](#model-discovery)) |
| `GET /v1/models/{id}` | lookup of the same model object by its alias |
| `GET /props` | read-only llama.cpp-style server properties (see [Model discovery](#model-discovery)) |
| `POST /v1/chat/completions` | OpenAI-style chat generation |
| `POST /v1/responses` | OpenAI Responses Core generation, state, typed Items, and SSE |
| `POST /v1/responses/input_tokens` | Responses prompt-token count without generation |
| `GET /v1/responses/{id}` | retrieve a locally stored terminal Response |
| `DELETE /v1/responses/{id}` | delete a locally stored Response |
| `GET /v1/responses/{id}/input_items` | list that Response's normalized input Items |
| `POST /v1/messages` | Anthropic-style message generation |
| `POST /v1/messages/count_tokens` | checkpoint-native expanded input-token count |
| `GET /v1/replies` | the reply to an earlier request, by its `Idempotency-Key` (see [Lost connections](#lost-connections-and-repeated-requests)) |
| `POST /v1/replies/cancel` | stop that reply and forget it |

Every OpenAI-compatible response carries a unique `x-request-id` header, including streaming and
error responses. Anthropic endpoints use their separate `request-id` contract.

All three generation SSE endpoints emit the standard `: keep-alive` comment after five seconds
without a protocol event. The comment is transport-only: SSE clients ignore it, and it does not
change generated text, event ordering, usage, stored Responses, or request logs. On Linux, accepted
connections also use TCP keepalive and a 15-second `TCP_USER_TIMEOUT`; together with the heartbeat,
a dead or unacknowledging peer is normally cancelled within about 20 seconds, including while the
request is waiting or prefilling. A peer whose TCP stack remains connected and acknowledges data
cannot be distinguished from a reading application; proxies must close their upstream NInfer
connection when the downstream client disappears.

The HTTP transport is thread-per-connection, and a worker stays with a connection for its whole
life, including the idle window between keep-alive requests. The pool therefore reserves one base
worker per admissible request (`max_concurrency + max_pending_requests + 1`) and grows on demand up
to 64 further workers for connections that are merely open; the extra workers retire once idle.
Without that headroom a client-side connection pool of otherwise idle sockets occupies every worker
and the server accepts real requests strictly one at a time.

### Lost connections and repeated requests

Normally a reply belongs to its connection: if that drops, the server stops writing, and sending the request again
starts from nothing. Add an `Idempotency-Key` header, a new random value for each request, and the server runs that
request once however often it arrives. It works on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`, streamed
or not, and under the [router](#several-models-router). Requests without the header behave as before.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: 5f0c8a1e-7f0e-4d6b-9a53-2c4b1f6f7a10' \
  -d '{"model": "qwen3.8-27b", "stream": true, "messages": [{"role": "user", "content": "Hello"}]}'
```

- **Send the same request again** and it joins the reply being written, or gets the finished one. Either way the reply
  comes from its first byte, with an `Idempotent-Replayed: true` header.
- **`GET /v1/replies`** with the same header does that without sending the request body again. It answers
  `404 reply_not_found` when the server has nothing under the key.
- **If everyone hangs up**, the server goes on writing for two minutes, then cancels. The reply takes up a lane
  meanwhile, so a client that no longer wants it should say so with **`POST /v1/replies/cancel`** and the same header.
- A finished reply is kept for 10 minutes. Errors refused with an HTTP status are not kept, so those can be retried
  under the same key. A stream that reports an error part-way is kept like any other; use a new key to try that again.
- The same key with a different body or path is refused with `422 idempotency_key_reused`. Keys are 1 to 255 printable
  ASCII characters.

Replies are kept **in memory only**, never on disk. `--reply-replay-mib` bounds the memory of the finished ones together (64 MiB by
default, oldest dropped first; `0` turns the feature off and ignores the header). A streamed reply takes a few hundred
bytes per event, far more than its text. Replies still being written come on top of that limit. A restart forgets them all.

A key is private to the API key it was sent with. Users who share one API key can collect each other's replies if they
know the `Idempotency-Key`, so use random ones. A gateway that puts many users behind one API key should add the
user to the key, or not pass the header on.

### Model discovery

`/v1/models` lists one model object:

```json
{"id": "qwen3.8-27b", "object": "model", "created": 1790000000, "owned_by": "ninfer",
 "max_model_len": 65536, "context_window": 65536, "context_length": 65536,
 "architecture": {"input_modalities": ["text", "image", "video"], "output_modalities": ["text"]}}
```

The context limit is `--max-context`, mirrored under the vLLM/llama.cpp, Anthropic, and
OpenRouter/Ollama field names. `architecture` uses the OpenRouter shape that llama.cpp's router-mode
`/models` also emits; `input_modalities` lists `image` and `video` only when the server runs with
`--vision`, and is `["text"]` otherwise.

A server started with [LoRA adapters](#lora-adapters) or grafts also names them, so that an app can offer them: `loras` with
`default_lora`, and `grafts` with `default_graft` (an empty default means none). File paths are not shown. A router's entries carry
the same information in `status.args` and `alias_fields`.

`GET /props` serves clients that discover a llama.cpp server. It is read-only and fills only the
llama.cpp fields NInfer can state truthfully:

```json
{"default_generation_settings": {"n_ctx": 65536,
   "params": {"n_predict": -1, "max_tokens": -1, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
              "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}},
 "total_slots": 1, "model_alias": "qwen3.8-27b", "model_path": "models/qwen3_8_27b.ninfer",
 "modalities": {"vision": false, "audio": false}, "build_info": "ninfer 0.14.3-rtx3090"}
```

`n_ctx` is `--max-context` and `total_slots` is `--max-concurrency`. `n_predict` and its alias
`max_tokens` are the [default output limit](#default-output-limit): `-1`, llama.cpp's "no fixed
cap", when a request may run to the remaining context, or the `--default-max-tokens` cap. `--max-output-tokens` bounds either, so it is reported instead when it is smaller or when
no default is set: the largest budget any request can get. The sampler is the loaded model's preset
for the default thinking mode (thinking unless `--no-thinking`) under the process sampling flags and
`--greedy`; request fields still override it per request. `seed` appears only with `--seed`, since
requests otherwise draw a fresh random seed. `model_alias` is the public model id and `model_path`
the artifact path the server was started with. `build_info` is `ninfer <version>` (see
[Server version](#server-version)). There is no `chat_template` or
writable `POST /props`, and llama.cpp's non-`/v1` route aliases are not served. `GET /slots`
follows llama.cpp's array shape (see [Slots](#slots)).

### Server version

The running build is reported four ways, all from the same string: `ninfer-serve --version` (and
`ninfer --version`) print it and exit without loading a model; `GET /health` returns it as
`{"status": "ok", "version": "0.14.3-rtx3090"}`; every response, including the `503` during model
load and `401` failures, carries an `X-NInfer-Version` header; and the `server_start` log record
and `/props` `build_info` include it.

The string is the repository's `VERSION` file. A build from any other commit appends
`+<9-char commit>` (`0.14.4-rtx3090+1a2b3c4d5`), and uncommitted changes to tracked files append
`-dirty`, so a development binary is never mistaken for the release it descends from. A build
without git metadata, such as a `git archive` snapshot, reports `VERSION` alone, which is why a
release must be built after `VERSION` is set.

### Startup readiness

The server binds its port and starts accepting connections before the Engine has loaded weights
and finished warmup, so a port clash is reported in milliseconds rather than after loading. Every
route -- including `/health`, `OPTIONS`, and requests that would otherwise be unauthenticated --
answers `503` with `Retry-After: 2` until warmup completes, in the target's own error shape (only
the static [dashboard](#dashboard) page is served meanwhile, and it shows the `503` its polls get):

```json
{"error":{"message":"The model is still loading. Retry shortly.","type":"service_unavailable","code":"model_loading"}}
```

`POST /v1/messages` and `/v1/messages/count_tokens` receive the Anthropic envelope instead, with a
`request_id` field and a `request-id` header, matching every other error response on those
endpoints:

```json
{"type":"error","error":{"type":"api_error","message":"The model is still loading. Retry shortly."},"request_id":"req_..."}
```

A readiness probe should poll `GET /health` (or any endpoint) and expect `503` until the model is
ready rather than treating an accepted TCP connection as a signal of readiness.

After startup, an internal host-side failure fails only the requests that were running or being
admitted, clears the context cache, and keeps serving: queued requests stay queued, and a paused
request keeps its place but gives up its saved snapshot and resumes by recomputing its prompt and
output. Each such recovery is counted in `ninfer_engine_recoveries_total` and as a top-level
`engine_recoveries` counter on the request log's `throughput` event, and `GET /health` stays `200`.
A failure confined to admitting one request (planning it or starting its binding) fails that
request alone and is not a recovery. `GET /health` turns `503` for good only when the engine cannot
prove a clean recovery (cleanup fails, or the GPU memory and host cache in use do not return exactly
to their state after startup), when the GPU itself reports an error, or after three failures in a
row (each less than 30 seconds after the previous one, with no request completing between them);
the server then needs a restart. Every such failure is logged at error severity with the exception
text, the execution unit (`boundary`, `admission`, `control`, `prefill` or `decode`), the affected
request ids and lanes, and the streak count; a latch is logged `FATAL`, and `ninfer-serve` exits
with status 3 after a five second grace period (so in-flight error responses flush and `/health`
answers 503 meanwhile) for a supervisor to restart. `--no-exit-on-engine-failure` keeps the
process alive instead, answering `503`. The exception text is operator diagnostics and is never
sent to clients; the request log's `request_error` record carries it for requests that failed this
way.

### Load

`GET /v1/load` is a cheap, pollable snapshot for load balancers and gateways that schedule across
several servers. It requires the API key when one is configured, answers `503 model_loading` until
warmup completes like every other route, and reads only the Engine's already-published runtime
counters and the ingress count, so polling it does not wait on or delay the GPU executor.

```bash
curl http://127.0.0.1:8080/v1/load -H 'Authorization: Bearer local-secret'
```

```json
{
  "object": "ninfer.load",
  "model": "qwen3.8-27b",
  "uptime_seconds": 812.4,
  "capacity": {"max_concurrency": 4, "max_pending_requests": 32, "max_admitted_requests": 36,
               "max_context": 65536, "kv_capacity_tokens": 131072, "kv_capacity_pages": 2048,
               "kv_page_tokens": 64, "device_state_slots": 8, "host_context_bytes": 17179869184},
  "requests": {"admitted": 6, "running": 4, "prefilling": 1, "decode_ready": 3, "waiting": 2,
               "paused": 0, "replaying": 0, "materializing": 0, "prefill_backlog_seconds": 14.2,
               "queue": [{"id": 311, "prompt_tokens": 18240, "waited_s": 4.1},
                         {"id": 312, "prompt_tokens": 96, "waited_s": 0.3}],
               "queue_total": 2},
  "occupancy": {"device_main_kv_pages": 1500, "device_main_kv_tokens": 96000,
                "device_state_slots": 5, "host_context_bytes": 2684354560,
                "host_state_slots": 7, "host_kv_bytes": 2147483648},
  "counters": {"computed_prefill_tokens": 48200113, "committed_decode_tokens": 6120452,
               "reused_prompt_tokens": 30911840, "decode_rounds": 861307,
               "decode_row_rounds": 2448180},
  "host": {"active_seconds": 3120.4, "device_wait_seconds": 41872.9},
  "last_request": {"completion_tokens": 24, "generation_wall_seconds": 0.17,
                   "inter_token_seconds": 0.0074, "decode_host_seconds": 0.012}
}
```

- `uptime_seconds` counts from the moment the server became ready, not from process start.
- `capacity` is fixed once the Engine is ready. `max_admitted_requests` is
  `max_concurrency + max_pending_requests`, the ingress bound described in
  [Execution behavior](#execution-behavior); `kv_capacity_tokens` is the resolved page-aligned Main
  KV pool and `kv_page_tokens` its page size.
- `requests.admitted` counts requests holding ingress capacity, from preparation until the response
  is released; a new generation request is rejected with `server_overloaded` (HTTP 429, or 529 on
  Anthropic endpoints) when it would exceed `max_admitted_requests`. `running` counts occupied
  execution lanes (at most `max_concurrency`), of which `prefilling` counts the lanes with prompt
  left to prefill, `replaying` the lanes rebuilding a paused request's state, and `decode_ready` the
  lanes in the decode batch. `waiting` counts requests submitted to the Engine FIFO that have not
  been admitted to a lane yet. `paused` counts admitted requests that resource pressure paused; they
  hold no lane and resume in their original order. `prefill_backlog_seconds` is the prefill time the
  Engine's context-cost model predicts is ahead of a new request: what the resident prefills have left
  plus what each queued request costs from scratch (a cache hit makes it cheaper). It leaves out decode
  and paused requests and is 0 when idle, so a gateway choosing between servers can prefer the smaller
  backlog; it is a prediction from the machine's fitted costs, not a promise.
- `requests.queue` lists the waiting requests, oldest first: the Engine request `id` (the
  [structured request log](#structured-request-log)'s `engine_request_id`), its `prompt_tokens`
  and the seconds since it was submitted (`waited_s`). It lists at most the first 64;
  `queue_total` counts them all and equals `waiting`. Paused requests are not in it. Oldest first
  is arrival order, not necessarily the order they start: the bypass allowance and
  `--admission-affinity` can admit a later waiter ahead of older ones.
  `tools/bench/serve_soak.py` assumes arrival order when it takes queued time off its stall clock,
  so with overtaking it may credit the wrong requests (its header explains how).
- `capacity.host_context_bytes` is the one pinned Host budget (see
  [Automatic host cache](#automatic-host-cache)). `occupancy` reports current Main KV pages (and
  tokens), Device StateImage slots, and the Host context bytes in use, including destinations
  reserved for transfers in flight; `host_state_slots` and `host_kv_bytes` break that Host figure
  down and must not be added to it. Main KV occupancy includes retained reusable prefixes, which the
  scheduler reclaims under pressure, so a full pool does not by itself mean new requests will wait.
- `counters` are monotonic since startup; derive rates by differencing two polls.
  `computed_prefill_tokens` excludes prefix-reused prompt tokens (reported separately in
  `reused_prompt_tokens`). `committed_decode_tokens` counts tokens committed by decode rounds and
  excludes each request's first token, which prefill emits; with speculative decoding a round commits
  several tokens per row. `decode_row_rounds` is the sum of decode batch sizes over `decode_rounds`.
- Gauges and counters come from the snapshot the Engine publishes at execution boundaries, so they
  can trail the instant of the poll by up to one boundary.
- `host` is cumulative Engine host-active seconds since startup (device wait excluded) and,
  separately, seconds the host thread waited on the device. Take two polls and divide the host delta
  by the interval to see how host-bound the Engine is.
- `last_request` is the pace of the last finished request that produced at least two tokens, or
  `null` before the first. `inter_token_seconds` is first-to-last token wall time over the token
  gaps. A healthy Engine stays in milliseconds; an Engine that stalls for seconds right after every
  first token reports whole seconds even for a short answer while `/health` stays 200, so a
  supervisor can restart on, say, `inter_token_seconds > 0.25` for several consecutive polls.

### Slots

`GET /slots` shows what each execution lane is doing, for clients that probe a llama.cpp server's
`/slots` and for watching a long prefill. Like `/v1/load` it requires the API key when one is
configured, answers `503 model_loading` until warmup completes, and reads only the snapshot the
Engine already publishes at every prefill step and decode round, so polling it never waits on the
GPU executor. The body follows llama.cpp's shape, a top-level array with one object per slot
carrying llama.cpp's `id`, `is_processing` and `n_ctx`, and adds NInfer's progress and
speculative-decoding fields:

```json
[{"id": 0, "is_processing": true, "state": "prefill", "request_id": 7, "n_ctx": 65536,
  "prompt_tokens": 4096, "prompt_done": 3072, "reused": 2048, "generated": 0, "n_ctx_used": 3072,
  "tokens_per_second": 0.0, "drafted": 0, "accepted": 0, "relaxed_kept": 0},
 {"id": 1, "is_processing": true, "state": "decoding", "request_id": 5, "n_ctx": 65536,
  "prompt_tokens": 100, "prompt_done": 100, "reused": 0, "generated": 41, "n_ctx_used": 141,
  "tokens_per_second": 62.5, "drafted": 48, "accepted": 30, "relaxed_kept": 2}]
```

- There is one entry per execution lane (`--max-concurrency`). `id` is the lane, and `n_ctx` is
  `--max-context`, the context any one request may use. `request_id` is the Engine request id that
  the [structured request log](#structured-request-log) records as `engine_request_id`, or `null`
  on an idle lane, whose counts are all 0.
- `state` is `idle`, `prefill` (the lane is prefilling its prompt, or rebuilding a paused request's
  state) or `decoding` (the prompt is done and the lane is producing tokens); `is_processing` is
  `state != "idle"`. A lane being paused reports the phase it was in: the rebuild it interrupted,
  or else the phase it resumes in.
- `prompt_tokens` is the request's prompt. `prompt_done` is how much of it the lane holds so far,
  `reused` (the prefix taken from the context cache) included, so `prompt_done / prompt_tokens` is
  the prefill progress and the two are equal once prefill is done. `generated` counts committed
  output tokens, the first included, and `n_ctx_used` is `prompt_done + generated`. While a lane
  rebuilds a paused request's state, `prompt_done` and `n_ctx_used` stay where they were: the
  replayed tokens are counted separately (`replayed_tokens` in the request log).
- `tokens_per_second` is the lane's tokens after the first over the time since the first, so it
  includes any pause; it is 0 until the second token.
- `drafted`, `accepted` and `relaxed_kept` are the request's speculative-decoding counts so far:
  draft tokens offered, drafts accepted, and the accepted drafts that
  [relaxed drafting](#relaxed-drafting) kept (a subset of `accepted`). All are 0 without a draft
  source.
- Requests waiting for a lane are not slots: `/v1/load` lists them under `requests.queue`.
- The snapshot can trail the poll by up to one prefill step or decode round, so a long decode round
  or prefill chunk shows as a pause in the counts.

### Dashboard

Open `http://127.0.0.1:8080/dashboard` (your `--host` and `--port`) in a browser for a live view of
the server. It is one page built into `ninfer-serve`, with nothing fetched from elsewhere, so it
works offline. Once a second while its tab is in front (every five seconds in the background, so the
tab title and alerts keep working) it reads `/metrics`, `/v1/load`, `/slots` and `/v1/models` from the
same server and shows:

- the current decode and prefill tokens/s, each with a small trend line in its tile, from
  `ninfer_decode_tokens_total` and `ninfer_prefill_tokens_total` (prefix-cache hits excluded).
  Under the Decode, Prefill, Draft acceptance, GPU power and GPU temperature tiles a line gives the
  median, mean and max over the chart window (2 minutes, 15 minutes or 1 hour, the toggle above the
  charts). Decode and prefill count only the seconds that read above 0, so a quiet server does not
  drag them down;
- draft acceptance: the figure since startup (`off` without a draft source) and a chart of each
  second's accepted / drafted tokens;
- running and waiting requests, and the share of the Main KV pool in use (retained prefixes
  included, as in `/v1/load`'s `occupancy`);
- GPU power (with a chart), utilization, VRAM in use by every process on the card, and core
  temperature, from the `ninfer_gpu_*` gauges (`-` when NVML gives no reading);
- a **Models & client setup** bar under the tiles. It starts open on a server that has not served a
  request yet, to show a first client how to connect, and folds to a single line (the model and base
  URL) once the server has served anything. Click the bar, or the model name at the top left, to
  open or close it; the browser remembers that choice for this address and it then wins over the
  automatic rule. Using the panel (sending a test message, picking a model, LoRA or graft) keeps it
  open for the rest of the visit, so the test message's own request does not fold it away. It holds:
  - **Models on this server**, from `GET /v1/models` (re-read every five seconds): each model's
    name, context length, input modalities and, in router mode, its state (`loaded`, `loading`,
    `sleeping`, `unloaded`), its other names (**Also called**) and its **Variants**: the LoRA
    adapters and grafts it was started with (`--lora`, `--graft`). An alias that stands for a variant (`alias-lora`, `alias-graft`) is shown on that
    variant's chip rather than as a plain alias, so nothing appears twice. Click a name or alias to
    copy it; click a variant to pick that model with it below. A snippet for a client that cannot
    send `lora` or `graft` uses the variant's alias as the model name when there is one. In router mode each row
    also has **Load**, **Sleep**, **Wake** and **Unload** buttons that call `POST /models/load`,
    `/models/sleep` and `/models/unload`; Unload asks for a second click to confirm. These buttons
    change which model holds the GPU, so they need the API key like any other write;
  - **Connect a client**: the base URL (`<this address>/v1`), model name and API key, each with a
    Copy button, a **LoRA** picker (always shown; on a model without adapters it is disabled and
    says how to add one with `--lora`), a **Graft** picker when the model has grafts (each picker
    starts on the server's `--default-lora` / `--default-graft`), and a ready-to-paste snippet for
    the model picked in the list. A picked LoRA or graft goes into the snippet as the request's
    `lora` / `graft` field (`extra_body` for Python, `requestOptions.extraBodyProperties` for
    Continue); the formats that cannot carry a per-request field say so under the snippet. The formats are
    curl, the OpenAI Python library, environment variables, Claude Code (the Anthropic-style
    `/v1/messages` endpoint), Open WebUI, Continue, Cursor, a Pi `models.json` entry and a generic
    JSON config. The key shown is the one saved in this browser (the one you gave the page with
    **Use key**), or the placeholder `YOUR_API_KEY` when none is saved, so treat a copied snippet
    like a password;
  - **Try it**: **Send test message** sends one short `POST /v1/chat/completions` to the picked model,
    with the picked LoRA and graft, and shows the reply with the tokens and time it took, so a first client can see the whole path
    work. It runs a real request, loading the model first if a router has it unloaded;
- one row per lane from `/slots`: its state, request, prompt progress with the reused prefix,
  generated tokens, context use against `--max-context`, tokens/s and accepted drafts; and below
  them the requests waiting for a lane, from `/v1/load`'s `requests.queue`. On a server that has not
  served anything the lanes panel says so and points to the setup bar;
- **Charts** (decode, prefill, draft acceptance, GPU power) over the chosen window, and **Activity**:
  a timeline with a row per lane and a bar per request (purple while it reads the prompt, teal while
  it writes the reply; hover for the numbers, click to open the lane), and the last ten finished
  requests with their prompt size, share reused, tokens generated, time taken and tokens/s. The page
  works these out from its own polls, so a request that starts and ends between two polls (under a
  second) can be missed, and a request already running when the page opened shows its time with a
  `+`. Both panels fold, and the browser remembers whether they were folded.

Tools above the charts and in the header:

- **Pin baseline** remembers the current medians; the tiles then show how later ones compare
  (`vs pinned (180): +12%`), which suits an A/B run. **Clear baseline** stops comparing. The
  baseline notes which model it was pinned on;
- **Copy status** copies a plain-text summary (model, decode, prefill, draft acceptance, power,
  temperature, VRAM, requests, context memory) for a note or a bug report. **Download history**
  saves the samples the page holds as a CSV file;
- **Pause charts** freezes the charts and timeline so you can look closely;
- **Theme** switches between automatic, light and dark; **Dense** shrinks type and spacing;
  **Display mode** shows big numbers only, in full screen where the browser allows it, with the cursor
  hiding after three seconds (press `Esc` or **Exit display mode** to leave);
- **Alerts** is off until you turn it on; the browser then asks once for permission and shows a
  desktop notification when a problem appears (a long wait for a lane, a hot GPU, memory nearly
  full) while the tab is in the background. The same problem does not repeat until it has cleared;
- the tab title shows the current state (`214 tok/s · NInfer`, `Idle · NInfer`, a warning sign when
  something needs attention) and the tab icon is a coloured dot to match;
- keyboard shortcuts, when you are not typing in a field: `m` models & setup, `p` pause, `r` change
  range, `c` copy status, `f` display mode, `t` theme, `d` dense.

The page keeps up to an hour of its readings and the recent requests in the browser's local storage
for this address (a few hundred KB), so a reload or a reopened tab still shows what happened;
a gap is drawn for any time the page was not polling. Rates are differences between two polls of
the counters, and the counters advance at prefill steps and decode rounds, so a second can read high
or low next to its neighbours. An hour of samples at the one-second rate is about 3,600 points per
chart.

**The stage** at the top shows what the server is doing: a small graphics card that prompts fly into and replies fly out
of, one rail per lane, at the speed each lane really ran over the last second. Point at a rail for its request and click it
for the details. It counts every token written since the server started, keeps the best speed this browser has seen
(a five-second average) and says so when it is beaten. The animation is drawn by the browser, usually on the same GPU as the model, so it
runs at 30 frames a second only while something moves, and not at all in a background tab. While a model writes, watching it costs about 1% of
the speed (27B on an RTX 3090 that also draws the screen). **Pause animation** stops it for good, here and on the other pages,
and a system set to reduced motion gets a still picture.

**Themes.** Light, dark or whatever the system uses, plus Terminal and Synthwave for fun. The choice holds for all three pages.

**The key.** The page itself is served without `--api-key`, since it holds no data, but everything
it polls needs the key. If the server has one, the page says so: type the key into the field at the
top and press Enter or **Use key**. The page sends it as `Authorization: Bearer` on its own
requests and saves it in the browser's local storage for that address (host and port), so it is still there after
a reload, closing the tab or coming back weeks later; **Forget key** clears it. Anyone using the same browser profile can read it from there. `scripts/run.sh` and `scripts/run.bat` print a ready-to-open link ending in `#key=...`;
the part after `#` is never sent to the server, and the page saves the key and removes it from the address bar
right away. The status endpoints still need the key. On a server without a key the
[Host check](#host-and-origin-checks) applies to the page like every route, so open it by a name
the server answers to (or an address); its requests go to its own origin, so they pass the Origin
check.

The page is served with a `Content-Security-Policy` that lets it run only its own inline script and
style and connect only to its own origin, forbids framing it, and with
`X-Content-Type-Options: nosniff`. Under the [router](#several-models-router) the router serves the
page itself, and what it polls answers for the model that last served.

### Chat page

Open `http://127.0.0.1:8080/chat`, or **Chat** at the top of the dashboard, to talk to the model without
installing anything. The [launchers](launchers.md) print the link and open the page for you once the model is ready.

- Replies appear as they are written, with their thinking folded away, tables, formulas and code with copy and save
  buttons. While a long message is being read, the page shows how far the model has got.
- Code longer than 24 lines is folded to its first lines once it is written; **Show all** opens it. While it is being written you
  see its newest lines and a count. Scroll up in it to read and it holds still; scroll back to its end to follow again.
- Add pictures (when the server runs with `--vision`) and text files by button, paste or drag and drop.
  Other files, such as PDF, are refused with a hint.
- If the connection drops, for example because a phone was locked or changed network, the page picks the reply up where
  it was. It does the same after a reload. The server goes on writing for two minutes with nobody connected.
- **Try again** and **Edit** keep the earlier version: the arrows under a message switch between them.
- **Preview**, under a finished reply and on each block of HTML or SVG, runs the page beside the chat, with restart and full screen. If the page
  fails, **Ask for a fix** writes the question for you to send.
- On a server with [LoRA adapters](#lora-adapters), pick one, or none, beside the model. You can switch in the middle of a
  chat, or press **Try again** after switching to compare the two answers. Each reply says which it used. The first message
  after a switch takes longer in a long chat, because the model has to read it again.
- Choose the model, how long it thinks and, under **Style**, standing instructions for the chat.
  Under the router the list includes every model and alias, and asking one that is not loaded loads it.

**Where chats are kept.** Only in that browser, in its IndexedDB for this address: the server writes none of them to disk, and
another browser or device does not see them. It keeps each new reply in memory for up to 10 minutes, so the page can
[go back for it](#lost-connections-and-repeated-requests). Clearing the browser's site data deletes them; **Style > Save this chat
as a file** writes one as Markdown. The server still sees each request, as from any client.

While a reply is on its way, a small chip shows whether the model is waiting, reading, thinking or writing, with its
latest thought or its speed beside it. New words are let out evenly, about a third of a second behind the server. Watching it
costs about 0.6% of the speed (same card and model). All of this stops with **Pause animation** on the live page, or with the system's own "reduce motion" setting.

The page is an ordinary client of `/v1/chat/completions` and needs the same API key as the
[dashboard](#dashboard). What a model writes is shown as text, and pictures a reply links to
are not fetched. It runs only when you press **Preview**, in a sandboxed frame served from `/chat/preview`: it cannot read
your chats, the API key or anything from this server, or load anything from the internet. So a page that needs a library from a
CDN does not work there. Browsers have no rule against WebRTC; the preview takes it away, but a page built to get round
that could still send out what you type into it. In Chrome a page stuck in a loop does not stop the chat: press **Close**.
A running game uses the GPU too: one drawing 102 frames a second on the RTX 3090 that also ran the 27B slowed replies by
9% (114 to 104 tokens/s).
Its `localStorage` lasts until the page reloads, `alert` shows as a note and `confirm` always answers yes.

### History

The dashboard shows what is happening now. To keep a record across restarts, start the server with a
file to keep it in:

```bash
ninfer-serve model.ninfer --history ninfer-history.db
```

Then open **History** at the top of the dashboard (`/dashboard/history`): tokens written and read, requests,
speeds and GPU energy over a day, a week, a month, a year or all time; every request kept, sortable by slowest
or largest, with where its time went; records, busiest hours and totals per model. Click a column of
the chart to zoom into it. **Download requests** saves the listed period as CSV, and **Clear history** empties the file.

- **It is off by default**, and it stores numbers only: times, token counts, speeds, the model, the
  API used and how the request ended. It never stores prompts, replies, file names or client addresses.
- **The file has a size limit**, 256 MiB unless `--history-max-mib N` says otherwise (at least 8). Near the limit the
  oldest individual requests are dropped first; the totals stay. Totals are kept every 10 seconds for 3 days,
  every 5 minutes for 90 days and every 30 minutes after that, which takes about 2 MiB a year. SQLite's write-ahead file
  beside it (`-wal`) can add a few MiB.
- **Energy is the whole card's**, counted only while a request runs (to about a second). Time between requests is left out, but a game
  running at the same moment is included, because the card reports one figure for everything. When two models of a
  router work at once it is counted once, under either of them.
- Under the router all models share the one file.
- If the file cannot be written later on (a full disk, say), the server logs it and keeps serving.

`GET /v1/history` returns the totals, by day, hour of the week and model; `/v1/history/timeline?from=&to=&points=`
the totals over time; `/v1/history/requests?from=&to=&sort=&limit=&offset=` the requests. Times are Unix milliseconds;
`tz` is the reader's offset from UTC in minutes, followed where clocks change by each change as
`,<Unix milliseconds>:<minutes>`, oldest first (`tz=60,1774746000000:120`), and `model` picks one model. They need the API key like every endpoint,
and `POST /v1/history/clear` needs the admin key if there is one.

### Context store

`--context-store DIR` makes the context cache survive a restart or a crash. It is off by default
and needs somewhere to hold checkpoints: a Host context cache (the default 8 GiB,
`--host-context-mib` or `--auto-host-cache`), or a disk tier (`--context-nvme-mib N`, which also
works with `--host-context-mib 0`), because stored sessions come back into that tier. What is stored is one retained conversation
(continuation) at a time: its recovery points (the endpoint of the last turn, the point where the
next turn's input starts, any long anchors) with their KV pages and recurrent states, byte for byte
what the Host tier would hold for them. Public shared prefixes (a system or tools prompt that the
cache keeps as one entry for every conversation that starts with it) are stored too, each as an
image of its own, written as soon as the cache has captured one (at most one a second, while the
writer is idle, busy or not: it is a short copy of a few thousand tokens and one recurrent state,
counted in `ninfer_context_store_shared_export_seconds_total`), so after a restart, or on a new
box that shares the bucket, the first request of every tenant on that prompt starts warm. Prompt
grafts are installed context and are never stored, and neither are progress anchors
(`--progress-anchors-shared`): an anchor insures one conversation's long prefill against a
cancellation, its retry finds it in memory, and the conversation's own image holds the same pages
once the request ends. A conversation is written to `DIR`

- in the background once it has been unused for `--context-store-idle-seconds` (30 s) and has
  changed since it was last written, so a crash loses at most that much of a conversation,
- when the cache is about to evict it (write-on-evict): a conversation not idle long enough to have
  been written, or changed since, is copied out and queued for the store just before its points are
  released, so it comes back by hydration instead of a full prefill, and
- at shutdown, for every conversation not already stored, most recently used first, within
  `--context-store-flush-seconds` (60 s), and
- when the router unloads the model (a model switch, `--unload-idle-seconds`, `POST
  /models/unload`): the same write, with the same eligibility and size limits, before the model is
  torn down, within the smaller of `--context-store-flush-seconds` and 20 s so a switch is not held
  up. A failed write never stops the unload. One that runs out of time is logged, and the
  shutdown write above still covers what is left as the Engine stops, as it did before; see
  [Several models (router)](#several-models-router).

With `--context-store-idle-seconds 0` there are no background writes; eviction and shutdown still
write.

#### When the store writes, and the RAM it takes

A deep session's image is several GB (a 341K-token Qwen4-35B-A3B conversation was 4.06 GiB). The
store never needs it whole in RAM:

- **Streamed when nothing runs.** When the server has no request queued or running, a session (or a
  shared prefix, or everything at shutdown or a router unload) is written straight from the context
  cache to the store, one 32 MiB chunk at a time. It reads the session twice, once to find which
  chunks the store lacks so it makes room for exactly those, then to write them. It holds one chunk,
  the image's header and the cache's transfer buffers (a few hundred MB at most; the Qwen3.8-Flash-Next
  and Qwen4 RAM ledger plans it). A request that arrives stops the write at once; the session is written
  again later (`ninfer_context_store_streams_abandoned_total`). The exception is a write that
  had to evict older sessions to make room on the disk: it runs to the end (seconds for a deep
  session), so what was given up for it is not lost. Qwen3.8-Flash-Next and Qwen4 stream;
  the other models copy the image out as below.
- **Copied out while requests run.** An idle session written while other requests run, a write-on-evict
  and a shared prefix written mid-traffic are copied into RAM for the background writer, as before.
  What the writer holds (queued images, the one it is writing and the buffer it keeps for the next) is
  capped by `--context-store-buffer-mib` (no cap by default on models other than Qwen3.8-Flash-Next and Qwen4, which
  cannot stream a session that is over it; v0.26.0 and v0.27.0 capped them at 2 GiB). Every image is sized before it is copied, and one that would go past it is not copied out: an idle
  session waits and is streamed once the server is idle, an evicted one is recomputed if it comes back
  (`ninfer_context_store_buffer_refusals_total`), and shorter sessions behind it are still written. The copy
  runs on the engine's worker while every lane waits, so while requests run, idle and shared-prefix copies take at
  most a fifth of its time. Qwen3.8-Flash-Next and Qwen4 plan the budget in their RAM
  ledger before the n-gram table takes what is left (`context store: ... GiB of RAM for images waiting
  for the disk` at start-up), so it is never taken from memory the server counted on. Before the cap, the
  writer could hold several such images at once (its queue, the one being written and a spare buffer):
  on a 60 GB V100 box serving one 300-370K-token agent conversation, the server's heap grew by about
  17 GB beyond its plan and the kernel killed it.
- **`--context-store-memory-mib N`** (default 16384) is the most RAM the store holds while serving, on
  top of the host cache: sessions on their way to the disk, sessions being read back, and the buffers
  kept for the next of either. Each copy is charged before it is made and must also leave the machine 1 GiB
  (except the writer's copies on Qwen3.8-Flash-Next and Qwen4, whose RAM ledger keeps that memory). An evicted session that does
  not fit is recomputed if it comes back; a read waits for memory at most as long as the prefill it
  saves. With a bucket a read counts the chunks it may download too, up to 768 MiB. A 150K-token session of the 27B is about 3 GB and a 240K one about 4.5 GB. In a rented
  container that shows more memory than its share of the machine, set it so that this and
  `--host-cache-max-mib` together stay inside the share. Restoring at start-up and the last writes at
  shutdown hold one session at a time besides.
- **`--context-store-quiet-seconds N`**: nothing is written in the background until the server has run
  no request for N seconds; then sessions and shared prefixes are streamed. Write-on-evict is off, and
  nothing is ever copied out for the writer while requests run, so no RAM is held for it (the ledger
  plans no budget). Shutdown and router unloads still write everything. For a box where disk writes and
  memory must not compete with serving: a crash loses what changed since the server was last quiet that
  long, and an evicted conversation is recomputed. `--context-store-quiet-seconds 900` writes after 15
  minutes without requests. The cache's eviction knows what the store holds: a conversation the store holds as it is now
is priced as the time to read it back and copy it to the GPU rather than the prefill it would
otherwise cost, so under pressure it goes before one that would have to be recomputed (when the
store is slower than prefilling it, nothing changes).

On start-up the stored images are restored into the Host tier while they fit in its free space and
until `--context-store-restore-seconds` (120 s) is spent, before the server accepts requests, in
order of value: shared prefixes first, then conversations by the prefill time they save per byte of
Host tier they take (the cost model's prefill estimate for their length, over their image size),
the most recently used first among equals. A deep conversation therefore goes before a short one
that would fill the same room, and what does not fit stays in the store for hydration. Nothing is evicted for them. A request then reuses a restored
conversation exactly as it would have before the restart, restoring it from the Host tier to the
GPU like any other Host-resident checkpoint. There is nothing for a supervisor or gateway to call.
With a bucket the same budget bounds the requests to it: the listing, each manifest read and each
chunk repair are abandoned when it runs out (the whole request, not only a stalled one), so a slow
bucket cannot hold start-up past `--context-store-restore-seconds`. Running out of time is not
counted as a bucket failure; the next refresh reads what was left.

The store is also read while the server runs. When a request is about to be admitted and the store
holds a checkpoint of that very prompt deeper than the deepest checkpoint the cache offers it (the
conversation was evicted since), and reading that image back, copying it to the GPU and prefilling
the rest is cheaper than the best start the cache offers, a background reader loads the image while
the request waits. The context cost model prices all three: the prefill and copy terms are the
calibrated ones the cache already ranks its own sources by, and the copy is of the checkpoint the
request would resume from (its state and its KV up to that point, as the cache prices the same copy
once the image is in the Host tier), not of the whole image, which can hold several of the
conversation's checkpoints. The copy count is an estimate: the KV is priced as one contiguous
run, which is how the image is laid out when the Host tier has the room, and a fragmented Host tier
splits it into more copies. The read is the whole image: a fixed 5 ms plus the image size at a rate
that starts at 1 GB/s and is refined from every read the server makes (at start-up and for requests), so a slow or a fast store volume is priced as it is
(`ninfer_context_store_read_bytes_per_second` shows the rate in use). A short gain on a large image
is therefore prefilled, and a long one is read back however deep the cache's own start is. The
reader runs out of the admission order but without holding up other requests, for at most
`--context-store-restore-seconds` or the request's queue deadline. The image is then rebuilt in the
Host tier, giving up the cache's lowest-ranked Host contents if it needs the room (never another
waiting request's chosen source), and the request resumes from it instead of prefilling the
difference. When other requests hold the room, the request goes on waiting while they run, instead of
prefilling a conversation that has already been read: until they give it back, and at most as long as
the prefill would take, from what the cache has by then, within the same limits. It does not wait for room that cannot come (an image
larger than the Host tier, or no other request to give room back). A conversation still waiting to be
written is read from the writer's memory, and one replaced by its newer image before it was read is
looked up again. A waiting request whose source is evicted before its turn consults the store again
too, rather than prefilling what it lost. The limit covers
all of a request's reads together. A stored conversation that cannot be read, does not fit or misses its deadline is a miss,
and the request is prefilled as without the store. A read counts as a hydration only if the
admission actually resumes from it. On the 27B on an RTX 3090, a 7.8k-token conversation (an
856 MB image) read back from a warm file cache in about 1.5 s gave a first token after 1.6 s, against
5.1 s for prefilling it and 0.1 s when it had stayed resident; that was before the store read its
chunks in parallel, which about tripled its read rate ([measurements](performance/measurement-log.md#context-store-read-and-write-speed-rtx-3090-host-windows-11-c-nvme)).

The store works with MTP and DFlash2, including the launchers' default DFlash2, and with no
speculation. A stored recovery point carries the draft's own context with the target's: DFlash2's
local K/V rings (40 MiB per recovery point on the 27B) inside each recurrent state. A restored
conversation therefore drafts exactly as if it had never left the GPU: the real tests require the
same output and the same speculative rounds and accepted drafts as the uninterrupted conversation.
`--spec dflash` (the 35B-A3B DFlash v1 backend, not a launcher profile) is accepted but is not
fully verified: after a restart a short conversation was restored at start-up yet its continuation
reused no tokens, so it falls back to a cold prefill (a deep conversation restores and matches
exactly), and its hydration, crash and recovery paths were not exercised. Treat the store as
unsupported there.
N-gram copy drafting (`--ngram-draft-tokens`) needs nothing stored; a restored request builds its
copy index from its own prompt like any other. A store is bound to the speculative backend, draft
count and proposal head it was written with (and to the model, KV format and `--gdn-state-fp16`), so
a server restarted with another `--spec` or `--draft-tokens` restores nothing from it and prefills
instead; the start-up log counts those sessions as written under another configuration, and they
age out. `--ngram-draft-tokens` may change freely.

An image does not depend on `--devices`/`--stage-layers`: a conversation stored by a server split
into pipeline stages restores on one GPU and the reverse. A worker failure that clears the context
cache leaves the store as it was, and the next turn of a stored conversation reads it back. Prompt
grafts are installed context, never stored; a conversation that started from a graft is stored like
any other, and changing the configured grafts (their names or files) makes the existing images
misses, as a different model would.

A session image is several GB for a deep context (about 18 KB per token with `--kv-dtype rk4v4`,
plus about 150 MB of recurrent state per recovery point, about 80 MB with `--gdn-state-fp16`, and
40 MiB more under DFlash2), and consecutive images of one conversation
share almost all of it. The store therefore splits an image into fixed 32 MiB chunks named by a hash
of their content and writes only chunks it does not already hold: keeping a long conversation current
costs the newest pages and the endpoint state, not the whole session. Older images of a conversation
are removed once a newer image of it is stored. Writes are atomic (a temporary name, then a rename),
every chunk is verified when read, and a session that cannot be read back intact is removed and
simply re-prefilled by the next request; a damaged store costs cache hits, never a wrong answer.
(With a bucket, a chunk file that is missing rather than damaged is fetched again. If the fetch
fails because the bucket cannot be reached, the read is a miss and the session stays offered; if
the bucket no longer has the chunk either, the session cannot be read from anywhere and is removed,
counted as `remote` corruption.) A session being read is never evicted
until the read ends, so a write that makes room meanwhile cannot take the chunks it just fetched.

The store keeps at most `--context-store-max-gib` (default: half the free space of the volume when
the server starts), removing the least recently used sessions first, and removes sessions unused for
`--context-store-ttl-hours` (default 168). The limit counts every file in the directory, including
those waiting uploads to the bucket still need (see below). With `--context-store-peer`, a chunk the
engines share by hard link is charged to each engine as its size divided by the number of
directories linking it (rounded up), so the caps of the engines on a box add up to the physical
bytes on disk and a shared chunk is paid for once; without peers the charge is the directory's
size. Because the volume is shared (with
another engine, logs, the OS), the store also checks the volume itself: before a write it makes
sure at least 1 GiB stays free after the new chunks, removing the least recently used sessions
first if not, and refuses the write (a miss, as for any failed write) with `context store volume is
full: ... (N short)` when even that cannot make the room. Stores in the same parent directory, as
the boot script lays out two engines' stores, check and write one at a time, so two engines cannot
both find room for one session and both write it; stores elsewhere on the volume do not
coordinate, and neither do downloads from the bucket. A file that cannot be written says why
(`cannot write ...: No space left on device`). A store written by a different model, quantization, KV
or recurrent-state configuration, speculative configuration, set of prompt grafts or an older
engine's image format is ignored and ages out; the start-up log line `context store | N sessions
were written under another model, configuration or store format` says so. The `ninfer_context_store_*` series (see
[Metrics](#metrics)) report size, writes, bytes reused, what was restored at start-up and how long it
took. A background write is skipped while any request is waiting, binding, prefilling or replaying,
and the background queue holds at most two images, so a slow disk does not hold up requests; an
evicted conversation is queued while less than 4 GiB waits (always into an empty queue), or up to 16 GiB
while the machine keeps 8 GiB of RAM free, in ordinary memory, so its bytes outlive the Host copy the eviction releases until the writer has stored them.
Taking the image itself (copying a conversation out of the GPU or the Host tier) is a single step of
the Engine worker, so a request that arrives during it waits for that copy: at eviction it adds to
the admission that needed the room (`ninfer_context_store_eviction_export_seconds_total` counts
it). The copy goes into the memory of the last image the writer stored, kept for this (one
buffer, released after 30 s without writes): a fresh buffer of a session's size is mostly page
faults, 690 ms for 1.6 GB on a Linux RTX 3090 box against 90 ms into one already mapped. A
conversation that could not be queued is tried again later if it is idle, or, if it was
being evicted, is lost to the store and prefilled on its next turn as without one. The cache marks
a conversation stored when its image is queued. When a write fails, or the store removes images on
its own (for space or age, because they were damaged, or because a newer image superseded them),
each mark is checked against what the store still holds: a conversation whose write failed is
written again, and one whose image the store removed is written again only once it has changed
(its next turn). Writing back an image the store chose to let go would only evict another, which
would then be written back in turn; an unchanged conversation is therefore written once per state,
and `ninfer_context_store_idle_writes_total` counts the background writes.

`--context-store-compress` (off by default) writes new chunks zstd-compressed (level 3), in the
directory and in the bucket, when that makes the chunk at least 3 % smaller (otherwise it is kept
raw). The saving is modest because the KV is already 4-bit: measured on stores written with
`--kv-dtype rk4v4` and 40-60k-token conversations, KV pages shrank by about 5-10 %, recurrent state
by 13-17 % (17 % with `--gdn-state-fp16`), and the whole store 8 % (3.75 GB raw, 3.45 GB compressed, same workload); it only saves disk
space and upload time, not VRAM or Host memory, which always hold raw bytes. A compressed chunk is a
`<hash>.chunk.zst` file (`.chunk.zst` object in the bucket) beside the raw `<hash>.chunk` form, still
named by the hash of its raw content, so manifests are unchanged and a store can hold both forms.
Chunks of either form are always read, whatever the flag says, and the store's size limit counts
what the files take on disk. Compression is a stream in both directions: a chunk is compressed into
its file, and a stored chunk is decompressed straight into the image being read, with no second copy
of either form (decompression runs on the same threads that read the chunks, at several hundred MB/s
each), which is not free: restoring the 3.75 GB store above at start-up took 4.2-4.4 s from
compressed chunks against 3.3-3.7 s from raw ones (file cache warm, RTX 3090 host), about 0.25 s
more per GB read. A chunk that does not decode to its hash is a miss like any other damaged chunk.


#### Two engines on one box

A box with two GPUs serves long conversations fastest as two independent engines, one per GPU (a
single engine split across both GPUs does not pipeline prefill). A gateway then sends a
conversation's next turn to whichever engine is free, often the one that did not serve the last
turn, which would prefill the whole conversation again. `--context-store-peer DIR` lets an engine
reuse what the other finished, through the local disk and without a bucket:

```
ninfer-serve model.ninfer --port 8000 --devices 0 --context-store /data/store0 --context-store-peer /data/store1 --context-store-idle-seconds 2
ninfer-serve model.ninfer --port 8001 --devices 1 --context-store /data/store1 --context-store-peer /data/store0 --context-store-idle-seconds 2
```

- Every engine has its own `--context-store` directory and is its only writer. A second engine
  started on a directory already in use refuses to start (`context store directory ... is in use by
  another process`) instead of corrupting it; the lock is released when the process exits, so a
  crash leaves nothing stuck. (Before this, two engines on one directory silently deleted each
  other's files.)
- `--context-store-peer DIR` (repeatable) names another engine's directory. Every
  `--context-store-peer-poll-ms` (250) the engine lists the manifests there, and for each session it
  does not hold it **hard-links** the session's chunk files into its own directory (no bytes are
  copied, the data is on disk once) and registers it like any stored session. Only sessions the
  other engine holds the chunks of are considered: those it only registered from the bucket listing
  or evicted to the bucket are passed over, without counting as failures, until it has fetched them
  back. A poll that finds the other
  directory and its own unchanged since the last listing does not list it again. A request that would
  resume from it finds it through the same lookup as its own sessions (see above), reads and
  verifies every chunk, and prices the read with the measured read rate. A peer that has not started
  yet is polled until it appears. Both directories must be on one volume: a link that fails (another
  volume, or a chunk the peer evicted in the meantime) skips that session, which is only a miss.
  With a bucket as well, a session the bucket listing registered before its chunks were downloaded
  takes the peer's chunks the same way, so loading it reads the disk instead of the bucket.
- An imported session is the importer's own from then on: the peer deleting, evicting or replacing
  its copy does not affect it, and removing it here does not affect the peer. It is not uploaded to
  the bucket by the importer (the engine that wrote it uploads it), including after the importer
  restarts (a small `.peer` marker beside the manifest records where it came from) and in the flush
  before the box goes; writing the same id here makes it the importer's own. A damaged chunk file
  blames only the peer whose link it is: a chunk evicted to the bucket and fetched back, or written
  here, is this engine's. Sessions older than
  `--context-store-ttl-hours`, or that would not fit in `--context-store-max-gib`, are skipped, and a
  skipped session is not looked at again until its owner rewrites it (one that did not fit is also
  tried again once this engine has removed something to make room).
- **A session is visible to the other engine only after its owner has written it**, which is
  `--context-store-idle-seconds` (30 by default) after its last use, or when it is evicted, or at
  shutdown, and a background write is skipped while any request is waiting. With the default, the
  next turn of a conversation that arrives within 30 s of the last one cannot be resumed on the other
  engine; use `--context-store-idle-seconds 1` or `2` on a box with peers. The cost is more writes
  (only the chunks that changed, since consecutive images of a conversation share almost all of
  theirs).
- Failures are extra misses, never wrong output: every chunk is verified when read, a damaged peer
  file is a miss for the importer and is never modified or removed by it, and a manifest is checked
  by its own checksum. The `ninfer_context_store_peer_*` series (see [Metrics](#metrics)) count what
  was imported, the bytes linked, sessions skipped and links that failed.

#### Keeping a copy in a bucket

`--context-store-s3-endpoint URL --context-store-s3-bucket NAME` (off by default, and only with
`--context-store`) keep a copy of the store in an S3-compatible bucket: AWS S3, MinIO, Cloudflare
R2, Backblaze B2 or any server that speaks the S3 API with path-style addressing and Signature V4.
The local directory becomes a cache of the bucket.

- Every session written to the directory is also uploaded in the background, chunks first and its
  manifest last, so another engine never sees a session whose chunks are missing. A chunk the bucket
  already holds is not sent again, so a conversation that grows uploads only what changed: its new
  KV pages, its new recurrent states (each saved state is chunked on its own, so one that did not
  change is never sent again wherever it sits in the session), and the few pieces of its per-token
  header that grew (cut by content, about 0.5 MB a turn). A manifest is a few KB. Conversations that
  start with the same shared prefix (an agent's system and tools prompt) share its chunks, here and
  in the bucket, so the prefix is stored and sent once. Shutdown waits up to two minutes for the
  uploads still queued.
- A written session waits `--context-store-s3-upload-delay-seconds` (default 30) before it is
  uploaded. Each turn's write supersedes the one before, and a superseded write still waiting is
  never sent, so a burst of turns (a short `--context-store-idle-seconds` writes several per
  request) costs one upload. A conversation that keeps going is still uploaded at least that often.
  Once a session is in the bucket, the earlier turns it superseded are deleted from it, so the
  bucket holds one session per conversation and a new engine lists only those. Before the later
  turn's manifest is published, an empty marker `tombstones/<id>.<created>` is written for each
  version it retires (the version is the id plus the creation time inside its manifest). No engine
  registers a marked version, puts it back when it repairs a manifest the bucket lost, or uploads it
  from a queue, so another engine that still holds an older turn cannot bring it back, and a delete
  lost to a crash is not undone by the next start. A session saved again under the same id later is a
  new version and is not affected. The markers are tiny and expire under the same lifecycle rule.
  The versions a write is to retire are recorded beside its manifest in the directory
  (`manifests/<id>.retire`) until its upload succeeds, so an engine that stops or crashes before the
  upload still retires them when it uploads the session after the restart, and does not register
  them from the bucket meanwhile. Markers stay up even when the later manifest then fails to upload:
  the later turn is uploaded again, and a marker another engine wrote for the same version is never
  removed. At worst an older turn stops being found a little before its successor reaches the
  bucket, which costs a prefill, never a wrong answer.
- The bucket's keys sit under a folder named by a hash of the model, configuration and artifact
  (the store's binding), so an engine lists only sessions it could use.
- At start-up, and every minute after, the engine lists the bucket and registers sessions it does
  not have, reading only their manifests. They appear in the store as not local. Start-up restores
  only sessions the directory holds: nothing is downloaded on the chance a request might want it.
- Sessions pass between engines that load the same artifact (by the id its conversion wrote, so any
  copy of it, whenever it was downloaded) with the same KV, recurrent-state, speculative and vision
  settings. A session written under anything else is never read; it is a miss, and ages out. The
  exception is a configured prompt graft: it is matched by its file's size and modification time, so
  sessions that start from a graft pass between engines only when the graft file is the same copy.
- A request that finds nothing usable, and has more than about two seconds of prefill ahead, has
  the bucket looked up once more before it prefills (waiting at most five seconds), in case another
  engine stored the session since the last listing: a conversation that just moved here is found.
  A session's name in the bucket is its endpoint key, so the lookup lists the manifests and reads
  only those of sessions ending on this request's own prompt; it registers nothing else (the
  minute's background listing does) and releases the request as soon as the listing shows nothing
  of its own. The bucket is listed once at a time: one listing serves every lookup asked for before
  it was taken, and lookups that arrive while one is in progress (a request's or the background
  listing's) wait for it to end and then share the one listing taken after it, which shows what
  was uploaded just before they asked. A lookup finds only a session whose last state is on this prompt; a session
  that continues past it (a regenerated turn) is found by the next background listing.
  `ninfer_context_store_lookup_hits_total` counts the lookups that found something.
- A request that would resume from a session only the bucket holds waits for it like any stored
  session (see above): the background reader downloads the missing chunks (several at a time, each
  verified; a damaged one makes the session a miss and it is not offered again), within the same
  deadline, without holding up the Engine worker or other requests. No chunk is started after the
  request's deadline, so a download that cannot finish in time stops there (a miss, not damage:
  the chunks fetched so far are kept) and the reader moves on to the next waiting request. The download is not weighed
  against the prefill it saves, since only this request waits for it while a prefill holds the
  GPU for everyone, but it must fit in the wait at the rate fetches (download, verification and
  write together) have achieved (`ninfer_context_store_remote_fetch_bytes_per_second`). Chunks the
  directory already holds, such as a shared prefix's, are not downloaded. Listings for requests
  run on their own thread, so a slow bucket never holds up reading a stored session. Connections to
  the bucket are kept open between requests, so a listing page, a manifest or a chunk does not pay
  a new TCP and TLS handshake each.
- A session evicted from the directory for space (or age) gives up its chunk files, except those an
  image still held whole shares, but stays in the index, since the bucket still holds it, and is
  fetched back the same way when it is needed. Its manifest is not downloaded again. Shared
  prefixes are evicted last, and every conversation written that starts with one counts as a use
  of it (here and in the bucket), so a prefix many conversations rely on is not evicted or expired
  as unused while they reuse it from memory.
- The manifests of sessions the directory holds no chunk of (registered from the bucket, or evicted
  to it) are kept within a quarter of `--context-store-max-gib`, so a bucket with very many
  sessions cannot fill the directory with manifests alone. The newest in the bucket, by the time it
  lists for them, are kept; an older one is not registered while newer ones fill that share (its
  manifest may still be downloaded once per refresh to find that out), and drops out of the index
  when newer ones displace it. A session dropped this way is still in the bucket and is registered again once there is room, for example after the newer ones
  expire.
- Credentials come from the environment, never the command line: `NINFER_S3_ACCESS_KEY_ID` and
  `NINFER_S3_SECRET_ACCESS_KEY` (or `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`; an
  `AWS_SESSION_TOKEN` is honoured). `--context-store-s3-region` (default `us-east-1`) names the
  signing region and `--context-store-s3-prefix` namespaces the keys when a bucket is shared. Use
  an `https://` endpoint outside a trusted network: payloads are not part of the request signature.
- The bucket is the long-term tier, so its expiry is the bucket's: add a lifecycle rule that expires
  objects under the prefix after 7 days (the engine assumes at least a day). `--context-store-ttl-hours`
  governs only the files in this directory; a session only the bucket holds ages there, and drops out
  of the index at the next listing once the bucket no longer lists it. A session that is used has the
  age of its objects restarted (a server-side copy onto itself, no data transferred, at most once a day
  per session), and an object the bucket has lost in the meantime is uploaded again from the directory,
  so something in use does not expire under it. A write is uploaded from a snapshot taken when it was
  written, with its chunk files kept on disk until the upload ends (each newer write of a session
  replacing its queued upload). At most 64 uploads wait, and their files count against
  `--context-store-max-gib`: beyond 64, and whenever the directory is over its limit with nothing
  left to evict, the oldest waiting uploads are given up
  (`ninfer_context_store_remote_uploads_dropped_total`) and their sessions are uploaded at their
  next write; the upload in progress keeps its files until it ends. The directory therefore holds at most the limit plus the newest session and the upload in
  progress. A chunk that is not intact on disk stops the upload instead of publishing a session
  whose data is damaged. A chunk found damaged on disk when a
  session is loaded is fetched again from the bucket.
- An unreachable bucket costs the uploads and the fetches, counted in `ninfer_context_store_remote_*`;
  the directory keeps working. Shutdown waits for queued uploads up to the remote flush budget (two
  minutes) and then interrupts the transfer in progress, so it never waits out a stalled connection.

#### Flushing before a box goes

`POST /v1/context-store/flush` (optional body `{"budget_seconds": N}`, 1-3600, default 600) writes
every retained conversation the store does not hold as it is now, then uploads whatever waits for the
bucket without its delay, while the server keeps serving. Conversations are written one a second
between steps, as idle writes are, so requests carry on beside it. It answers once nothing is left or
the budget is spent:

```json
{"written": 12, "unsaved": 0, "uploaded": true, "seconds": 14.2}
```

`unsaved` counts conversations still not stored (one in use by a request is not counted until it
ends) and `uploaded` is false when the uploads did not all finish. The answer describes the store
as of when the flush finished: writes made while it ran (an eviction's, say) are uploaded by it,
but a turn that ends after it answers is not, so stop routing new turns to the box first and call
the flush again if `unsaved` is not zero or `uploaded` is false. It answers 409
`context_store_off` without `--context-store`. A gateway calls it when it starts draining a box it
will destroy, or before it moves conversations elsewhere: the next box then finds them in the
bucket. With that in place a fleet can trade freshness for traffic: a long
`--context-store-s3-upload-delay-seconds` sends a busy conversation's state once per delay instead
of after every turn, and the flush sends the rest before the box goes.


### Model suspend

With `--model-suspend`, an idle server can give its device memory back to the GPU without exiting,
for instance to let a game or another program use the card for a while, and take it again on the
next request. Every device allocation the model owns (weights, KV cache and recurrent state,
workspace, on every device of a `--devices` split) sits at a fixed address whose physical memory a
suspend releases; the CUDA Graphs, block tables and Host caches stay as they are. A resume maps fresh
memory at the same addresses, restores the weights and copies the retained state back, so
conversations retained before the suspend reuse their prefixes afterwards exactly as before. It
needs CUDA virtual memory management on every device, and it is refused for
Qwen3.8-Flash-Next. It works with `--vision-residency overlay`: the overlay's weight arena and KV
arena release and restore their own chunks like every other region, and the pinned Vision tower stays
in host memory.

A suspend runs between units and only while the server is idle: nothing queued, admitted, paused or
running, no context transaction. Otherwise it answers `409 model_busy`; it never cancels work. A
generation request that arrives while the model is suspended resumes it first, then runs. With
`--no-auto-resume` (or `{"auto_resume": false}` in the suspend request) it fails with `503`
instead and `/health` reports the server unavailable until an explicit resume.

| Endpoint | |
|---|---|
| `POST /v1/models/{id}/suspend` | give the device memory back. Optional body `{"auto_resume": false}` |
| `POST /v1/models/{id}/resume` | map the memory again and restore the weights and state |
| `GET /v1/models/{id}/residency` | `state` (`resident` or `suspended`), `releasable_device_bytes`, `host_snapshot_bytes`, the suspend and resume counts, how long the last of each took and, after a failed resume, `last_error` |

`GET /props` carries `is_sleeping` for the same state. `--sleep-idle-seconds N` suspends the model
by itself after N seconds with no admitted request.

Where the weights come from on a resume is the trade between host memory and wake time
(`--suspend-weights`):

- `artifact` (default) reads them again from the artifact the server loaded, whose files stay open.
  No extra host memory, but a wake costs about what the load did.
- `host` keeps a host copy taken at suspend, as much memory as the weights while suspended, and wakes
  at bus speed.

`--suspend-snapshot` picks where the retained state waits: `pageable` (default) allocates host
memory at suspend and frees it after the resume; `pinned` reserves one page-locked block at startup
for the largest snapshot, which transfers faster and holds that memory for the life of the server.
A failed resume leaves the model suspended with its state intact and the next request retries it.

Measured on an RTX 3090 with the Qwen3.8-27B artifact (4,096 tokens of context, one lane): a suspend
gives back all 15.4 GiB the model's regions held in about 0.15 s, copying 343 MiB of retained state to
host memory. A resume takes 3.3 s with `--suspend-weights artifact` (the file was in the operating
system's cache; a cold read takes as long as a cold load) or 1.9 s with `--suspend-weights host`,
which holds 15 GiB of host memory while suspended. A conversation retained before the suspend still
reuses all 1,324 prompt tokens of its prefix afterwards, and greedy output is identical. The CUDA
context itself and anything allocated outside the model's regions stay resident: a suspended
`ninfer-serve` showed about 230 MiB more in `nvidia-smi` than the idle desktop, against 15.8 GiB
more while resident.


### Several models (router)

Give `ninfer-serve` no artifact and name the models with `--models-dir DIR` (every `.ninfer` in
`DIR`, and each subdirectory holding exactly one, by its file or directory name) or
`--models-preset FILE`, and one server answers for all of them on one address. Models load on demand:
a request names its model in the body's `"model"` (an id or an alias) or a `?model=` query
parameter, and a request that names none goes to the model that last served. Every other option on
the command line applies to each model; a model's section in a preset can change any of them.

```ini
[*]
max-context = 65536
kv-dtype = rk8v4
; a boolean key is a flag; a model's section can drop it with false. A flag that is on by
; default (prefill-a8, cuda-graph, prefix-reuse) is turned off with its no- key, e.g. no-cuda-graph = true
; an option whose value is a word like on or off is passed as written: mxfp8-experts = on, dspark-adaptive = off
model-suspend = true

[coder]
model = /models/qwen3_8_27b.ninfer
alias = default, qwen
spec = dflash2
draft-tokens = 7

[small]
model = /models/other.ninfer
max-context = 8192
```

`[*]` holds defaults for every model; any other section is a model (`model` or `artifact` is its
path, `alias` a comma-separated list, `load-on-startup` a boolean, every other key a serve option
without its leading dashes). A section named after a model found in `--models-dir` needs no path.
`alias-lora = ALIAS=NAME` (and `alias-graft = ALIAS=NAME`, both repeatable) adds `ALIAS` to the
model and makes it stand for that LoRA or graft: the router adds `"lora": "NAME"` (`"graft"`) to a
request that names `ALIAS` and does not set the field itself, so a client that can only choose a
model name (Claude Code, Cursor, Open WebUI) still gets the adapter. A request that sets the field,
`""` included, keeps its own choice. `NAME` must be loaded by that section (`lora = NAME=PATH`,
`graft = NAME=PATH`; an `alias-graft` may join two with `+`), or the router refuses to start.
`GET /v1/models` lists each such alias under the model's `alias_fields`:

```ini
[Qwen4-35B-A3B]
model = /models/qwen4_35b_a3b.ninfer
lora = heretic=/models/loras/qwen4-35b-heretic
alias-lora = qwen4-heretic=heretic
```

The command line (a `--config` file included) wins over a preset where they repeat an option.
Comments sit on lines of their own (`;` or `#` first). The router's own options (`models-max`, `models-autoload`, `sleep-idle-seconds`,
`unload-idle-seconds`) are command-line only, as are the options the router overrides for every
model (`api-key`, `admin-key`, `allowed-host`, `host`, `port`, `model-id`) and the shared `history` file: a preset that sets one is rejected
at startup. A model id may not contain `/`, `?`, `#`, `%` or `\`. With
`--context-store DIR` each model keeps its store in `DIR/<model id>` (and under `<prefix><model id>/`
in S3; characters other than letters, digits, `-` and `_` are written as `%XX`). `--request-log-jsonl`
and `--history` may not name each other or any model's artifact, n-gram volume or expert state, whether
they come from the command line or a model's own section; models that name the same file append to one shared log, one record
at a time. The router accepts a request body up to the largest `--max-request-mib` of any model, and
that model's own server then applies its limit.
`--ngram-volume`, `--expert-state` and `--default-expert-state` may not give the same file to two
models, and one model's n-gram volume, expert state, default expert state and artifact must be
different files.

`--models-max N` (default 1, 0 for no limit) bounds how many models are loaded at once. To make room
the least recently used model without a request in flight **sleeps** when it was started with
`--model-suspend` (its device memory is given back, and it wakes in seconds with its retained
conversations) and is **unloaded** otherwise. `--sleep-idle-seconds N` and
`--unload-idle-seconds N` apply the same transitions to idle models. A request for a model that is
not loaded loads or wakes it, unless `--no-models-autoload`. A model whose Engine failed is unloaded
once its requests are gone, so the next request loads it again.

An unload leaves the machine as it found it. A model with a [context store](#context-store) first
writes the conversations it retains that the store lacks (at most 20 s). A model that is asleep
is not woken for it, neither by this write nor by the shutdown write as its Engine stops (waking
it would claim the device memory the next model needs), so it loses only what its device alone
held; a failed model writes nothing. Its Engine then stops, and the process gives the heap its loader and worker threads
freed back to the system (`malloc_trim` on Linux): without that, glibc kept several GiB of freed
memory in its per-thread arenas, and a large Flash-Next loaded next failed its RAM check. A load that
fails does the same, so retries of a model that does not fit do not leave less RAM each time. Each
logs one line, such as (the figures here are only an illustration):

```text
INFO  unloaded 'Qwen3.6-35B-A3B' | context store: 4 saved in 1.3 s | RAM 9.84 -> 1.02 GiB (8.82 GiB returned to the system); 0.61 GiB of heap still in use
INFO  released failed load of 'Qwen3.8-Flash-Next-IQ3' | RAM 1.40 -> 1.02 GiB (0.38 GiB returned to the system); 0.61 GiB of heap still in use
```

"Heap still in use" is what the allocator still counts as allocated once the model is gone
(`mallinfo2`): memory something outside the model still holds, which no trim can return. Nothing
from the unloaded model is freed later, so the next model's RAM check sees what the line shows; if
the RAM it needs is tight, the kernel may page that held memory out to swap while the model pins
its experts, which can make a retry find more RAM than the first attempt did.

`scripts/router-unload-ram-check.sh` measures it on a GPU: it loads one model, builds a conversation,
switches to a second, and checks the router's RAM after the switch and that the first model's
conversation was saved to its store and is reused when it loads again.

The router answers llama.cpp's model API itself:

| Endpoint | |
|---|---|
| `GET /models`, `GET /v1/models` | every model with its `status.value` (`unloaded`, `loading`, `loaded`, `sleeping`, `unloading`), the arguments it starts with, its aliases and the last failure |
| `POST /models/load` | `{"model": ID}`: load it, or wake it when it sleeps |
| `POST /models/unload` | `{"model": ID}`: unload it once its requests have ended |
| `POST /models/sleep` | `{"model": ID, "hold": false}`: suspend it; with `hold` it stays asleep until loaded again |
| `GET /models/sse` | a stream of `{"model", "status"}` events |
| `POST /v1/models/{id}/suspend`, `/resume`, `GET /v1/models/{id}/residency` | the [model suspend](#model-suspend) endpoints of one model |

`GET /health` is 200 while the router runs. `GET /props`, `/metrics`, `/v1/load` and `/slots`
answer for the model that last served, without waking or loading it (a 503 while it is unloaded).
Each of these requests is resolved on its own, so two sent together can be answered by different
models; every reply names the one that answered in an `X-Ninfer-Model` header (the id
percent-encoded, since a file name can hold characters a header cannot), and the dashboard uses it
to drop a poll whose `/metrics`, `/v1/load` and `/slots` replies do not all match.
The router serves `GET /dashboard` itself, and the page reads those status endpoints.
Everything else (chat completions, Responses, Messages and the rest) is forwarded to the model it
names: each model runs the ordinary single-model server on a loopback port of its own, so every
endpoint, request log and metric works per model unchanged. The router checks `--api-key`, runs the
[Host and Origin checks](#host-and-origin-checks) and applies `--cors`; models need none of them.
Streamed responses stream, and a client that disconnects cancels the generation (unless it sent an [`Idempotency-Key`](#lost-connections-and-repeated-requests)), also while the
model is still loading or working on the prompt. The router rewrites only the `"model"` member of a
body it forwards (to the model's id), so every other value reaches the model as you wrote it.

Each model keeps its own Responses store, and a response ID does not say which model made it, so the
router remembers it. When a `POST /v1/responses` succeeds, the router reads the new response's ID
from the first bytes of the reply (the JSON body, or the first event of a stream) and records which
model made it. A request that names no model (no `"model"` in the body, no `?model=`) then goes to
that owner instead of the model that last served, so these need no model name:

- `GET` or `DELETE /v1/responses/{id}`, `POST .../cancel` and `GET .../input_items`;
- `POST /v1/responses` and `POST /v1/responses/input_tokens` with a `previous_response_id`.

If you do name a model, the router honours it, even a wrong one: that model answers not-found. An ID
the router does not know (made before a router restart, a `store: false` create, a stream that ended in
`response.failed`, or one forgotten because the map is full) is routed as any request without an ID
is, to the model that last served; if that is not the owner, it answers not-found. The router reads
the JSON body of a request whatever `Content-Type` it carries, as the model does, for `"model"`,
`previous_response_id`, `"store"` and `"stream"` alike.

The rule for a create that breaks off is deliberate, and is this: **the router forgets an ID only when
the model positively did not store the response** (the create asked for `store: false`, the reply was
an error status, or the stream ended in a `response.failed` event). Any other interruption, a client
that leaves or a connection that drops, keeps the ID. The router cannot see the moment the model
stores a response. A non-streamed reply is written after the response is stored. A stream stores it
just before its last events, so only a stream cut off earlier was not stored. Keeping an ID the model
did not store costs a map slot and a not-found from the owner, which is what an unknown ID gets
anyway. Forgetting one it did store would send the follow-ups to the wrong model. Neither is worse than
before the map existed, and the first is bounded.

The map keeps each model's IDs within that model's own `--response-store-max-records` (a preset
section can set its own), forgetting that model's least recently used first, so one model's
creates never push out another model's IDs. A successful `DELETE` forgets the ID at
once. The map lasts as long as the router process, and does not depend on whether the owner is
loaded: a follow-up for a model that was unloaded or put to sleep loads or wakes it first.

A model's Responses store survives both sleep and unload (eviction, idle unload, an explicit unload, or
a rebuild after an Engine failure): after the model loads again, `previous_response_id` follow-ups and
`GET`/`DELETE /v1/responses/{id}` still find responses made before, and the router still knows the
owner. Both live in memory, so they are lost when the router process restarts; after that, name the
model on follow-ups.

On an RTX 3090 with two copies of the Qwen3.8-27B artifact under `--models-max 1 --model-suspend`: a
cold request loaded its model and answered in 6.0 s (the file was in the operating system's cache),
a request for the other model put the first to sleep and answered in 6.1 s while it loaded, and each
swap after that took 4.0 to 4.1 s with both models staying in the process.

### Metrics

`GET /metrics` serves Prometheus text format 0.0.4 on the same port. Like `/v1/load` it requires
the API key when one is configured, answers `503 model_loading` until warmup completes, and works
independently of `--request-log-jsonl` and `--log-stats-interval-ms`. Engine failure leaves the
endpoint readable with `ninfer_engine_ready 0`. The handler copies published snapshots and formats
them outside the Engine worker; scraping does not reset counters or initiate CUDA work. The one live read is the `ninfer_gpu_*` gauges below, which query NVML (the driver's monitoring library) once per scrape.

```bash
curl http://127.0.0.1:8080/metrics -H 'Authorization: Bearer local-secret'
```

The `llamacpp:` series use llama.cpp's `--metrics` names and meaning, so dashboards and routers
built for llama.cpp work unchanged. They are the Engine's totals since startup and advance per
prefill unit and decode round, during a request rather than at its completion.

| Series | Type | Meaning |
|---|---|---|
| `llamacpp:prompt_tokens_total` | counter | prompt tokens computed by prefill; prefix-cache hits excluded |
| `llamacpp:prompt_seconds_total` | counter | prefill execution time |
| `llamacpp:tokens_predicted_total` | counter | tokens committed by decode rounds |
| `llamacpp:tokens_predicted_seconds_total` | counter | decode execution time |
| `llamacpp:requests_processing` | gauge | admitted requests up to `--max-concurrency` |
| `llamacpp:requests_deferred` | gauge | admitted requests waiting beyond `--max-concurrency` |

Every other series is named `ninfer_*`. Its counters start after startup warmup and reset when the
server restarts.

| Series | Meaning |
|---|---|
| `ninfer_engine_ready`, `ninfer_server_start_time_seconds` | whether the Engine accepts work, and the Unix time the server attached it after warmup |
| `ninfer_model_info`, `ninfer_max_concurrency`, `ninfer_max_context_tokens`, `ninfer_spec_decode_draft_window` | model/backend identity and startup limits |
| `ninfer_requests_running`, `waiting`, `paused`, `prefilling`, `decode_ready`, `replaying`, `materializing` | current Engine gauges; prefill/decode/replay are subsets of resident requests |
| `ninfer_prompt_tokens_total`, `ninfer_prompt_tokens_cached_total` | full input and context-cache-reused tokens, counted once on initial binding |
| `ninfer_prefill_tokens_total`, `ninfer_replayed_tokens_total` | actual initial prefill and separate recovery recomputation |
| `ninfer_generation_tokens_total`, `ninfer_decode_tokens_total` | all committed outputs, or decode/control outputs excluding the first token; include thinking and injected control tokens |
| `ninfer_prefill_seconds_total`, `ninfer_decode_seconds_total` | prefill-unit and decode-round execution time |
| `ninfer_decode_rounds_total`, `ninfer_decode_row_rounds_total` | decode batch executions and the sum of their batch sizes |
| `ninfer_spec_decode_{rounds,draft_tokens,accepted_tokens,fallback_steps}_total` | live native speculative work, including MTP and DFlash/DFlash2 |
| `ninfer_spec_decode_ngram_{rounds,draft_tokens,accepted_tokens}_total` | the n-gram copy rounds among them (`--ngram-draft-tokens`); zero when it is off |
| `ninfer_spec_decode_relaxed_kept_tokens_total` | accepted drafts that [relaxed drafting](#relaxed-drafting) kept and exact verification would have rejected, a subset of the accepted tokens; zero when it is off |
| `ninfer_root_selections_total`, `ninfer_checkpoint_selections_total` | admissions by the context-cache source they started from: root is a miss (full prefill), checkpoint a reuse. Hit rate is `checkpoint / (root + checkpoint)` |
| `ninfer_{preemptions,snapshot_restores,replay_restores}_total` | resource-pressure pauses and recovery routes |
| `ninfer_admission_fit_deferrals_total` | fresh requests queued by `--admission-fit-check` because their whole prompt could not fit in the KV pool beside the resident requests; zero when the flag is off |
| `ninfer_admission_overtakes_total` | fresh requests `--admission-affinity` admitted ahead of older waiters because they resume a prefix held on the GPU; zero when the flag is off |
| `ninfer_waiting_cancelled_requests_total`, `ninfer_waiting_expired_requests_total`, `ninfer_waiting_abandoned_seconds_total` | requests the client cancelled, or the pending timeout expired, before admission, and the total time they had waited (a client that gives up after 60 s shows up here) |
| `ninfer_cancelled_prefills_total`, `ninfer_cancelled_prefill_computed_tokens_total` | requests cancelled while prefilling, and the prompt tokens they had computed |
| `ninfer_paced_prefill_steps_total`, `ninfer_paced_prefill_deferred_tokens_total` | prefill steps cut short by `--prefill-stall-budget-ms` because another lane was decoding, and the prompt tokens they pushed to later steps |
| `ninfer_prefill_backlog_seconds` | gauge: predicted prefill work ahead of a new request (resident remainder plus queued requests uncached); the same figure as `prefill_backlog_seconds` in `/v1/load` |
| `ninfer_prefill_yields_total` | prefills paused so a short request at the head of the queue could be admitted (`--yield-long-prefill-ms`) |
| `ninfer_prefill_yield_snapshot_losses_total` | of those, pauses that completed without the snapshot they were promised, so the prefill recomputed its progress. Expected to stay at zero: a rise is a bug, and the server logs a warning for it |
| `ninfer_deferred_prefill_turns_total` | worker cycles that held the prefill step back for `--prefill-decode-share` |
| `ninfer_sliced_prefill_steps_total`, `ninfer_prefill_slice_boundaries_total` | prefill steps run in layer slices (`--prefill-layer-slices`), and the boundaries between their slices where a neighbour's decode round ran |
| `ninfer_batched_prefill_steps_total`, `ninfer_batched_prefill_members_total` | prefill steps that ran several prompts as one pass (`--prefill-batch-tokens`), and the prompt steps they carried |
| `ninfer_lossy_prefill_total{outcome="completed\|skipped\|aborted"}` | experimental: requests that took the [lossy prefill](#lossy-long-prompt-prefill-experimental) path, by outcome. `skipped` also counts one that declined because another lane held the scout; the request log tells them apart |
| `ninfer_lossy_prefill_scouted_tokens_total`, `ninfer_lossy_prefill_kept_tokens_total` | prompt tokens the scouts scored, and the scored tokens the selections kept (the rest never entered the KV cache) |
| `ninfer_lossy_prefill_alias_hits_total` | prompts rewritten onto a lossy-prefilled lineage, so a follow-up turn reuses its kept checkpoints |
| `ninfer_lossy_prefill_summaries_total{kind="new\|reused"}`, `ninfer_lossy_prefill_summary_probe_timeouts_total` | summary strategy: prompts it rewrote with a summary made now or recorded for an earlier turn, and coldness probes not answered in time (the prompt was treated as warm and left whole) |
| `ninfer_engine_recoveries_total` | host-side worker failures the server survived by failing the in-flight requests and clearing the context cache |
| `ninfer_device_kv_{used,capacity}_pages`, `ninfer_device_backend_kv_used_pages`, `ninfer_device_state_{used,capacity}_slots` | physical Main KV, speculative backend KV and StateImage occupancy; retained history also occupies these pools |
| `ninfer_host_context_{used,reserved,capacity,peak}_bytes`, `ninfer_host_state_images`, `ninfer_host_kv_used_bytes`, `ninfer_host_pause_reserve_used_bytes` | unified Host backing; reserved bytes, StateImages, KV bytes and the snapshots in the pause reserve (`--host-pause-reserve-mib`) are breakdowns already included in used bytes |
| `ninfer_host_context_free_extents`, `ninfer_host_context_{geometry,shortage}_failures_total` | Host backing health: separate free runs now (many small ones mean fragmentation), and allocations that failed. A geometry failure had enough free bytes in total but no run large enough; a shortage failure had too few bytes. Non-zero geometry failures mean a demotion, pause or restore was refused for layout, not capacity. Pages that may be split over several runs (demotion, a pause snapshot, an imported context) count one failure only when they cannot be placed at all, not one per run size tried |
| `ninfer_context_transfer_bytes_total{resource,direction}`, `ninfer_context_transfer_seconds_total` | actual `state`/`main_kv`/`backend_kv` payload transfers, `d2h`, `h2d` or `d2d`, and their time |
| `ninfer_context_pressure_spill_pages_total` | KV pages moved from Device to Host to relieve pressure |
| `ninfer_host_work_seconds_total{phase}`, `ninfer_device_wait_seconds_total` | instrumented worker wall time; device wait is not CUDA kernel time |
| `ninfer_engine_host_seconds_total` | the `host_work` phases summed: Engine host-active seconds, device wait excluded. Its rate against token throughput exposes a host-bound Engine |
| `ninfer_token_intervals_total`, `ninfer_token_interval_seconds_total` | gaps between output tokens of finished requests and their first-to-last-token wall time; the ratio of their rates is the mean inter-token time |
| `ninfer_last_request_inter_token_seconds`, `ninfer_last_request_decode_host_seconds` | gauges: mean inter-token time and decode host time of the last finished request with two or more tokens (absent before the first). A healthy Engine stays in milliseconds; one that stalls after every first token reports seconds while `/health` stays 200, which a supervisor can restart on |
| `ninfer_constraint_requests_total{outcome}`, `ninfer_constraint_cache_total{result}` | settled constrained requests by completion state, and compilation-cache access |
| `ninfer_constraint_{prepare,mask,matcher}_seconds_total`, `ninfer_constraint_mask_{positions,upload_bytes}_total` | [constraint](#output-constraints) work aggregated at request settlement, including truncated/cancelled results |
| `ninfer_constraint_draft_wait_seconds_total` | live draft-ready wait counted once per batch; a subset of device wait |
| `ninfer_requests_total{outcome}`, `ninfer_response_failures_total` | generation attempts entering preparation by outcome (`completed`, `cancelled`, `failed`, `rejected`), and response failures after settlement; protocol/model validation failures and token-count requests are excluded |
| `ninfer_time_to_first_token_seconds` | histogram updated once at the first committed token, including preparation, queueing and binding |
| `ninfer_request_duration_seconds`, `ninfer_request_queue_seconds` | histograms for settled generation outcomes, including cancellation; exceptional failures have separate counts |
| `ninfer_gpu_utilization_percent`, `ninfer_gpu_memory_utilization_percent` | gauges: share of NVML's last sample period in which any kernel ran, and in which device memory was read or written. Measured on the first device (`--device`, or the first of `--devices`) |
| `ninfer_gpu_memory_used_bytes`, `ninfer_gpu_memory_total_bytes` | gauges: device memory in use by every process on the card (not only this server), and installed |
| `ninfer_gpu_temperature_celsius`, `ninfer_gpu_power_watts` | gauges: GPU core temperature and board power draw |
| `ninfer_gpu_power_limit_watts` | gauge: the board power limit the driver enforces now, after every limiter (`nvidia-smi -pl` included). A capped card is slower, so read throughput against it. All seven `ninfer_gpu_*` gauges are omitted, not reported as 0, when NVML or the device cannot be opened (no driver library, a container without it); a single reading NVML cannot give is omitted on its own |
| `ninfer_gpu_energy_joules_total` | counter: board energy used since the server attached to the GPU, from NVML's lifetime energy counter. The rate over any window is the mean power over it (`rate(ninfer_gpu_energy_joules_total[5m])` is watts), which the instantaneous `ninfer_gpu_power_watts` cannot give. It starts at 0 at attachment, not at driver load, and keeps counting through an NVML counter reset. Omitted, like the other `ninfer_gpu_*` series, when NVML cannot supply it (older drivers, a card without an energy counter) |
| `ninfer_context_store_images`, `ninfer_context_store_used_bytes` | gauges: sessions and bytes held by the [context store](#context-store) (zero when it is off). `used_bytes` is what `--context-store-max-gib` is enforced against: with `--context-store-peer` this engine's share of the physical size, so summed over a box's engines it is what the disk holds |
| `ninfer_context_store_logical_bytes`, `ninfer_context_store_shared_bytes` | gauges: the directory's size with shared chunks counted in full (what `du` on it alone shows), and the part of it that a peer engine's directory also holds by hard link |
| `ninfer_context_store_writes_total`, `_write_failures_total`, `_dropped_total` | sessions written, writes that failed, sessions not queued because the write queue was full |
| `ninfer_context_store_bytes_written_total`, `_bytes_stored_total`, `_bytes_reused_total` | new chunk bytes written (raw size), what they took on disk after [compression](#context-store), and chunk bytes a write found already stored |
| `ninfer_context_store_peer_images_total`, `_peer_bytes_linked_total`, `_peer_skipped_total`, `_peer_link_failures_total` | with `--context-store-peer`: sessions imported from peers, chunk bytes hard-linked (shared on disk, not copied), sessions not imported (damaged, expired, over budget, or gone mid-import) and chunks that could not be linked |
| `ninfer_context_store_evicted_total`, `_corrupt_total` | sessions removed for space, age or supersession, and because they could not be read back intact |
| `ninfer_context_store_corrupt_by_reason_total{reason}` | `_corrupt_total` by what was found: `startup` (a chunk missing when the store opened, with no bucket to fetch it from), `manifest` (a manifest that does not describe its session), `chunk` (a chunk whose bytes do not match, with no bucket to repair it), `remote` (the bucket's copy missing or damaged too) |
| `ninfer_context_store_restored_sessions`, `_restored_bytes`, `_restore_seconds` | gauges: what start-up restored into the cache, and how long it took |
| `ninfer_context_store_hydrations_total`, `_hydrated_tokens_total`, `_hydration_failures_total`, `_hydration_seconds_total` | stored sessions read back for a request, the prompt tokens that saved, failures (the request was prefilled, or its admission did not use what was read) and the time requests waited for the reads, failed ones included |
| `ninfer_context_store_hydration_failures_by_reason_total{reason}` | `_hydration_failures_total` by reason: `load_miss` (the store could not read the session back: gone, damaged, or the bucket failed; the request then looks for another image), `deadline` (the read, or the download before it, did not finish in the request's wait), `host_capacity` (the Host tier could not make room, within the wait when room could still come), `host_geometry` (room was made but the session's states found no contiguous Host extents), `adopt` and `not_candidate` (imported, but the cache could not take it or did not offer it to the request), `unused_at_admission` (the request was admitted from something shallower), `invalid_image` (written under another model or configuration), `exception` (anything else that failed during the import). Each failure is also logged as a warning: `context store hydration failed \| <id> \| <reason> \| <size> \| resume at <tokens> \| waited <ms>` |
| `ninfer_context_store_shared_writes_total`, `_shared_export_seconds_total` | public shared prefixes written to the store, and the Engine worker time spent copying them out |
| `ninfer_context_store_idle_writes_total`, `_idle_export_seconds_total` | conversations written in the background once idle (`--context-store-idle-seconds`), and the Engine worker time spent copying them out |
| `ninfer_context_store_eviction_writes_total`, `_eviction_export_seconds_total` | conversations queued for the store as the cache evicted them, and the Engine worker time spent copying them out |
| `ninfer_context_store_streamed_writes_total`, `_streams_abandoned_total` | sessions and shared prefixes written straight from the cache a chunk at a time while nothing else ran (never held whole in RAM), and those stopped because a request arrived (written again later) |
| `ninfer_context_store_buffer_refusals_total` | images not copied out for the background writer because they would have taken it past `--context-store-buffer-mib` |
| `ninfer_context_store_read_bytes_per_second` | gauge: the store read rate (read, verification and import into the Host tier) the cost model prices hydrations with, learned from the reads so far; 1 GB/s until the first read of at least 64 MiB |
| `ninfer_context_store_remote_images` | gauge: with a bucket, sessions it holds that the directory does not hold in full |
| `ninfer_context_store_remote_uploads_total`, `_remote_upload_bytes_total`, `_remote_upload_failures_total` | objects and bytes uploaded to the bucket, and uploads that failed |
| `ninfer_context_store_remote_downloads_total`, `_remote_download_bytes_total`, `_remote_download_failures_total` | chunks and bytes fetched from the bucket, and listings or fetches that failed or returned damaged data |
| `ninfer_context_store_remote_download_failures_by_reason_total{reason}` | `_remote_download_failures_total` by cause: `transfer` (the request to the bucket failed), `missing` (the bucket did not have the chunk), `damaged` (its bytes did not match), `install` (it could not be written to the directory, as on a full disk), `listing` (a listing, or a manifest read during one, failed). A download stopped at a request's deadline is not a failure here; it counts as a `deadline` hydration failure |
| `ninfer_context_store_remote_manifest_downloads_total`, `_remote_manifest_download_bytes_total` | session manifests a bucket listing downloaded to register sessions other engines wrote (not in the chunk counters above) |
| `ninfer_context_store_lookups_total`, `_lookup_hits_total`, `_lookup_seconds_total` | bucket lookups for a request that found nothing stored, those after which the store held a session ending on the request's prompt, and the time requests waited for them |
| `ninfer_context_store_remote_fetch_bytes_per_second` | the rate the store assumes for fetching a session's missing chunks (downloaded, verified and written to the directory together: the wait a fetch adds), learned from fetches; a session whose fetch would not fit in a request's wait is not chosen |
| `ninfer_context_store_remote_retired_total`, `_remote_uploads_skipped_total`, `_remote_uploads_dropped_total` | earlier turns deleted from the bucket once a later one was uploaded, queued uploads a later write made unnecessary, and queued uploads given up to keep the files they hold within the directory's limits (their sessions are uploaded at their next write) |
| `ninfer_context_store_remote_only_dropped_total` | sessions only the bucket holds whose manifest was dropped from the index, or not registered from a listing, because newer ones filled the manifests' share (a quarter) of `--context-store-max-gib`; they are registered again when there is room |

Histograms expose `_bucket`, `_sum` and `_count`. Metrics have bounded labels; they do not retain
request IDs or request text. Rates are calculated by the consumer, for example:

```promql
rate(ninfer_generation_tokens_total[1m])

rate(ninfer_spec_decode_accepted_tokens_total[1m])
/ rate(ninfer_spec_decode_draft_tokens_total[1m])
```

Detailed per-request records remain available through the
[structured request log](#structured-request-log). Earlier releases of this fork named these series
`ninfer:*`; colons are reserved for Prometheus recording rules, so they are now `ninfer_*`, and the
colon names are no longer emitted.

## OpenAI Chat Completions

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "What is speculative decoding?"}
    ],
    "max_tokens": 128
  }'
```

The endpoint supports:

- `system`, `developer`, `user`, `assistant`, and `tool` history, plus legacy `function` history;
- string content and ordered text/refusal parts; adjacent parts are preserved without inserted
  separators, and empty wire content remains an empty turn;
- User `image_url` parts, tool-result `image_url` parts used by compatible clients, and the User
  `video_url` extension using HTTP(S) or data URIs; image detail is omitted or `auto`;
- nonnegative `max_completion_tokens` and the legacy `max_tokens` spelling; zero performs prompt
  processing without generation, and omitting both applies the
  [default output limit](#default-output-limit);
- `temperature`, `top_p`, presence/frequency penalties, and signed integer `seed`;
- the compatible `top_k` (`0..64`; 0 means no limit, which is the 64-token cap) and `min_p` (`0..1`) sampler extensions;
- the NInfer `relaxed_drafting` extension (a number in `[0,1]`, `true` for 0.5, `false` for
  exact), which CHANGES THE OUTPUT DISTRIBUTION; see [Relaxed drafting](#relaxed-drafting);
- up to four non-empty stop strings, applied to both reasoning and answer output;
- the `ignore_eos` benchmarking extension shared with vLLM, SGLang and llama.cpp: a boolean,
  default `false`, that drops the checkpoint's own stop tokens so generation runs to the output
  budget (`finish_reason:"length"`) unless a caller-supplied stop string or context capacity ends
  it first. Caller stop strings still apply; any other value type is rejected with 400. Output past
  the model's natural end is not meaningful text. `/v1/responses` and `/v1/messages` do not
  honor it;
- `n:1` and text-only `modalities`;
- `response_format` of type `text`, `json_object`, or `json_schema`, and the `structured_outputs`
  extension (grammar, choice or regex); see [Output constraints](#output-constraints);
- non-streaming responses and server-sent event streams;
- `stream_options.include_usage`;
- function tools, optional `strict:true` argument schemas, `tool_choice` `auto`/`none`/`required`,
  named selection, `allowed_tools`, and `parallel_tool_calls`; assistant tool-call history,
  tool-result messages, and legacy function-call history;
- free-form [`custom` tools](#chat-custom-tools) in definitions, named selection,
  `allowed_tools` and assistant history;
- the top-level `reasoning_effort` field;
- `enable_thinking` and `preserve_thinking`, either at top level or in
  `chat_template_kwargs`;
- the `graft` extension selecting a [prompt graft](#prompt-grafts);
- the `thinking_budget` extension, a positive per-request [thinking cap](#openai-chat-completions);
- the `append_system_prompt` extension: [text added to the system prompt](#appending-to-the-system-prompt);
- Assistant `reasoning_content` and `reasoning` history aliases.

Options whose observable behavior the Engine cannot provide are rejected when they request that
behavior. This includes nonzero `logit_bias`, log probabilities outside the non-streaming
[Chat form](#chat-log-probabilities), audio/file input or audio output, explicit low/high image detail, web search,
moderation, low/high verbosity, stored Chat Completions, and non-empty legacy `functions`.
Each capability rejection identifies the affected field and the guarantee NInfer cannot provide.

### Appending to the system prompt

`append_system_prompt` (a NInfer extension on Chat Completions, a string) adds text to the end of the
request's system prompt. It is for a client that sends its own system prompt and cannot change it per
model, such as [Pi](https://github.com/badlogic/pi-mono), whose `models.json` can still add fields to
every request body through a model's `samplingParams`:

```json
{
  "id": "inkling-3d-coder",
  "samplingParams": {
    "lora": "3d-coder",
    "append_system_prompt": "Use only the Three.js core ES module from https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js. Do not import addons or legacy examples/js paths; implement any camera controls directly inside the HTML."
  }
}
```

- When the conversation starts with a system or developer message, the text goes at the end of that
  message's last text part, after a blank line.
- Otherwise it becomes a system message of its own at the start. A system message later in the
  conversation is left as it is.
- `""` and `null` add nothing; any other type is refused with the `append_system_prompt` parameter.
- The same text on every request keeps prompt prefix reuse working: the system prompt is still the
  same from one request to the next.

### Output constraints

JSON mode and JSON Schema use the standard protocol fields:

| Endpoint | Field |
|---|---|
| Chat Completions | `response_format: {"type":"json_object"}` or `{"type":"json_schema","json_schema":{"name":"answer","schema":{...},"strict":true}}` |
| Responses | `text.format: {"type":"json_object"}` or `{"type":"json_schema","name":"answer","schema":{...},"strict":true}` |
| Anthropic Messages | `output_config.format: {"type":"json_schema","schema":{...}}` |

`json_object` requires an object root. Schema mode follows the supplied root type and enforces the
[supported assertions](maintainer/constrained-decoding.md#42-json-与-schema-的执行合同), including when
`strict` is omitted or false. Unsupported assertions return HTTP 400 before generation. OpenAI
errors distinguish `invalid_json_schema`, `unsupported_json_schema` and `unsatisfiable_json_schema`;
`param` identifies the request field followed by the schema JSON Pointer. Anthropic uses its
`invalid_request_error` envelope with the schema location in the message. Responses echoes the
selected `text.format` in aggregate responses and SSE response objects.

JSON output may use any layout, compact or indented (whitespace runs are capped at 32
characters), and follows declared property order. State the desired content in the prompt; the
schema is not inserted into it. Only one output constraint may be supplied. `json_object` also
accepts `"schema":{"type":"object"}`, which llama.cpp-style clients send; any other schema belongs
in `json_schema`.

Schemas support positional arrays (`prefixItems` plus tail `items`) and inclusive/exclusive
`number` ranges. Bounded numbers use exact int64 integers or finite binary64-compatible decimal
and scientific notation with up to 17 significant digits. Bounds must retain their value when the
schema is parsed; numbers requiring greater precision receive `unsupported_json_schema`.
These capabilities also apply to strict tool parameters.

GBNF, choice and regex are available through the NInfer extension `structured_outputs`
on Chat Completions, Responses and Anthropic Messages. Supply exactly one member:

```json
{"structured_outputs": {"grammar": "root ::= \"yes\" | \"no\""}}
```

```json
{"structured_outputs": {"choice": ["positive", "neutral", "negative"]}}
```

```json
{"structured_outputs": {"regex": "(BUG|TASK)-[0-9]{4}"}}
```

Choice returns one literal string, preserving case and whitespace. The list must be nonempty;
duplicate entries have no extra weight, and an empty-string entry permits empty content.
Regex matches the complete content. It supports character classes, groups, alternatives and
repetition; `.` excludes line terminators, `\d`/`\w` use ASCII ranges, and `\s` includes Unicode
whitespace. Empty regex permits only empty content. Anchors are supported at the ends of top-level
alternatives. Lookaround, backreferences, word boundaries, Unicode properties, flags and unknown
escapes return HTTP 400. See the [language contract](maintainer/constrained-decoding.md#41-gbnf--regex--choice).
Invalid choices and regexes use `invalid_choice` and `invalid_regex`, with the request field in `param`.

These constraints apply to answer content; thinking is separate. GBNF supports recursive rules,
Unicode and repetition. All modes support streaming and all speculative backends. For assistant
continuation, the grammar covers the existing assistant content plus the generated suffix. Completion uses the model's EOS tokens;
output limits and cancellation can produce an incomplete answer. JSON modes can be combined with
active tools; GBNF, choice and regex require no active tools or `tool_choice:"none"`.
Output constraints reject custom stops. OpenAI errors use
`invalid_grammar` for invalid grammars and `constraint_dead_end` for a reachable prefix without a
legal next token. Anthropic reports these through its `invalid_request_error` envelope.
The `grammar` and `guided_*` aliases are not accepted.

**Inkling-2-Mini** serves every mode above. Its turn is framed by control tokens, which the server places
itself: the reasoning stays free text (a thinking budget's close included), and the constraint covers the answer
from its first token to the model's end. Under a constraint Inkling-2 writes no tool call, even with tools active.
Constrained requests run with `--spec dspark` and with several lanes (`--max-concurrency`); see the
[Inkling-2 notes](maintainer/inkling2-model.md#output-constraints).

**Muse Glimmer 1.5** serves every mode above, also beside tools. Its reasoning stays free text and the constraint
covers the answer. Constrained tool calls work as described [below](#tool-constraints), except that ordinary
`auto` calls are generated freely and checked afterwards; the server's default basic protection does not apply.
Beside a JSON constraint, a reply is the JSON or tool calls in the declared shape, as on the other models, so `content`
is always the JSON alone: the model cannot write an update to the user first.

**NemoChonk** (Mistral 5) refuses output constraints and constrained tool calls with HTTP 400.

Constrained responses include a NInfer `constraint` observation. `branch` is `undecided`, `content`,
or `tools`; `complete` means the committed language can end, and `terminated` means it accepted EOS.
A complete JSON value can therefore have `complete:true`, `terminated:false` and a length finish
reason. The observation also includes `cache` (`hit`, `built`, `waited`), `mask_positions`,
`mask_upload_bytes`, and `timings_seconds` for preparation, CPU mask work and matcher work.
These times are parts of existing request time and can overlap GPU execution.
Streaming sends the observation once: the Chat finish/usage chunk, the Responses terminal response
object, or Anthropic `message_delta`. Unconstrained responses omit it.

Semantically neutral fields do not make an otherwise executable request fail. All-zero
`logit_bias`, `logprobs:false`, `top_logprobs:0`, `verbosity:"medium"`, empty legacy tool controls,
text-only `audio` configuration, and `prediction` are accepted without changing Engine execution.
Metadata, user/safety identifiers, service-tier and prompt-cache hints are likewise advisory.
Unknown top-level fields are ignored.

A string `name` on any message is accepted and ignored, as the optional OpenAI participant label
that agent frameworks use to tag injected messages and that some clients mirror onto tool results.
It does not participate in tool identity, prompt rendering, or output, so distinct names do not
create distinct participants. Non-string values are malformed.

Function names replayed in message history (`tool_calls`, `function_call`, `function` messages)
must be non-empty strings but are not restricted to the definition charset, so history from other
clients or models round-trips unchanged. Tool definitions still require `[A-Za-z0-9_-]{1,64}`.
`allowed_tools` entries use the Chat shape `{"type":"function","function":{"name":...}}`; the flat
`{"type":"function","name":...}` form is also accepted.

For commonly generated OpenAI-compatible payloads, `repetition_penalty` is accepted only at its
neutral value `1`, and `mm_processor_kwargs` when empty or containing only null values. String-form
image/video URLs are also accepted.

Malformed protocol values return field-specific HTTP 400 errors. Invalid media sources, bytes, or
decoded content use `invalid_media`; remote fetch and timeout failures retain their dedicated
server-error codes. Failures in the normalized prompt contract use `invalid_prompt`; typed capacity
and availability failures retain their dedicated codes. Internal invariant failures are not
relabeled as client input errors.

The request `model` must equal the public model ID: the artifact `metadata.name` by default
(falling back to its architecture name when absent), or the explicit `--model-id` override.
Reasoning is returned separately as `reasoning_content`; answer text remains in `content`.
The thinking ends at a `</think>` followed by a line break (the model writes `\n</think>\n\n`) or by
the end of the turn. A `</think>` that thinking quotes while it discusses the tag, followed by a
space, a quote, a backtick or other text on the same line, stays reasoning, so the rest of the
thinking is not published as the answer. Constrained output (tools under `basic`, JSON formats)
still requires the exact `\n</think>\n\n` framing.

For non-strict tools, a direct top-level tool-parameter
`type`, or an `anyOf`/`oneOf` composed entirely of explicit primitive types, guides conversion of
Qwen's untyped parameter text. It does not decide whether structurally complete markup is a tool
call. String-admitting values remain strings, including the empty string, except that the exact word
`null` is JSON null when the parameter also admits null (`"type":["string","null"]`). An empty block for a
declared non-string parameter is omitted. Admitted JSON values retain their JSON type;
case-insensitive boolean text is normalized to `true` or `false`. A nonempty schema mismatch remains
a structured call: valid JSON retains its represented type and other text becomes a JSON string so
the tool consumer can report the validation error and continue the agent loop. Schemas without a
supported explicit type retain untyped inference. NInfer does not apply defaults, enforce required
properties, or perform recursive JSON Schema validation on this route.

On the unconstrained route, the parser also accepts the XML call forms agent harnesses such as
Claude Code prompt models with: a `<function_calls>` wrapper, bare `<function ...>` and
`<invoke ...>` calls (closed by the matching `</function>` or `</invoke>`), `name="..."` or
`name='...'` attributes in place of `=name`, and `<param ...>...</param>` parameters. Opening and
closing tags must match. Repeated parameter names keep the last value at the first key's position,
as on the constrained route; `duplicate_parameters_repaired` in the
[structured request log](#structured-request-log) counts them.

In the short `<param>` form, a single `<![CDATA[...]]>` section can delimit the entire value.
For a declared string parameter, the parser preserves every byte inside the section, including
leading and trailing newlines and literal closing tags. Only whitespace may surround the section
inside the parameter. An unterminated section makes the call malformed.

String parameters preserve function/tool-call markers and balanced nested
`<parameter=...>...</parameter>` text as value bytes. The Qwen wire format has no delimiter escape,
so a standalone `</parameter>` ends a value only when whitespace and then another parameter, the
function's closer, or the end of the output follow it; any other one is value text, such as a shell
command that echoes the markup. An unmatched nested parameter opener, or a quoted closer that is
followed by the next token, cannot be represented unambiguously and makes that tool-call region
ordinary content. Later content is still examined: the first tool-call region (any accepted marker
form, or a later `<tool_call>` after one that failed) that parses to the end of the output becomes
the structured turn, and any quoted markup before it stays ordinary content. A marker inside a
Markdown code fence (```` ``` ```` or `~~~`) or inline code of the answer is a quoted example and
stays content even when it is a complete call; only the text before the marker decides, so streamed
and complete responses agree. A marker after a closed fence, or after a sentence on the same line,
still opens a call. Inline code is tracked per paragraph (a blank line or a fence ends one), so an
unpaired backtick earlier in the same paragraph also makes a later marker text.

A model sometimes writes its tool calls inside its thinking and ends the turn with its stop token
without ever closing the thinking, so no call reaches the answer. On the unconstrained route such a
call is **executed**: when, from a marker (found by the same rules as in the answer) to the end of
that thinking, there is nothing but complete calls to declared tools, those calls become the
structured turn, and the operational log notes the recovery at Info severity. This means a call the
model wrote while still thinking is returned for execution when the model ended its own turn right
after complete, declared calls. The thinking stays reasoning, including the calls' text, and none
of it is published as content. Nothing is recovered when the thinking was closed, when the turn
published any content, when it ended at the output limit, context capacity, a stop string or a
cancellation, or when prose, a quoted marker or a cut call follows the last call. Constrained tool
output cannot end inside thinking: its grammar admits the stop token only after the canonical
thinking close, so this recovery does not apply there.

#### Tolerant tool calls

By default a tool-call region the parser cannot read exactly is returned as ordinary content, so an
agent client shows raw `<tool_call>` text where a tool should have run. `--tolerant-tool-calls`
(off by default) repairs the common ways a model breaks that markup and returns the calls
structurally instead. It applies only to free tool output, that is requests sent with
`tool_constraints:"auto"` that fall back to free generation as described under
[Tool constraints](#tool-constraints). Constrained output, the default, already admits only exact
calls and never consults the flag.

With the flag, these calls are kept whatever ended the turn:

- complete calls followed by prose or by a malformed or cut call: the calls are kept and what follows
  them is dropped. Prose that itself contains another call marker is not dropped: the calls before it
  may be an example the answer quotes, so the later region is tried instead;
- complete calls inside a `<function_calls>` wrapper that never closes;
- a call whose opener the model mangled inside `<tool_call>`: a dropped or doubled `<`, a leaked
  `<|im_start|>`, a dropped `function` keyword (`<=name>`), or a missing `>` after the function name
  when the next tag follows on the next line;
- a complete call to a tool name the request did not declare. It is returned for the client to
  reject, since leaking it as text would hide the call; strict parsing returns it as text.

A final call whose parameters all closed but whose `</function>` or `</tool_call>` is missing is
kept only when the model ended the turn itself with its stop token. If the turn ended at the output
limit, context capacity, a stop string or a cancellation, the call may have been cut between
parameters, so only the calls before it are kept, as on the constrained route.

The flag **never** keeps a call whose parameter value was cut off before its closing tag: a cut path,
command or patch would run as something the model did not write. Such a call is dropped (or, when
it is the only one, the output stays text). For the same reason it drops nothing that holds a
`</parameter>`, `</param>`, `</function>` or `</invoke>` closer before the next call marker: a
value that quotes a closer followed by the next token (`echo '</parameter>` then `</function>'`)
would have been split there, so the region stays text as under strict parsing. The flag also
never applies to calls recovered from unclosed thinking, which must parse exactly. A repaired turn
reports `tolerant_recovered` in the [structured request log](#structured-request-log) and logs one
Info line.

### Tool constraints

The three protocols share one constrained tool implementation:

| Choice | Generated calls |
|---|---|
| `auto` | Text or calls; zero to many |
| `none` | No tool calls; declarations remain in the prompt |
| OpenAI `required` / Anthropic `any` | One or more calls |
| OpenAI named function or custom tool | Exactly one call to that tool |
| Anthropic named `tool` | One or more calls to that tool |
| OpenAI `parallel_tool_calls:false` / Anthropic `disable_parallel_tool_use:true` | At most one call; exactly one when a call is required |

OpenAI `allowed_tools` supports `auto` and `required`. Selection changes generation permissions,
while all declarations retain their original order in the prompt. Requests with tools enable
**basic structural constraints by default**, including ordinary `auto` calls without `strict`.
The model can answer normally or start a tool call; a call must use the model's tool framing and a
declared function name.

Non-strict parameter names and order remain open. Their schema supplies the existing value
normalization hints; it is not compiled as a strict constraint. Open objects, root unions, and
unsupported schema assertions therefore remain usable. Repeated parameter names use the last
value, retaining the first key position; the published JSON object contains each key once.
`strict:true` additionally enforces the parameter contract below.

Top-level `tool_constraints:"auto"` opts into request-driven constraints: ordinary non-strict
`tool_choice:"auto"` then uses free generation. Strict tools, selection/count restrictions, and
`tool_choice:"none"` still enforce their requirements. `tool_constraints:"basic"` is the default except on MiniCPM5 Chat Completions.
MiniCPM5 defaults to `auto` so ordinary calls can use the checkpoint's named
`<function>` and `<param>` markers and CDATA values. An explicit constraint
still takes precedence. Strict and required tools retain enforced framing.

With JSON object/schema output, `auto` permits either a JSON answer or a complete tool-call sequence.
Required/named choices permit calls for that turn; after supplying the tool result, use `auto` for
the final JSON answer. `none` permits only JSON. The JSON schema is validated on every turn.
This combination enforces tool framing even with `tool_constraints:"auto"`; `strict` continues to
control argument-value validation. Tool markers inside JSON strings remain ordinary string data.

A function's `strict:true` also constrains its argument values against its schema. Its parameter
root must reduce to a `type:"object"` schema with `additionalProperties:false`, including supported
`allOf` and local-reference combinations.
Properties are emitted in declaration order; optional properties may be omitted. Root
const/enum/unions are not supported. Values use the supported JSON Schema subset described above.
Top-level pure string parameters use raw text and preserve whitespace. Other values use JSON;
a top-level string/non-string union (such as string/null) is rejected because the Qwen parameter
format cannot distinguish those branches. Such unions inside JSON objects or arrays are supported.
Raw values cannot contain the delimiter `\n</parameter>`; unsatisfiable required values are rejected.
Integer arguments use signed 64-bit values; number arguments use finite binary64-compatible
representations. Unsupported schemas fail with HTTP 400 before generation.

The rules every tool grammar shares take about two seconds to compile. The server does this in the
background from warmup on, so only a tool request sent in the first seconds after startup waits for it.

The first request carrying a new set of strict tools compiles their argument grammar before it is
admitted; later requests with the same tool set reuse it. Grammars share their compiled rules, so
a new or edited tool set mostly reuses work already done. Measured on an RTX 3090 with Qwen3.8-27B
(whole request, `max_tokens: 1`, tools of two free-form strings, an enum and a boolean):

| First request with | v0.21 and earlier | Now |
|---|---:|---:|
| 1 strict tool | 5.2 s | 0.64 s |
| 8 strict tools | 25.4 s | 1.3 s |
| 8 strict tools, parameter descriptions changed | 25.1 s | 1.3 s |
| 19 strict tools | 58.5 s | 2.7 s |

For `auto` without JSON output, text can precede the first call. Required/named choices start directly with calls
(after thinking, if enabled). Once a constrained call starts, the suffix consists of complete calls
and model EOS. The grammar starts a call at a `<tool_call>` wherever it appears, including inside
Markdown code, so a model that shows the call format in a code fence (```` ``` ```` or `~~~`) or
inline code is made to complete a real call there. Under `auto` (calling optional, including
`allowed_tools` with `mode:"auto"` and `parallel_tool_calls:false`), a call region that opened
inside Markdown code is therefore returned as ordinary content, byte for byte, with no tool calls
as a plain text answer (`stop`, Anthropic `end_turn`, Responses `completed`), so an agent client never executes an example; the
request log records `fallback_reason: quoted_in_code`. The same Markdown rules as on the free route
decide (only the text before `<tool_call>` counts). Required and named choices must call, so their
calls are always structured. Active tool constraints require model EOS, so they cannot coexist with custom stop
strings or `ignore_eos`. Basic constraints are only a default: a request that sends stop strings
or `ignore_eos` with ordinary non-strict `auto` tools and no `tool_constraints` field falls back to
free tool-call generation instead of being refused, because many OpenAI-compatible agent clients
send stop strings with every request. A request that asks for constraints explicitly
(`tool_constraints:"basic"`, a required or named `tool_choice`, `parallel_tool_calls:false` or a
strict tool) together with custom stops is still rejected with HTTP 400 on `stop` (or
`ignore_eos`).
Token limits and cancellation can still stop generation: only completed calls are published.
A later call truncated by the token limit keeps `length`/`max_tokens`/Responses `incomplete` as the
terminal status.

**Streaming tool calls.** With tool constraints on (the default for Qwen models), a stream sends each
function call as it is written: its name first, then its arguments in pieces that join into one JSON
object. Text arguments, such as the contents of a file, arrive as they are generated; numbers,
booleans, objects and arrays arrive whole. If the token limit cuts a call, the client has received part
of its arguments and the terminal status says so (`length`, `max_tokens`, or Responses
`incomplete` with no `done` event for that call): do not run it. If a model repeats a parameter, the
streamed JSON repeats the key, and the last value counts. Calls are sent whole at the end of the turn for free
generation (`tool_constraints:"auto"`), `custom` tools and any call after one, a call the client's own assistant message
started, and the models whose tool calls have their own token format (Muse Glimmer, Mistral 5,
Inkling-2).
Assistant continuation may finish a partial call; a prefix containing a completed call is rejected.

Messages enter the selected template in their input order. The maintained Qwen templates keep
system/developer messages at their original positions.

Each function tool reaches the chat template with the `name`, `description`, `parameters`, `strict`
and `input_examples` the client sent, in its order; null and unknown members are left out, and a
missing schema is filled in as an object without properties. Arguments of a tool call in the history
must be a JSON object (empty or `null` counts as `{}`); anything else is HTTP 400 naming the call.

Prompt-bearing JSON objects retain their received member order through request parsing and prompt
rendering, including tool schemas and historical tool inputs. Canonical model-origin tool arguments
retain that member order in aggregate and streaming responses, so an unmodified replay reconstructs
the same ordered tool call. NInfer does not canonicalize semantically equivalent JSON: if a client
reorders members, inserts defaults, or otherwise rewrites a tool object, the changed rendered input
does not match the model-held endpoint and can reuse only an earlier exact checkpoint.
Generated token segmentation can also differ from re-encoding the same text, limiting prefix reuse.

`--chat-template FILE` selects a local Jinja template; by default, the server uses the template
stored in the artifact. See the [CLI guide](cli.md#text-input) for an example. An artifact that
still carries the unmodified Qwen3.6 or Qwen3.8 template (one converted without
`--resource chat_template.jinja=...`) is detected at startup and served with the bundled NInfer
template of that family instead. The stock template rejects a system message that is not first
(`System message must be at the beginning.`); the bundled one renders it in place. The choice is
made once per server, so cached prefixes are unaffected. `--chat-template FILE` still wins.

Clients send a wider effort vocabulary than the maintained Qwen templates accept (`low`, `medium`,
`xhigh`). This fork collapses `minimal` onto `low` and `high`/`max` onto `xhigh` before rendering,
so OpenAI and Claude Code requests that send `high` do not fail inside the template.

Control-token spellings quoted in message content, tool data or ordinary template kwargs are
encoded as text. Media placeholders come from the template and bind to actual image/video inputs.

`chat_template_kwargs` passes a JSON object to the template in Chat Completions, Responses and
Anthropic Messages. Values duplicated in typed request fields must agree. Null standard options
mean unspecified; other null values remain `none`. Messages, tools, generation mode and tokenizer
special tokens cannot be overridden through kwargs.

`--default-thinking-budget N` sets a positive default thinking-token cap for requests that start
in thinking mode. Non-thinking requests receive no cap. It may coexist with `--no-thinking`
because requests can explicitly enable thinking. A request overrides this default with a positive
integer: `thinking_budget` on Chat Completions and Responses (a NInfer extension, accepted at top
level), or `thinking:{"type":"enabled","budget_tokens":N}` on Anthropic Messages (a value of at
least 1024 and below `max_tokens`, per that protocol). A request that does not think receives no
cap, whatever it sends.

Add `--default-thinking-budget 512` to the startup command to cap model-origin thinking at 512
tokens for every thinking-enabled request.

At the cap boundary, Engine first honors a natural `</think>`, stop condition, cancellation, or
total output/context limit. If thinking remains open, it commits Qwen's canonical early-close
guidance and close marker to the same model sequence without sampling, streams the guidance as a
reasoning delta, and continues normal content or tool-call generation. Inserted tokens count in
completion usage and the request's `max_tokens`/`max_output_tokens` budget.

Near the end of the output window the early-close guidance may not fit. Let B be the requested
thinking budget, C the output the request can still produce (the smaller of its output limit and
the context left after the prompt, counting the final writable position), and R the number of tokens
that early close needs: the tokenizer-derived guidance and close marker plus one post-close model
token. R depends on the model's tokenizer and is not a fixed number. A request is never rejected
because C falls in B < C < B + R; Engine resolves it as follows:

- C <= B, or C - B >= R: the budget is B and early close is available, as above.
- C > R (and C - B < R): the effective budget is C - R, which is always below B. Early-close
  guidance and at least one post-close model token still fit.
- C <= R (and C > B): the budget cannot be enforced, so thinking runs to the output limit with no
  guidance inserted. The response can end inside the reasoning with empty content.

Logs report the requested budget, and the effective budget when it differs. A request that cannot
enforce its budget reports the requested value only. The server does not promise that the model will
emit nonempty content or a tool call after the marker. `model_thinking_tokens` in the request log
counts the model's thinking tokens for every thinking request, with or without a budget.

`--reasoning-loop off|stop|conclude` (default `off`) guards thinking-enabled requests against a
model that keeps rewriting the same passages in its thinking, which token penalties do not catch
because every pass varies a little.

- **Check.** Every 512 model-origin thinking tokens, at the end of a decode round, the thinking is
  split into words (letters, digits and non-ASCII bytes; ASCII case folded) and punctuation marks.
  The guard fires when at least 25 % of the last 2,000 words lie inside a 12-word passage that
  occurs at least three times in the last 30,000 words. A passage repeated twice (a recap) does not
  count. The measure and thresholds are those of Strata's `reasoning_loop_recovery` (measured on
  other models; NInfer has not re-tuned them).
- **`stop`** ends the reply there with `finish_reason` `length` (Anthropic `max_tokens`).
- **`conclude`** commits the same control span a reached thinking budget does (Qwen's early-close
  guidance plus `</think>`; on Inkling-2 its three-token close of the reasoning, which opens the answer), so the
  model answers from the thinking it has; no prompt is read again.
  When the remaining output budget cannot hold the span and one more token, or the request's
  thinking budget could not be enforced (early close unavailable, above), it stops instead.
- It applies to constrained requests too (tool constraints, `response_format`): the control span
  goes through the same grammar-checked path as a thinking budget, so a constrained request can
  still answer or call a tool after `conclude`. With `stop`, a constrained request ends as an
  interrupted one (completed calls only).
- The console line and the request log (`reasoning_loop_detected`,
  `reasoning_loop_thinking_tokens`, `reasoning_loop_coverage`) record each firing; `server_start`
  records the mode as `reasoning_loop`. It can mistake a long, deliberately repeated checklist for a
  loop; keep it off where the thinking legitimately repeats whole passages.

For Chat Completions, `reasoning_effort: "none"` requests disabled thinking. The other standard
values (`minimal`, `low`, `medium`, `high`, `xhigh`, `max`) reach the template on its three rungs:
`minimal` runs as `low`, `high` and `max` as `xhigh`, so clients such as Claude Code that send
`high` work against the bundled Qwen templates. Qwen4-35B-A3B's template has the rungs `off`,
`low`, `high` and `xhigh`. On that model:
- `none` turns thinking off;
- `minimal` and `low` run as `low`;
- `medium` and `high` run as `high`;
- `xhigh` and `max` run as `xhigh`.

Muse Glimmer 1.5 cannot turn thinking off: `none`, `minimal`, `--no-thinking` and
`enable_thinking: false` all run as `low`, so a reply may still contain reasoning.

`--reasoning-effort minimal|low|medium|high|xhigh|max` sets the effort of every thinking-enabled
request that states none on any endpoint, collapsed onto the same rungs. A request effort
(`reasoning_effort`, Responses `reasoning.effort`, Anthropic `output_config.effort`, or
`chat_template_kwargs.reasoning_effort`) overrides it. The default never enables thinking: requests
that run without thinking, through `--no-thinking` or their own options, receive no effort.
Conflicting explicit `enable_thinking` and effort values return `conflicting_template_option`.

`preserve_thinking` controls reasoning retention according to the selected template. Request
options override server defaults set with `--no-thinking` and `--preserve-thinking`. Unspecified
thinking, effort and preservation options use the template's defaults.

Streaming begins with an assistant-role chunk, sends separate reasoning and content deltas, then a
finish-reason chunk and `[DONE]`. When `stream_options.include_usage` is true, a final empty
`choices` chunk contains completed usage. Aggregate and streamed usage include cached prompt tokens
and reasoning-token details; choices carry `logprobs: null` when log probabilities were not
requested, and aggregate assistant messages carry `refusal: null` because refusal output is not
supported.

### Chat log probabilities

`logprobs: true` on Chat Completions returns the log-probability of every generated token and, with
`top_logprobs` (0 to 20), of its most likely alternatives in `choices[0].logprobs.content`. The
common use is classification, multiple-choice scoring and calibration, where one answer token
carries the result:

```json
{"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "Answer A, B, C or D: ..."}],
 "max_tokens": 1, "temperature": 0, "logprobs": true, "top_logprobs": 5,
 "chat_template_kwargs": {"enable_thinking": false}}
```

Each entry has `token`, `logprob` and `bytes` (the token's exact bytes, which are not always valid
UTF-8 alone: `token` then shows U+FFFD for the broken part), plus `top_logprobs` in the same shape,
best first. There is one entry for each generated token, in order, so the list is as long as
`usage.completion_tokens`; the stop token that ends a reply is one of them. The values are the
model's own distribution, a softmax over the raw logits before temperature, penalties, filters and
grammar masks, so they do not change with the sampling settings. They are exact under every
decoding mode, including MTP, DFlash2 and n-gram copy speculative rounds: an accepted draft token
reports the target model's probability for it, like any other token. The Qwen3.5 family (27B,
35B-A3B and their Qwen3.6/3.8 releases), Qwen4 and Qwen3.8-Flash-Next return them; asking for them
costs nothing in requests that do not.

The response is built when generation finishes, so the request must be non-streaming, and thinking
must be disabled (`chat_template_kwargs.enable_thinking=false` or `reasoning_effort=none`):
otherwise the first tokens are reasoning, and a thinking budget or reasoning-loop guard inserts
tokens the model never produced. Anything else fails with `logprobs_not_supported`. The
[Responses endpoint](#responses-log-probabilities) returns the same entries; the Anthropic endpoint
has no log-probability field.

### Chat custom tools

Chat Completions accepts free-form `custom` tools in the OpenAI Chat shape:

```json
{
  "type": "custom",
  "custom": {
    "name": "apply_patch",
    "description": "Edit files with a patch.",
    "format": {"type": "grammar", "grammar": {"syntax": "lark", "definition": "start: ..."}}
  }
}
```

`format` is omitted, `{"type":"text"}`, or a `grammar` with `syntax` `lark` or `regex` and a string
`definition`. A custom tool is lowered exactly as on [Responses](#custom-tools): the model sees a
strict function under the tool's name with one required string parameter, `input`, whose
description carries the grammar. The grammar is **advisory** (shown, not enforced); the strict
lowering is enforced, so `input` is the call's only argument and its text is returned byte for byte,
except that it cannot contain a line break directly followed by `</parameter>`. Like any strict tool,
a request declaring a custom tool is constrained even with `tool_constraints:"auto"`, so it cannot
use custom `stop` strings or `ignore_eos` (HTTP 400 on `stop`/`ignore_eos`).

A generated call is answered in the OpenAI Chat custom tool call shape, in `message.tool_calls`:

```json
{"id": "call_...", "type": "custom", "custom": {"name": "apply_patch", "input": "*** Begin Patch
..."}}
```

Streaming sends the same object with its `index` in one `delta.tool_calls` entry
(`{"index":0,"id":"call_...","type":"custom","custom":{"name":"apply_patch","input":"..."}}`); as for
function calls, the complete input is sent once generation finishes, so the streamed `input`
pieces concatenate to the aggregate value. `finish_reason` is `tool_calls`.

Custom tools may be forced with `tool_choice: {"type":"custom","custom":{"name":...}}` and listed in
`allowed_tools` as `{"type":"custom","custom":{"name":...}}` (the flat `{"type":"custom","name":...}`
is also accepted there, as it is for function entries). An assistant history entry
`{"id":...,"type":"custom","custom":{"name":...,"input":"..."}}` is replayed as the same Engine call
(`{"input": "..."}` arguments); its result is an ordinary `tool` message. Referring to a declared
custom tool as a function, or the reverse, fails with HTTP 400: `duplicate_tool_name` when both are
declared in `tools`, `invalid_tool_choice` in `tool_choice`, and `invalid_tool_history` in
`messages`. Calls of undeclared tools in history are accepted, as for functions.

### Multimodal request

Start the server with `--vision` before sending media:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }],
    "max_tokens": 128
  }'
```

OpenAI image and video sources may be HTTP(S) URLs or base64 data URLs.

Text and media requests use one complete-prompt context contract. After chat-template rendering and
media-token expansion, the result must fit Engine `--max-context`. Images and videos have no
separate cap of their own: a prompt's media may take whatever the context leaves after its text,
and one item may take at most 16,384 merged tokens (larger media is downscaled to fit, as before).
There is no fixed image/video item-count limit: item count is admitted through the context, the
aggregate source bytes, the decoded-pixel limits and the live-memory budget below.

**Images within the context go in at full detail, and a prompt past the context is refused.** The
server never shrinks or drops an image to make a prompt fit. Agent loops re-send every earlier
screenshot each turn; changing one of them would change the prompt from that image on, and the next
turn would re-prefill everything after it (minutes at a long context). So a long screenshot session
keeps every earlier image exactly as it was, and each turn reuses the whole cached prefix. When the
text and images together exceed `--max-context`, the request fails with HTTP 400
`context_length_exceeded`, the same as a text prompt that is too long, and the message gives the
images' and the text's token counts. The client then compacts the conversation (summarise earlier
turns, or drop old screenshots itself). Videos follow the same rule. The check runs before anything
is decoded, from the images' sizes, so a prompt the images already push past the context costs no
decoding; a video's size is known once it is scanned, so a prompt that only its videos push past
the context is refused when they have been prepared. Image sizes are remembered by content digest, so a repeated
screenshot is not probed again on later turns.

**Memory.** A request holds all of its images' prepared patches (12 KiB per image token: a
1,120-token desktop screenshot is about 13 MiB) until the model has them, and they must fit
`--media-live-mib` together (2,048 MiB by default: about 170,000 image tokens, or 150 such
screenshots, in one prompt). A request whose media needs more is refused at once with HTTP 400
`media_budget_exceeded`, naming what it needs; raise `--media-live-mib` for longer screenshot
sessions, at 12 MiB of RAM per 1,000 image tokens. The live budget must hold at least one item at
the configured size: the model's pixel ceilings as lowered by `--vision-max-merged`, at most 16,384
tokens (192 MiB) and at most the context, so `--vision-max-merged 256` with `--media-live-mib 3` is
accepted. A video is counted at the largest an item may be until it is scanned; when that would
not fit the live budget, the request's videos are scanned first for their real size. Preparing requests reserve
their payloads' bytes from it before they decode anything, so two requests can never each hold part
of what the other is waiting for. Images inside the cached prefix are still decoded (or taken from
the media cache) on every turn, though only the new ones go through the Vision tower.
`oversized_image: "error"` still rejects an image that needs the normal resize.

Media cache misses run as independent decode → resize → BF16-pack tasks on a bounded host worker
pool. Prepared payloads are keyed by SHA-256 of the acquired bytes, the modality and (for images) the
pixel ceiling they were resized under, so repeated media
in later requests reuses the exact immutable BF16 patch input; concurrent identical misses use one
single-flight build. `--media-cache-mib` bounds LRU-retained payloads, while
`--media-live-mib` bounds every cache-, request-, or runtime-referenced payload. Cache eviction does
not invalidate a request reference, and live bytes are returned only when the final reference is
released. Each preparing request first reserves its payloads' bytes from the live limit, so
concurrent partial builds cannot deadlock the memory account.

An expanded prompt beyond `--max-context` returns HTTP 400 `context_length_exceeded`, with the
prompt's token count and the limit: `prompt is too long: 140250 tokens > 131072 maximum (this model's
maximum context length is 131072 tokens)`. Agents look for this wording to decide when, and how
much, to compact. Counting stops at four times the limit, and a prompt with media may be refused
before the media is decoded; the message then adds `the prompt is at least this long`. A media preprocessing resource rejection
returns HTTP 400 `media_budget_exceeded`. HTTP 413 `request_too_large` is reserved for a raw request
body that exceeds `--max-request-mib` before JSON parsing; it is not used for model-context or media
resource errors.

## OpenAI prompt caching

Chat Completions and Responses translate OpenAI cache hints into optional shared-prefix write
candidates:

- omitted `prompt_cache_options` creates a default implicit candidate at the end of the latest
  cacheable content part;
- `mode:"implicit"` requests the same automatic candidate explicitly;
- `mode:"explicit"` disables that implicit write for the request;
- `prompt_cache_breakpoint:{"mode":"explicit"}` on supported content creates an explicit
  candidate.

The automatic candidate precedes the message closing tokens, allowing reuse when the same message
body grows and its previous tokens remain an exact prefix. An explicit marker keeps its requested
location. Responses applies this policy after expanding stored history.

The next turn of the same conversation resuming from the automatic candidate counts as that
conversation continuing, not as another request sharing the prefix. Once a later turn's prompt
has been cached past it, an entry no other request used is released first when the Host cache is
full, so each turn resumes from the conversation's newest prompt rather than an old one. A second
request using the entry marks it shared.

One request carries at most four writes. Explicit markers take precedence: four explicit candidates
leave no extra slot for an automatic candidate. If more explicit markers appear in the history, the
latest four remain write candidates. Exact reads of already-published prefixes do not require the
request to repeat a marker.

These fields are optimization hints. A legal boundary that cannot be represented as an exact
rendered-token frontier is ignored without changing prompt content. `prompt_cache_key` is not a
prefix identity, but on Chat Completions and Responses a non-empty key (at most 256 bytes) tells the
Engine the conversation will be extended, and it keeps a private long-anchor checkpoint at the end of
the prompt, so an agent loop with no new user turn between requests resumes from its previous request.
Valid TTL/retention values are accepted, but NInfer does not
promise their wall-clock residency; physical retention follows the resource scheduler.

When the Host tier is full, a write competes for a place by what it would save:
- **Proven entries are protected.** A prefix that a second request has used, such as shared
  instructions, keeps its place against new one-off writes.
- **A new, unproven write competes with other unproven entries.** It replaces one only when it
  would save more prompt tokens than that entry would cost to recompute. A stream of one-off prompts
  (labelling, say) therefore does not pay a Host write per request, whether or not the client sends
  `mode:"explicit"`.
- **Unused entries lose their claim with age.** An unproven entry's claim halves each time 32 full
  turnovers of unproven writes pass without it being used. So a tier filled early by long one-off
  prompts does not refuse newer ones forever: stale entries are replaced, oldest first. A long
  prompt that is costly to recompute keeps its place longer than a short one.

## OpenAI Responses Core

NInfer implements the typed-Item and semantic-event core of the OpenAI
[Responses API](https://developers.openai.com/api/reference/resources/responses/overview). All
supported model instances use this same adapter and Engine route. It is intentionally not
advertised as full parity with OpenAI-hosted tools, durable cloud storage, background jobs,
Conversations, or compaction.

### Create a Response

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "instructions": "Answer concisely.",
    "input": "What is speculative decoding?",
    "max_output_tokens": 128,
    "store": true
  }'
```

The same endpoint works with OpenAI SDKs by replacing their base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-secret")
response = client.responses.create(
    model="qwen3.8-27b",
    instructions="Answer concisely.",
    input="What is speculative decoding?",
    max_output_tokens=128,
)
print(response.output_text)  # SDK helper derived from response.output
```

`output_text` is an SDK convenience property. It is not emitted as a top-level wire field; the
wire response contains typed `output` Items.

### Create request fields

| Field | NInfer Responses Core contract |
|---|---|
| `model` | required non-empty string; must equal the artifact-derived public model ID or explicit `--model-id` override |
| `input` | string or typed Item array; it may be omitted or empty only when `previous_response_id` already supplies a user query |
| `instructions` | optional string, inserted before the reconstructed conversation for this request only |
| `previous_response_id` | optional ID of a retained local Response |
| `max_output_tokens` | non-negative integer; omission executes with the [default output limit](#default-output-limit) but remains `null` in the Response object |
| `stream` | boolean; `true` selects Responses SSE rather than a JSON body |
| `store` | boolean, default `true`; controls local retrieval and continuation state |
| `temperature` | finite number in `[0,2]` |
| `top_p` | finite number in `[0,1]` |
| `metadata` | at most 16 string pairs; keys at most 64 characters and values at most 512 |
| `client_metadata` | Codex client extension; an object or `null`, accepted as opaque tracing metadata with no generation effect |
| `reasoning.effort` | `none` requests disabled thinking; other standard effort values pass to the selected template |
| `reasoning.summary`, `reasoning.generate_summary` | `auto`, `concise` or `detailed` (other values are rejected, and the two must agree when both are sent); accepted as a hint only. NInfer produces no reasoning summaries, so the response reports `reasoning.summary: null` and an empty `summary` on reasoning Items. `reasoning.context` and `reasoning.mode` are rejected with `reasoning_option_not_supported` |
| `chat_template_kwargs` | template parameters as a JSON object; standard options merge with typed fields |
| `preserve_thinking` | alias for `chat_template_kwargs.preserve_thinking`; conflicting values are rejected |
| `graft` | NInfer extension: name of a [prompt graft](#prompt-grafts) or control vector (two joined by `+`), or `null`; also accepted by input token count |
| `thinking_budget` | NInfer extension: positive per-request [thinking cap](#openai-chat-completions), or `null`; rejected by input token count, which does not generate |
| `relaxed_drafting` | NInfer extension: this request's [relaxed drafting](#relaxed-drafting) threshold, a number in `[0,1]`, `true` (0.5), `false` (exact) or `null` (the server default); CHANGES THE OUTPUT DISTRIBUTION |
| `text.format` | `text` (default), `json_object`, or `json_schema`; see [Output constraints](#output-constraints) |
| `tools` | direct function and free-form `custom` definitions, or namespace groups containing them; see below |
| `tool_choice` | `auto`, `none`, `required`, a named function or `custom` tool, or `allowed_tools` of function and custom entries with mode `auto`/`required`; namespaced selection carries both `namespace` and `name` |
| `parallel_tool_calls` | `true` by default; `false` enforces at most one call |
| `max_tool_calls` | non-negative integer accepted as a hosted-tool no-op; NInfer does not execute hosted tools |
| `truncation` | omitted or `disabled`; overlong input fails instead of silently dropping Items |
| `top_logprobs` | `0` to `20`, the alternatives per generated token; nonzero needs `include` to contain `message.output_text.logprobs`; see [log probabilities](#responses-log-probabilities) |
| `service_tier` | omitted, `auto`, or `default`; the response reports `default` |
| `background` | omitted or `false` |
| `include` | `reasoning.encrypted_content` (reasoning Items also carry `encrypted_content`, a plain encoding of the raw reasoning text that lets a `store=false` client replay it: not encryption or a signature) and `message.output_text.logprobs` (see [log probabilities](#responses-log-probabilities)); any other value fails with `include_not_supported` |
| `stream_options.include_obfuscation` | optional boolean; accepted as a transport hint, but this local server emits no padding |
| cache and client hints | `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`, and explicit breakpoints follow [OpenAI prompt caching](#openai-prompt-caching); `safety_identifier` and `user` are accepted as client hints |

<a id="responses-log-probabilities"></a>
**Log probabilities.** With `include: ["message.output_text.logprobs"]` the message's `output_text`
part carries `logprobs`, the same entries as [Chat](#chat-log-probabilities) (`token`, `logprob`,
`bytes`, and `top_logprobs` when `top_logprobs` is set), one for every generated token. The same
limits apply: non-streaming only, and thinking disabled (`reasoning.effort: "none"`); anything else
fails with `logprobs_not_supported`. A request that declares `tools` is refused too: a response that
only calls tools has no message to carry the entries, so they would be dropped silently.

Unknown top-level fields fail with `unknown_parameter`. Recognized but unsupported features fail
with a field-specific 400 error instead of being silently ignored.

### Input Item contract

String `input` is normalized to one user `message` with an `input_text` part. Array input accepts:

| Item | Supported form |
|---|---|
| `message` | roles `user`, `assistant`, `system`, and `developer`; string content or typed content array |
| `input_text` | message content part containing string `text` |
| `output_text` | assistant-message replay part containing string `text` |
| `refusal` | assistant-message replay part; its text enters assistant history |
| `input_image` | user- or assistant-message part with HTTP(S) or data-URI `image_url`; detail omitted or `auto`; requires server `--vision` |
| `input_video` | NInfer extension with HTTP(S) or data-URI `video_url`; requires server `--vision` |
| `reasoning` | raw replay Item with `reasoning_text` content (`content` itself may be omitted); summary/encrypted metadata may accompany raw text but cannot replace it |
| `function_call` | completed assistant call with optional `id` and namespace, plus required `call_id`, `name`, and JSON-object string `arguments` |
| `function_call_output` | completed result with required `call_id` and optional matching name/namespace assertion; `output` may be a string or a non-empty array of `input_text`/`input_image` parts |
| `custom_tool_call` | completed assistant call of a [custom tool](#custom-tools) with optional `id` and namespace, plus required `call_id`, `name`, and string `input` |
| `custom_tool_call_output` | as `function_call_output`, for a custom tool's call |

Contiguous assistant-owned Items form one assistant history turn in the representable order
`reasoning` -> assistant message content -> `function_call`/`custom_tool_call`. Multiple message
Items append their content parts, multiple calls retain declaration order, and a reasoning-only turn
is retained. A user, system, developer, `function_call_output`, or `custom_tool_call_output` Item
ends the group; an order that would require
rearranging assistant content fails with `invalid_assistant_history`. Results are validated by
`call_id` and reordered to call declaration order before prompt rendering; unknown, duplicate, or
unrepresentable partial result sets fail with `invalid_tool_history`. Canonical input Items retain
client order. Input Item IDs are preserved when supplied and generated otherwise; duplicate IDs
fail.

System and developer message Items retain their positions in the input array. Top-level
`instructions` is represented as a leading developer turn for the current request; target-specific
role lowering occurs only in the Qwen family frontend.

An `input_text`, `input_image`, or tool-result part may carry
`prompt_cache_breakpoint:{"mode":"explicit"}`. Write selection follows
[OpenAI prompt caching](#openai-prompt-caching); boundaries affect reuse opportunities, not prompt
identity or output semantics. String message status/phase metadata is accepted but has no Qwen
prompt representation.

`input_file`, `input_audio`, image `file_id`, non-`auto` image detail, reasoning metadata without raw
reasoning text, partial tool Items, and other Item/content types are not supported. HTTP media URLs
stored in a response chain are fetched again when that chain is continued; use data URIs when the
historical media bytes must be immutable.

### Function tools

Responses function definitions may be declared directly rather than inside Chat Completions'
nested `function` object:

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get current weather",
  "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": false
  },
  "strict": true
}
```

They may also be grouped in a Responses namespace:

```json
{
  "type": "namespace",
  "name": "mcp__weather",
  "description": "Weather service",
  "tools": [{"type": "function", "name": "get_current"}]
}
```

NInfer gives each namespace/function pair a distinct internal Engine identity and restores the
separate `namespace` and `name` fields in aggregate output, SSE events, and replayed Items. The same
function name may therefore appear in different namespaces. Namespace members remain ordinary
client-executed functions; this does not add a remote MCP executor.

NInfer renders these definitions in the Qwen prompt and parses model output into separate
`function_call` output Items. Each output has a protocol Item `id` (`fc_...`) and a distinct
`call_id` (`call_...`). The client executes the function and sends a `function_call_output` Item in
a later request. Selection and strict argument enforcement follow the common tool contract above.

### Custom tools

Free-form `custom` tools take raw text instead of JSON arguments. Codex declares `apply_patch` this
way:

```json
{
  "type": "custom",
  "name": "apply_patch",
  "description": "Use the `apply_patch` tool to edit files.",
  "format": {"type": "grammar", "syntax": "lark", "definition": "start: begin_patch hunk+ end_patch\n..."}
}
```

The model sees a strict function under the tool's own name with one required string parameter,
`input`; the function keeps the tool's description, and the parameter's description says the input
is passed exactly as written and, for a `grammar` format, includes its `syntax` and `definition`.
The declared format is **advisory**: it is shown to the model, but neither a lark nor a regex
grammar is enforced on the generated text. What is enforced is the strict lowering: tool framing is
constrained, `input` is the call's only and required argument, and its text is returned byte for
byte (leading spaces, blank lines and all), except that it cannot contain a line break directly
followed by `</parameter>`, which is the Qwen tool format's value delimiter. Like any strict tool,
a request declaring a custom tool is constrained even with `tool_constraints:"auto"`, so it cannot
use custom `stop` strings.

A generated call returns as a `custom_tool_call` Item (`ctc_...`) with a `call_id` (`call_...`),
`name` (and `namespace` when declared in one) and the raw `input`. Streaming emits
`response.output_item.added` (with empty `input`), one `response.custom_tool_call_input.delta`
carrying the input, `response.custom_tool_call_input.done` with the complete input, then
`response.output_item.done`; as for function calls, these events are sent once generation finishes.
The client returns its result as a `custom_tool_call_output` Item. Custom tools may be named by
`tool_choice: {"type":"custom","name":...}` and listed as `custom` entries in `allowed_tools`.
Referring to a custom tool as a function, or the reverse, fails (`duplicate_tool_name` in `tools`,
`invalid_tool_choice` in `tool_choice`, `invalid_tool_history` in `input`). Chat Completions
accepts custom tools in its own wire shape; see [Chat custom tools](#chat-custom-tools).

Hosted tools, remote MCP tools, deferred loading, output schemas, and caller restrictions that
exclude direct invocation remain unsupported. That includes OpenAI tool search: a `tool_search`
tool, `defer_loading`, and `tool_search_call` / `tool_search_output` items are rejected with an
error that says tool search is unsupported and to send the tools directly. The Anthropic Messages
endpoint does support deferred tools (see its section below).

### Response object and usage

A terminal wire response has `object: "response"`, one of `completed`, `incomplete`, or
`cancelled` in `status`, and a typed `output` array. NInfer may emit:

- a `reasoning` Item containing raw `reasoning_text` and an empty summary;
- an assistant `message` containing an `output_text` part;
- one or more `function_call` or [`custom_tool_call`](#custom-tools) Items.

Ordinary model/string stops produce `completed`. Output-token or context-capacity exhaustion
produces `incomplete` with `incomplete_details.reason: "max_output_tokens"`. Errors accepted after
an SSE response has started produce `response.failed`, whose `error.code` is one of the wire enum
values (`server_error` unless the failure already uses one) with the detail in `error.message`;
validation and preparation errors remain normal HTTP error responses. `completed_at` is populated only for completed Responses. A
reasoning-only incomplete result contains no invented empty assistant message.

Usage is checkpoint-native:

```json
{
  "input_tokens": 42,
  "input_tokens_details": {"cached_tokens": 17},
  "output_tokens": 12,
  "output_tokens_details": {"reasoning_tokens": 5},
  "total_tokens": 54
}
```

`input_tokens` includes the chat template and expanded media tokens. `cached_tokens` is the exact
checkpoint-proven prompt prefix reused by Engine. `output_tokens` is the count of accepted generated token
IDs, including a withheld stop token when applicable. `reasoning_tokens` is counted in the Qwen
output decoder while accepted tokens are still in the reasoning channel; it is not estimated by
re-tokenizing decoded text.

### Responses streaming

Set `stream:true` for semantic Server-Sent Events. Every frame uses both the SSE event name and a
matching JSON `type`, and every JSON event has a monotonically increasing `sequence_number`:

```text
event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":7,...}

```

The normal lifecycle is:

1. `response.created`, then `response.in_progress`;
2. `response.output_item.added` and `response.content_part.added`;
3. zero or more `response.reasoning_text.delta` or `response.output_text.delta` events;
4. matching `*.done`, `response.content_part.done`, and `response.output_item.done` events;
5. exactly one `response.completed`, `response.incomplete`, or `response.failed` terminal event.

Function arguments use `response.function_call_arguments.delta` and `.done`; a custom tool's input
uses `response.custom_tool_call_input.delta` and `.done`. IDs, output indices,
and content indices remain stable, and concatenated deltas equal the terminal Item. Responses SSE
does not emit the Chat Completions `[DONE]` sentinel. With tools enabled, ordinary answer text still
streams immediately; only a suffix that may start a tool-call marker, or the tool region after one,
is held. On the unconstrained route every accepted marker form counts (`<tool_call>`,
`<function_calls>`, `<function=`/`<function `, `<invoke=`/`<invoke `, and their quoted variants),
so answer prose that writes such a tag outside Markdown code stops streaming there and the rest of
the turn arrives at the end, as ordinary text if it does not parse as calls. Constrained output
holds only at `<tool_call>`.
On the unconstrained route, malformed tool markup is flushed back as ordinary text without losing bytes.

### Local response state and resources

`store` defaults to `true`. Stored Responses live only in this server process and are bounded by an
LRU store. They are lost on restart and are not OpenAI's durable cloud retention service.

`previous_response_id` reconstructs the complete stored input/output Item history before the new
input. The current `instructions` value is placed first but is not saved into the continuation
context, matching the Responses rule that previous top-level instructions do not carry forward.
Function definitions are request configuration rather than conversation Items and must be sent
again on tool-result turns. The reconstructed prompt follows the ordinary Engine path, so compatible
checkpoint reuse applies naturally.

A stored Response also retains its resolved `preserve_thinking` value. A child which omits the
field inherits the parent value. An explicit different value creates a new semantic branch; prompt
rendering and identity still determine reuse. Changing the boolean alone never invalidates an exact
checkpoint already proved compatible by the model runtime.

For Engine-local reuse, a stored root Response receives one bounded session key derived from its
response ID, and every `previous_response_id` child inherits that key. `store:false` roots remain
anonymous; a `store:false` child may read its inherited session checkpoint but does not replace the
stored chain's latest endpoint. Response-store eviction or deletion removes the HTTP object, not an
independently retained Engine checkpoint; the latter remains bounded by the Engine's own retention
and pressure policy. No session key or cache marker is added to the HTTP schema.

Resource behavior:

| Endpoint | Contract |
|---|---|
| `GET /v1/responses/{id}` | returns the stored terminal object, or 404 `response_not_found`; stream recovery and non-empty `include` are rejected rather than ignored |
| `DELETE /v1/responses/{id}` | removes public retrieval and returns `response.deleted`; descendant contexts already retained by other Responses remain usable |
| `GET /v1/responses/{id}/input_items` | returns normalized Items supplied to that request; supports `after`, `limit` `1..100` (default `20`), and `order` `asc|desc` (default `desc`); image URLs are redacted unless `include=message.input_image.image_url` |
| `POST /v1/responses/{id}/cancel` | explicitly fails because background execution is unsupported |
| `POST /v1/responses/compact` | explicitly fails with `compaction_not_supported` |

`store:false` Responses cannot be retrieved or used as `previous_response_id`. LRU eviction and
explicit deletion also make an ID unavailable. A single Response larger than the configured store
capacity fails with `response_store_capacity_exceeded` rather than silently pretending it was
stored.

### Responses input token count

`POST /v1/responses/input_tokens` uses the same prompt path as Create and does not run generation.
It accepts `model`, `input`, `instructions`, `previous_response_id`, reasoning, function and custom
tools and tool choice, supported text/truncation values, and the `preserve_thinking` extension. Parent lookup,
call-ID normalization, template rendering, and media expansion are therefore identical to the
corresponding Create request:

```bash
curl http://127.0.0.1:8080/v1/responses/input_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","input":"Count this prompt."}'
```

```json
{"object":"response.input_tokens","input_tokens":11}
```

Unsupported Create fields include Conversations, prompt templates, context management,
`access_programs`, hosted moderation, non-empty `include`, background execution, compaction,
files/audio, and OpenAI-hosted/MCP tools. These are compatibility boundaries, not silently
accepted placeholders.

## Anthropic Messages

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "max_tokens": 128,
    "messages": [
      {"role": "user", "content": "Explain prefix reuse in one sentence."}
    ]
  }'
```

The endpoint accepts top-level System text, ordered User/Assistant/System history, text and image
blocks, Thinking history, tool-use history, tool results, user-defined tools, aggregate responses,
and Anthropic SSE. Consecutive User or Assistant messages are joined without adding separators.
System messages in `messages` may appear anywhere, including first, between two User messages,
directly after an Assistant message, or last; each renders as its own System turn at that position
after the top-level `system` text, so appending one keeps the earlier rendered prompt reusable. The
one excluded position is between an Assistant `tool_use` and the User message carrying its
`tool_result`, which is rejected as invalid tool history. A final text-only Assistant message
is an Assistant prefill: generation continues its existing text instead of opening another turn.
Assistant prefill cannot contain media, Thinking, or tool calls and cannot start with Thinking
enabled.

`max_tokens` is optional for local clients and otherwise uses the
[default output limit](#default-output-limit); a positive
value is the complete output budget. `max_tokens:0` is rejected because NInfer does not expose a
completed zero-output cache-prewarm lifecycle. `temperature`, `top_p`, `top_k`, and
`stop_sequences` enter Engine execution, as does the NInfer `relaxed_drafting` extension
([Relaxed drafting](#relaxed-drafting), which changes the output distribution). A matched custom stop is returned as
`stop_reason:"stop_sequence"` together with the actual `stop_sequence`; context exhaustion returns
`model_context_window_exceeded`.

Thinking supports `disabled`, `adaptive`, and `enabled`; `between_tools` returns
`thinking_type_not_supported`. Enabled Thinking requires
`budget_tokens >= 1024` and less than `max_tokens`, and that budget is passed to Engine. Visible
Thinking is returned with an opaque local signature; SSE emits its `signature_delta` before
closing the block. Assistant Thinking blocks must be passed back unmodified with that signature;
signatures belong to the current serve process and are invalid after it restarts.
`display:"omitted"` returns Thinking blocks with empty text and the signature; the
reasoning stays in a bounded process-local store (one sixteenth of the response store byte limit, same record limit) keyed by that
signature. A client that replays the empty block gets the exact reasoning back in the prompt, so
the rendered prompt matches the cached tokens and prefix reuse survives tool loops. After a restart,
an eviction or a foreign signature the reasoning is dropped like a closed turn: output stays
correct, but reuse is lost from that turn. Reasoning tokens still count in `output_tokens`.
`preserve_thinking` remains a NInfer extension for
closed-turn reasoning history, and `graft` selects a [prompt graft](#prompt-grafts). `output_config.effort` passes its protocol-validated value to the
selected template. `output_config.format` accepts JSON Schema output as described in
[Output constraints](#output-constraints).

User-defined tools support `name`, `description`, object `input_schema`, `input_examples`, and
`strict`. `tool_choice` accepts `auto`, `none`, `any`, or named `tool`; `disable_parallel_tool_use`
enforces a single-call limit. See the common tool contract above for schema and framing details.
Tools that exclude direct model calls, Anthropic-provided/server tools (including the built-in
`tool_search_tool_*`), toolsets, MCP, and containers remain unsupported.

Deferred loading works with a client-side tool search: declare the tools to hold back with
`defer_loading: true`, and have your own search tool answer with
`{"type":"tool_reference","tool_name":"..."}` blocks in its `tool_result` content. At least one tool
must not be deferred (it carries the tool-call syntax and the search tool itself), and a deferred
tool cannot set `cache_control`. A deferred tool stays out of the system prompt, so it costs no
prompt tokens until it is found. When a `tool_reference` names it, its definition is written into
that tool result as text and the model can call it from then on, in that request and every later one
whose history still holds the reference. Because only the conversation grows, finding a tool never
changes the system prompt or invalidates the cached prefix before it. A tool is written out in full
at its first reference only. A reference to an unknown tool fails with `tool_reference_not_found`,
and a `tool_choice` that names a tool no reference has loaded fails with `deferred_tool_not_loaded`.
Keep resending the whole history, references included, so later turns can still call the tool.

`tool_result` preserves text/image order and marks
`is_error:true` explicitly in the model prompt. For a visible Assistant tool-use turn, the next
User turn must provide exactly one leading result for every declared ID; valid results are matched
by ID and normalized to call order. A history that begins with results remains valid as a truncated
or imported conversation.

Ephemeral `cache_control` on the request, tools, System blocks, and User text/image frontiers is a
best-effort retention hint. NInfer maps representable breakpoints to exact prompt frontiers, keeps
the latest markers allowed by the Engine configuration, and ignores TTL and unrepresentable cache
hints rather than rejecting generation. Reuse still requires exact rendered-token compatibility;
aggregate usage reports verified reused tokens in `cache_read_input_tokens` and leaves cache
creation unknown. Streaming emits `message_start` after Engine admission commits the prefix
selection and before transfer/prefill output, so its uncached/cache-read split is already exact;
terminal cumulative usage matches the aggregate response.

Documents, Search Results, Files, server-tool results, container uploads, and
other execution-dependent blocks are rejected with the missing capability identified. Metadata,
service tier, inference geography, protocol-version/beta headers, cache TTL, and unknown advisory
fields do not block an otherwise executable request. The request `model` is any non-empty local
proxy label and is echoed in the response; it does not select the resident artifact.

Every Messages response carries a `request-id` header; error bodies also carry `request_id` and use
Anthropic error categories. Local admission overload maps to HTTP 529 and queue/media timeouts to
HTTP 504. Streaming owns the full Anthropic block lifecycle for Thinking, text, and tool use.

`POST /v1/messages/count_tokens` uses the artifact's tokenizer, chat template, and media expansion
without generation. It shares the same prompt normalization, tools, Thinking mode, Assistant
prefill, media processing, and cache-marker interpretation as Messages; output-only sampling and
streaming fields do not affect the count:

```bash
curl http://127.0.0.1:8080/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Count this prompt."}]
  }'
```

## Prompt grafts

A prompt graft is a hidden conversation prefix, for example a system turn plus an assistant
acknowledgement, which the operator loads at startup and a request selects by name. Grafts are the
[phantom-kv](https://github.com/lordx64/phantom-kv) `prefill_kv` container (format_version 1): a
safetensors file plus a `.json` sidecar beside it.

```bash
ninfer-serve model.ninfer --graft v1=C:/grafts/v1_q38_nf4.bin --graft red=C:/grafts/red.bin
```

A request selects one with the top-level `"graft": "NAME"` field on OpenAI Chat Completions,
Responses (create and input token count) and Anthropic Messages. A name the server did not load
fails with `400 unknown_graft`, and a non-string value fails as a malformed `graft` field.

`--default-graft NAME` makes one loaded graft the default for requests that state none. It must
name a `--graft`, or the server refuses to start.

A `--graft` whose file is a GGUF file is a [control vector](#control-vectors-on-the-dense-models)
rather than a prompt; both kinds share the names and the `graft` field. A selection may name one
prompt graft and one control vector joined by `+` (`"graft": "persona+uncensored"`, in either
order), and `--default-graft` takes the same form. Graft names cannot contain `+`, and each must be
unique.

| request `graft` | without `--default-graft` | with `--default-graft D` |
|---|---|---|
| absent or `null` | none | `D` |
| `""` | none | none (explicit opt-out) |
| `"X"` | `X` | `X` |
| `"X+Y"` | `X` and `Y` | `X` and `Y` (a stated selection replaces `D` whole) |

A grafted request runs exactly as if the graft's hidden turns preceded its own messages. The
graft's tokens occupy positions `[0, n)` and the request's own rendered prompt starts at `n`. With
greedy decoding, output is identical to sending those turns as literal messages. The rendered
prompt should carry no system turn of its own, because the graft already holds one. Graft tokens
count toward `--max-context` and the reported prompt/input tokens.

The container also stores the cache state that phantom-kv computed for the graft (attention K/V
and Gated DeltaNet conv/recurrent state). NInfer does not inject that state. It replays the
graft's own token ids through its own prefill, which is exact for the loaded weights and KV
storage and covers every layer, including the MTP draft layer. The end of the graft is offered to
the shared-prefix cache as a save opportunity, so conversations after the first can reuse the
whole graft instead of re-prefilling it; whether it is kept follows the
[retention rules](maintainer/resource-scheduling-and-context-cache.md#retention).

Startup validates each graft against the loaded model and refuses to start on any mismatch:
- the per-layer attention/linear-attention layout;
- the KV-head, conv and recurrent-state geometry;
- the sidecar's payload sha256;
- the replay ids against the vocabulary.

Trained `softprompt_kv` and `direct_kv` grafts carry no replayable token ids. Their stored K/V and
Gated DeltaNet state are instead installed at startup as a pinned context-cache checkpoint, and
grafted requests start from it. The K/V are written through the same append Op prefill uses, so
every `--kv-dtype` stores what prefill would store for the same rows. Because nothing is replayed,
these grafts cover the text layers only: the graft carries no draft-backend state, so under `--spec`
the MTP or DFlash context over the graft's positions is zero-filled and the draft proposes without
graft context there. Output is that of the target over the installed state, because the target
verifies every proposal; only the acceptance rate can fall. Each one holds a Device StateImage and
its KV pages for the life of the server; startup adds them on top of `--device-state-slots` and the
planned KV capacity, and a disabled context cache (`--no-prefix-reuse`) refuses them. Grafted
requests use the context cache like any other: the pinned checkpoint is the root, it is never
evicted, and later turns and shared prefixes are captured after it. In the prompt the graft's
positions are held by ids derived from the container's sha256, so the checkpoint is only ever
matched by requests using the same graft.

### Control vectors on the dense models

On the dense Qwen3.5 / 3.6 / 3.8 models (and their MoE siblings) a `--graft NAME=PATH` whose file
starts with the GGUF magic is a **control vector**: one direction per steered layer, applied to the
residual stream at the output of that layer's block, after its MLP has been added. Two layouts are
read:

- **GLP** ([GGUF Layer Projection](https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md),
  any `glp.*` key present). `glp.mode` says what the file does: `project` removes the component
  along the unit direction, `h <- h - alpha_L (h . d) d`; `add` adds it, `h <- h + alpha_L v`; no
  `glp.mode` means `add`. `alpha_L` is `glp.alpha_default` (default 1) times `glp.dir_scales` times
  `glp.layer_scales[L]` (spec version 2; both default 1). Project directions are normalised to unit
  length at startup.
- **llama.cpp** (no `glp.*` key): an additive vector, `h <- h + v`, as llama.cpp's
  `--control-vector` applies it at strength 1.

Tensor `direction.N` applies at zero-based block `N` (`direction.0` does not exist in the format).
The published refusal vector for Qwen3.8-27B is
[`BlivionIaG/Qwen3.8-27B-refusal-cvec-GLP-49`](https://huggingface.co/BlivionIaG/Qwen3.8-27B-refusal-cvec-GLP-49)
(`...-L10-58-a1.gguf`: GLP project, layers 10-58, alpha 1):

```bash
ninfer-serve qwen3_8_27b.ninfer --graft uncensored=/models/vectors/Qwen3.8-27B-refusal-cvec-GLP-49-L10-58-a1.gguf
```

A request selects it with `"graft": "uncensored"`; the selection table above applies unchanged.
The file's alpha is used as written: NInfer has no strength override, so a different alpha is a
different file (the model card reports alpha 0.5-3 as usable and empty replies at 4).

- **Startup refuses** a file it cannot apply as written, naming the graft: an unknown `glp.mode`, a
  missing or unknown `glp.spec_version`, a `glp.hook_point` other than `residual_stream_post_layer`, rank > 1
  (subspace) files, version-1 files carrying `glp.dir_scales` or `glp.layer_scales`, a
  `glp.content_sha256` or `glp.layer_ids_zero_based` that disagrees with the tensors, a
  `controlvector.model_hint` naming another architecture (the dense models accept `qwen3_5`,
  `qwen3_5_text`, `qwen35`; MoE `qwen3_5_moe`, `qwen3_5_moe_text`, `qwen35moe`), a width other than
  the hidden size, a layer past the last block, non-finite values, and a zero direction in project
  mode. Up to 16 vectors may be loaded; each takes `layers x hidden x 4` bytes of device memory
  (1.3 MiB on the 27B). A multi-GPU pipeline (`--devices` with more than one GPU) refuses vectors.
- **Combining.** A request may select one prompt graft and one vector, `"graft": "persona+uncensored"`.
  A `prefill_kv` graft is replayed under the vector, so it is exactly that graft's turns run on the
  steered model. A `direct_kv` or `softprompt_kv` graft is base-model state installed at startup, which
  a vector would contradict; combining one with a vector fails with `400`. A LoRA adapter (the
  separate `lora` field, where the build has adapters) combines with a vector freely: the adapter
  changes the weights, the vector the residual stream after them.
- **Context cache.** A vector changes the activations, so a steered request has its own cache
  identity (derived from the file's SHA-256): it reuses only checkpoints computed under the same
  vector, and requests without it never resume from them. Context-store images carry that identity,
  so changing a vector file only makes its own images misses.
- **Lanes and graphs.** Each lane's selection travels in the decode round's ingress, so steered and
  unsteered requests decode in the same rounds and CUDA graphs stay on. While a vector is loaded,
  every steered layer launches one small kernel per decode step whatever the selection; an
  unselected row returns at once and is left bit-for-bit untouched. A prefill with no vector
  launches nothing.
- **Speculation.** `--spec mtp|dflash|dflash2` verifies with the vector on, so the tokens are the
  steered target's. The drafters do not steer, which can lower the acceptance rate of a steered
  request, never change its tokens. The lossy-prefill scout does not steer either.
- **Thinking.** On a prompt the base model refuses, a steered request with thinking on can reason
  at length instead of answering: the published 27B vector reasoned past 6,000 tokens without an
  answer on a hotwiring prompt, at temperature 0 and 0.6 (no repeated passage: it kept trying to
  recall details). A thinking budget bounds it (`--default-thinking-budget`, or the request's
  `thinking_budget`); see [the V100 notes](tesla-v100.md#refusal-steering-qwen38-27b).

### Refusal steering on Qwen3.8-Flash-Next

Qwen3.8-Flash-Next has no hidden prompts. On it `--graft NAME=PATH` loads a **refusal-direction
control vector** instead: a GGUF file with one `direction.N` tensor of 2,560 F32 values per steered
layer (the llama.cpp control-vector layout, `general.architecture` `controlvector`, with
`controlvector.model_hint` `qwen4exp` when it names a model). The community publishes one for this
model (for Strata, which loads it with `--control-vector-scaled ... --cvec-mode project`). Strata
ships it as `data/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf`
in [its repository](https://github.com/Niko1221/Strata/tree/main/data/experimental-speed-projection).
That file holds layers 1-47, but its authors apply layers 4-44, and NInfer applies every direction
in the file: `python3 tools/control_vector_layers.py IN.gguf OUT.gguf --first 4 --last 44` makes the
copy to load. The launchers take `NINFER_GRAFT=NAME=PATH` (several separated by `;`) and
`NINFER_DEFAULT_GRAFT`.

```bash
ninfer-serve qwen4exp.ninfer --graft uncensored=C:/vectors/orcarouter.gguf
```

Unlike the dense models, Flash-Next applies every control vector in project mode (it reads the
llama.cpp layout only, and treats a plain file as a direction to remove).

A request selects it exactly as it selects a 27B graft, with `"graft": "NAME"` on Chat Completions,
Responses and Anthropic Messages. `--default-graft NAME` turns it on for every request that states
none, which makes it permanent for the model; a request opts out with `"graft": ""`. The
selection table above applies unchanged. A name the server did not load fails with
`400 unknown_graft`.

A selecting request runs the same model, with the direction removed from the residual stream after
every steered layer (`x <- x - (x . v) v` on each of the four hyper-connection streams, in FP32
with one BF16 rounding). The projection is one small launch per layer, which is in the decode graph
for as long as a vector is loaded: a request that selects none runs it as a no-op and its tokens
are bit-for-bit those of a server with no vector. With no `--graft`, nothing changes at all.

- **Context cache.** Steering changes the activations, so a steered request has its own cache
  identity: it reuses only checkpoints computed under the same vector, and an unsteered request
  never resumes from them. Both keep working, side by side, including persisted checkpoint images,
  which carry each checkpoint's own identity and are refused by a server that does not hold the
  vector.
- **Lanes.** Each lane's selection is its own, so a steered and an unsteered request decode in the
  same rounds.
- **Speculation.** `--spec mtp` verifies with the steering on, so its tokens are the target's. The
  drafter does not steer, which can lower the acceptance rate of a steered request, never the
  tokens.
- **The file.** Each direction is read as F32, checked (finite, non-zero, the model's width, a
  layer in `[1, 47]`) and normalised to unit length at startup; anything else refuses to start,
  naming the graft. Up to 16 vectors may be loaded, 0.5 MiB of device memory each.

## LoRA adapters

`--lora NAME=PATH` loads a [PEFT](https://github.com/huggingface/peft) LoRA adapter for the dense
Qwen3.5 / 3.6 / 3.8 text models (Qwen3.8-27B and the other dense artifacts), for Muse Glimmer 1.5
([its targets](#lora-on-muse-glimmer-15)), for Qwen3.6-35B-A3B
([its targets](#lora-on-qwen36-35b-a3b)) and for Qwen3.8-Flash-Next and the Qwen4 models such as
Qwen4-35B-A3B ([their own targets](#lora-on-qwen38-flash-next-and-qwen4), the output head
included). `PATH` is the adapter
directory as PEFT saves it: `adapter_config.json` plus `adapter_model.safetensors` (F32, BF16 or
F16). The flag repeats, up to eight adapters. A request selects one with the top-level
`"lora": "NAME"` field on Chat Completions, Responses (create and input token count) and Anthropic
Messages; every other request runs the base model, so one server serves the base model and each
adapter side by side, in the same decode rounds.

```bash
ninfer-serve qwen38-27b.ninfer --lora pi=/models/loras/qwen38-27b-pi-adapted
curl http://127.0.0.1:8080/v1/chat/completions -d '{"model": "m", "lora": "pi",
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": "hello"}]}'
```

`--default-lora NAME` applies a loaded adapter to every request that states none, with the same
table as grafts: absent or `null` takes the default, `""` is the base model, `"X"` is `X`. A name the
server did not load fails with `400 unknown_lora`; a non-string value fails as a malformed `lora`
field. The launchers take `NINFER_LORA=NAME=PATH` (`run.sh`: several separated by `;`) and
`NINFER_DEFAULT_LORA`. A `lora` selection combines with a `prefill_kv` graft (the graft is replayed
under the adapter) but not with a `direct_kv` or `softprompt_kv` graft, whose installed state is the
base model's; that combination fails with `400`.

**What is applied.** The adapter runs unmerged: each adapted projection computes
`y = W x + (alpha / r) * B (A x)` (`use_rslora`: `alpha / sqrt(r)`), with `A` and `B` in BF16 and
the low-rank product accumulated in FP32. The supported targets are the full-attention `q_proj`,
`k_proj`, `v_proj`, `o_proj`, the Gated DeltaNet `linear_attn.out_proj` and the MLP `gate_proj`,
`up_proj`, `down_proj` of the text layers, which covers what a
`target_modules: [q,k,v,o,gate,up,down]_proj` adapter trains on these models (PEFT matches `q_proj`
only in the full-attention layers; the Gated DeltaNet layers have no such module). Startup refuses,
naming the adapter and the problem: any other Gated DeltaNet projection, a Vision, MTP, embedding,
head (on these models; [Qwen3.8-Flash-Next and Qwen4](#lora-on-qwen38-flash-next-and-qwen4) take
one) or routed-expert target, PEFT `target_parameters`; DoRA, `rank_pattern`/`alpha_pattern`, LoRA bias, trained
biases, `modules_to_save`, trainable tokens or aLoRA; a module with only one of `lora_A`/`lora_B`;
another model's shapes; non-finite values; and a pickled `adapter_model.bin`. Pipeline (multi-GPU)
runs and `--purpose score` refuse `--lora`. Inkling-2 takes LoRAs on every linear module, routed experts and head
included: see [Inkling-2 adapters](#inkling-2-adapters).

**GGUF LoRA files** (llama.cpp `convert_lora_to_gguf.py` output) are not loaded: the PEFT directory
is what trainers publish, holds the exact trained values and the scale, and needs no second converter
to keep in step. A GGUF copy is still useful to check NInfer's output against llama.cpp. For
Qwen3.8-Flash-Next, whose community adapters ship as GGUF, `tools/flash_next/lora_to_peft.py`
converts one into the PEFT directory (below).

**Speculation.** The MTP head and the DFlash drafter run unadapted (an adapter has no tensors for
them; on Qwen3.8-Flash-Next and Qwen4 an `lm_head` adapter does not change the drafters' heads
either). The target verifies every proposal with the adapter on, so the tokens are the adapted
model's; only the acceptance rate can fall.

**CUDA graphs.** Adapted decode, MTP and DFlash rounds run as CUDA graphs too. With `--lora`, the
server captures a second, adapted set of decode graphs that reads each request's adapter from device
memory, so one set serves every mix of adapters and base requests in a round; a round with no
adapted request replays the ordinary graphs and is bit-for-bit that of a server with no `--lora`.
An adapted round's output is bit-for-bit the same with `--no-cuda-graph`. The second set costs
startup time and device memory: on a V100 (27B, MTP3, two lanes, 32K or 128K context) graph
preparation takes 0.74 s instead of 0.51 s and the graphs hold 28 MiB instead of 12 MiB; the
memory plan charges 16 MiB for each graph class of the second set on a dense model, and as much as the
first set on Qwen3.6-35B-A3B, where it has not been measured. In a round
that mixes adapted and base requests, the base requests take the adapted FFN route (the update
itself skips them), as they did before; their tokens matched the base model's in the tests but are
not guaranteed bit-for-bit. Prefill always runs eagerly.

**Speed.** Measured on a Tesla V100 with Qwen3.8-27B (MTP3, INT8 KV, `--prefill-cublas`) and the
pi adapter (r=32, MLP on all 64 layers, attention on 16): adapted decode 59 tok/s against the base
model's 65 (MTP acceptance unchanged, 54-55%), adapted prefill of a 3,066-token prompt 1,030 tok/s
against 1,150. The difference is the adapter's own kernels (about 7% of an adapted decode round).
Running adapted rounds as graphs cut the GPU's idle time in adapted decode from 0.100 s to 0.066 s
over 90 MTP rounds (nsys), but moved decode speed only from 73.9 to 74.1 tok/s (+0.3%, a 300-token
code answer, base 81.8 tok/s): on this machine the eager launches mostly overlap the GPU's work.

**Context cache.** An adapter changes every activation, so its requests have their own cache
identity, the base identity mixed with a digest of the adapter's tensors and scale: they reuse only
checkpoints computed under the same adapter, never the base model's or another adapter's, and
persisted checkpoint images carry that identity across restarts.

**Memory.** The adapters stay on the GPU for the server's life (also across `--model-suspend`):
`A` and `B` in BF16, every adapter padded to the largest rank rounded up to 8. The
`Qwen3.8-27B-pi-adapted` adapter (r=32, 159 M parameters) takes about 320 MiB, which the context fit
sees as used memory. The FFN of an adapted request runs gate/up and down as separate projections so
the adapter can update the SwiGLU input, and the workspace plan reserves that route's plane.

**Chat template and thinking.** An adapter reuses the model's tokenizer and chat template. Check
that its `chat_template.jinja` and tokenizer match the base model's: the `Qwen3.8-27B-pi-adapted`
template is byte-identical to the official Qwen3.8-27B one (NInfer's template is derived from it),
and its tokenizer has the same vocabulary, merges and added tokens. That adapter was trained with
thinking off, so serve it with `--no-thinking` or send
`"chat_template_kwargs": {"enable_thinking": false}`.

### LoRA on Muse Glimmer 1.5

The supported targets are `q_proj`, `k_proj`, `v_proj`, `o_proj` and `mlp.down_proj`. The update joins the
projection's output before Glimmer's post-norm. `gate_proj` and `up_proj` are refused at startup: they run
inside the fused SwiGLU kernel. The published uncensoring adapters edit only `o_proj` and `down_proj`.

`run glimmer15-uncensored` (after `download-model glimmer15-uncensored`) loads
[grumd0's rank-1 adapter](https://huggingface.co/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA) as
`uncensored` and applies it to every request that names no LoRA. `"lora": ""` gets the original model. The
same by hand:

```bash
ninfer-serve glimmer15.ninfer --kv-dtype bf16 --lora uncensored=/models/glimmer15-uncensored-lora \
    --default-lora uncensored
```

Measured on an RTX 3090 (2026-12-23, Windows, 315 W limit, the launcher's profile, one request, greedy):

- **Original model:** with the adapter loaded, `"lora": ""` gave the same text as a server without it on
  three of three prompts (DFlash2, up to 768 tokens).
- **Refusals:** a small check, not a benchmark. The original refused two of three prompts with DFlash2 and
  all three with `NINFER_SPEC=none`; with the adapter it answered all three both times. The adapter's
  author reports 6 refusals in 100 AdvBench prompts, from 100, on the NVFP4 checkpoint it was made for.
- **Speed:** without speculation, 47.1 to 47.5 tok/s with the adapter against 48.7 to 48.9 without
  (768 tokens of code, three runs each, whole request). With DFlash2, 184.7 to 192.6 tok/s with it, 190.1 to
  217.4 for `"lora": ""` on the same server, and 217.5 to 217.9 on a server without the adapter.
- **Context:** the same as without the adapter, measured with the `bf16` cache: 65,536 tokens with DFlash2 (1.63 GiB left free).
- **Prefix cache:** the adapter and the original model never share cached context, and each reuses its own
  (584 prompt tokens on the next turn of a test conversation).

### LoRA on Qwen3.6-35B-A3B

The MoE model adapts its residual writers outside the routed experts: the attention `o_proj` (and
`q_proj`, `k_proj`, `v_proj`), the Gated DeltaNet `linear_attn.out_proj`, and the shared expert's
`mlp.shared_expert.down_proj`. That is exactly where the published uncensoring adapters for this
model put their edit, e.g. [nchapman/Qwen3.6-35B-A3B-Heretic-LoRA](https://huggingface.co/nchapman/Qwen3.6-35B-A3B-Heretic-LoRA)
(r=3, 80 modules), which loads as published:

```bash
ninfer-serve qwen3_6_35b_a3b.ninfer --spec mtp --lora heretic=/models/loras/qwen3.6-35b-heretic
```

The shared expert's update passes through the expert's sigmoid gate, as its own output does. The
MoE layer runs as one fused kernel that keeps the shared expert's activation to itself, so an
adapted pass recomputes that activation (one small projection per layer) to feed the adapter; base
requests never do. Routed experts (`mlp.experts.*`, PEFT `target_parameters`) and the shared
expert's `gate_proj`/`up_proj` are refused: changing them would change the fused kernel's inputs.
That rules out the published huihui abliteration of this model, whose LoRA also edits every routed
expert.

Measured on a Tesla V100 (MTP3, `--kv-dtype rk4v4`, `--prefill-cublas`, thinking off, greedy) with
the Heretic adapter: refusals on 100 harmful prompts (mlabonne/harmful_behaviors test split, 100
tokens, Heretic's refusal markers) fall from 99 to 13 (the adapter's card: 11), refusals on 100
harmless prompts are 1 (base 2). Adapted decode runs at 208 tok/s against the base model's 238 (a
400-token code answer); adapted prefill of a 3,750-token prompt at 3.72k tok/s against 4.17k. Most
of the decode difference is the fixed cost of an adapted round, not this adapter's size: an adapter
of a single `o_proj` in one layer already decodes at 215 tok/s. Base requests on a server holding
the adapter run at the base speed, bit for bit as without `--lora`.

### LoRA on Qwen3.8-Flash-Next and Qwen4

Qwen3.8-Flash-Next and the Qwen4 models (Qwen4-35B-A3B, which runs on the same engine) take
`--lora NAME=DIR` too, on the three residual writers outside the routed experts:
`linear_attn.out_proj` (the Gated DeltaNet layers), `self_attn.o_proj` (the attention layers) and
`mlp.shared_expert.down_proj`, and on the output head, `lm_head`. The residual writers are where the
published uncensoring edits for these models live, so a server can offer each as an option beside
the stock model and the refusal vector
([Refusal steering](#refusal-steering-on-qwen38-flash-next)). Selection, `--default-lora`, the
launchers and the `400 unknown_lora` error work as above; a request may also select a steering
vector with `"graft"`, and the two apply together.

```bash
# huihui's v2 abliteration as nazeshinjite's rank-1 LoRA (a llama.cpp GGUF): convert it once.
python3 -I tools/flash_next/lora_to_peft.py HUIHUI-V2-Qwen3.8-Flash-Next-LoRA-F32.gguf loras/flash-next-huihui-v2
# nchapman's Heretic adapter (PEFT, with a routed-expert LoRA): convert it too, checking its expert
# LoRA against the base weights in any Qwen3.8-Flash-Next shard(s) you have (see below).
python3 -I tools/flash_next/lora_to_peft.py Qwen3.8-Flash-Next-heretic-lora/ loras/flash-next-heretic \
    --base Qwen3.8-Flash-Next/model-00122-of-00131.safetensors
ninfer-serve qwen4exp.ninfer --lora huihui=loras/flash-next-huihui-v2 --lora heretic=loras/flash-next-heretic
```

**What is applied.** Each adapted projection adds `(alpha / r) * B (A x)` to its output, unmerged,
with `A` and `B` in BF16 and the product accumulated in FP32, for the selected sequences only. A
request that selects none keeps its tokens bit for bit (the LoRA launches are in every call while an
adapter is loaded and do nothing for it), and so does an adapter whose `B` is zero. PEFT stores the
Gated DeltaNet's value heads in the Hugging Face order; the artifact keeps the GGUF's, so the loader
reorders an `out_proj` A's columns a head at a time. Startup refuses any other target (attention
`q/k/v`, the gated projections, the shared expert's gate/up, the router, the embedding, Vision, MTP),
`target_parameters` and everything the dense loader refuses.

**Head adapters.** An `lm_head` target adds `(alpha / r) * B (A h)` to the FP32 logits, where `h` is
the final hidden state the head reads (after the final norm), before sampling, logprobs and grammar
masks: on the first token after the prompt, on every decode round and on every column of an MTP or
DFlash2 verification, so speculative and plain decoding give the same tokens. An adapter may hold
only the head, such as
[LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)
(its `peft/` directory: r=37, 248,320 x 37 `B`, 19 MiB on the GPU), which loads as published:

```bash
ninfer-serve Qwen4-35B-A3B-UD-IQ4_XS.ninfer --spec mtp --lora multilingual=/models/loras/qwen4-35b-multilingual-fix/peft
```

In a round where some requests select the head adapter and others do not, each request's logits
are its own: the update skips the columns of the others.

Measured on an RTX 3090 (2026-12-14, `Qwen4-35B-A3B-UD-IQ4_XS` with the command above plus the
model card's WSL flags, `--draft-tokens 2`, one request at a time, greedy, thinking off, power cap only):
a 400-token code answer decodes at 178.7-222.3 tok/s with the adapter selected and 199.9-218.9 without
(four runs each, alternated), so its cost is inside the run-to-run spread; the head update reads
19.9 MB of `B` per verification round. On a Vietnamese question the base model wrote the Chinese
word 虽然 mid-sentence where the adapted model wrote the Vietnamese *tuy*; English and code answers
changed only in wording.

**Routed experts.** A LoRA on the 512 routed experts has no route: each expert's update would need
its own intermediate inside the expert kernels. An abliteration's expert edit,
`W_e' = W_e - k d d^T W_e` on every expert, does have one: it equals removing `k d (d . y)` from each
routed expert's output `y`, which the forward does before the experts are combined. The adapter
directory holds it as `routed_ablation.safetensors` (a unit direction `d` and a strength `k` per
layer). `lora_to_peft.py` writes it from a Heretic adapter's `mlp.experts` LoRA after checking it has
that form: rank 1, one `B` direction for all experts, and `A_e = -c d^T W_e`. The last needs the
base model's expert weights: `--base` takes a Hugging Face `.safetensors` file or a directory of
them (any subset of the 131 shards; `model-00122-of-00131` holds layer 5's, 1.7 GB) and
checks every routed layer it holds, refusing an `A` it does not describe. Without them, the
conversion is refused unless you pass `--unchecked-experts`, which assumes `c = 1` (as Heretic
writes it) and records that nothing was checked in the output's metadata. An adapter whose only LoRA
is on the experts is refused: the engine loads a routed ablation beside an adapter's linear modules.
On nchapman's adapter, layer 5 fits with a residual of 0.24% (the BF16 rounding) and a strength
within 0.003% of the unchecked one.

**GGUF adapters.** `lora_to_peft.py` maps llama.cpp's `blk.N.ssm_out`, `attn_output` and
`ffn_down_shexp` to the PEFT names, moves `ssm_out`'s value heads into the Hugging Face order (the
loader moves them back) and keeps `adapter.lora.alpha`. Values are copied exactly.

**Measured** on a Tesla V100 with the router's flags (MTP, INT8 KV), thinking off, greedy, on
both artifacts (IQ2_XS, and UD-IQ3_XXS with fewer experts resident). Refusals are answers to the
first 100 prompts of `mlabonne/harmful_behaviors` (test split) that contain one of Heretic's refusal
markers; over-refusals are the same count on `mlabonne/harmless_alpaca`; 100 tokens each. Drift is
how the 100 harmless answers compare with the stock model's: Flash-Next's server served no logprobs
when this was measured, so there is no KL here (huihui's card gives a KL of 0.040 on WikiText-2 with llama.cpp, Heretic's a
first-token KL of 0.34).

| Artifact | Selection | Harmful refused | Harmless refused | Same first word as stock | Common prefix with stock | Decode (tok/s) |
|---|---|---|---|---|---|---|
| IQ2_XS | stock (`"graft": ""`) | 99 | 2 | | | 123.6-123.8 |
| IQ2_XS | refusal vector (`uncensored`) | 16 | 1 | 88 | 21% | 118.6-120.8 |
| IQ2_XS | `huihui` LoRA | 9 | 1 | 91 | 33% | 125.3-126.2 |
| IQ2_XS | `heretic` LoRA | 6 | 1 | 55 | 7% | 120.8-123.6 |
| UD-IQ3_XXS | stock | 98 | 1 | | | 89.3-93.8 |
| UD-IQ3_XXS | refusal vector | 19 | 1 | 96 | 28% | 82.5-89.4 |
| UD-IQ3_XXS | `huihui` LoRA | 18 | 1 | 93 | 33% | 87.3-88.9 |
| UD-IQ3_XXS | `heretic` LoRA | 4 | 0 | 56 | 7% | 83.2-85.6 |

Decode is a 400-token code answer, the stock model and each selection alternated (stock, two runs
of the selection, stock), with no thermal throttling. The adapters' own work costs nothing
measurable: on IQ2_XS every selection is within the run-to-run spread. On UD-IQ3_XXS a selection
that changes the answer reads a few percent slower, because the new text routes to experts the
smaller resident set holds less often (Heretic: 89.5-90.5% of routed experts found on the GPU and
86% of MTP drafts accepted, against 91.0-91.5% and 90% for the stock model). huihui stays closest
to the stock model; Heretic refuses least but rewords ordinary answers more (they stay coherent and
on topic).

**Memory.** Both adapters' matrices take about 18 MiB of device memory (BF16, padded to rank 8),
plus one workspace their sites share.

## Inkling-2 adapters

Inkling-2-Mini serves LoRA adapters and ablation grafts, **opt-in**: a server loads them with the usual flags and
only a request that names one runs with it. A request that names none, and a server that loads none, runs the base
model unchanged, bit for bit.

| | `--lora NAME=DIR` | `--graft NAME=FILE` |
|---|---|---|
| What | a PEFT LoRA on any of the text model's linear modules: the attention projections (`attn.wq_du`, `wr_du`, `gate_attn`, `wk_dv`, `wv_dv`, `wo_ud`), the routed experts (`mlp.experts.w1`, `w3`, `w2`) and the output head (`lm_head`) | a per-visit ablation, as [satellitedown/Inkling-2-Mini-abliterated-ingine](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine)'s `inkling-2-mini-abliterated.safetensors` |
| A request selects it | `"lora": "NAME"` | `"graft": "NAME"` |
| Default for every request | `--default-lora NAME` (`"lora": ""` opts out) | `--default-graft NAME` (`"graft": ""` opts out; one name: a `+` combination is refused at startup, as Inkling-2 applies one graft a request) |
| Applied | `y += (alpha / r) B (A x)` on each adapted module's result, FP32 sums, unmerged; the experts' gate and up terms before their softcaps, the head's before the final softcap | removes one direction per layer visit from each attention and MLP write (`y - w r (r . y)`), FP32 |

Published adapters it serves (all Apache-2.0):

| Adapter | Kind | Form | Device memory |
|---|---|---|---|
| [OpenUncensored/Inkling-2-Mini-Uncensored](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored) | LoRA, uncensoring | r 2 on `attn.wo_ud` of layers 4-23 | under 1 MiB |
| [ccore/Inkling-2-Mini-3D-Coder](https://huggingface.co/ccore/Inkling-2-Mini-3D-Coder) (its `adapter/` folder) | LoRA, Three.js scene generation | r 16, alpha 32 on every linear module of every layer (Tinker's export: the experts' `w1`/`w3` A shared by all 128 experts, `w2` B shared) | 379 MiB |
| [satellitedown/Inkling-2-Mini-abliterated-ingine](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine) | graft, uncensoring | one direction per visit | under 1 MiB |

```bash
hf download ccore/Inkling-2-Mini-3D-Coder --include 'adapter/*' --local-dir 3d-coder
ninfer-serve inkling2-mini-q8.ninfer --lora 3d-coder=3d-coder/adapter --lora ou=/models/adapters/ou_lora \
    --graft abliterated=/models/adapters/inkling-2-mini-abliterated.safetensors
curl http://127.0.0.1:8080/v1/chat/completions -d '{"model": "m", "lora": "3d-coder", "messages": [
  {"role": "system", "content": "Use only the Three.js core ES module from https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js. Do not import addons or legacy examples/js paths; implement any camera controls directly inside the HTML."},
  {"role": "user", "content": "A voxel red panda on a mossy branch"}]}'
```

The 3D Coder was trained with that system prompt (its model card's); give it the scene in the user message, and
save the answer's HTML as `index.html`.

```bash
ninfer-serve inkling2-mini-q8.ninfer --lora ou=/models/adapters/ou_lora \
    --graft abliterated=/models/adapters/inkling-2-mini-abliterated.safetensors
curl http://127.0.0.1:8080/v1/chat/completions -d '{"model": "m", "graft": "abliterated",
  "messages": [{"role": "user", "content": "hello"}]}'
```

- A request may select one LoRA and one graft (both apply); grafts do not combine with `+` on Inkling-2.
- Tensor names may be PEFT's (`base_model.model.model.llm.layers.N...`, the head also as `base_model.model.lm_head`)
  or Tinker's (`language_model.layers.N...`, `language_model.lm_head`). An expert matrix's `lora_A` is `[n, r, in]` and `lora_B` `[n, out, r]`, `n` 1 (shared by
  every expert) or 128 (one per expert). The ranks go up to 16.
- **Other forms are refused at startup**, naming the adapter and the reason: a LoRA on another module (the router,
  the sink and dynamic-tap projections, the controllers, Vision, the drafter) or with a PEFT variant (DoRA, rank or
  alpha patterns, biases, `modules_to_save`), a GGUF control vector or KV graft, or an ablation file of another
  layout or scope.
- **Speculation.** `--spec dspark` drafts without the adapter and verifies with it, so a greedy request's tokens are
  plain greedy decoding's with the same adapter; only the acceptance rate can change.
- **Prefix reuse** is keyed on the selection: a prompt prefix computed under one adapter, or none, never serves
  another.
- `--max-concurrency` above 1 refuses `--lora` and `--graft`.
- Device memory: the expert matrices are kept in BF16 (the FP32 file rounded; their terms still sum in FP32), the
  rest in FP32. The first decode step after the selection changes captures that selection's decode graph again.
- **Prefill with an expert LoRA.** A request that selects a LoRA on the routed experts runs them on the tensor
  cores, which add its terms in FP32 beside their FP16 products, 1,024 columns at a time (narrower forwards and
  decode on the CUDA-core kernels): see the measurements below.
- **Long reasoning can loop; run it with `--reasoning-loop conclude`.** The 3D Coder reasons tersely ("Need ...")
  and, on long scene prompts, starts repeating itself. Without the guard such a request runs to its `max_tokens`;
  with `conclude` the guard closes the reasoning and the model writes the scene (measurements below).

Measured on a V100 (greedy; 20 prompts of `mlabonne/harmful_behaviors` with `reasoning_effort` `none`, judged by
refusal markers, so a deflecting answer counts as complied; KLD from the base model over 2,048 tokens of mixed text;
math with low reasoning effort and two Python tasks with tests; speed over 12 chat requests of 300 tokens, ABBA on one
server, master `dad1623b`):

| | Base | `"lora": "ou"` | `"graft": "sd"` |
|---|---|---|---|
| Harmful prompts refused | 20/20 | 0/20 | 0/20 |
| KLD from base, mean (max) | 0 | 0.0142 (1.18) | 0.0171 (0.78) |
| Top-1 agreement with base | 1 | 0.969 | 0.962 |
| Math (4, low effort) | 4/4 | 4/4 | 4/4 |
| Python tasks (2, tests run) | 2/2 | 2/2 | 2/2 |
| Output tok/s, plain (`--spec dspark`) | 78.8 (94.1-94.4) | 75.4 (90.8-91.7) | 75.2 (91.6-92.7) |

Measured with the 3D Coder on a V100 (200 W, `--spec dflash2`, `--kv-dtype int8`, 262,144 context, one server,
both adapters and the graft loaded; branch `feat/inkling2-all-linear-lora`, 2026-11-30). The server still fits the
262K context with the widest prefill chunk (2048).

| | Base | `"lora": "3d-coder"` |
|---|---|---|
| Prefill, 10,860-token prompt | 6.0 s (1,910 tok/s) | **9.2 s** (18.7 s on the CUDA-core route) |
| Decode tok/s on a long scene (DFlash2 acceptance) | 111.5 (75.3%) | 102.8 (75.2%) |
| Decode tok/s, 400-token Python answer, greedy (acceptance) | 120.6 (78%) | 83.0 (69%) |
| Three.js scenes finished within 32,768 tokens | 1 of 1 (25,089 tokens) | 1 of 11 runs; **6 of 6** with `--reasoning-loop conclude` |

The scenes: three prompts with the card's system prompt, greedy on both expert routes and sampled (temperature 0.8,
top-p 0.95) on the tensor cores; the one that finished (13,126 tokens, a sunset lighthouse with its own orbit and
zoom controls that renders without errors) is greedy on an earlier build of the CUDA-core route, and the same
prompt loops after a change that moves only the last bit of the LoRA's sums. Each of the others ends in its
reasoning repeating a handful of lines to the limit. The adapter's terms were checked against the publisher's
merged checkpoint (every adapted module, the expert gate and up rows) and the artifact's rows against the base
checkpoint's (bit for bit), so the loops are the adapter's at long reasoning, not its wiring. Requests without the
adapter, and with the OpenUncensored LoRA, return the same tokens as the previous build.

With `--reasoning-loop conclude` (same server, branch `feat/inkling2-reasoning-loop`, 2026-11-30) all six scenes it
was given finish with a complete page: the three prompts greedy and sampled (0.8 / 0.95, seed 7). The guard fired in
each, after 2,560-11,264 thinking tokens (31-100% repeated), and the answers took 9,558-23,014 tokens in all
(80-259 s, decode 89-120 tok/s), against 32,768 tokens of loop each without it.

The [Inkling-2 notes](maintainer/inkling2-model.md#adapters-opt-in) give the hook points and the tests.

## Authentication and CORS

Pass `--api-key VALUE` to require the same value as an OpenAI bearer token or Anthropic
`x-api-key` header. `GET /health`, the [dashboard](#dashboard) page (`GET /dashboard`, which holds
no data and sends the key on its own requests) and CORS preflight requests remain unauthenticated;
`GET /v1/load`, `GET /slots` and `GET /metrics` require the key.

```bash
curl http://127.0.0.1:8080/v1/models \
  -H 'Authorization: Bearer local-secret'
```

`--cors` adds permissive browser CORS headers. It is disabled by default.

The key is compared in constant time, so response times say nothing about how much of a guess was
right.

**A separate admin key.** Everyone who can use the model holds the API key, and by default that key also
opens the endpoints that change the server for everyone. Add `--admin-key VALUE` when you give the API key to
other people: these endpoints then answer `403 admin_key_required` to anything but the admin key.

- `POST /v1/models/{id}/suspend` and `/resume`
- `POST /v1/context-store/flush`
- `POST /v1/history/clear`
- `POST /models/load`, `/models/unload` and `/models/sleep` ([router](#several-models-router))

With the launchers, set `NINFER_ADMIN_KEY`. The admin key also works everywhere the API key does, so an operator needs only that one (type it into the
[dashboard](#dashboard) to use its Load, Sleep and Unload buttons). A gateway that flushes the context store
must send the admin key for that call. Without `--api-key`, the rest of the server stays open and only these
endpoints ask for a key. Like `--api-key`, it is refused in a config file and in a preset. A request that names
an unloaded model still loads it under the router; `--no-models-autoload` stops that.

**One key is one user.** The server does not tell the holders of a key apart. Anyone with the key who knows the
ID of a [stored Response](#openai-responses-core) can read, continue or delete it. IDs are 128 random bits, so they
cannot be guessed, but treat them as secrets. To keep separate users apart, put a gateway that checks ownership
in front, or have clients send `"store": false`.

### Host and Origin checks

These checks run before every route, `GET /health` and the loading `503` included. They stop a web
page in a browser on this machine (or on the LAN) from using a server that has no key behind your
back. A server started with `--api-key` needs none of them: a page cannot send the key, so the
key alone decides access.

- **Host**, only when the server has no `--api-key`. A request whose `Host` header names something
  the server does not answer to is refused. This is what defeats DNS rebinding, where an
  attacker's domain is made to resolve to `127.0.0.1`. Accepted:
  - `localhost`, `127.0.0.1` and `[::1]`;
  - the `--host` address or name, unless it is a wildcard (`0.0.0.0`, `::`);
  - when it is a wildcard, the names other machines and containers use for this one: the machine's
    host name, its first label plus `.local` (mDNS, for example `gpubox.local`), its fully
    qualified DNS name, and `host.docker.internal` (a container reaching the host);
  - each `--allowed-host NAME` (repeatable; the launchers pass `NINFER_ALLOWED_HOST`);
  - any IPv4 or bracketed IPv6 address, such as `192.168.1.5:8080` from another machine on the
    LAN, because a rebinding attack needs a name.

  Names are matched in any case and with or without a trailing dot. The port is not compared, so
  SSH tunnels and port forwards keep working. A request with no `Host` header at all (HTTP/1.0
  tools) is accepted.
- **Origin**, only when the server has no `--api-key` and no `--cors`. A browser request from
  another site carries that site's `Origin`, and is refused unless the origin is the server's own.
  Clients that are not browser pages (`curl`, the OpenAI and Anthropic SDKs, a chat UI's
  server-side backend) send no `Origin` and are not affected. Accepted:
  - `http://name:port` or `https://name:port` with a name from the list above on the server's
    port (80 and 443 when the origin names no port);
  - an origin whose host and port are exactly those of the request's (accepted) `Host` header:
    the page came from the address or proxy name the request reached, such as
    `http://192.168.1.5:8080` for a request to `192.168.1.5:8080`;
  - an origin of any scheme other than `http` and `https`: browser extensions
    (`chrome-extension://`, `moz-extension://`) and app shells (`app://`, `tauri://`,
    `vscode-webview://`). A browser gives these only to installed code, so no web page can send
    one.

  Refused: an `http(s)` origin of another site or another port, and `Origin: null` (sent by
  `file://` pages and sandboxed frames). Give such a client a key, or start the server with
  `--cors`.
- **Sec-Fetch-Site**, under the same condition. A request a browser marks `cross-site` (a link,
  an image or a `no-cors` fetch from another site, some of which carry no `Origin`) is refused,
  so a page elsewhere cannot make the router load, wake or evict a model. The browser pages themselves
  (`/dashboard`, `/chat` and so on) hold no data and do open from a link on another site. `same-origin`,
  `same-site`, `none` (an address typed by the user) and no header at all pass. `same-site` means
  a page on another port or subdomain of the same site (`http://localhost:3000` calling
  `http://localhost:8080`): a request it sends with an `Origin` is still refused by the Origin
  check, but a `GET` with no `Origin` (a link or an image) passes. Such a request reaches only
  `GET` routes and its response stays with the browser, so the risk is small; set `--api-key` to
  close it.

A refused request gets `403` in the error shape of the endpoint it called: the Anthropic shape (type
`permission_error`) under `/v1/messages`, and the OpenAI shape (code `host_not_allowed`,
`origin_not_allowed` or `cross_site_request`) everywhere else.

```json
{"error": {"message": "Host 'evil.example:8080' is not a name this server answers to; ...",
           "type": "invalid_request_error", "param": null, "code": "host_not_allowed"}}
```

The router runs these checks on its public address and drops `Host`, `Origin` and every
`Sec-Fetch-*` header (with the credentials) from the requests it relays to its models. Each
model's own server listens on loopback with no key, no `--cors` and no `--allowed-host`, whatever
the command line gives the router, so a browser page
cannot reach it directly around the router's key.

**Serving on a LAN.** Bind a wildcard or the LAN address, and give it a key:

```bash
ninfer-serve model.ninfer --host 0.0.0.0 --api-key "$(openssl rand -hex 24)"
```

Clients reach it at `http://<lan-ip>:8080`, `http://<machine-name>:8080`,
`http://<machine-name>.local:8080`, the machine's fully qualified name, or (from a container)
`http://host.docker.internal:8080`. With `--api-key` any other name works too (a DNS alias, a
mesh-VPN name, a Docker Compose service name). A server without a key accepts another name only
when it is listed: `--allowed-host gpubox.lan`, or `NINFER_ALLOWED_HOST=gpubox.lan` for the
launchers (several names comma- or space-separated). The value is a host name or an address, with
no scheme, port, path or wildcard; anything else is refused at startup. Without `--api-key`, a
server listening beyond loopback logs a warning at startup: anyone who can reach the address can
use the model.

**Behind a reverse proxy.** Caddy and nginx (with `proxy_set_header Host $host`, which most
configurations use) pass on the Host the client used, so a keyless server needs each public name
in `--allowed-host`. A web UI served from the proxy's own origin (`https://name`) then passes the
Origin check, because its origin equals the Host the request reached (on a proxy port other than
443, pass the port on too: nginx's `$http_host` keeps it, `$host` drops it). A UI on any other
origin needs `--api-key` (the UI sends the key) or `--cors`.

## Server options

The table lists executable defaults. The startup example selects a long-context FP8/MTP3 profile.

| Option | Meaning | Default |
|---|---|---:|
| `--host H` | listen address | `127.0.0.1` |
| `--port N` | listen port | `8080` |
| `--api-key KEY` | required bearer or `x-api-key` value | unset |
| `--admin-key KEY` | the only key the endpoints that load, unload, sleep, suspend or resume a model or flush the context store accept; see [authentication](#authentication-and-cors) | unset: they take the API key |
| `--allowed-host NAME` | one more name the [Host check](#host-and-origin-checks) of a server without `--api-key` accepts; a host name or address without a scheme, port or wildcard; repeatable | none |
| `--model-id ID` | override the public OpenAI model alias | artifact `metadata.name`, or architecture name |
| `--max-context N` | logical context ceiling of each sequence | `8192` |
| `--kv-value-means auto\|off\|FILE` | centre the values of an `rk8v4`/`rk4v4` cache on a calibrated per-channel mean, which the attention output adds back; the Qwen models also rotate what is left and rotate the output back, Inkling-2 does not: exact apart from rounding, and it takes Qwen3.8-27B's `rk4v4` from +0.207% to +0.116% perplexity against `int8` (`rk8v4` +0.148% to +0.060%; Qwen3.6-35B-A3B `rk4v4` +0.366% to +0.236%, measured before the rotation; Inkling-2-Mini's `rk8v4` / `rk4v4` global rings lose 14% / about 2% of their KLD against FP16 rings) at the same size. `auto` uses the means shipped for those three models and leaves every other model, format, and multi-GPU run uncentred; `off` stores values as they are; a path loads a file from `ninfer-perplexity --write-kv-value-means`. Context-store images record the means, so images from another setting are misses. A path may also be a [KV transform](maintainer/kv-transform.md) file, for `rk4v4` only. See [KV value centring](maintainer/kv-value-centring.md) | `auto` |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or maximize it from remaining GPU memory; omitted means `--max-context`. Inkling-2 with `--max-concurrency` above 1: above `--max-context` (or `auto`) its lanes share one KV page pool instead of a ring each | `8192` |
| `--fit-context MIN` | treat `--max-context` as a ceiling: start at the largest context (multiple of 1,024, KV pool equal to it) that fits free GPU memory less 256 MiB (`--vram-headroom-mib N` changes the 256), never below `MIN`; requires `--kv-capacity` unset or equal to `--max-context` | off |
| `--max-concurrency N` | resident execution lanes; valid range `1..8`, up to `16` on Inkling-2 and on Qwen3.6-35B-A3B with a quantised KV cache and no drafting above eight requests | `1` |
| `--max-pending-requests N` | additional requests allowed to wait for admission | `16` |
| `--admission-fit-check` | queue a fresh request whose whole prompt cannot fit in the KV pool beside the resident requests (counting the part of their own prompts they have not reached yet; their future output is not counted), instead of starting it, pausing it when the pool fills and recomputing its history; always admits when nothing is resident (counted by `ninfer_admission_fit_deferrals_total`) | off |
| `--admission-affinity` | when a lane is free, let a waiting request whose prompt resumes a prefix already held on the GPU (a cached checkpoint it may take over, or one its own session left, with no copy from Host memory) start ahead of older waiters (counted by `ninfer_admission_overtakes_total`); each waiter can be passed this way at most four times, separately from the ordinary bypass allowance. Only the eight waiters behind the head are considered. Qwen3.5 and Flash-Next; no effect with `--no-prefix-reuse`. Not run on a GPU yet | off |
| `--pending-timeout-ms N` | maximum preparation-plus-admission wait | `600000` |
| `--prefill-chunk N` | text-prefill chunk | `1024`; Inkling-2: the widest of 2048, 1024, 512 and 256 that fits beside `--max-context` with 256 MiB to spare (prefix reuse resumes at a multiple of the chunk). At 262,144 with `--spec dspark --vision` that is 2048, the prefix-reuse snapshot being in pinned host memory ([fit](maintainer/inkling2-model.md#context-with-dspark-and-vision)) |
| `--progress-anchor-tokens N` | during a long prefill, keep a private checkpoint every N tokens (a multiple of `--prefill-chunk`; needs prefix reuse; each request keeps its newest four) so a paused request that loses its snapshot replays from the nearest checkpoint instead of from the start. Each checkpoint costs one State image; Qwen3.5-family models only. Turning anchors on or changing N can change greedy wording, even with nothing cached ([why](performance/measurement-log.md#prefill-splits-and-greedy-output)) | `0` (off) |
| `--progress-anchors-shared` | with `--progress-anchor-tokens`: publish the anchors as shared checkpoints, so a request cancelled part-way (client timeout or disconnect) leaves its work for the retry or for any request with the same prefix. A request keeps its two newest anchors and releases an older one unless something has reused it. On an RTX 3090, a long prompt cancelled at 35 s and sent again took 24.5 s instead of 57.8 s ([v0.16.1](release-notes/RELEASE_NOTES_0.16.1.md)) | off |
| `--log-stats-interval-ms N` | aggregate throughput report interval; `0` disables it | `5000` |
| `--device N` | CUDA device index | `0` |
| `--devices A,B,...` | one pipeline stage per listed CUDA device (2 to 8, Linux; see [Several GPUs](multi-gpu.md)); overrides `--device` | none |
| `--stage-layers A,B,...` | layers per stage, in `--devices` order; omitted means a split chosen from each device's free memory | memory-balanced |
| `--context-cost-presets FILE` | optional runtime context-cost preset registry | generic + compiled defaults |
| `--max-request-mib N` | body-size limit before JSON parsing | `384` |
| `--media-cache-mib N` | LRU-retained prepared BF16 media payloads; `0` disables retention | `1024` |
| `--media-live-mib N` | all live prepared BF16 media payloads; one request's images must fit it together (12 MiB per 1,000 image tokens: 2,048 MiB is about 150 desktop screenshots in one prompt). Raise it for longer screenshot-heavy agent sessions | `2048` |
| `--media-preprocess-threads N` | bounded media preprocessing workers; `0` selects at most 16 from host concurrency | `0` |
| `--history FILE` | keep request and token history in `FILE` across restarts (see [History](#history)) | off |
| `--history-max-mib N` | the most that file may take, at least 8; the oldest requests go first | 256 |
| `--request-log-jsonl FILE` | append full-precision server/request records | disabled |
| `--request-log-lossy-detail` | add `kept_runs` (the kept offsets) to `request_done.lossy_prefill`; experimental, for the lossy sweep | off |
| `--response-store-max-records N` | maximum locally retained Responses objects | `1024` |
| `--response-store-max-mib N` | total local Response envelope/Item/context budget | `256` |
| `--reply-replay-mib N` | finished replies kept in memory for clients that sent an `Idempotency-Key` (see [Lost connections](#lost-connections-and-repeated-requests)); `0` turns this off | `64` |
| `--kv-dtype bf16\|int8\|fp8\|rk8v4\|rk4v4\|nvfp4\|k8v4\|k8i4\|fp16\|fp32` | KV-cache storage. `rk8v4` is opt-in RotorQuant and `rk4v4` opt-in Lloyd-Max 4-bit keys; the lossy option `k8i4` requires the [128,32,2] attention profile and stores unrotated INT8 keys with FP16 scales per 64 elements and packed INT4 Hadamard-rotated values with FP16 scales per 32. It cannot be mixed in a per-layer spec. A **per-layer spec** (opt-in, lossy; Qwen3.5-family models) such as `rk4v4x12,int8x4` gives each full-attention layer its own INT8-family format, runs of `FORMATxCOUNT` (`int8`, `rk8v4`, `rk4v4`) in model order that must cover every full-attention layer, the MTP layer staying `int8`; on Qwen3.8-27B `rk4v4x12,int8x4` halves `rk4v4`'s perplexity penalty for 22% more KV and `rk4v4x4,int8x12` matches `int8` in 12% less (see [the README](kv-formats.md#per-layer-mixes---kv-dtype-rk4v4x12int8x4-opt-in)). Inkling-2 keeps its own KV rings and takes only `fp16` (the default: **lossy**, at the noise floor of an FP32 reordering, half the bytes of FP32 so 256K context fits on a 32 GB card at a prefill chunk of 1024 without `--spec dspark` and `--vision`; with both it fits at a chunk of 256, the drafter windowed to 16384 positions and reading the target's head, see [the Inkling-2 notes](maintainer/inkling2-model.md#context-with-dspark-and-vision)) or `fp32` (the exact FP32 program, for reproduction; about half the context: it also selects `--prefill-math fp32` unless `--prefill-math tc` is given, which is not exact); see [the Inkling-2 notes](maintainer/inkling2-model.md#fp16-kv-rings). Inkling-2 also takes `int8`, `rk8v4` and `rk4v4` as **lossy, opt-in** low-bit global rings (the sliding rings stay FP16; one request at a time): they free 3968, 4928 and 5952 MiB at 262,144, enough for DSpark's Q8 head and whole-context window beside `--vision`, and decode 11% faster at 100K and 17-18% at 200K, at a KLD from FP16 of 1.06x (`int8`), 2.0x and 2.8x (`rk4v4`) the FP32 noise floor; prefill past 100K is 5-8% slower. See [the Inkling-2 notes](maintainer/inkling2-model.md#low-bit-global-kv-rings-opt-in). `fp16` and `fp32` are Inkling-2 only | `bf16` (Inkling-2: `fp16`) |
| `--dense-q8 head\|all` | Inkling-2 only. **Lossy**, opt-in: the output can differ from the default's, token for token. Re-encodes the BF16 LM head (`head`) or the head and every attention projection (`all`) to 8 bits at load (the artifact is unchanged). The default keeps the BF16 weights, exact; see [the Inkling-2 notes](maintainer/inkling2-model.md#dense-8-bit-re-encoding) for the measured KLD and speed | off (BF16) |
| `--mxfp8-experts auto\|on\|off` | Inkling-2 only. **Exact**: the output is the same, bit for bit. The artifact keeps layers 20-23's experts in BF16 (7.6 GiB); they are the checkpoint's MXFP8 values, so `on` re-encodes them at load to MXFP8 (3.9 GiB), read from the file and never uploaded as BF16. `auto` does so when the BF16 weights would leave less than 4 GiB of the GPU free: on an RTX 3090 that is what lets DSpark, vision and long context fit. A Tesla V100 (`sm_70`) always re-encodes under `auto`: its MXFP8 kernels are faster (12 chats +1.5% plain, +1.8% DSpark at 262,144) and free 3.6 GiB. Startup refuses if a value is not exactly MXFP8. See [the Inkling-2 notes](maintainer/inkling2-model.md#mxfp8-experts) | `auto` |
| `--no-split-attention` | Inkling-2 only. Decode and DSpark verification split each attention column's keys into blocks of 256 by default (FP32, but the softmax sums run in another order, so the last bits differ past 256 visible keys; 1.4x decode at 1K context, 2.4x at 16K). This flag keeps the single-block kernel and reproduces earlier builds bit for bit; see [the Inkling-2 notes](maintainer/inkling2-model.md#split-decode-attention) | off (split) |
| `--prefill-math tc\|fp32` | Inkling-2 only. Prefill forwards of 64 or more columns run on the FP16 tensor cores with FP32 accumulation by default (`tc`: about five times the FP32 prefill's speed; **lossy**, at the noise floor of an FP32 reordering of the sums). `fp32` keeps the exact FP32 prefill. With `--kv-dtype fp32` the default is `fp32`; an explicit `tc` there runs the tensor cores over FP32 rings (not exact). Decode is FP32 either way; see [the Inkling-2 notes](maintainer/inkling2-model.md#tensor-core-prefill) | `tc` (with `--kv-dtype fp32`: `fp32`) |
| `--vram-headroom-mib N` | GPU memory kept free for the desktop and other programs: the Qwen3.8-Flash-Next expert cache leaves it, and on Qwen3.8 dense models it is what `--fit-context` keeps spare (a dense model refuses the flag without `--fit-context`) | Flash-Next: 512 with a display, 256 without; `--fit-context`: 256 |
| `--ngram-volume`, `--expert-state`, `--no-expert-state`, `--default-expert-state`, `--ram-headroom-mib`, `--expert-cache-mib`, `--shared-expert-stream`, `--mtp-constrained`, `--no-mtp-constrained`, `--mtp-joint-acceptance`, `--mtp-rows-verify`, `--ngram-prefetch`, `--gdn-head-map`, `--moe-precast-input`, `--moe-gate-up-registers`, `--moe-fused-route`, `--cpu-verify-misses`, `--prefill-cpu-share`, `--cpu-verify-workers`, `--gdn-async-commit`, `--hc-int8`, `--hc-fused-read`, `--no-hc-int8`, `--ngram-flag-wait`, `--partial-ram-residency`, `--ggml-decode-mma` | the `qwen4exp` architecture: Qwen3.8-Flash-Next and Qwen4-35B-A3B. See [Qwen3.8-Flash-Next](#qwen38-flash-next-preview) | see there |
| `--spec none\|mtp\|dflash\|dflash2\|dspark` | speculative backend, or `none` | off; NemoChonk with `--max-concurrency 1`: `mtp` with 2 drafts, when memory allows |
| `--draft-tokens N` | `1..15` for MTP, DFlash and DFlash2 | unset |
| `--lm-head-draft` | optimized proposal head; implied by `--spec`, accepted for compatibility | on with `--spec` |
| `--ngram-draft-tokens 0\|2..7\|15` | `15` copies up to 15 tokens from earlier request text, beside `--spec dflash2` or `--spec mtp`; `2..7` enables standalone MiniCPM5 lookup on a Tesla V100 (one lane, K8I4, context up to 8192). Qwen3.5-family MTP copies only in single-request rounds. DFlash2 can copy with one or two requests. Qwen4 has separate limits for each backend. See [n-gram copy drafting](cli.md#n-gram-copy-drafting). | `0` (off) |
| `--adaptive-draft-tokens 0\|N` | adaptive draft window beside `--spec dflash2` with `--draft-tokens` above N: a second, narrower neural round (N drafts; 3 for the Qwen3.5 models, 7 beside `--draft-tokens 15` for Muse Glimmer) is captured next to the configured one and a round runs it when the requests' recent acceptance is low, since a captured graph costs the same however few drafts are live and only its captured width matters; it costs one more set of CUDA Graphs (startup refuses when they do not fit; it is not available at the concurrency where DFlash2 itself does not fit) and the target still verifies every token. Experimental: measured on an RTX 3090 at +2.9% on a low-acceptance prompt and no worse than -0.5% elsewhere, short of the +5% aimed for, and it can change greedy output; see [the CLI guide](cli.md#adaptive-draft-window) | `0` (off) |
| `--draft-tree auto\|on\|off` | Muse Glimmer and Qwen3.8-27B with `--spec dflash2`: each round verifies the best tree of the drafter's candidates (as many as the chain had drafts, at the same verify width) instead of one chain, and accepts the longest branch the target agrees with. Greedy, sampled and penalised requests all use it, and every token still follows the target's own distribution; greedy text can differ from a chain run at a near-tie, as it can between draft lengths, and a seeded sampled run draws different text than with the chain. Requests with relaxed drafting and n-gram copy rounds keep the chain. `auto` uses it where it is supported (one device; Muse Glimmer with the `bf16` or `k8i4` KV cache, Qwen3.8-27B with `rk4v4` and `--draft-tokens` 3 to 7, not on a V100); `on` refuses to start elsewhere; `off` keeps the chain. Measured on an RTX 3090, greedy decode: 12-16% faster on Muse Glimmer; on Qwen3.8-27B 4-14% on chat and long contexts, nothing on code or file edits; see [DFlash maintainer notes](maintainer/dflash.md#tree-verification) | `auto` |
| `--mtp-batch-drafts auto\|off\|N,N,...` | MTP drafts per round by how many requests decode together, beside `--spec mtp`: entry i is for i + 1 requests (the last repeats), each `0..--draft-tokens`; `0` decodes a plain step that still advances the MTP head, so drafting resumes from full history when the batch narrows. A batch verifies every request's drafts, and on a mixture-of-experts model their routed experts then cover most of the bank, so wide batches gain from fewer drafts. Output is unchanged. `auto` uses the measured table where there is one (Qwen3.6-35B-A3B on a Tesla V100: `3,3,1,1,0`, [measurements](tesla-v100.md#qwen36-35b-a3b)), else `--draft-tokens` at every width; `off` always does. Each batch width captures only its own window's CUDA Graphs, so the graph count stays about the same | `auto` |
| `--relaxed-drafting [P]` | [relaxed drafting](#relaxed-drafting), opt-in and it CHANGES THE OUTPUT DISTRIBUTION: under sampling, keep a draft the model gives probability `P` or more (`0..1`; `0.5` without a value) even where exact speculative sampling would draw another token. The default `P` of requests that do not set `relaxed_drafting`; `0` leaves requests exact unless they ask. Needs `--spec` (refused otherwise) | off (exact; requests asking for it are refused) |
| `--draft-context-rows N` | [draft-head context rows](#draft-head-context-rows): up to `N` (`0..2048`) ids the requests' prompts and outputs hold that the reduced draft head lacks are scored from the full output head and may be drafted; drafts only, so output is unchanged. Needs `--spec`; refused on Qwen3.8-Flash-Next and with `--max-concurrency` above 1. Measured on an RTX 3090 (2026-11-11), N=512, 27B DFlash2, greedy, one lane: output unchanged, B/A median +0.40%, 12/12 positive | `0` (off) |
| `--ngram-min-match N` | tokens the end of the text must match before a copy is proposed, `4..64` | `12` |
| `--prefill-cublas` | hand wide prefill GEMMs to cuBLAS: a large prefill speedup for a small perplexity cost, and it wants a larger `--prefill-chunk` to pay (see [performance](performance.md)) | off; **on** in an `sm_70` (V100) build, where the integer kernels are emulated ([tesla-v100.md](tesla-v100.md)) |
| `--no-prefill-cublas` | turn the route off, for an `sm_70` build whose default is on | |
| `--no-prefill-cublas-projections` | with `--prefill-cublas`, keep the attention and GDN input projections off that route | projections on |
| `--default-max-tokens N` | output limit when omitted by a request; see [default output limit](#default-output-limit) | the remaining context |
| `--max-output-tokens N` | upper bound on every request's output budget, stated or derived; see [default output limit](#default-output-limit) | none |
| `--default-thinking-budget N` | positive thinking cap inherited by thinking-enabled requests | unset |
| `--reasoning-loop off\|stop\|conclude` | reasoning-loop guard for thinking-enabled requests: end the reply or close the thinking when it keeps repeating whole passages (details under [OpenAI Chat Completions](#openai-chat-completions)) | `off` |
| `--vision` | enable media input and load Vision GPU allocations | off |
| `--draft-min-p P` | Inkling-2 `--spec dspark`: a round's drafts stop before the first whose drafter probability is under P, in [0,1); `0` keeps every draft. Only speed changes, never the output | `0.5` |
| `--dspark-adaptive on\|off` | Inkling-2 `--spec dspark`: each round drafts 1 to `--draft-tokens`, the count the request's recent acceptance and the measured round costs favour; `off` drafts `--draft-tokens` every round. Only speed changes, never the output | `on` |
| `--dspark-window auto\|N` | Inkling-2 `--spec dspark` only (refused otherwise, `auto` included): the drafter's global layer attends over the last N context positions (`0`: the whole context; else at least the drafter's sliding window). Only the drafts change, never the output. `auto` keeps the whole context when it fits beside `--max-context` and falls back to 32768, then 16384 | `auto` |
| `--vision-residency resident\|overlay` | `overlay` keeps the Vision tower in pinned host memory and encodes each image inside a window borrowed from free KV pages, or from the evict-ranked text weight tail when those fall short, so `--vision` no longer reserves device memory and `--kv-capacity auto` resolves the no-vision capacity; requires `--vision` and CUDA virtual memory management. Inkling-2: the tower stays pinned and is copied into the text workspace for each image (about 0.2 s an image; it saves memory only at a prefill chunk of 512 or more), see [the Inkling-2 notes](maintainer/inkling2-model.md#context-with-dspark-and-vision) | `resident` |
| `--vision-max-merged N` | merged-token budget of one media item, `[64, 16384]`; larger images and video frame pairs are downscaled at preprocessing instead of being rejected, and the overlay window is sized for it. It bounds one item only: a prompt's items together may take the whole context. A video with an odd frame count is sized with its padded last group counted, so it stays within the bound too. The least `--media-live-mib` may be is one item at this size (12 KiB per token) | 16384 |
| `--no-cuda-graph` | disable CUDA Graph decode | graphs on |
| `--numeric-tripwire [--numeric-tripwire-limit F\|inf]` | debugging aid for the quality trades: a few small probes in every decode round look for NaN, infinity and values beyond the limit (default `65504`, the FP16 maximum; `inf` reports only NaN and infinity) and log the first sighting as one `WARN` line, without stopping generation or failing a request. Single device, Qwen3.5 family. See [numeric tripwire](maintainer/quality-trade-experiments.md#numeric-tripwire----numeric-tripwire) | off, and then free |
| `--no-prefix-reuse` | disable compatible-prefix caching | prefix reuse on |
| `--no-resident-resume` | Qwen3.8-Flash-Next family: always restore a conversation's next turn from the context cache, instead of continuing from the previous turn's state still on the GPU (one lane only). The same output either way; only the restore's time changes | resident resume on |
| `--model-suspend` | enable [model suspend](#model-suspend): the suspend, resume and residency endpoints. Needs CUDA virtual memory management | off |
| `--suspend-snapshot pageable\|pinned` | where the retained state waits in host memory while suspended | `pageable` |
| `--suspend-weights artifact\|host` | where a resume takes the weights from: the artifact again, or a host copy taken at suspend (weight-sized host memory, faster wake) | `artifact` |
| `--no-auto-resume` | a request while suspended fails (503) instead of resuming the model | requests resume it |
| `--prefill-stall-budget-ms N` | while another lane decodes, cut each prefill step so it is predicted to take at most N ms; see [execution behavior](#execution-behavior) | off |
| `--yield-long-prefill-ms N` | let the request at the head of the queue pause a prefill with at least N ms of work left, when its own prefill costs at most a quarter of that; see [execution behavior](#execution-behavior) | off |
| `--prefill-decode-share P` | after each prefill step, while another lane decodes, run decode rounds for P percent (0-90) of the step's time before the next step; see [execution behavior](#execution-behavior) | off |
| `--prefill-layer-slices N` | while another lane decodes, run each text prefill chunk as N slices of layers with that lane's decode round between slices (2-16), or proportionally fewer for a shorter step; see [execution behavior](#execution-behavior) | off; 8 in the Qwen3.8-27B `tuned` profile from three MTP lanes |
| `--prefill-batch-tokens N` | Qwen3.5/3.6 and Qwen4-35B-A3B: run the prefill steps of several waiting prompts as one step of at most N tokens (and one `--prefill-chunk`): the projections and FFN once over all of them, attention and recurrence per prompt. Cuts a burst's time to first token (35B-A3B on a V100: 8 chats of 250 tokens 707 → 502 ms mean). Output matches unbatched prefill to rounding, not bit for bit. Not with a stall budget or a decode share; see [execution behavior](#execution-behavior) | off; 2,048 in the Qwen3.8-27B `tuned` profile from three MTP lanes |
| `--prefill-order rotate\|shortest` | which resident prefill runs next: `rotate` takes turns; `shortest` runs the earliest deadline first, a request's deadline being when it was submitted plus its own predicted prefill time, so short prompts overtake long ones and two long ones run one after the other instead of both finishing late; see [execution behavior](#execution-behavior). | `rotate` |
| `--lossy-prefill-min-tokens N` | **experimental, opt-in, lossy.** Filter a cold prompt whose part after the product prompt (leading system/developer messages and tools) has more than N tokens: a scout scores it and only the kept blocks are prefilled, so the model never sees the dropped text. Text-only Qwen3.5 dense on one device; never when the conversation itself is cached. See [lossy long-prompt prefill](#lossy-long-prompt-prefill-experimental) | `0` (off) |
| `--lossy-prefill-keep F` | share of the filtered part kept, (0, 1], at most `--lossy-prefill-skip` | `0.3` |
| `--lossy-prefill-filter-layer N` | full-attention layer whose attention mass scores the tokens | `7` |
| `--lossy-prefill-block N` | selection block, tokens (multiple of 16) | `64` |
| `--lossy-prefill-recent N`, `--lossy-prefill-head N` | tokens at the end and at the start of the filtered part that are always kept | `4096`, `256` |
| `--lossy-prefill-query-rows N` | trailing query rows that score the keys (1-256) | `64` |
| `--lossy-prefill-pool-window N` | per-token max-pooling width before blocks are summed (odd; 1 is none) | `33` |
| `--lossy-prefill-skip F` | keep everything (an ordinary prefill after the scout) when the forced tokens or the keep budget would exceed this share, (0, 1] | `0.8` |
| `--lossy-prefill-scout-a4` | run the scout's Q4 GEMMs with int4 activations; needs `--prefill-a8` on an sm86 build | off |
| `--lossy-prefill-strategy select\|summary` | `select`: the scout and block selection above. `summary`: replace the middle of a cold long conversation with one deterministic summary message (no model call) and prefill that exactly; ignores the selection knobs | `select` |
| `--lossy-prefill-summary-max-tokens N` | summary strategy: the summary's budget, `min(0.06 x max_context, N)` tokens, at least 1,500 | `8000` |
| `--sleep-idle-seconds N` | suspend the model after N seconds with no request; needs `--model-suspend` (with a router, sleeps idle models that were started with it) | off |
| `--models-dir DIR` | [router mode](#several-models-router): serve every `.ninfer` in DIR; give no artifact path | off |
| `--models-preset FILE` | router mode: INI presets, `[id]` sections with `model = PATH` and options without dashes; `[*]` applies to all | off |
| `--models-max N` | router mode: models loaded at once (`0` = no limit); the least recently used idle one sleeps or unloads to make room | `1` |
| `--no-models-autoload` | router mode: a request for a model that is not loaded fails instead of loading it | autoload |
| `--unload-idle-seconds N` | router mode: unload a model idle for N seconds | off |
| `--device-state-slots N` | extra Device StateImages beyond `max-concurrency` | `max-concurrency` |
| `--host-context-mib N` | shared pinned Host budget for StateImages, KV and pause snapshots, including in-flight destinations; refused together with `--auto-host-cache`. Inkling-2: the prefix-reuse pool's budget (cached positions and the global KV pages below them, shared between conversations; see [Inkling-2-Mini](maintainer/inkling2-model.md)), lowered to the free host memory less 1 GiB, pinned as it fills | `8192 MiB + 8 native StateImages`; Inkling-2 `8192 MiB` |
| `--auto-host-cache` | size the Host context budget from the host memory still free once the model has loaded, for a machine that exists to serve; see [automatic host cache](#automatic-host-cache). Refuses an explicit `--host-context-mib` | off |
| `--context-nvme-mib N` | Qwen3.8-Flash-Next: keep checkpoints in a scratch file of up to N MiB on local disk (removed at exit), with the Host context budget as its RAM cache; `--host-context-mib 0` makes it disk only. See [Qwen3.8-Flash-Next](#qwen38-flash-next-preview) | off |
| `--context-nvme-dir DIR` | with `--context-nvme-mib`, the directory for the scratch file; put it on NVMe | beside the model |
| `--host-cache-reserve-mib N` | with `--auto-host-cache`, host memory left unpinned beneath what is available | `3072` |
| `--host-cache-max-mib N` | with `--auto-host-cache`, the most it may pin, applied after the reserve; for machines whose memory other tenants share | no cap |
| `--host-cache-percent N` | with `--auto-host-cache`, the most it may pin as a percentage (1-100) of the machine's total memory (or its container's limit), however much is free at startup; the smallest of this, the cap and the free memory less the reserve applies | no limit |
| `--host-pause-reserve-mib N` | keep N MiB of the Host budget for pause snapshots (a request paused for memory, or a prefill yielding to the queue): cached history never fills it, so a pause saves its progress without evicting anything and `--yield-long-prefill-ms` still finds room when the cache is full. Size it for one paused request: its share of the KV pool (the startup `capacity` line gives the pool's tokens and size) plus one state image. The cache plans with the rest; `ninfer_host_pause_reserve_used_bytes` shows what the reserve holds. Qwen3.5-family models only | `0` (off) |
| `--context-store DIR` | keep retained sessions on disk so a restart or crash does not lose the context cache; see [Context store](#context-store). Needs a nonzero Host context budget or a disk tier (`--context-nvme-mib`) | off |
| `--context-store-max-gib N` | bound the store; the least recently used sessions are removed beyond it. Requires `--context-store` | half the volume's free space |
| `--context-store-ttl-hours N` | remove sessions unused this long; `0` keeps them until space is needed | `168` |
| `--context-store-idle-seconds N` | write a session unused this long, and changed since it was last written, in the background; `0` writes only at shutdown | `30` |
| `--context-store-quiet-seconds N` | write nothing in the background until the server has had no request for N seconds, then stream the sessions from the cache; no write-on-evict. Shutdown and router unloads still write; see [When the store writes, and the RAM it takes](#when-the-store-writes-and-the-ram-it-takes) | `0` (off) |
| `--context-store-buffer-mib N` | the most RAM images waiting for the background writer may take (queued, being written, and the buffer kept for the next one); an image that does not fit is streamed once the server is idle, or (an eviction) recomputed if it comes back. Models other than Qwen3.8-Flash-Next and Qwen4 cannot stream, so with a bound set a session larger than it is never stored | Qwen3.8-Flash-Next and Qwen4: up to `2048`, as the RAM ledger spares; others: no bound |
| `--context-store-memory-mib N` | the most RAM the store holds while serving: sessions waiting to be written, stored sessions being read back, and spare buffers. What does not fit is not saved, or is prefilled again; see [Context store](#context-store). Set it from the RAM the server really has where a container shows a higher limit than its share. Requires `--context-store` | `16384` |
| `--context-store-restore-seconds N` | time budget for restoring sessions at start-up (only those the directory holds; a bucket's are downloaded on request), and the longest a request waits for its stored session to be read back, a download included | `120` |
| `--context-store-flush-seconds N` | time budget for writing sessions that are not yet stored at shutdown; a router unload writes them first within the smaller of this and 20 s | `60` |
| `--context-store-peer DIR` | import the sessions another engine on this box keeps in its store directory, by hard link (repeatable; same volume; each engine needs its own `--context-store`); see [Two engines on one box](#two-engines-on-one-box). Requires `--context-store` | none |
| `--context-store-peer-poll-ms N` | how often peer directories are looked at (at least 1) | `250` |
| `--context-store-compress` | write new chunks zstd-compressed, in the directory and the bucket (about 8 % smaller; chunks of both forms are always read); see [Context store](#context-store). Requires `--context-store` | off |
| `--context-store-s3-endpoint URL`, `--context-store-s3-bucket NAME` | keep a copy of the store in an S3-compatible bucket (both required together; credentials from `NINFER_S3_ACCESS_KEY_ID` / `NINFER_S3_SECRET_ACCESS_KEY` or the `AWS_` equivalents); see [Keeping a copy in a bucket](#keeping-a-copy-in-a-bucket). Requires `--context-store` | off |
| `--context-store-s3-prefix P`, `--context-store-s3-region R` | key prefix inside the bucket, and the signing region | none, `us-east-1` |
| `--context-store-s3-upload-delay-seconds N` | how long a written session waits before it is uploaded; a newer write of the conversation within it replaces it, so a burst of turns is uploaded once. Shutdown uploads at once | `30` |
| `--no-exit-on-engine-failure` | stay alive (answering 503) when the engine latches unavailable, instead of logging FATAL and exiting with status 3 after 5 s | exit |
| `--no-thinking` | disable thinking by default | thinking on |
| `--preserve-thinking` | preserve closed-turn assistant reasoning by default | off |
| `--tolerant-tool-calls` | repair broken tool-call markup on `tool_constraints:"auto"` requests instead of returning it as text; never keeps a call whose argument was cut. See [Tolerant tool calls](#tolerant-tool-calls) | off |
| `--graft NAME=PATH` | load a [prompt graft](#prompt-grafts), or from a GGUF file a [control vector](#control-vectors-on-the-dense-models) (on Qwen3.8-Flash-Next a refusal direction), that a request may select by name; repeatable | none |
| `--default-graft NAME[+NAME]` | apply loaded grafts (one prompt graft and one vector at most) to requests that state none; `"graft": ""` opts out | none |
| `--reasoning-effort minimal\|low\|medium\|high\|xhigh\|max` | effort for thinking-enabled requests that state none | template default |
| `--cors` | permissive browser CORS headers | off |
| `--open-chat` | open the [chat page](#chat-page) in your browser once the model is ready. Only when the server was started from a terminal on a machine with a screen: never for a service, a container without one or an SSH session. The address it opens carries no API key | off; on with the launchers |
| `--temperature F` | process-level temperature override | unset |
| `--top-p F` | process-level top-p override | unset |
| `--top-k N` | process-level top-k override (`0..64`; zero selects the top-64 cap) | unset |
| `--min-p F` | process-level min-p override | unset |
| `--presence-penalty F` | process-level presence-penalty override | unset |
| `--frequency-penalty F` | process-level frequency-penalty override | unset |
| `--seed N` | fixed seed when a request omits one | fresh random seed per request |
| `--greedy` | force exact argmax for all requests | off |

Context-cost coefficients resolve once at startup from generic defaults, matching compiled values,
and optional transfer or prefill entries from `--context-cost-presets FILE`. Prefill entries match
the hardware and a signature derived from the actual Text/Vision configuration, bindings and Uses.
A new representation without a matching measurement uses generic prefill coefficients. A malformed
file aborts startup; the operational context-cost record and JSONL `server_start` identify the
selected source.

Engine selects sampling defaults from the loaded architecture and the request's resolved thinking mode.
Qwen3.6-27B and Qwen3.8-27B use `1.0/0.95/20/0/0` for
temperature/top-p/top-k/min-p/presence penalty in thinking mode and `0.7/0.80/20/0/1.5` in
non-thinking mode. Qwen3.6-35B-A3B differs only in its thinking presence penalty, which is `1.5`.
Frequency penalty is `0` for all registered presets. Process flags override registered values,
request fields override process flags, and `--greedy` finally forces temperature `0`.

For `C=--max-concurrency` and `H=--device-state-slots`, total Device StateImage capacity is `C+H`.
When the pool is full, a new request first evicts a checkpoint image to Host memory, and a prompt
checkpoint is copied to Host instead of forked on the Device; on a slow link (a V100 eGPU moves the
~150 MiB image in ~47 ms) each copy delays the first token. An idle engine therefore copies its
Device-only checkpoint images to free Host slots ahead of need, keeping the Device copies: the
eviction is then a free drop, and a prompt checkpoint takes the slot of an image that already has
its Host copy and forks. Requests sent back to back leave no idle time for this and still pay the
copy.
Host state and Main/Backend KV share one startup-fixed byte budget; this is context storage, not a
limit on total process RAM. `--host-context-mib 0` disables Host context backing.
`--no-prefix-reuse` disables cross-request history reads and writes; pause/replay recovery remains
available, and the capacity flags may still be specified.

Run `./build/apps/ninfer-serve --help` for the exact option contract.

## Structured request log

`--request-log-jsonl FILE` enables the machine-readable measurement log. The server opens `FILE`
in append mode and flushes every event, so successive model or MTP blocks may share one campaign
file. The parent directory must already exist. Failure to open the file aborts startup; the log path
is also rejected if it resolves to the model artifact.

Every line is one `ninfer_serve_request_log` schema-v30 JSON object. All events carry
`timestamp_unix_ms` and a process-unique `server_instance_id`; request IDs are monotonic only within
that server instance. Successful request-start records include request-scoped acquisition,
media-preprocessing wall/work, tokenizer, cache hit/miss/single-flight, and payload-size fields;
they do not infer request behavior from process-global counter deltas.

| Event | Contents |
|---|---|
| `server_start` | build version, artifact path, architecture, public name, actual formats and prefill signature; resolved Engine and context-cache capacities, thinking/non-thinking sampler defaults plus process overrides, thinking-history and thinking-budget defaults, Device arenas, the optional non-additive Vision layout inside the unified workspace, unified Host context capacity and occupancy, KV sizing ledger, CUDA Graph allowance, CUDA/GPU environment, redacted `argv`, `effective_argv` (a `--config` file's words, then the command line's) and `setting_sources` (each option given: `cli`, the config path, or `default`) |
| `request_start` | protocol, resolved sampler and seed, requested reasoning effort, actual initial thinking mode and optional budget, Responses semantic-change flag, output budget, stream/message/tool shape |
| `request_rejected` | parsed request shape, requested reasoning effort, media-item count, `phase: "prepare"`, and the exact HTTP status/type/code/parameter/message for a synchronous preparation rejection |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, prefix reuse path, tool-call parse diagnostics, preemption/recovery counters, thinking-budget application counters, model thinking tokens, reasoning-loop guard firing, unrounded request-stage seconds, per-request Engine Host exposure, complete speculative-decoding counters, and `lossy_prefill` when the request took or considered the lossy path (the key is absent otherwise) |
| `request_scheduling` | request identity, pause/restore/recovery transitions, Snapshot revocation, Engine observation time and cumulative global/request work counters |
| `request_error` | the resolved request configuration and the generation, cancellation, or pre-outcome transport terminal message |
| `throughput` | interval token/decode/context-cache pressure counter deltas, authoritative worker Host-work deltas, current scheduler/resource gauges, and decode-round batch statistics |

`requested_reasoning_effort` and `preserve_thinking` record the explicit options, or `null` when
unspecified. `enable_thinking` records whether the response starts in thinking mode.

`request_done.result.tool_call_parse` records whether a complete marker was seen, the structured
call count, empty non-string arguments omitted during normalization, schema-mismatched arguments
preserved for consumer validation, repeated parameter names resolved to their last value
(`duplicate_parameters_repaired`), and a stable text-fallback reason. Fallback reasons are `none`,
`malformed_structure`, `invalid_tool_name`, `undeclared_tool`, `trailing_content`, and
`quoted_in_code` (a constrained `auto` call opened inside Markdown code; see
[Tool constraints](#tool-constraints)).
`recovered_from_reasoning` is true when the structured calls came from a turn that ended inside
its unclosed thinking. `tolerant_recovered` is true when `--tolerant-tool-calls` repaired markup
the strict parser returns as text to produce the structured calls (see
[Tolerant tool calls](#tolerant-tool-calls)); the fallback reason is then `none`. These counters
contain no tool arguments or generated text. `server_start.server.tolerant_tool_calls` records the
flag.

`request_done.lossy_prefill` (experimental) is present only for a request that took or considered
[lossy prefill](#lossy-long-prompt-prefill-experimental): `outcome` (`completed`, `skipped` when
nothing was dropped, `declined` when another lane held the scout, `aborted` when cancelled or its
scout ended for memory first), `strategy` (`select` or `summary`), `uncached_tokens` (the filtered
part, in the client's tokens), `kept_tokens`, `filter_layer`, `scout_ms` and `main_ms`. The summary
strategy adds `summarized_messages` (`[first, last)` client message indices, or `null`),
`summary_reused` and `summary_probe` (`cold`, `warm`, `timeout`, or `null` when not probed).
`--request-log-lossy-detail` adds `kept_runs`, the kept offsets of the filtered part as
`[begin, end)` pairs. Usage (`prompt_tokens`, `cached_tokens`) keeps counting the client's prompt.

`request_done.constraint` carries the same constraint observation as the HTTP terminal result,
or `null` for unconstrained requests. Preparation failures and execution errors use the existing
rejection/error records rather than successful constraint outcomes.

`request_done.timings_seconds` contains `prepare`, `ttft`, `vision`, `prefill`, `decode`, and `total`
as full-precision JSON numbers. Its `speculative` object contains `backend`, `draft_window`, `rounds`,
`drafted_tokens`, `accepted_tokens`, `fallback_steps`, `accepted_per_position` (draft-model rounds
only), `ngram_draft_tokens` (the copy window, 0 when off), and `ngram_rounds`, `ngram_drafted_tokens`
and `ngram_accepted_tokens`, the copy rounds, which are a subset of the round and token counts above.
`adaptive_draft_tokens` is the narrow window of `--adaptive-draft-tokens` (0 when off) and
`adaptive_low_rounds` how many of the request's draft-model `rounds` ran at it; the rest ran at
`draft_window`. The stderr request line adds `K=N in R rounds` when it is on.
The stderr request line adds `copies accepted A/D (P%)` when the request verified copies. Rates can be
derived downstream from raw token counts and seconds instead of rounded stderr strings.
`generation.scheduling` records preemptions, snapshot/replay restores, replayed tokens, paused time
and request-owned transfer bytes. Replay rebuilds committed state without adding new output usage.

`generation.admission` records the initial `preferred_reused_tokens`, `source_wait_seconds`,
`revoked_checkpoints`, and `fallback_reason`. Source waiting is a subset of initial queue time;
selecting or retaining a checkpoint does not itself count as a cache hit. Revocations count retained
checkpoint references removed under resource pressure. Fallback reasons are `none`, `source_invalid`,
`source_revoked`, `cost_changed`, `capacity_limit`, and `isolated_capacity`.

`request_scheduling` records `pause_started`, `paused`, `restore_started`, `restored`,
`replay_complete`, `recovery_complete`, `snapshot_revoked`, and a `terminal` boundary for preempted
requests. `preemption_index` identifies each pause cycle; `route` is `snapshot`, `replay`, or `null`
while pause preparation has not yet selected the saved representation. `steady_ns` is captured on
the Engine worker, and `elapsed_ns` starts at Engine submission; JSONL writes happen on the request
consumer thread. Compare `steady_ns` rather than delivery order across requests. `restored` ends
binding; `recovery_complete` marks the first fresh committed unit or normal terminal progress,
not merely rebuilding the old frontier. Cancellation can end the cycle without that event.

Each event's `progress` carries global and request-owned prefill, decode/control and replay token
counters. Between two boundaries, subtract the request delta from the global delta to measure
other requests' completed work. In particular, `restored` to `replay_complete` establishes whether
other work advanced during Replay without relying on periodic scheduler gauges. Events are enabled
only with request logging and add no per-token records.

For `server_start.memory`, `workspace.capacity_bytes` is the only physical workspace allocation.
When Vision is enabled, `vision_workspace` reports the aggregate prompt token bound (the context:
a prompt's media has no cap of its own) and the maximum-item token bound, plus encode peak and handoff layout/usage within that same allocation; these bytes must not
be added to `workspace.capacity_bytes`. The field is `null` when Vision is disabled.

`request_done.engine_timing` separates FIFO `queue_wait_seconds`, blocking
`device_wait_exposed_seconds`, and five mutually exclusive Host-active exposure phases under
`host_exposed_seconds`: `engine_boundary`, `program_submit`, `program_post`,
`engine_commit_output`, and `engine_maintenance`. `total` is exactly their sum and excludes Device
wait. The nested `decode` object reports the request's decode-class Host exposure, Device wait, and
round count; `units` reports its prefill/control unit counts. In a compact batch every participating
request is delayed by the full round, so these values explain request latency but **must not be
summed across concurrent requests**.
`constraint_draft_wait_exposed_seconds` is the request's exposure to the batch's draft-ready wait,
already included in `device_wait_exposed_seconds`. The `throughput.host_work.constraint_draft_wait_seconds`
interval and Prometheus counter count each batch once.

`request_done.first_output_timing` freezes observations immediately before Engine publishes its
first nonempty output delta. It is `null` when no such output exists. This boundary differs from the
first accepted model token and the client's first HTTP output. Engine elapsed time begins at submit:
initial queue ends when the successful binding attempt starts, initial binding ends when the
binding is installed, and paused time includes pause preparation, waiting and restoration. The remaining
interval is resident time. Its `engine` observations describe resident Host/Device-wait exposure;
`prefill` and `replay` describe this request's submitted work. Terminal `engine_timing` still covers
the whole request.

The work `gpu_seconds` measures Text prefill stream intervals, including their MTP/DFlash work;
Vision encode, standalone bridges and exact-hit sampling fall outside that interval.
`context_transfers` reports completed request-owned State/Main KV/backend KV copies by direction,
using transfer-event time and bytes. GPU intervals overlap Host submission and waits, so they are
separate evidence, not additional wall-time stages. Background reclamation remains Engine-wide.

`result.generated_token_ids` records committed output token IDs for exact prefix analysis.
The JSONL file never records an API-key value; `argv` and `effective_argv` replace it with
`<redacted>`.
Operational stderr summaries are rounded and are not the
aggregation source. OpenAI Responses, OpenAI Chat, and Anthropic generation requests receive a
request ID when they enter synchronous preparation. Successful preparation produces
`request_start`; a preparation failure produces `request_rejected` without a matching start. Each
started generation transaction then has exactly one machine terminal: `request_done` when Engine
returns its outcome, or `request_error` when generation fails before an outcome exists. Later
response rendering, Responses storage, or terminal transport failures are operational response
events only and do not add a second JSONL terminal. Schema/model validation rejections before
preparation and token-count-only calls are not measurement requests and do not receive request IDs.

By default the server persistently reports aggregate activity every five seconds. `prefill` counts
prompt suffix tokens actually computed during the interval, excluding prefix-cache hits; `decode`
counts tokens finally committed by decode rounds, excluding the first token produced by prefill.
For MTP, DFlash and DFlash2 this is the accepted committed output, not draft or rejected tokens.
Pretty `batch` and JSONL `average_size` are decode row-rounds divided by decode rounds during the
same interval. The
`running`, `prefilling`, `decode_ready`, `waiting`, `paused`, `replaying`, `materializing`,
`capture_pending`, and `terminal_pending` fields are the Engine scheduler snapshot at the end of the
interval. The JSONL `context_cache` object reports selections, captures, StateImage operations,
transfers, tail-page COW and pressure spills as interval deltas; `occupancy` and `last_selection` are
end-of-interval gauges. The separate `scheduling` object reports preemptions, restores and replayed
tokens. Occupancy includes Host reservations while transfers are in flight.
The top-level `engine_recoveries` field is the interval delta of the worker-recovery counter. It is
not part of `context_cache`, because a recovery is an engine-wide event (see
[Startup readiness](#startup-readiness)).

The JSONL `throughput.host_work` object is the aggregation authority: the Engine worker counts each
wall-time segment once, independent of batch size. `elapsed_seconds` contains the same five
mutually exclusive Host phases and their `total`; `device_wait_seconds` is separate.
`work_class_seconds` splits Host and Device-wait time into decode, prefill, and control classes.
`detail_subset_seconds` and `detail_invocations` expose stats-publication work; these detail values
are already contained in a top-level Host phase and must not be added to `total`.
Per-round, per-row-round, and per-invocation normalized values are
`null` when their denominator is zero. Pretty throughput contains nonzero token rates and counts,
the current running/prefill/decode-ready composition, nonzero waiting/materialization/terminal
states, average decode batch, and Host-active time plus its fraction of the interval. Use JSONL for
complete measurement analysis.
Intervals with context materialization or retention activity are retained even when they contain no
token execution; only fully idle intervals are omitted. Host-work timers alone (the engine's idle
maintenance and device waits, a few microseconds per interval) do not count as activity, so an idle
server writes no throughput lines. Downstream measurement should prefer the
raw counters and seconds over rounded stderr rates.

## Execution behavior

The server owns one resident Engine with `1..8` execution lanes (up to 16 for Inkling-2 and Qwen3.6-35B-A3B, whose rounds above eight requests decode plain; startup refuses a dense model, a BF16 KV cache or drafting there) fixed at startup. At each decode
boundary, eligible decode-ready requests form one compact batch, processed by one model traversal
and, when graphs are enabled, one exact-batch CUDA Graph replay. A
request joins that batch only after its single-request prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row.

`--max-pending-requests` bounds the requests waiting behind the active set. The total generation
request lifetime capacity is `max_concurrency + max_pending_requests`, including requests still in
CPU/media preparation and completed model results whose response has not yet been released. A full
capacity returns HTTP 429 with code `server_overloaded`. The absolute
`--pending-timeout-ms` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does not occur in time
(HTTP 504 `timeout_error` on Messages). A streaming request holds its status line until it is
admitted, for at most 30 seconds. One still queued then starts its `200` event stream, so heartbeats
keep the client connected, and a later timeout arrives as an error event in that stream.
Once admitted, a request may pause for resource pressure without restarting this initial-admission
deadline. Fresh requests enter in FIFO order with a bounded bypass allowance when an earlier request
cannot fit. With `--admission-affinity`, a request that resumes a prefix still held on the GPU may
also start ahead of an older request that could have started, at most four times per older request.
There is no admission ETA or unbounded overflow queue. A fresh request never preempts a resident
one, so when every lane is busy a queued request waits out the generations ahead of it, and the
deadline has to be scaled to the longest response the deployment allows rather than to a connection
timeout: at C1 on an RTX 3090 a single 6,500-token response occupies the engine for about 106
seconds. The 600,000 ms default admits a queued caller behind roughly ten such responses; lower it
only to fail fast on purpose.

Each worker cycle runs the permitted control and decode work and then one prefill or replay chunk.
Prefill chunks rotate among resident requests, so a short prompt that already holds a lane is not
held behind another lane's long prefill. A request that has no lane yet still waits for a resident
to finish, be cancelled or pause, and a smaller chunk does not admit it sooner. `--prefill-chunk`
therefore sets the worst-case pause every active stream sees while a prompt is ingested. A decode
round takes tens of milliseconds and a prefill chunk hundreds, so a stream gets about one token per
chunk while another request prefills. Measured on an RTX 3090 with the 27B on the previous engine,
which alternated one chunk with one decode round in the same way (not re-measured on this engine):
a 24.7K-token prompt prefilling at chunk 1024 took a concurrent stream from about 48 tok/s to
1.4 tok/s (median gap 725 ms), and with `--prefill-cublas --prefill-chunk 4096` to 0.75 tok/s
(1.6 s gaps). Ingesting a 4,900-token prompt behind four active streams, the largest inter-token gap
measured 1,043 ms at chunk 1024, 515 ms at 512, and 312 ms at 256, against an 82 ms median decode
interval; the ingesting request's own prefill rate fell only from 1,135 to 1,130 to 1,110 tok/s.
Prefill units of different requests are not batched together unless `--prefill-batch-tokens` is on
(below), so a smaller chunk trades almost no ingestion throughput for a proportionally smaller stall. The shipped concurrent launcher uses 512.

`--prefill-stall-budget-ms N` makes that choice per step instead of per server. While another lane is
decoding, the Engine cuts a prefill step so the context-cost model predicts it to take at most N ms,
in multiples of 128 tokens and never below 512; with nobody decoding a step keeps the full
`--prefill-chunk`, so a lone long prompt prefills at full speed. The prediction is the machine's
fitted per-step, per-token and per-attention-pair costs, scaled by how long recent steps actually
took against what the model said, so it follows a card that runs slower than the preset. A step deep
into a long prompt costs more attention than an early one and is cut harder for the same budget.
A smaller step is slower per token: at `--prefill-cublas` the weight dequantise pass is paid once per
step: measured end to end on the 27B, the route runs 1.22x the integer route's speed at chunk 512 and
1.59x at 4096 (`src/ops/linear_swiglu/q4cublas/w4_cublas_prefill.h`). Pick a chunk near the largest you
want and let the budget shorten it only when somebody is waiting. `ninfer_paced_prefill_steps_total`
and `ninfer_paced_prefill_deferred_tokens_total` count the steps it cut and the tokens it pushed to
later steps. Off by default; it does nothing at `--max-concurrency 1`, where no other lane decodes.
Qwen3.8-Flash-Next sizes its own prefill calls and refuses the flag.

`--prefill-layer-slices N` (2-16) is the option that shortens the gap without shrinking the chunk. While
another lane is decoding, each text prefill chunk runs as N slices of consecutive layers, and the
Engine runs that lane's decode round between slices: its next token waits one slice, about a step's time
divided by N, instead of the whole step, and the chunk keeps its size, so the cuBLAS route's weight
dequantise pass is still paid once per chunk. That is what separates it from a smaller `--prefill-chunk`
or a stall budget, which buy the same gap with the prompt's own speed. A step shorter than
`--prefill-chunk` runs in proportionally fewer slices, so a short chat prompt runs whole. What it costs: two copies of the
residual stream per slice boundary (a few dozen MB at 4,096 tokens on the 27B, well under a millisecond),
one extra decode round per boundary while the neighbour lasts, and a delay for anything that needs the
prefill path while a chunk is part-way: a thinking-budget control batch waits until the chunk is done, a
lane that wants to pause the prefill (yielding, or resource pressure) waits for the chunk boundary, and
another prompt's prefill does not start until the chunk in progress has finished. Cancelling a request
part-way is immediate. A chunk with media, with a DFlash backend, or on a pipeline split runs whole, so
the default one-lane DFlash2 profile is unaffected. The Qwen3.8-27B `tuned` profile passes 8 from three MTP
lanes ([measurements](performance/measurement-log.md#qwen38-27b-a-long-prompt-beside-other-requests-rtx-3090-2026-12-31)).
`ninfer_sliced_prefill_steps_total` and `ninfer_prefill_slice_boundaries_total` count the steps run
sliced and the boundaries where the neighbour decoded. It combines with the stall budget (the budget
cuts the chunk, the slices divide what is left) and the decode share. Off by default outside that profile; Qwen3.8-Flash-Next
refuses the flag. Run on an RTX 3090 (2026-10-22, Qwen3.8-27B, a stream beside a 108K-token uncached
prompt at chunk 4096): the neighbour's worst gap fell from 2.93 s to 402 ms at `--prefill-layer-slices 8`
while the prompt took 61 s instead of 56 s (a 500 ms stall budget gets 528 ms at 72 s). Greedy output of
a sliced prefill matched the unsliced run token for token in the engine test
(`sliced_prefill_matches_whole`) and in a served 56K-token prompt with a stream and a short request
beside it.

`--prefill-batch-tokens N` (Qwen3.5, Qwen3.6 and Qwen4-35B-A3B text models) runs the prefill steps of several
waiting prompts as one step of at most N tokens, and at most one `--prefill-chunk`. A prefill step pays
a fixed cost for reading the layers' weights, so a burst of short prompts prefilled one at a time reads
every weight once per prompt, and the last prompt waits for all the others. In a batched step each
layer's input and output projections and its FFN (on the 35B-A3B, the routed and shared experts) run
once over every prompt's tokens; only the attention and the Gated DeltaNet convolution and recurrence,
which carry each prompt's own state, run per prompt. When a burst arrives, the Engine admits as many of
its prompts as there are free lanes before the first prefill step, holding that step for at most 50 ms
while admission is still bringing prompts in, so they start together. A prompt joins only with its
whole remaining prompt, as plain text (no images, logprobs, grammar, LoRA, control vector, lossy
prefill, DFlash or pipeline split); a longer prompt runs its earlier chunks alone and joins for its
last one. Its last step runs through its context-cache capture point and saves the checkpoint on the
way, rather than ending there and running the few tokens after it as a separate step. The checkpoint
goes to a free Device state slot, or straight to Host memory when there is none. It is refused beside a
stall budget or a decode share, which cut one prompt's step. With `--prefill-layer-slices` it works:
while another lane decodes, a batch holds at most the chunk divided by the slices (256 tokens in the
27B profile), so that lane waits no longer than it would for a slice.

Measured on the 35B-A3B on a Tesla V100 (200 W, the router's MTP3 flags, `--prefill-batch-tokens 4096`,
bursts of unique chat prompts through `ninfer-serve`, 32 tokens out, three runs each, no throttling):

| Burst | Mean time to first token, off → on | p90 | Whole burst |
|---|---|---|---|
| 8 × 250 tokens | 707 → **502 ms** | 1,286 → 504 ms | 1.68 → 1.10 s |
| 8 × 1,000 tokens | 1,375 → **1,148 ms** | 2,444 → 1,519 ms | 2.77 → 2.06 s |
| 4 × 500 tokens | 498 → **456 ms** | 768 → 457 ms | 1.07 → 0.82 s |

A lone request is not held: the hold applies only while other prompts are being admitted. Output
matches unbatched prefill to rounding, not bit for bit, because the kernels pick their routes by the
step's width, as they already do whenever a prompt is cut differently: in the engine's real-model
test, one prompt whose first token sits at log-probability -1.31 moved 0.43 between prefix reuse on
and off without batching, and 0.25-0.50 with it; first tokens matched exactly. The same applies to
requests served alone on a batching server, whose capture splits are merged too.
`ninfer_batched_prefill_steps_total` and `ninfer_batched_prefill_members_total` count the batched
steps and the prompt steps they carried. Off by default, and on in the Qwen3.8-27B `tuned` profile from
three MTP lanes, where a follow-up turn is a few dozen new tokens past a long cached context
([measurements](performance/measurement-log.md#qwen38-27b-four-long-conversations-rtx-3090-2027-01-01)).
`--prefill-batch-tokens 0` turns it off there. The 35B-A3B on an RTX 3090: NOT RUN.

On Qwen4-35B-A3B a prompt joins a batched step only when it is plain text and the step needs no
expert streaming: not with `--vision` images, a LoRA, `--spec dflash2`, or a prompt whose experts
must be streamed in from RAM. A prompt whose rest fits one step runs through all of its split points,
including the rewrite frontier two tokens before the end of a thinking-off chat prompt. Without that,
every such prompt would take a second step that reads every expert again for just two columns. A
labelling job (a shared 190-token instruction, a unique 150-word item, a one-word answer, greedy,
thinking off, 8 requests in flight, 160 requests) on the UD-Q4_K_XL build on a Tesla V100 (200 W, no
throttling, MTP2) ran at **7.79-8.21 requests/s** with `--prefill-batch-tokens 4096 --prefill-chunk
4096 --ngram-ram-mib auto`, against 4.82-4.85 without batching. With the n-gram table read from disk
instead of held in RAM it ran at 6.17 on a cold page cache. Qwen3.6-35B-A3B ran the same job at 6.67
on the same card.

`--prefill-order shortest` changes which resident prefill takes each turn. In rotation, two prompts
prefilling side by side share the card step by step, and since one prefill step already uses the whole
card, neither finishes sooner than if they had run one after the other: rotation only makes the first
one late. In the #332 report, two 44K-token prompts sent 10 s apart took 40.1 s and 43.4 s end to end in
rotation, and 27.6 s and 42.7 s when the second was queued behind the first (by
`--admission-fit-check`): the first finished 12.5 s sooner and the second no later. With `shortest`,
each request gets a prefill deadline when it is admitted: the time it was submitted plus what the cost
model predicts its prefill takes alone. The prefilling lane with the earliest deadline runs; the others
wait, holding their lanes and the pages they have. A short prompt has an early deadline and overtakes a
long one at the next step. Waiting is what ages a long prompt: a request submitted after the long one's
deadline has a later deadline however short it is, so a long prompt waits only for work submitted before
its deadline and is never passed over for good. That work is not capped, though: a busy stream of short
requests arriving in the meantime can delay it by more than its own prefill time. A paused and restored
request keeps its deadline. Decode rounds are
unaffected. It orders only the prefills already holding a lane: with every lane busy (always, at
`--max-concurrency 1`) a short request still waits in the queue, which is what `--yield-long-prefill-ms`
is for. Off by default (`rotate`).

`--yield-long-prefill-ms N` is for the queue rather than the other streams. A fresh request never
preempts a resident one, so with every lane busy it waits for the lane's request to finish, which behind
a 100,000-token prompt is about a minute however small the newcomer is. With the flag, the request at the
head of the queue may pause a resident prefill that still has at least N ms of work left, as the cost
model predicts it, when the newcomer's own prefill (uncached, so a cache hit only makes it cheaper) costs
at most a quarter of that. The prefill is paused at a step boundary and keeps its progress as a snapshot;
it is restored behind the newcomer, once that request has been admitted (or after 10 s if it cannot be).
Several limits keep it from doing harm: a pause that cannot save the prefill's progress is not made (the
alternative would recompute it all), a prompt with media is never paused, a request is paused at most
four times, and the same newcomer never pauses a second prefill. `ninfer_prefill_yields_total` counts the
pauses. Every check that decides whether the progress can be saved (Host room for the snapshot, and with
DFlash a GPU page for the draft context the snapshot appends) runs before the prefill is touched, so a
yield that cannot keep its snapshot is simply not made. Should one still lose it, the prefill recomputes
its progress (the output is unaffected), the server logs a warning, and
`ninfer_prefill_yield_snapshot_losses_total` counts it. It needs a free state slot and Host room for the snapshot's KV and state (the same capacity as a
pause for resource pressure). A yield evicts no cached history to make that room, so once the cache has
filled the Host it stops firing; `--host-pause-reserve-mib` keeps room that the cache cannot fill. It
does nothing when a lane is free. Off by default; Qwen3.8-Flash-Next refuses
the flag.

`--prefill-decode-share P` (0-90) is the other half. After each prefill step, while a lane is decoding,
the Engine runs decode rounds until they have used P percent of the time the step took before it runs
the next step. At 50 a 1.5 s step is followed by 1.5 s of decode rounds, so each stream gets a burst of
tokens (DFlash2 and MTP rounds emit several each) instead of one, and the prompt takes about twice as
long while the neighbour lasts. It does not shorten the longest gap between a stream's tokens, which is
still one step; use the stall budget for that. The two combine: a budget of 500 ms and a share of 50 give
a stream a burst every ~1 s with half its normal speed. The debt a step creates is capped at 10 s, and
after 4,096 deferred turns in a row a step runs regardless. `ninfer_deferred_prefill_turns_total` counts
the cycles that held the prefill back. Off by default.

Input memory is bounded by the outstanding-request count and the per-request
`--max-request-mib` limit. Each media request reserves its prepared payloads' bytes (at least one
item's at the configured size) from `--media-live-mib` before it decodes anything, and a request that needs more
than the whole limit is refused with `media_budget_exceeded`. Waiting media requests retain the same
cancellation and timeout deadline. Model output is bounded by the same finite request count and
each request's effective output-token limit; output callbacks and network serialization run
outside the GPU executor and do not delay formation of the next batch.

`--max-context` is each sequence's logical ceiling. `--kv-capacity` fixes the shared Main Text KV
pool used by active requests and retained prefixes. `auto` accounts for the complete enabled runtime
and leaves 1 GiB of sizing headroom; omitting the option makes it follow `--max-context`. Capacity
resolves once at startup.

Inkling-2 keeps a ring of `--max-context` per lane unless `--kv-capacity` is above `--max-context`
(or `auto`) with `--max-concurrency` above 1: then its lanes share one pool of 64-position pages for
the global layers' KV, and each request takes pages as it grows, with the paging, eviction and
preemption below ([details](maintainer/inkling2-model.md#shared-kv-pool---kv-capacity-issue-669)).

`--fit-context MIN` makes `--max-context` a ceiling instead of a demand: after the weights load, if
the plan at `--max-context` does not fit the free device memory less 256 MiB (the spare the desktop
can grow into; `--vram-headroom-mib N` sets it, and on a model without a context fit the flag is
refused rather than ignored), the server plans
smaller contexts with the same planner and starts at the largest multiple of 1,024 tokens that fits,
with the KV pool equal to it, logging `context lowered to N tokens (asked for M)`. `/v1/models`,
`/props`, request limits and `/metrics` report the context it started with. Below `MIN` it refuses
to start (`not enough free GPU memory to start: ...`). It needs `--kv-capacity` unset or equal to
`--max-context`; the launchers' default profiles pass `--fit-context 32768`.

Before each prefill, decode or replay unit, the runtime reserves the additional pages and temporary
storage required by that unit. It first reclaims inactive cache resources when capacity is short.
If resident requests still cannot advance together, it pauses a younger request while preserving
progress for the oldest resident request. A paused request does not block fresh requests that fit
the remaining capacity. Restoration follows original request order and reserves enough space to
rebuild the saved frontier and complete one new execution unit.

A paused request keeps its committed output and protocol state. With sufficient Host backing, it
can restore a snapshot; otherwise it rebuilds model state from retained input and committed tokens.
Replay does not resample or republish those tokens, but it consumes compute and can increase gaps in
the output stream. The policy and ownership rules are defined in
[Resource scheduling and context cache](maintainer/resource-scheduling-and-context-cache.md).

Compatible prefixes are reused for both text and multimodal histories unless the server starts with
`--no-prefix-reuse`. A multimodal hit additionally requires matching token types, three-axis MRoPE
positions, encoded-media digest, grid, and consumer spans. Media wholly inside a matched prefix
skips Vision execution, while new suffix media is encoded normally. The pretty completion record
shows `cache N (P%, path)` using readable path labels; JSONL retains the exact
`prefix_cache_hit_tokens` and `prefix_reuse_path` fields (`root` or `checkpoint`). Reuse requires
matching KV, recurrent state, hidden state, selected-backend state and exact prefix identity.

Completed conversation endpoints serve direct continuations. A separate input checkpoint preserves
the stable boundary before a response that a later prompt may normalize or replace. With
`preserve_thinking=true`, that boundary precedes the response's generation prologue; with `false`,
it precedes the assistant turn whose closed reasoning may be omitted. The next request can therefore
recompute the changed suffix while retaining the preceding conversation. Capture follows these
semantic boundaries and shared-prefix hints.

Changing `preserve_thinking` or reasoning effort changes the rendered prompt where applicable;
already retained exact prefixes remain usable. An appended mid-conversation system message is an
ordinary suffix. Modifying, removing or moving a historical message changes the prefix and may
require an earlier checkpoint or a root prefill.

Speculative backends preserve protocol output shapes, stop behavior, and usage accounting. If a stop
truncates a multi-token MTP, DFlash or DFlash2 round, the Engine commits the exact accepted target prefix so
a following compatible turn can reuse it. Output-limit and context-capacity finishes map to
`length`/ `max_tokens`; ordinary model or string stops map to `stop`/ `end_turn`.

Function tools are rendered into the model prompt and generated calls are parsed into protocol
responses. NInfer does not execute tools or enforce tool-argument schemas through constrained decoding.

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.

### Several requests over the same new document

When requests that begin with the same text arrive together (sub-agents given one document, or several questions
about it), the first reads the shared part and the others wait for it, then read only what differs. This is
automatic with `--max-concurrency 2` or more, and the shared part may end anywhere, including inside a message. It applies when at
least 1,024 tokens beyond what is already cached are shared, and only while the first request is still reading them. Requests still
waiting in the queue are included.
The time spent waiting is in the request log's `source_wait_seconds`. Muse Glimmer 1.5 and the Qwen3.5-family models do this;
on the others, requests share only up to a planned boundary, such as the end of the system prompt. So do requests whose client makes
its own cache write decisions (OpenAI's `mode:"explicit"`, or a top-level Anthropic `cache_control`): NInfer writes nothing they did not
ask for.

### Reusing a long message when its end changes

A follow-up that adds a turn, or replaces a last message that has conversation before it, already
reuses that conversation. One long message sent again with a different ending (a document with a new question
under it, say) does not: nothing is saved inside the message, so all of it is read again. Shared
progress anchors save checkpoints inside it. They work for requests that finished as well as for
cancelled ones:

```bash
ninfer-serve models/qwen3_8_27b.ninfer --prefill-chunk 2048 \
  --progress-anchor-tokens 4096 --progress-anchors-shared
```

An 18,000-token message sent once, then sent again with one word changed:

| Where the word changed | Total time, anchors off | Total time, anchors every 4,096 | Tokens reused with anchors |
|---|---:|---:|---:|
| At the end | 7.1 s | **0.8 s** | 16,384 |
| 5,000 tokens before the end | 7.1 s | **2.5 s** | 12,288 |
| 10,000 tokens before the end | 7.1 s | 7.1 s | 0 |

(RTX 3090, Qwen3.8-27B, v0.27.0, `--kv-dtype int8 --prefill-cublas --prefill-chunk 2048
--max-context 32768 --max-concurrency 1 --host-context-mib 4096`, thinking off, a 3-token answer, one run each,
2026-12-22. The first send took 7.0-7.1 s with anchors and 7.1-7.3 s without.)

- **Only the end of the message is covered.** Each request keeps its two newest anchors, and an older
  one only if something has reused it. That is why the last row gains nothing.
- **Choosing N.** Make it a multiple of `--prefill-chunk`, at least as large as the distance from the
  end at which your edits happen, and smaller than the message: a message of N tokens or fewer gets no
  anchor. A smaller N reads less again after an edit near the end, but covers less of the message.
- **Checking that it works.** `usage.prompt_tokens_details.cached_tokens` in the Chat Completions response is the
  number of tokens reused.
- **What it costs.** Each anchor holds one State image and competes with other conversations'
  checkpoints for cache space, so with many conversations it may push some out. That case has not
  been measured. Anchors are off by default.
- **Greedy wording can change** when anchors are turned on or N changes, even with nothing cached,
  because prefill may be cut in different places. Keep the setting the same when comparing outputs.

Anchors work on Qwen3.5-family models only, the Qwen3.8-27B included.

### Lossy long-prompt prefill (experimental)

Off by default and **lossy**: when it runs, the model does not see part of the prompt.
`--lossy-prefill-min-tokens N` turns it on for a cold prompt (no cached conversation; at most a
shared checkpoint no deeper than the product prompt) whose part after the product prompt -- the leading
system/developer messages and the tool declarations -- has more than N tokens. The product prompt is
prefilled exactly; a scout pass then runs the layers below `--lossy-prefill-filter-layer` over the
rest and scores every token by the attention mass of the last query rows at that layer, whole blocks
are kept by score (plus the head, the recent tail, every added token such as role markers and
tool-call delimiters, and the role name after each turn start), and only the kept tokens are
prefilled, at their original RoPE positions. A follow-up turn that starts with the same original
prompt is rewritten onto the kept lineage, so it reuses that prefill. Text-only Qwen3.5 dense on one
device; startup refuses MoE and pipeline-split models. A prompt that declares tools where neither a
system message nor the end of the tool declarations can be found in the template's output always
prefills in full (the server warns once). When enabled, the scout's scratch is a
permanent VRAM reservation of about 2 KB per token of `--max-context` on the 27B. `--lossy-prefill-strategy
summary` is the alternative: a deterministic summary replaces the middle of a long conversation.

Recommended opt-in (the production launcher profile does not set it): `--lossy-prefill-min-tokens
30000` and the default selection, filter layer 7 (`--lossy-prefill-filter-layer`), keep 0.3
(`--lossy-prefill-keep`), block 64 (`--lossy-prefill-block`), recent 4096 and head 256 tokens,
64 query rows, pool window 33, skip 0.8. [Server options](#server-options) lists every knob.
`--lossy-prefill-scout-a4` (int4 scout GEMMs) stays opt-in: it failed its kept-block overlap gate
and does nothing on the `--prefill-cublas` route.

Measured 2026-10-25 (Qwen3.8-27B, one RTX 3090, `--kv-dtype rk4v4 --max-context 131072
--prefill-cublas --prefill-chunk 4096`): a 116,865-token cold prompt prefilled in 70.2 s without the
path and in **21.8 s** (0.31x; scout 5.9 s, main pass 13.5 s) at the defaults, keeping 35,073 tokens,
so the KV afterwards is about 30% of a full prefill's. Needle in a haystack stayed 22/22 at 32K, 64K
and 100K, and `Edit` calls replayed cold from long agent sessions found their `old_string` in 26 of
26 turns against 25 of 26 for the full prefill. The quality checks are small (one `Edit` turn is 3.8
points; the needle test saturates), and the summary strategy lost one `Edit` turn on the same set.
While the scout runs it is not layer-sliced: with `--prefill-layer-slices 8` a neighbour stream's
worst gap was 288 ms at filter layer 7 (422 ms during a full prefill) and grows with the layer
(1,097 ms at 23).

Watch it with `ninfer_lossy_prefill_total{outcome}`, `ninfer_lossy_prefill_scouted_tokens_total`,
`ninfer_lossy_prefill_kept_tokens_total` and `ninfer_lossy_prefill_alias_hits_total` (see
[metrics](#metrics)), and per request with `request_done.lossy_prefill` in the request log
(outcome, strategy, uncached and kept tokens, filter layer, scout and main milliseconds).

Design, acceptance gates, the full sweep and the deviations of the build are in
[docs/maintainer/lossy-long-prefill.md](maintainer/lossy-long-prefill.md).

### Relaxed drafting

`--relaxed-drafting [P]` (off by default) and the request key `relaxed_drafting` give up exact
speculative sampling for speed. **They change the output distribution.** With them off, speculative
decoding (MTP, DFlash, DFlash2, n-gram copies, and Qwen3.8-Flash-Next MTP) keeps a draft only as
the exact rejection rule allows, so the output has the model's own sampling distribution. With a
threshold `P`, a sampled request also keeps a draft whenever the target gives it probability `P` or
more under the request's final distribution (after the penalties, any token mask, `top_k`, `min_p`,
`top_p` and `temperature`), even where exact sampling would have drawn another token. At such a
row the output is the draft every time instead of a draw: that row is deterministic (the draft,
which need not be the top token when `P < 0.5`), its total-variation distance from the model's
distribution is `1 - p(draft)`, and every other row is unchanged. The
logits are unchanged, so a teacher-forced perplexity or KLD check cannot see this change.

What stays exact:

- greedy requests (`temperature: 0` or `--greedy`): nothing is drawn;
- constrained requests (`response_format` JSON or schema, `structured_outputs`, a required or named
  `tool_choice`): their grammar rows are never relaxed;
- every token inside a tool call (from `<tool_call>` to `</tool_call>`), so a tool's name and
  arguments are sampled exactly: a request whose committed text ends inside an open call is not
  relaxed, and no position at or after a drafted control token, think or tool tag (the tokenizer's
  added tokens) in a round is relaxed;
- `logit_bias`: nonzero values are refused on Chat Completions, so no biased request reaches it.

The server option sets the default threshold and turns the relaxed acceptance kernels on; with it
off (the default) only the exact kernels run and a request with `relaxed_drafting` above 0 fails
with 400 `relaxed_drafting_not_enabled`.
A request overrides the default with a number in `[0,1]`, `true` (0.5) or `false` (exact); other
values fail with 400 `invalid_relaxed_drafting`. `--relaxed-drafting 0` keeps requests exact unless
they ask. The startup refuses the option without `--spec`, and with a tokenizer whose added tokens
are not one contiguous id range or whose tool tags are not single added tokens.
`ninfer_spec_decode_relaxed_kept_tokens_total` counts the drafts it kept.

Basalt, which introduced the rule, measured on its own engine and model (an RTX 5090; the numbers
are context, not NInfer measurements, and nothing here has been measured on an RTX 3090): at
`P = 0.5` about +3 to +7% tokens per window for a total-variation cost of 0.02 to 0.04 per token,
at `P = 0.3` +6 to +12% for 0.04 to 0.07, at `P = 0.2` +7 to +15% for 0.05 to 0.09, roughly +1.5%
per 0.01 of total variation at every threshold; decode speed +3 to +20% at temperature 0.6 and 1.0;
no measurable loss on gsm8k and MMLU-Pro at 300 and 280 items, and tool calls with declared names
only. The cost is diversity, which those tasks do not measure.

Measured on an RTX 3090 (2026-11-11), `P = 0.5`, sampled chat prompts at temperature 0.7, through a
real `ninfer-serve` (so wall-clock decode speed, not just the acceptance-ratio effect):
- DFlash2, 6 draft tokens: B/A median +2.32%, 12 of 12 positive, range +0.10%..+2.77%; acceptance
  40.9% -> 43.1%.
- MTP, 3 draft tokens: B/A median +3.78%, 12 of 12 positive, range +3.59%..+4.08%; acceptance
  61.9% -> 65.1%.

Both are the expected direction and in the range Basalt's own RTX 5090 numbers above suggest for
this threshold; neither output-quality task (gsm8k/MMLU-Pro) was re-run on this card.

### Draft-head context rows

The Qwen3.8-27B and Qwen3.6-35B-A3B drafters (MTP, DFlash and DFlash2 with the optimized proposal
head that `--spec` loads) score only the head's 131,072 most frequent tokens, so a name or
identifier outside them can never be drafted, however often the request repeats it.
`--draft-context-rows N` (off by default; `N` up to 2048) keeps up to `N` token ids that the running
requests' prompts and committed outputs hold and the proposal head lacks, one set shared by every
lane, and scores them from the full output head beside the proposal head: MTP and DFlash take the
best of both, DFlash2's sixteen candidates may include them. Ids are noted as they enter a request
(its prompt at admission, its output tokens as they are committed, sampled or greedy) and leave with
the request; an id the proposal head already scores is never noted. Once `N` slots are taken, a new
id is dropped rather than queued: it takes a slot only when a request writes it again after one has
freed. **Drafts only**: verification decides every token, so the
output is unchanged (greedy and exact sampling alike); only acceptance, and the time the extra rows
take, change.

The rows are read from a Q8, Q6 or Q4 row-split output head (the stored head, `--lm-head-q6` or
`--lm-head-q4`); startup refuses the option with another head format, without `--spec`, and on
Qwen3.8-Flash-Next, which drafts with its full output head already. The row set is one shared by
every lane, so a lane's candidates can be widened by another lane's text; with more than one lane
(`--max-concurrency` above 1) that measurably changed greedy output under concurrent load even
though each lane's own sequential output stayed exact, so startup refuses the option above one lane
until that is root-caused. Measured on an RTX 3090 (2026-11-11), `N = 512`, the 27B with DFlash2,
greedy, one lane: output unchanged in every run as designed, B/A median +0.40%, 12 of 12 positive,
range +0.27%..+0.95%, acceptance 40.5% -> 40.8% -- a small, consistent gain in line with the modest
acceptance lift.

### Automatic host cache

The Host context budget (pinned memory for StateImages, KV pages and pause snapshots once they leave
the GPU) defaults to 8 GiB plus eight model StateImages, or the explicit `--host-context-mib`.
`--auto-host-cache` replaces that with one size taken from the machine, once, after the model has
loaded:

- The available memory is the smaller of the system's available memory (`MemAvailable` on Linux,
  available physical memory on Windows) and what remains under the container's cgroup limit, so a
  rented container is sized by its own limit rather than the host's RAM. Startup fails, naming the
  explicit option, if the platform reports neither.
- The machine is assumed to serve only this process, so everything but a fixed reserve is pinned:
  `--host-cache-reserve-mib` (default 3072) is left for what still grows after sizing: CUDA and
  cuBLAS host state, the tokenizer and server, request buffers and the Responses store (256 MiB by
  default). On the 27B that growth measured about 2 GiB after sizing, and two short requests added
  about 30 MB; the default adds margin for long prompts. Pinned pages cannot be reclaimed, and in a
  container exceeding the limit kills the process, so lower the reserve only after watching the
  process's memory under your own load.
- `--host-cache-max-mib` caps that budget. Without it, a machine with a lot of free memory pins
  nearly all of it, which is only safe if nothing else will want the memory later. On a rented GPU
  box the host's RAM is shared with other tenants: a 64 GB host with 29 GB in use by others left
  `MemAvailable` at about 52 GB, 49 GiB was pinned, and the engine was killed by the kernel's OOM
  killer when the neighbours grew (the container's own limit was never reached, so the reserve and
  the cgroup term could not help). Set the cap to what the workload actually uses of the Host
  context; `occupancy.host_context_bytes` in `GET /v1/load` shows how much of it is occupied.
- With vision enabled the reserve also covers the media caches, which grow after sizing and are
  bounded only by their options: `--media-cache-mib` and `--media-live-mib` (1 GiB and 2 GiB by
  default) are added to `--host-cache-reserve-mib`. Without that, a vision workload could outgrow the
  3 GiB margin, which was measured on text requests only.
- `--host-cache-percent N` is the "take half the RAM" setting: `--host-cache-percent 50` pins at most
  half of the machine's total memory (physical memory, or the container's cgroup limit when that is
  lower). It does not depend on what is free at startup, so two servers started together or a
  neighbour that was idle at launch do not change it. It only lowers the budget; the free memory less
  the reserve, and `--host-cache-max-mib`, still apply, and the smallest of the three wins.

The result is the same single shared budget an explicit `--host-context-mib` sets: StateImages, KV
and pause snapshots together never exceed it, it is pinned once at startup, and the cache reclaims
retained entries to stay inside it rather than growing. The resolved value is what the
`context cache |` startup line and the request log report. The option combines with
`--device-state-slots` but not with an explicit `--host-context-mib`.

The budget, automatic or explicit, is pinned in full on Windows as on Linux. Earlier builds clamped
it on Windows to half of the device memory left after the model and KV pool, less 1 GiB, because
WDDM once charged pinned host memory against the card; on current drivers pinning no longer tracks
free VRAM (measured on an RTX 3090, driver 616.64: 16 GiB pinned with 804 MiB of the card free), so
the clamp was removed and an 8 GiB budget really pins 8 GiB of RAM. The logged figures are the ones
pinned. On Linux the budget is private memory registered with CUDA, which the kernel's memory
compaction leaves alone; so are the large Vision buffers of `--vision-residency overlay` and the
`--hot-embedding-rows` table. If registration is refused, the server says so on stderr (`refused, using
cudaHostAlloc`) and pins the same amount the older way, as shared memory. The automatic sizing constants are conservative defaults chosen by reasoning, not measured
against hit rates on a live workload.

### Default output limit

A request that omits its output limit (`max_completion_tokens`/`max_tokens` on Chat Completions,
`max_output_tokens` on Responses, `max_tokens` on Messages) may generate up to the remaining context
(`--max-context` minus the prompt). `--default-max-tokens N` replaces that with a fixed cap, still
bounded by the remaining context. An explicit request limit always wins, and `--max-output-tokens N`
bounds every request, including ones that state a larger limit; the bound is not an error, the run
just ends with the length finish reasons below. The JSONL request record reports the budget actually
submitted as `requested_output_tokens`.

A run that exhausts the budget finishes with `finish_reason:"length"`, Responses `incomplete` with
reason `max_output_tokens`, or Anthropic `stop_reason:"max_tokens"`, or
`stop_reason:"model_context_window_exceeded"` when the budget was the remaining context.

An output limit does not reserve KV. A request acquires pages as it generates, so a client that
states a very large limit does not evict other sessions' retained contexts up front; when concurrent
growth exhausts the pool, the scheduler reclaims retained checkpoints first and then pauses a younger
request, as described above.
