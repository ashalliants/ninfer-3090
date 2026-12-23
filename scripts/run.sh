#!/usr/bin/env bash
# ------------------------------------------------------------------------------------------------
# Serve a model on one RTX 3090.
#
#   run.sh <model> [profile]
#
#   model             profiles
#   qwen38-27b        tuned (default), int8, c8   <- recommended
#   qwen38-27b-qad    tuned (default)      <- NVIDIA's NVFP4 QAD build of the same model: closer to
#                                             full precision, slower decode (V100-measured; preview here)
#   qwen36-35b-a3b    tuned (default)
#   qwen38-flash-next tuned (default)      <- Qwen3.8-Flash-Next from the IQ2_XS GGUF (preview)
#   qwen38-flash-next-iq3 tuned (default)  <- the same model from Unsloth's UD-IQ3_XXS GGUF (preview)
#   qwen4-35b-a3b     tuned (default)      <- Qwen4-35B-A3B from Unsloth's Q8_0 GGUF. Measured on a Tesla
#                                             V100 32 GB only (serve it with run-v100.sh); not run on the
#                                             RTX 3090
#   glimmer15         tuned (default)      <- Meta's Muse Glimmer 1.5 30B from its INT4 QAT weights: one
#                                             request (NINFER_CONCURRENCY=N: N), text only, DFlash2
#                                             (NINFER_SPEC=none: longest context)
#   nemochonk         tuned (default)      <- Mistral 5 NemoChonk-Nano-95B-A7B from the official MXFP4
#                                             weights (preview): four requests at once, text only, no
#                                             speculation; routed experts in VRAM and pinned RAM, the
#                                             rest read from the artifact (keep it on NVMe)
#
# `tuned` is the recommended profile: rk4v4 KV, speculation plus the draft head, the memory flags,
# vision in overlay residency, and an 8 GiB pinned Host context budget for the cache. `int8` and
# `c8` are the older reference profiles for the 27B -- one user at 64K of INT8 KV (the quality
# default), and eight lanes at 8K -- with every serving flag fixed.
#
# QWEN3.8-FLASH-NEXT: one request at a time (NINFER_CONCURRENCY=N: N, up to 8), 32,768 tokens of context,
# INT8 KV, prefix reuse from a 4 GiB Host cache (a conversation's next turn prefills only what is
# new; NINFER_PREFIX_CACHE=off turns it off, NINFER_HOST_CONTEXT_MIB sizes it,
# NINFER_CONTEXT_NVME_MIB adds a disk tier, NINFER_CONTEXT_STORE keeps it across restarts). MTP
# speculation (up to 3 drafts) is on when the model is qwen4exp-iq2xs-mtp.ninfer or
# qwen4exp-iq2xs-mtp-vision.ninfer, preferred in that order (vision first) when they sit beside the
# plain qwen4exp-iq2xs.ninfer; NINFER_SPEC=none turns it off. Images are accepted with a -vision
# model (NINFER_VISION=off: text only). It pins all 33 GiB of routed experts in host RAM and caches
# the most-used ones in VRAM; startup refuses, saying how much is missing, when the box cannot keep
# 2 GiB free beside them. The expert cache's state is saved beside the model, so the second start is
# warm. NINFER_CONTEXT overrides the context.
#
# This Vast container's RLIMIT_MEMLOCK is often capped near zero by the host, well below what
# Flash-Next needs to pin -- startup then refuses with "the memory-lock limit is ... GiB". Raise
# it (ulimit -l unlimited, or a service's LimitMEMLOCK=infinity) if you can; where you cannot (a
# rented container that caps it), NINFER_ALLOW_UNLOCKED_HOST_MEMORY=on passes
# --allow-unlocked-host-memory, which continues anyway and still fails loudly if the pin itself
# fails for a real reason. Windows does not need this: its WDDM page-lock cap is advisory already.
#
# The 29 GB n-gram volume (<model>.ngram) is read on every prompt, so keep it on the fastest drive:
# with the model on a SATA SSD, a copy of only the volume on NVMe prefills 1.1-1.4x faster. Point
# NINFER_NGRAM_VOLUME at that copy (the 40 GB model can stay where it is):
#
#   NINFER_NGRAM_VOLUME=/mnt/nvme/qwen4exp/qwen4exp-iq2xs.ninfer.ngram ./run.sh qwen38-flash-next
#
# One copy serves both the plain and the -mtp artifact when the -mtp one was converted with
# --ngram-reuse, as docs/weight-conversion.md shows; the server refuses a volume from another
# conversion. NINFER_NGRAM_VOLUME is refused for any other model, rather than silently ignored.
#
# QWEN4-35B-A3B: the same engine path as Flash-Next (qwen4exp), with the flags the V100 router serves it
# with (profiles/qwen4-35b-a3b-tuned.json plus the block below): one request at a time, a 1,048,576-token
# context in INT8 KV, RadixArk's DFlash2 drafter beside MTP when download-model.sh fetched it
# (qwen4-35b-a3b-dflash2/ beside the model, or NINFER_DFLASH2_DIR; up to 7 drafts, else 2 of MTP's, fixed in the engine;
# NINFER_SPEC=mtp for MTP alone; with DFlash2, n-gram copies of text the request already holds unless NINFER_NGRAM=off),
# MTP with up to 3 drafts without it (NINFER_DRAFT_TOKENS; 3 since Qwen's 2026-12-07 MTP weights), staged drafts and CPU-computed
# verification misses, images (NINFER_VISION=off: text only), the reasoning-loop guard at conclude
# (NINFER_REASONING_LOOP), a 4,096-token default thinking budget and sampling at temperature 1.0, top-p
# 0.95, top-k 20 (NINFER_DEFAULT_THINKING_BUDGET, NINFER_TEMPERATURE, NINFER_TOP_P, NINFER_TOP_K). Its
# n-gram volume is qwen4_35b_a3b_q8_0.ngram, passed with --ngram-volume from beside the model unless
# NINFER_NGRAM_VOLUME names another copy. It pins about 32 GiB of experts in host RAM
# (NINFER_ALLOW_UNLOCKED_HOST_MEMORY as for Flash-Next).
#
# Every measurement behind these defaults, the memory model, and the reasoning for each flag are
# in docs/maintainer/launcher-profiles.md. What follows is what you need to run it.
#
# PROFILE FILES. Each profile's fixed flags are a `ninfer-serve --config` file under profiles/
# (profiles/<model>-<profile>[-<spec>].json), shared with run.bat, so Linux and Windows serve the
# same flag set. What stays here is what differs between the two or is decided at start: the
# context, KV pool and lanes of the `tuned` profiles, n-gram copies, vision, the Host context
# budget, the sampling guard, the context fit and the host retry. An environment override is passed
# after --config, where it wins over the file.
#
# QWEN3.8-27B, `tuned`: two flag sets, each measured (docs/performance.md, "Recommended
# configurations"), chosen with NINFER_SPEC. The default is the fast one.
#
#   NINFER_SPEC=dflash2 (default): fastest at one stream, the full 262,144-token context headless
#     (profiles/qwen38-27b-tuned-dflash2.json, plus --ngram-draft-tokens 15 and vision)
#
#   NINFER_SPEC=mtp: the full context, two lanes sharing it, still fast
#     (profiles/qwen38-27b-tuned-mtp.json, plus vision)
#
#   MTP accepts NINFER_DRAFT_TOKENS up to 15. Three suits chat and prose; for coding work that
#   returns edited files, 11-15 decodes up to 1.85x faster (docs/performance.md has the table).
#
# rk4v4 KV (Lloyd-Max 4-bit keys) is 31% smaller than rk8v4 at the same decode speed, for +0.10%
# perplexity over it. Measured beside a desktop on an RTX 3090 (2026-09-24), the DFlash2 set starts
# at up to 180,224 tokens and needs about 1.45 GB more for 262,144 -- roughly what a headless card
# gets back -- so the full context below is the headless extrapolation, and the server fits a card
# that falls short (IF THE CARD IS BUSY). The mtp set starts at 262,144 with two lanes even beside a
# desktop.
# `none` is the mtp set without speculation.
#
# Every qwen38-27b profile but `none` (not qwen38-27b-qad: its embedding is Q8) keeps only the token embedding's first 8,192 rows in VRAM (hot-embedding-rows in
# the profile file): the rest of the table is read from pinned RAM, with the same output bit for bit
# and no measured speed change, and the 622 MiB freed goes to the KV cache. NINFER_HOT_EMBEDDING_ROWS=0
# keeps the whole table in VRAM; NINFER_EMBEDDING_Q4/Q6 turn it off (the server refuses the pair).
#
# SHARED POOL. NINFER_SPEC=mtp with NINFER_CONCURRENCY=3 or more caps each request at 131,072 tokens
# and sizes the lanes' shared KV pool to the card (--kv-capacity auto --device-state-slots 0), so
# several long agent sessions run at once instead of queueing behind a pool of one context. One and
# two lanes keep the pool of one context.
# The qwen3_8_27b.ninfer that download-model.sh fetches is the DFlash2 bundle and carries the MTP
# weights too, so one file serves both.
#
# IF THE CARD IS BUSY. A desktop (or another job) holding VRAM can leave too little for the default
# context. The `tuned` profiles' context is therefore a ceiling: the server is started with
# --fit-context 32768 and, when the profile's context does not fit the GPU memory free at startup
# with a 256 MiB safety margin, it starts at the largest context that does (a multiple of 1,024
# tokens, at least 32,768) and prints one line saying so. If not even 32,768 tokens fit, it stops
# and says how much memory is missing. Separately, if pinning the Host context budget fails (a
# machine short of RAM), the launcher retries with half the budget, down to none. Values the
# caller sets are honoured as given and fail loudly: an explicit NINFER_CONTEXT or
# NINFER_KV_CAPACITY turns the fit off, an explicit NINFER_HOST_CONTEXT_MIB (or
# NINFER_AUTO_HOST_CACHE=on) the host retry, and NINFER_FALLBACK=off turns both off.
#
# OVERRIDES, from the environment. All profiles: NINFER_MODEL (artifact path), NINFER_MODEL_DIR,
# NINFER_SERVER, NINFER_HOST, NINFER_PORT, NINFER_ALLOWED_HOST (more names the server answers to
# without a key, e.g. "gpubox.lan,ninfer.example", comma- or space-separated; each becomes
# --allowed-host), NINFER_CHAT_TEMPLATE (path to a local Jinja file, passed
# straight to --chat-template; overrides the artifact's built-in template). `tuned` also:
# NINFER_CONTEXT, NINFER_CONCURRENCY,
# NINFER_KV_CAPACITY, NINFER_KV_DTYPE, NINFER_SPEC, NINFER_DRAFT_TOKENS, NINFER_PREFILL_CHUNK,
# NINFER_NGRAM (on|off; n-gram copy drafting, on with DFlash2 at one or two lanes), NINFER_VISION (on|off), NINFER_VISION_RESIDENCY, NINFER_HOST_CONTEXT_MIB (8192), NINFER_MIN_P (0.03) and
# NINFER_PRESENCE_PENALTY (0.5), the loop guard ("default" keeps the registered preset). On
# qwen38-flash-next those two are passed only when set, and NINFER_REASONING_LOOP (below) applies too.
#
# SERVING KNOBS, `tuned` only. Each is passed to ninfer-serve only when set, so leaving them all
# unset keeps the profile exactly as measured; `ninfer-serve --help` says what each one does.
#   NINFER_AUTO_HOST_CACHE=on           --auto-host-cache              size the Host context budget from free
#                                                                      RAM instead of NINFER_HOST_CONTEXT_MIB
#     NINFER_HOST_CACHE_PERCENT         --host-cache-percent N         share of free RAM to use (1-100)
#     NINFER_HOST_CACHE_RESERVE_MIB     --host-cache-reserve-mib N     RAM to always leave free
#     NINFER_HOST_CACHE_MAX_MIB         --host-cache-max-mib N         hard cap on pinned RAM
#   NINFER_MAX_OUTPUT_TOKENS            --max-output-tokens N          cap every request's output budget
#   NINFER_MLP_A8_DECODE=on             --mlp-a8-decode                INT8-activation MLP decode
#   NINFER_NUMERIC_TRIPWIRE=on          --numeric-tripwire             debug: log the first NaN/Inf/overflow
#                                                                      a decode round produces (off = free)
#   NINFER_REASONING_LOOP=stop|conclude --reasoning-loop MODE          end (stop) or close the thinking
#                                                                      (conclude) when it keeps repeating
#                                                                      whole passages; off (the default)
#                                                                      leaves thinking unguarded
#   NINFER_CONTEXT_STORE               --context-store DIR            keep the context cache across restarts
#                                                                      and crashes (dflash2, mtp, none)
#     NINFER_CONTEXT_STORE_MAX_GIB      --context-store-max-gib N      disk budget for the store
#
# EVERY OTHER ninfer-serve FLAG, all profiles. A flag with no launcher variable of its own is read
# from NINFER_<FLAG>: the flag name upper-cased, dashes to underscores (--prefill-stall-budget-ms is
# NINFER_PREFILL_STALL_BUDGET_MS). Each is passed only when set, so unset keeps the profile as
# measured; `ninfer-serve --help` says what each one does. A flag the profile itself sets
# (--max-concurrency, --kv-capacity, --gdn-state-fp16, ...) has its own variable above or none.
# A variable here is appended after the profile's own arguments, so it wins over a value the profile
# sets (the c8 profile's --device-state-slots).
#   value:  DEVICE_STATE_SLOTS API_KEY MODEL_ID LOG_LEVEL LOG_STATS_INTERVAL_MS REQUEST_LOG_JSONL DEVICE
#           DEFAULT_MAX_TOKENS DEFAULT_THINKING_BUDGET REASONING_EFFORT
#           TEMPERATURE TOP_P TOP_K FREQUENCY_PENALTY SEED NGRAM_MIN_MATCH
#           MAX_REQUEST_MIB MEDIA_CACHE_MIB MEDIA_LIVE_MIB MEDIA_PREPROCESS_THREADS VISION_MAX_MERGED
#           RESPONSE_STORE_MAX_RECORDS RESPONSE_STORE_MAX_MIB CONTEXT_COST_PRESETS
#           PREFILL_STALL_BUDGET_MS YIELD_LONG_PREFILL_MS PREFILL_DECODE_SHARE PREFILL_LAYER_SLICES
#           PROGRESS_ANCHOR_TOKENS SLEEP_IDLE_SECONDS SUSPEND_SNAPSHOT SUSPEND_WEIGHTS
#           CONTEXT_STORE_TTL_HOURS CONTEXT_STORE_IDLE_SECONDS CONTEXT_STORE_RESTORE_SECONDS
#           CONTEXT_STORE_FLUSH_SECONDS CONTEXT_STORE_PEER_POLL_MS CONTEXT_STORE_S3_ENDPOINT
#           CONTEXT_STORE_S3_BUCKET CONTEXT_STORE_S3_PREFIX CONTEXT_STORE_S3_REGION
#           CONTEXT_STORE_S3_UPLOAD_DELAY_SECONDS PREFILL_ORDER HOST_PAUSE_RESERVE_MIB
#           LOSSY_PREFILL_MIN_TOKENS (experimental; the model does not see part of a long cold
#           prompt) and its tuning: LOSSY_PREFILL_KEEP _FILTER_LAYER _BLOCK _RECENT _HEAD
#           _QUERY_ROWS _POOL_WINDOW _SKIP _STRATEGY _SUMMARY_MAX_TOKENS
#           and for Qwen3.8-Flash-Next: DEVICES STAGE_LAYERS EXPERT_STATE VRAM_HEADROOM_MIB
#           RAM_HEADROOM_MIB EXPERT_CACHE_MIB CONTEXT_NVME_DIR
#   on|off: CORS GREEDY NO_THINKING PRESERVE_THINKING TOLERANT_TOOL_CALLS NO_CUDA_GRAPH
#           NO_PREFIX_REUSE NO_PREFILL_A8 NO_PREFILL_CUBLAS NO_PREFILL_CUBLAS_PROJECTIONS CONTEXT_STORE_COMPRESS
#           NO_EXIT_ON_ENGINE_FAILURE ADMISSION_FIT_CHECK PROGRESS_ANCHORS_SHARED MODEL_SUSPEND
#           NO_AUTO_RESUME LM_HEAD_Q4 LM_HEAD_Q6 EMBEDDING_Q4 EMBEDDING_Q6 NO_EXPERT_STATE
#           LOSSY_PREFILL_SCOUT_A4 REQUEST_LOG_LOSSY_DETAIL MTP_STAGED_DRAFTS NO_MTP_CONSTRAINED
# NINFER_GRAFT (NAME=PATH;NAME=PATH, each --graft: prompt grafts and GGUF control vectors) and
# NINFER_DEFAULT_GRAFT (--default-graft, NAME or NAME+NAME).
# NINFER_LORA (NAME=PATH;NAME=PATH, each --lora) and NINFER_DEFAULT_LORA (--default-lora).
# Not here: the repeatable --context-store-peer, router mode (--models-*), and
# --allow-unlocked-host-memory (NINFER_ALLOW_UNLOCKED_HOST_MEMORY, Flash-Next and Qwen4-35B-A3B, above). The S3
# store reads its credentials from the environment (NINFER_S3_ACCESS_KEY_ID,
# NINFER_S3_SECRET_ACCESS_KEY), never from a flag.
#
# Each spec's defaults (context, lanes, chunk) are the ones that fit a headless card; beside a
# desktop the server fits the context to what is free (see IF THE CARD IS BUSY above).
# ------------------------------------------------------------------------------------------------
set -euo pipefail

usage() {
  printf 'usage: %s <model> [profile]\n' "${0##*/}"
  printf '  qwen38-27b       tuned (default), int8, c8   (recommended)\n'
  printf '  qwen38-27b-qad   tuned (default)      (NVIDIA NVFP4 QAD: higher accuracy, slower; preview)\n'
  printf '  qwen36-35b-a3b   tuned (default)\n'
  printf '  qwen38-flash-next tuned (default)      (preview)\n'
  printf '  qwen38-flash-next-iq3 tuned (default)   (preview, Unsloth UD-IQ3_XXS)\n'
  printf '  qwen4-35b-a3b    tuned (default)      (Tesla V100 only: serve it with run-v100.sh)\n'
  printf '  glimmer15        tuned (default)      (Muse Glimmer 1.5 30B: text only; NINFER_CONCURRENCY=1-8 for that many requests)\n'
  printf '  glimmer15-uncensored tuned (default)   (the same model with an adapter that removes most refusals)\n'
  printf '  nemochonk        tuned (default)      (Mistral 5 NemoChonk-Nano-95B-A7B, preview: four requests at once, text only)\n'
}

model_key="${1:-}"
profile="${2:-tuned}"
case "$model_key" in
  -h|--help) usage; exit 0 ;;
  qwen38-27b)        artifact='qwen3_8_27b.ninfer';     title='Qwen3.8-27B' ;;
  qwen38-27b-qad)    artifact='qwen3_8_27b_nvfp4_qad.ninfer'; title='Qwen3.8-27B (NVIDIA NVFP4 QAD)' ;;
  qwen36-35b-a3b)     artifact='qwen3_6_35b_a3b.ninfer'; title='Qwen3.6-35B-A3B' ;;
  qwen38-flash-next)  artifact='qwen4exp-iq2xs.ninfer';  title='Qwen3.8-Flash-Next (IQ2_XS)' ;;
  qwen38-flash-next-iq3) artifact='qwen4exp-ud-iq3xxs-mtp-vision.ninfer'; title='Qwen3.8-Flash-Next (Unsloth UD-IQ3_XXS)' ;;
  qwen4-35b-a3b)      artifact='qwen4_35b_a3b_q8_0_vision.ninfer'; title='Qwen4-35B-A3B (Q8_0)' ;;
  glimmer15)          artifact='glimmer15.ninfer';       title='Muse Glimmer 1.5 30B' ;;
  glimmer15-uncensored) artifact='glimmer15.ninfer';     title='Muse Glimmer 1.5 30B, uncensored' ;;
  nemochonk)          artifact='nemochonk-mxfp4.ninfer'; title='NemoChonk-Nano-95B-A7B (Mistral 5 Nano)' ;;
  '') usage >&2; exit 2 ;;
  *) printf 'Unknown model: %s\n' "$model_key" >&2; usage >&2; exit 2 ;;
esac
# NINFER_NGRAM_VOLUME only means anything for the qwen4exp models' n-gram volume (Flash-Next and
# Qwen4-35B-A3B): refuse rather than silently ignore it elsewhere. Every other once-Flash-Next-only override (devices, stage layers,
# expert state and headroom, the NVMe tier directory) is now a plain passthrough flag below, since
# the server itself decides whether a flag applies to the model it loaded.
if [[ -n "${NINFER_NGRAM_VOLUME:-}" && "$model_key" != 'qwen38-flash-next' && "$model_key" != 'qwen38-flash-next-iq3' &&
      "$model_key" != 'qwen4-35b-a3b' ]]; then
  printf 'NINFER_NGRAM_VOLUME is for the qwen38-flash-next models and qwen4-35b-a3b only; clear it to serve %s\n' "$model_key" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/.." && pwd)"
# The profile files sit beside this launcher in both layouts: scripts/profiles/ in a checkout, and
# profiles/ at the root of the release archive.
profiles_dir="$script_dir/profiles"
# Two layouts reach this script: a checkout, where the artifacts sit in the repository's own
# models/ directory beside build-linux/, and an unpacked release archive, where the launcher
# sits next to ninfer-serve and models/. Probe for the checkout first, then the archive -- the
# same order the server lookup below uses.
#
# An explicit NINFER_MODEL_DIR is taken verbatim and never probed. Falling back past a
# directory the caller named turns their typo into a 'Missing model' error about a path they
# never mentioned, which is worse than failing on the one they did.
if [[ -n "${NINFER_MODEL_DIR:-}" ]]; then
  model_dir="$NINFER_MODEL_DIR"
else
  # Test for the artifact, not merely for a models/ directory. An archive unpacked below a
  # directory that happens to have its own models/ would otherwise stop at the parent and
  # never look beside the launcher, failing while its own artifact sits right there.
  model_dir="$root/models"
  [[ -f "$model_dir/$artifact" ]] || model_dir="$script_dir/models"
fi
MODEL="${NINFER_MODEL:-$model_dir/$artifact}"
HOST="${NINFER_HOST:-127.0.0.1}"
PORT="${NINFER_PORT:-8080}"

server="${NINFER_SERVER:-$root/build-linux/apps/ninfer-serve}"
# Same two layouts as the artifact lookup above: build tree in a checkout, then the archive
# root, where this launcher sits beside the binary.
[[ -x "$server" ]] || server="$script_dir/ninfer-serve"

# use_profile <name>: serve profiles/<name>.json, the profile's fixed flags (--config).
use_profile() {
  profile_file="$profiles_dir/$1.json"
  [[ -f "$profile_file" ]] && return 0
  printf 'Missing launcher profile: %s\n' "$profile_file" >&2
  exit 1
}
# profile_value <key>: the value the profile file gives <key>, or nothing, for the banner. Every
# file under profiles/ holds one "key": value pair per line, which scripts/check-linux-scripts.sh
# checks along with the banner this builds.
profile_value() {
  sed -n "s/^[[:space:]]*\"$1\":[[:space:]]*\"\{0,1\}\([^\",[:space:]]*\).*/\1/p" "$profile_file"
}
# tuned_overrides: the environment's overrides of a `tuned` profile file's values, passed after
# --config so they win over it. A draft count means nothing without speculation.
tuned_overrides() {
  [[ -z "${NINFER_KV_DTYPE:-}" ]] || profile_args+=(--kv-dtype "$NINFER_KV_DTYPE")
  [[ "$SPEC" == 'none' || -z "${NINFER_DRAFT_TOKENS:-}" ]] || profile_args+=(--draft-tokens "$NINFER_DRAFT_TOKENS")
  [[ -z "${NINFER_PREFILL_CHUNK:-}" ]] || profile_args+=(--prefill-chunk "$NINFER_PREFILL_CHUNK")
}

# Reasoning-loop guard (--reasoning-loop): off unless asked for, on every model's tuned profile. It
# has never fired on the 27B in the measurements behind it (#217: 21 requests, including one written
# to make the model loop), and its thresholds come from other models, so turning it on by default
# would trade an unmeasured false-positive risk for no observed benefit. `off` is the server's own
# default and passes nothing.
reasoning_loop_guard() {
  loop_note=''
  case "${NINFER_REASONING_LOOP:-}" in
    '') ;;
    off) loop_note='Reasoning-loop guard: off  (NINFER_REASONING_LOOP)' ;;
    stop)
      profile_args+=(--reasoning-loop stop)
      loop_note='Reasoning-loop guard: stop - a reply whose thinking keeps repeating itself ends early  (NINFER_REASONING_LOOP)' ;;
    conclude)
      profile_args+=(--reasoning-loop conclude)
      loop_note='Reasoning-loop guard: conclude - thinking that keeps repeating itself is closed and the model answers  (NINFER_REASONING_LOOP)' ;;
    *) printf 'NINFER_REASONING_LOOP must be off, stop or conclude, got %s\n' "$NINFER_REASONING_LOOP" >&2; exit 2 ;;
  esac
}

# The profile fixes the whole serving shape. `label` is the banner; `profile_file` is the profile
# file and `profile_args` everything after it on the command line.
label=''
profile_file=''
profile_args=()
loop_note=''
fn_sampling_note=''
case "$model_key/$profile" in
  qwen38-27b/tuned)
    # The speculative backend fixes everything that has to move with it, so each has its own file:
    # the prefill chunk (the cuBLAS route's workspace scales with it) and the draft count there,
    # the context and lanes that fit here (Windows fits less of the DFlash2 context beside a
    # desktop). The artifact stores the embedding as Q4 and the head as Q6, so no load-time
    # transcode is passed.
    SPEC="${NINFER_SPEC:-dflash2}"
    case "$SPEC" in
      dflash2) default_context=262144; default_concurrency=1 ;;
      mtp|none) default_context=262144; default_concurrency=2 ;;
      *) printf 'NINFER_SPEC must be dflash2, mtp or none, got %s\n' "$SPEC" >&2; exit 2 ;;
    esac
    use_profile "qwen38-27b-tuned-$SPEC"
    DRAFT_TOKENS="${NINFER_DRAFT_TOKENS:-$(profile_value draft-tokens)}"
    case "$SPEC" in
      dflash2) spec_label="DFlash2 K=$DRAFT_TOKENS + draft head" ;;
      mtp) spec_label="MTP$DRAFT_TOKENS + draft head, two lanes" ;;
      none) spec_label='no speculation' ;;
    esac
    spec_args=()
    CONCURRENCY="${NINFER_CONCURRENCY:-$default_concurrency}"
    # SHARED POOL: MTP at three or more lanes serves several long sessions at once. A pool of one
    # context (the default below) runs only as many of them as fit it, so here each request is
    # capped at 131,072 tokens and the pool is sized to the card (--kv-capacity auto, with no device
    # state slots beyond the active ones): four agent sessions of 75-84K tokens all ran at once
    # (docs/performance.md, "Shared KV pool"). NINFER_CONTEXT sets the per-request cap,
    # NINFER_KV_CAPACITY a fixed pool, NINFER_DEVICE_STATE_SLOTS the slots.
    shared_pool=0
    if [[ "$SPEC" == 'mtp' && "$CONCURRENCY" =~ ^[0-9]+$ ]] && (( CONCURRENCY >= 3 )); then
      shared_pool=1
      default_context=131072
    fi
    CONTEXT="${NINFER_CONTEXT:-$default_context}"
    if (( shared_pool )); then
      KV_CAPACITY="${NINFER_KV_CAPACITY:-auto}"
    else
      KV_CAPACITY="${NINFER_KV_CAPACITY:-$CONTEXT}"
    fi
    KV_DTYPE="${NINFER_KV_DTYPE:-$(profile_value kv-dtype)}"
    PREFILL_CHUNK="${NINFER_PREFILL_CHUNK:-$(profile_value prefill-chunk)}"
    # N-gram copy drafting rides on DFlash2 and is on at one and two lanes: +42% decode at one lane on
    # agent traffic that writes back files it has read, +15% batch throughput at two, where a lane
    # without a copy is widened only as far as its own balance allows (about 3% of its round time).
    # Three or more lanes never copy, so it stays off there unless NINFER_NGRAM=on.
    default_ngram=off
    if [[ "$SPEC" == 'dflash2' && ( "$CONCURRENCY" == '1' || "$CONCURRENCY" == '2' ) ]]; then
      default_ngram=on
    fi
    NGRAM="${NINFER_NGRAM:-$default_ngram}"
    case "$NGRAM" in
      on)
        [[ "$SPEC" == 'dflash2' ]] || { printf 'NINFER_NGRAM=on needs NINFER_SPEC=dflash2\n' >&2; exit 2; }
        spec_args+=(--ngram-draft-tokens 15)
        spec_label="$spec_label + n-gram copies" ;;
      off) ;;
      *) printf 'NINFER_NGRAM must be on or off, got %s\n' "$NGRAM" >&2; exit 2 ;;
    esac
    profile_args=(
      --max-concurrency "$CONCURRENCY" --max-context "$CONTEXT" --kv-capacity "$KV_CAPACITY"
      ${spec_args[@]+"${spec_args[@]}"}
    )
    if (( shared_pool )); then
      profile_args+=(--device-state-slots 0)
      spec_label="MTP$DRAFT_TOKENS + draft head"
    fi
    tuned_overrides
    label="C$CONCURRENCY  |  context $CONTEXT  |  KV pool $KV_CAPACITY  |  $KV_DTYPE  |  $spec_label"
    if (( shared_pool )) && [[ "$KV_CAPACITY" == 'auto' ]]; then
      label="C$CONCURRENCY  |  context $CONTEXT per request  |  KV pool sized to the card  |  $KV_DTYPE  |  $spec_label"
    fi
    prefill_note="Prefill: cuBLAS route, chunk $PREFILL_CHUNK"
    if [[ "$SPEC" == 'dflash2' ]]; then
      hint="Need a second lane?  NINFER_SPEC=mtp ${0##*/} $model_key  (slower decode)"
    fi ;;

  qwen38-27b-qad/tuned)
    # NVIDIA's quantization-aware-distilled NVFP4/FP8 weights: closer to BF16 than the Q4/Q5 mix, and
    # slower to decode. MTP3 is the default. Since revision 2026-11-27 the artifact also carries the
    # Q4/Q5 build's DFlash2 drafter (NINFER_SPEC=dflash2): faster on code and JSON, slower on prose
    # (docs/tesla-v100.md). Overlay vision borrows its encode window from the speculative weights,
    # so speculation stays on (NINFER_SPEC=none would need NINFER_VISION_RESIDENCY=resident).
    # Measured on the Tesla V100 only; not yet on the RTX 3090.
    SPEC="${NINFER_SPEC:-mtp}"
    case "$SPEC" in
      mtp|dflash2) ;;
      *) printf 'NINFER_SPEC must be mtp or dflash2 for qwen38-27b-qad, got %s\n' "$SPEC" >&2; exit 2 ;;
    esac
    use_profile "qwen38-27b-qad-tuned-$SPEC"
    DRAFT_TOKENS="${NINFER_DRAFT_TOKENS:-$(profile_value draft-tokens)}"
    CONTEXT="${NINFER_CONTEXT:-262144}"
    CONCURRENCY="${NINFER_CONCURRENCY:-2}"
    KV_CAPACITY="${NINFER_KV_CAPACITY:-$CONTEXT}"
    KV_DTYPE="${NINFER_KV_DTYPE:-$(profile_value kv-dtype)}"
    PREFILL_CHUNK="${NINFER_PREFILL_CHUNK:-$(profile_value prefill-chunk)}"
    spec_args=()
    case "$SPEC" in
      mtp) spec_label="MTP$DRAFT_TOKENS + draft head, two lanes" ;;
      dflash2) spec_label="DFlash2 K=$DRAFT_TOKENS + draft head" ;;
    esac
    # N-gram copies ride on DFlash2, on at one and two lanes as for qwen38-27b.
    default_ngram=off
    if [[ "$SPEC" == 'dflash2' && ( "$CONCURRENCY" == '1' || "$CONCURRENCY" == '2' ) ]]; then
      default_ngram=on
    fi
    case "${NINFER_NGRAM:-$default_ngram}" in
      on)
        [[ "$SPEC" == 'dflash2' ]] || { printf 'NINFER_NGRAM=on needs NINFER_SPEC=dflash2\n' >&2; exit 2; }
        spec_args+=(--ngram-draft-tokens 15)
        spec_label="$spec_label + n-gram copies" ;;
      off) ;;
      *) printf 'NINFER_NGRAM must be on or off, got %s\n' "$NINFER_NGRAM" >&2; exit 2 ;;
    esac
    profile_args=(
      --max-concurrency "$CONCURRENCY" --max-context "$CONTEXT" --kv-capacity "$KV_CAPACITY"
      ${spec_args[@]+"${spec_args[@]}"}
    )
    tuned_overrides
    label="C$CONCURRENCY  |  context $CONTEXT  |  KV pool $KV_CAPACITY  |  $KV_DTYPE  |  $spec_label"
    prefill_note="Prefill: cuBLAS route, chunk $PREFILL_CHUNK" ;;

  qwen36-35b-a3b/tuned)
    SPEC="${NINFER_SPEC:-mtp}"
    case "$SPEC" in
      mtp|none) ;;
      *) printf 'NINFER_SPEC must be mtp or none, got %s\n' "$SPEC" >&2; exit 2 ;;
    esac
    # DFlash2 is 27B-only and n-gram copy rounds ride on it, so refuse rather than ignore the flag.
    case "${NINFER_NGRAM:-off}" in
      off) ;;
      on) printf 'NINFER_NGRAM=on needs NINFER_SPEC=dflash2, which only qwen38-27b has\n' >&2; exit 2 ;;
      *) printf 'NINFER_NGRAM must be on or off, got %s\n' "$NINFER_NGRAM" >&2; exit 2 ;;
    esac
    use_profile "qwen36-35b-a3b-tuned-$SPEC"
    DRAFT_TOKENS="${NINFER_DRAFT_TOKENS:-$(profile_value draft-tokens)}"
    case "$SPEC" in
      mtp) spec_label="MTP$DRAFT_TOKENS + draft head" ;;
      none) spec_label='no speculation' ;;
    esac
    # rk4v4 fits three lanes at the full context even beside a desktop (2026-09-24; four fall 48 MB
    # short there, so a headless card may take NINFER_CONCURRENCY=4). Lanes share the one
    # --kv-capacity pool: any request may use all of it, but not every lane at once.
    CONTEXT="${NINFER_CONTEXT:-262144}"
    CONCURRENCY="${NINFER_CONCURRENCY:-3}"
    KV_CAPACITY="${NINFER_KV_CAPACITY:-$CONTEXT}"
    KV_DTYPE="${NINFER_KV_DTYPE:-$(profile_value kv-dtype)}"
    # cuBLAS prefill at chunk 4096 (the profile file): 8,848 tok/s on a 4K prompt against 5,470 at
    # the old default-route chunk 512 (2026-10-02), for about 240 MiB more workspace.
    PREFILL_CHUNK="${NINFER_PREFILL_CHUNK:-$(profile_value prefill-chunk)}"
    profile_args=(
      --max-concurrency "$CONCURRENCY" --max-context "$CONTEXT" --kv-capacity "$KV_CAPACITY"
    )
    tuned_overrides
    label="C$CONCURRENCY  |  context $CONTEXT  |  KV pool $KV_CAPACITY  |  $KV_DTYPE  |  $spec_label" ;;

  qwen38-flash-next/tuned|qwen38-flash-next-iq3/tuned)
    # The serving shape this release supports: INT8 KV and one lane, or two (NINFER_CONCURRENCY=2:
    # two requests decode in the same rounds; docs/maintainer/flash-next-plan.md has the
    # measurements). No step-down ladder here (its refusals are another model's); a refusal below
    # says what to change. profile is renamed at the end so the tuned profiles' cache and sampling
    # notes, and the host-pin retry, are not applied to it.
    #
    # The file holds the INT8 KV, the prefill chunk and the request queue; the rest is chosen below.
    use_profile qwen38-flash-next-tuned
    # Two builds share this block. The IQ2_XS build (the first, GSQ-RCO) pins all its experts in host
    # RAM. The Unsloth UD-IQ3_XXS build (qwen38-flash-next-iq3) is 3 bits per routed weight, so its
    # experts do not all fit beside the OS on a 64 GB machine: --partial-ram-residency keeps the
    # hottest in VRAM and pins only the rest. That mode does not take images (--vision is refused
    # with it), so the build runs text only whatever the file carries, and its n-gram volume is the
    # IQ2_XS build's (the same table).
    fn_base='qwen4exp-iq2xs'
    fn_iq3=0
    fn_partial_args=()
    fn_partial=0
    if [[ "$model_key" == 'qwen38-flash-next-iq3' ]]; then
      fn_base='qwen4exp-ud-iq3xxs'
      fn_iq3=1
      # NINFER_PARTIAL_RAM_RESIDENCY=off pins every expert instead (the full 42.3 GiB bank: about 50
      # GiB of available RAM), which takes images and a context above 32,768 tokens.
      case "${NINFER_PARTIAL_RAM_RESIDENCY:-on}" in
        on)  fn_partial=1; fn_partial_args=(--partial-ram-residency) ;;
        off) ;;
        *) printf 'NINFER_PARTIAL_RAM_RESIDENCY must be on or off, got %s\n' "$NINFER_PARTIAL_RAM_RESIDENCY" >&2; exit 2 ;;
      esac
    fi
    CONTEXT="${NINFER_CONTEXT:-32768}"
    # MTP speculation needs the artifact converted with the drafter (--mtp-gguf). Without an
    # explicit NINFER_MODEL, that artifact is preferred when it sits beside the plain one;
    # speculation is on when the model is it. NINFER_SPEC=none turns it off, NINFER_SPEC=mtp forces
    # it (a plain artifact then refuses at startup with the conversion to run). A ceiling of 3
    # drafts measured best or tied at 1K-32K (docs/maintainer/flash-next-plan.md, PR 13); each round
    # drafts what acceptance pays for. Image input needs the artifact converted with the vision
    # tower (--mmproj); the one with the drafter and the tower
    # (qwen4exp-iq2xs-mtp-vision.ninfer) is preferred over the drafter-only one, and --vision is
    # passed when the model is a -vision artifact (NINFER_VISION=off drops it).
    model_folder="$(dirname -- "$MODEL")"
    if [[ -z "${NINFER_MODEL:-}" ]]; then
      [[ -f "$model_folder/$fn_base-mtp.ninfer" ]] && MODEL="$model_folder/$fn_base-mtp.ninfer"
      [[ -f "$model_folder/$fn_base-mtp-vision.ninfer" ]] && MODEL="$model_folder/$fn_base-mtp-vision.ninfer"
    fi
    model_base="$(basename -- "$MODEL")"
    SPEC='none'
    FN_VISION='off'
    case "$model_base" in
      "$fn_base-mtp.ninfer"|"$fn_base-mtp-vision.ninfer") SPEC='mtp' ;;
    esac
    case "$model_base" in
      "$fn_base-mtp-vision.ninfer"|"$fn_base-vision.ninfer") FN_VISION='on' ;;
    esac
    [[ -z "${NINFER_SPEC:-}" ]] || SPEC="$NINFER_SPEC"
    # The file carries the vision tower, but --partial-ram-residency does not load it: images are off
    # then unless asked for, and asking is an error. The override is applied (and validated by the case
    # below) in either mode, so a mistyped NINFER_VISION fails here too, as in run.bat.
    [[ "$fn_partial" == 0 ]] || FN_VISION='off'
    [[ -z "${NINFER_VISION:-}" ]] || FN_VISION="$NINFER_VISION"
    if [[ "$fn_partial" == 1 && "$FN_VISION" == 'on' ]]; then
      printf 'The Unsloth UD-IQ3_XXS build runs with --partial-ram-residency, which does not take images; set NINFER_PARTIAL_RAM_RESIDENCY=off (needs about 50 GiB of available RAM) or use qwen38-flash-next.\n' >&2
      exit 2
    fi
    fn_vision_args=()
    fn_input='text only'
    case "$FN_VISION" in
      on)  fn_vision_args=(--vision); fn_input='text and images' ;;
      off) ;;
      *) printf 'NINFER_VISION must be on or off, got %s\n' "$FN_VISION" >&2; exit 2 ;;
    esac
    DRAFT_TOKENS="${NINFER_DRAFT_TOKENS:-3}"
    spec_args=()
    case "$SPEC" in
      # The two MTP-only options of the tuned profile ride with --spec mtp: the server refuses them without
      # it, so they cannot sit in the profile file (NINFER_SPEC=none and a drafter-less artifact start).
      mtp)  spec_args=(--spec mtp --draft-tokens "$DRAFT_TOKENS" --mtp-joint-acceptance --gdn-async-commit)
            spec_label="MTP, up to $DRAFT_TOKENS drafts" ;;
      none) spec_label='no speculation' ;;
      *) printf 'NINFER_SPEC must be mtp or none for Qwen3.8-Flash-Next, got %s\n' "$SPEC" >&2; exit 2 ;;
    esac
    # NINFER_CPU_VERIFY_MISSES=on: each MTP verification round's uncached experts are partly computed
    # on CPU threads instead of read over PCIe (--cpu-verify-misses; the same output). It needs MTP,
    # so it is dropped with NINFER_SPEC=none. Off by default; run-v100.sh turns it on.
    case "${NINFER_CPU_VERIFY_MISSES:-off}" in
      on)  [[ "$SPEC" != 'mtp' ]] || spec_args+=(--cpu-verify-misses) ;;
      off) ;;
      *) printf 'NINFER_CPU_VERIFY_MISSES must be on or off, got %s\n' "$NINFER_CPU_VERIFY_MISSES" >&2; exit 2 ;;
    esac
    # Prefix reuse (the context cache): checkpoints of the conversation in a pinned Host tier beside
    # the experts, 4 GiB by default; the server shrinks it to what its RAM ledger can spare (off
    # below 512 MiB) and says so. NINFER_PREFIX_CACHE=off turns it off; NINFER_HOST_CONTEXT_MIB sets
    # its size.
    FN_CACHE="${NINFER_PREFIX_CACHE:-on}"
    fn_cache_args=()
    fn_cache_label='prefix cache'
    case "$FN_CACHE" in
      on)
        [[ -z "${NINFER_HOST_CONTEXT_MIB:-}" ]] || fn_cache_args+=(--host-context-mib "$NINFER_HOST_CONTEXT_MIB")
        # NINFER_CONTEXT_NVME_MIB=N also keeps checkpoints in a scratch file of up to N MiB beside
        # the model (deleted at exit), the host cache its RAM cache; with
        # NINFER_HOST_CONTEXT_MIB=0, disk only.
        if [[ -n "${NINFER_CONTEXT_NVME_MIB:-}" ]]; then
          fn_cache_args+=(--context-nvme-mib "$NINFER_CONTEXT_NVME_MIB")
          fn_cache_label='prefix cache + disk'
        fi ;;
      off) fn_cache_args=(--host-context-mib 0); fn_cache_label='no prefix cache' ;;
      *) printf 'NINFER_PREFIX_CACHE must be on or off, got %s\n' "$FN_CACHE" >&2; exit 2 ;;
    esac
    # NINFER_CONTEXT_STORE=DIR keeps the conversations across restarts (--context-store); not with
    # the cache off.
    store_args=()
    if [[ "$FN_CACHE" == 'on' && -n "${NINFER_CONTEXT_STORE:-}" ]]; then
      store_args+=(--context-store "$NINFER_CONTEXT_STORE")
      [[ -z "${NINFER_CONTEXT_STORE_MAX_GIB:-}" ]] || store_args+=(--context-store-max-gib "$NINFER_CONTEXT_STORE_MAX_GIB")
    fi
    FN_LANES="${NINFER_CONCURRENCY:-1}"
    case "$FN_LANES" in
      1) fn_lanes_label='one request' ;;
      [2-8]) fn_lanes_label="up to $FN_LANES requests at once" ;;
      *) printf 'NINFER_CONCURRENCY must be 1 to 8 for Qwen3.8-Flash-Next, got %s\n' "$FN_LANES" >&2; exit 2 ;;
    esac
    # This box's RLIMIT_MEMLOCK may be capped well below what Flash-Next needs to pin; see the
    # top-of-file note. Off by default: a pin that genuinely cannot be made should still fail loudly.
    case "${NINFER_ALLOW_UNLOCKED_HOST_MEMORY:-off}" in
      on) profile_args_fn_memlock=(--allow-unlocked-host-memory) ;;
      off) profile_args_fn_memlock=() ;;
      *) printf 'NINFER_ALLOW_UNLOCKED_HOST_MEMORY must be on or off, got %s\n' \
           "$NINFER_ALLOW_UNLOCKED_HOST_MEMORY" >&2; exit 2 ;;
    esac
    profile_args=(
      --max-concurrency "$FN_LANES" --max-context "$CONTEXT" --kv-capacity "$CONTEXT"
      ${spec_args[@]+"${spec_args[@]}"} ${fn_vision_args[@]+"${fn_vision_args[@]}"}
      ${fn_cache_args[@]+"${fn_cache_args[@]}"} ${store_args[@]+"${store_args[@]}"}
      ${profile_args_fn_memlock[@]+"${profile_args_fn_memlock[@]}"}
      ${fn_partial_args[@]+"${fn_partial_args[@]}"}
    )
    label="$fn_lanes_label  |  context $CONTEXT  |  INT8 KV  |  $fn_input, $spec_label  |  $fn_cache_label"
    if [[ "$fn_partial" == 0 && "$FN_VISION" == 'off' && -z "${NINFER_VISION:-}" ]]; then
      hint="Images: convert with --mtp-gguf and --mmproj to $fn_base-mtp-vision.ninfer (docs/weight-conversion.md); this launcher then uses it."
      if [[ -n "${NINFER_MODEL:-}" && -f "$model_folder/$fn_base-mtp-vision.ninfer" ]]; then
        hint="Images: $fn_base-mtp-vision.ninfer is beside this model; clear NINFER_MODEL to use it."
      fi
    fi
    if [[ "$SPEC" == 'none' ]]; then
      case "$model_base" in
        "$fn_base-mtp.ninfer"|"$fn_base-mtp-vision.ninfer") ;;
        *)
          hint="Faster decode: convert with --mtp-gguf to $fn_base-mtp.ninfer (docs/weight-conversion.md); this launcher then uses it."
          if [[ -n "${NINFER_MODEL:-}" && -f "$model_folder/$fn_base-mtp.ninfer" ]]; then
            hint="Faster decode: $fn_base-mtp.ninfer is beside this model; clear NINFER_MODEL to use it."
          fi ;;
      esac
    fi
    prefill_note='Loads in about 2 minutes: 33 GiB of experts are pinned in host RAM'
    if [[ "$fn_partial" == 1 ]]; then
      prefill_note='Loads in 2-3 minutes: 36 GiB of experts are pinned in host RAM, the hottest 6,000 live in VRAM'
    elif [[ "$fn_iq3" == 1 ]]; then
      prefill_note='Loads in about 3 minutes: all 42 GiB of experts are pinned in host RAM (NINFER_PARTIAL_RAM_RESIDENCY=off)'
    fi
    # The 29 GB n-gram volume is read unbuffered on every prompt, so its drive sets prefill speed
    # while the 40 GB artifact is read once at load. NINFER_NGRAM_VOLUME points at a faster copy;
    # the server checks it belongs to the model, so one copy serves the plain and the -mtp artifact
    # alike when they share a volume (--ngram-reuse).
    ngram_note='N-gram volume: beside the model. It is read on every prompt; if that is a SATA drive, a copy on NVMe (NINFER_NGRAM_VOLUME) prefills 1.1-1.4x faster'
    if [[ -n "${NINFER_NGRAM_VOLUME:-}" ]]; then
      if [[ -d "$NINFER_NGRAM_VOLUME" ]]; then
        printf 'NINFER_NGRAM_VOLUME must name the .ngram file itself, not a folder: %s\n' \
          "$NINFER_NGRAM_VOLUME" >&2
        exit 2
      fi
      if [[ ! -f "$NINFER_NGRAM_VOLUME" ]]; then
        printf 'NINFER_NGRAM_VOLUME names a file that does not exist: %s\n' "$NINFER_NGRAM_VOLUME" >&2
        printf 'Copy the model'"'"'s .ngram file there, or clear NINFER_NGRAM_VOLUME to read the one beside the model.\n' >&2
        exit 2
      fi
      profile_args+=(--ngram-volume "$NINFER_NGRAM_VOLUME")
      ngram_note="N-gram volume: $NINFER_NGRAM_VOLUME  (NINFER_NGRAM_VOLUME)"
    elif [[ "$fn_iq3" == 1 && -f "$model_folder/qwen4exp-iq2xs-mtp-vision.ninfer.ngram" ]]; then
      # The UD-IQ3_XXS build is bound to the IQ2_XS build's n-gram volume (the same table;
      # download-model fetches it once for both): use it when it sits beside the model.
      profile_args+=(--ngram-volume "$model_folder/qwen4exp-iq2xs-mtp-vision.ninfer.ngram")
    fi
    # The reasoning-loop guard, and the sampling guard's two overrides, only when asked for. The 27B's
    # tuned profile defaults min-p and the presence penalty for its small quant; Flash-Next keeps its
    # registered presets unless one is set ("default" also leaves the preset). A presence penalty
    # is what broke the reasoning loops seen with a refusal-steering graft at temperature 0
    # (docs/tesla-v100.md, "Refusal steering").
    reasoning_loop_guard
    fn_sampling=()
    [[ -z "${NINFER_MIN_P:-}" || "$NINFER_MIN_P" == 'default' ]] || fn_sampling+=(--min-p "$NINFER_MIN_P")
    [[ -z "${NINFER_PRESENCE_PENALTY:-}" || "$NINFER_PRESENCE_PENALTY" == 'default' ]] ||
      fn_sampling+=(--presence-penalty "$NINFER_PRESENCE_PENALTY")
    if (( ${#fn_sampling[@]} > 0 )); then
      profile_args+=("${fn_sampling[@]}")
      fn_sampling_note="Sampling: ${fn_sampling[*]}  (NINFER_MIN_P, NINFER_PRESENCE_PENALTY)"
    fi
    # Not the shared tuned profile: no vision/host-cache/sampling-guard block below, no host-pin
    # retry at the bottom. Renamed so both skip it cleanly, same trick as run.bat's PROFILE rename.
    profile='flash-next' ;;

  glimmer15/tuned|glimmer15-uncensored/tuned)
    # Muse Glimmer 1.5 (docs/maintainer/glimmer-model.md): BF16 KV (its D128 attention reads no other
    # KV format), text only. One request by default; NINFER_CONCURRENCY=N serves N at once, sharing
    # one KV pool (the context below) and batching their prefill and decode. DFlash2 with 15 drafts
    # and an adaptive window of 7 (the profile file) plus n-gram copies decodes one request fastest,
    # at 65,536 tokens of context. Two requests keep 15/7 without copies; three or more draft 7
    # tokens a round, whose verify batch (N x 8 columns) costs less than N x 16 at no loss of
    # throughput, and five or more prefill in 1,024-token chunks (below). NINFER_SPEC=none serves 262,144 as a ceiling, fitted to the card with 1 GiB of
    # headroom (the file), since without it the KV pool fills the card and spills into system RAM
    # under WSL and Windows. Both files prefill in 4,096-token chunks, which the cuBLAS prefill route
    # turns into 2.6k tok/s (1.97k at 1,024) for 20K tokens of the fitted context;
    # NINFER_PREFILL_CHUNK overrides. Meta's sampling presets stay unless NINFER_MIN_P or
    # NINFER_PRESENCE_PENALTY is set.
    SPEC="${NINFER_SPEC:-dflash2}"
    case "$SPEC" in
      dflash2) default_context=65536 ;;
      none) default_context=262144 ;;
      *) printf 'NINFER_SPEC must be dflash2 or none for glimmer15, got %s\n' "$SPEC" >&2; exit 2 ;;
    esac
    CONCURRENCY="${NINFER_CONCURRENCY:-1}"
    # A dense target takes up to eight lanes (the engine refuses more at startup).
    if ! [[ "$CONCURRENCY" =~ ^[1-8]$ ]]; then
      printf 'NINFER_CONCURRENCY must be a whole number of requests from 1 to 8 for glimmer15, got %s\n' \
        "$CONCURRENCY" >&2
      exit 2
    fi
    case "${NINFER_VISION:-off}" in
      off) ;;
      on) printf 'glimmer15 is text only: this build has no vision tower for it (clear NINFER_VISION)\n' >&2; exit 2 ;;
      *) printf 'NINFER_VISION must be on or off, got %s\n' "$NINFER_VISION" >&2; exit 2 ;;
    esac
    use_profile "glimmer15-tuned-$SPEC"
    CONTEXT="${NINFER_CONTEXT:-$default_context}"
    KV_CAPACITY="${NINFER_KV_CAPACITY:-$CONTEXT}"
    KV_DTYPE="${NINFER_KV_DTYPE:-$(profile_value kv-dtype)}"
    spec_args=()
    adaptive="$(profile_value adaptive-draft-tokens)"
    glimmer_floor=32768
    if [[ "$SPEC" == 'dflash2' ]] && (( CONCURRENCY >= 5 )); then
      # DFlash2's per-lane graphs and buffers grow with the lanes: on a 24 GB card six lanes no longer
      # fit beside 4,096-token prefill chunks, and eight fit only with 1,024-token chunks and a smaller
      # context (18,432 tokens). NINFER_PREFILL_CHUNK still overrides, for a card with room to spare.
      [[ -n "${NINFER_PREFILL_CHUNK:-}" ]] || spec_args+=(--prefill-chunk 1024)
      glimmer_floor=16384
    fi
    if [[ "$SPEC" == 'dflash2' ]] && (( CONCURRENCY >= 3 )); then
      spec_args+=(--draft-tokens 7 --adaptive-draft-tokens 0)
      DRAFT_TOKENS="${NINFER_DRAFT_TOKENS:-7}"
      adaptive=''
    else
      DRAFT_TOKENS="${NINFER_DRAFT_TOKENS:-$(profile_value draft-tokens)}"
    fi
    case "$SPEC" in
      dflash2) spec_label="DFlash2 K=$DRAFT_TOKENS${adaptive:+ (adaptive $adaptive)}" ;;
      none) spec_label='no speculation' ;;
    esac
    case "${NINFER_NGRAM:-$([[ "$SPEC" == 'dflash2' && "$CONCURRENCY" == '1' ]] && echo on || echo off)}" in
      on)
        [[ "$SPEC" == 'dflash2' ]] || { printf 'NINFER_NGRAM=on needs NINFER_SPEC=dflash2\n' >&2; exit 2; }
        spec_args+=(--ngram-draft-tokens 15)
        spec_label="$spec_label + n-gram copies" ;;
      off) ;;
      *) printf 'NINFER_NGRAM must be on or off, got %s\n' "$NINFER_NGRAM" >&2; exit 2 ;;
    esac
    profile_args=(
      --max-concurrency "$CONCURRENCY" --max-context "$CONTEXT" --kv-capacity "$KV_CAPACITY"
      ${spec_args[@]+"${spec_args[@]}"}
    )
    tuned_overrides
    label="C$CONCURRENCY  |  context $CONTEXT  |  KV pool $KV_CAPACITY  |  $KV_DTYPE  |  $spec_label  |  text only"
    # The context is a ceiling unless the caller chose it, as for the shared tuned profiles below.
    if [[ "${NINFER_FALLBACK:-on}" != 'off' && -z "${NINFER_CONTEXT:-}${NINFER_KV_CAPACITY:-}" ]]; then
      profile_args+=(--fit-context "$glimmer_floor")
      label="${label/context $CONTEXT/context up to $CONTEXT}"
    fi
    reasoning_loop_guard
    fn_sampling=()
    [[ -z "${NINFER_MIN_P:-}" || "$NINFER_MIN_P" == 'default' ]] || fn_sampling+=(--min-p "$NINFER_MIN_P")
    [[ -z "${NINFER_PRESENCE_PENALTY:-}" || "$NINFER_PRESENCE_PENALTY" == 'default' ]] ||
      fn_sampling+=(--presence-penalty "$NINFER_PRESENCE_PENALTY")
    if (( ${#fn_sampling[@]} > 0 )); then
      profile_args+=("${fn_sampling[@]}")
      fn_sampling_note="Sampling: ${fn_sampling[*]}  (NINFER_MIN_P, NINFER_PRESENCE_PENALTY)"
    fi
    if [[ "$SPEC" == 'dflash2' ]]; then
      hint="Longer context?  NINFER_SPEC=none ${0##*/} $model_key  (262,144 tokens, slower decode)"
    fi
    # Not the shared tuned profile: no vision, host-cache or sampling-guard block below, no host-pin
    # retry at the bottom (renamed as for Flash-Next).
    profile='glimmer' ;;

  nemochonk/tuned)
    # Mistral 5 NemoChonk-Nano-95B-A7B (docs/maintainer/nemochonk-model.md), the official MXFP4 experts
    # unchanged. Its route decodes up to eight requests together (four here; NINFER_CONCURRENCY sets 1 to 8),
    # text only, FP8 attention stores and no speculation, and refuses every option it would ignore
    # (--fit-context among them), so the launcher passes only the lanes, the context, the KV pool equal to
    # it and the prompt chunk (2,048, the route's largest; the file). About 10 GB of dense weights live on
    # the card. The 44.6 GiB of routed experts are resident when the RAM can pin them: the hottest in VRAM,
    # the rest in pinned RAM (about 35 GiB), or as much as fits with the coldest read from the model file when
    # routed; otherwise they are read through a pinned RAM cache (8 GiB by default; NINFER_EXPERT_CACHE_MIB
    # sizes it). Each lane's 32,768 tokens of context cost about 0.17 GB (5,280 bytes a token), which the
    # experts' VRAM would otherwise use; NINFER_CONTEXT changes it. Mistral's sampling presets stay unless
    # NINFER_MIN_P or NINFER_PRESENCE_PENALTY is set.
    case "${NINFER_SPEC:-none}" in
      none) SPEC=none ;;
      *) printf 'this launcher serves nemochonk without speculative decoding: clear NINFER_SPEC (got %s), or run ninfer-serve with --spec mtp --draft-tokens 2\n' "$NINFER_SPEC" >&2; exit 2 ;;
    esac
    case "${NINFER_CONCURRENCY:-4}" in
      [1-8]) LANES="${NINFER_CONCURRENCY:-4}" ;;
      *) printf 'nemochonk serves 1 to 8 requests at once: NINFER_CONCURRENCY must be 1 to 8, got %s\n' \
           "$NINFER_CONCURRENCY" >&2
         exit 2 ;;
    esac
    case "${NINFER_VISION:-off}" in
      off) ;;
      on) printf 'nemochonk is text only: this build has no vision tower for it (clear NINFER_VISION)\n' >&2; exit 2 ;;
      *) printf 'NINFER_VISION must be on or off, got %s\n' "$NINFER_VISION" >&2; exit 2 ;;
    esac
    # The shared tuned block below is skipped, so the variables it reads would be dropped without a word;
    # the route refuses what they turn on (plan_single_lane_options), so the launcher refuses them first.
    for var in NINFER_CONTEXT_STORE NINFER_CONTEXT_STORE_MAX_GIB NINFER_HOST_CONTEXT_MIB NINFER_HOST_CACHE_PERCENT \
               NINFER_HOST_CACHE_RESERVE_MIB NINFER_HOST_CACHE_MAX_MIB NINFER_CONTEXT_NVME_MIB; do
      if [[ -n "${!var:-}" ]]; then
        printf 'nemochonk has no context cache or context store: clear %s\n' "$var" >&2; exit 2
      fi
    done
    for var in NINFER_AUTO_HOST_CACHE NINFER_MLP_A8_DECODE NINFER_NUMERIC_TRIPWIRE; do
      case "${!var:-off}" in
        off) ;;
        *) printf 'nemochonk does not support %s (got %s): clear it\n' "$var" "${!var}" >&2; exit 2 ;;
      esac
    done
    use_profile nemochonk-tuned
    CONTEXT="${NINFER_CONTEXT:-32768}"
    if [[ -n "${NINFER_KV_CAPACITY:-}" && "$NINFER_KV_CAPACITY" != "$CONTEXT" ]]; then
      printf 'nemochonk keeps one context a lane: NINFER_KV_CAPACITY must equal the context (%s); set NINFER_CONTEXT instead\n' \
        "$CONTEXT" >&2
      exit 2
    fi
    profile_args=(--max-concurrency "$LANES" --max-context "$CONTEXT" --kv-capacity "$CONTEXT")
    tuned_overrides
    [[ -z "${NINFER_MAX_OUTPUT_TOKENS:-}" ]] || profile_args+=(--max-output-tokens "$NINFER_MAX_OUTPUT_TOKENS")
    label="$LANES requests at once  |  context $CONTEXT each  |  FP8 attention  |  no speculation  |  text only"
    reasoning_loop_guard
    fn_sampling=()
    [[ -z "${NINFER_MIN_P:-}" || "$NINFER_MIN_P" == 'default' ]] || fn_sampling+=(--min-p "$NINFER_MIN_P")
    [[ -z "${NINFER_PRESENCE_PENALTY:-}" || "$NINFER_PRESENCE_PENALTY" == 'default' ]] ||
      fn_sampling+=(--presence-penalty "$NINFER_PRESENCE_PENALTY")
    if (( ${#fn_sampling[@]} > 0 )); then
      profile_args+=("${fn_sampling[@]}")
      fn_sampling_note="Sampling: ${fn_sampling[*]}  (NINFER_MIN_P, NINFER_PRESENCE_PENALTY)"
    fi
    prefill_note="Routed experts (44.6 GiB) are pinned in VRAM and RAM as far as the RAM allows (the startup log says how many); the rest are read from the model file when routed: keep the model on NVMe"
    # Not the shared tuned profile: no vision, host-cache or sampling-guard block below, no host-pin
    # retry at the bottom (renamed as for Flash-Next).
    profile='nemochonk' ;;

  qwen4-35b-a3b/tuned)
    # The V100 router's flags for this model (measured there, ~119 tok/s geomean at 200 W with MTP2, 125.5 with
    # DFlash2 beside it, sampled; MTP3 with Qwen's 2026-12-07 MTP weights 148.4 greedy; never run on
    # an RTX 3090): the file holds INT8 KV, the prefill chunk, the request queue and the expert-path
    # switches (no --hc-int8, --hc-fused-read or --moe-gate-up-registers: those are Flash-Next's). Like
    # Flash-Next it skips the tuned block below: no overlay vision, no sampling guard, no context fit,
    # no host retry.
    use_profile qwen4-35b-a3b-tuned
    CONTEXT="${NINFER_CONTEXT:-1048576}"
    # One request at a time by default: on the Q8_0 build two lanes serve no more tokens per second than one.
    Q4_LANES="${NINFER_CONCURRENCY:-1}"
    case "$Q4_LANES" in
      1) q4_lanes_label='one request' ;;
      [2-8]) q4_lanes_label="up to $Q4_LANES requests at once" ;;
      *) printf 'NINFER_CONCURRENCY must be 1 to 8 for Qwen4-35B-A3B, got %s\n' "$Q4_LANES" >&2; exit 2 ;;
    esac
    # DFlash2 (RadixArk's drafter, which download-model.sh fetches into qwen4-35b-a3b-dflash2/ beside the
    # model) drafts beside MTP when its folder is there: up to 7 drafts a round, 2 of MTP's (fixed in the engine) whenever DFlash2
    # is not confident. Without the folder, MTP alone. NINFER_SPEC=mtp|dflash2|none chooses explicitly.
    # DFlash2 drafts for one request at a time (the engine refuses it with more), so several lanes take MTP.
    q4_dflash2="${NINFER_DFLASH2_DIR:-$(dirname -- "$MODEL")/qwen4-35b-a3b-dflash2}"
    if [[ "$Q4_LANES" == 1 && -f "$q4_dflash2/model.safetensors" ]]; then SPEC="${NINFER_SPEC:-dflash2}"; else SPEC="${NINFER_SPEC:-mtp}"; fi
    if [[ "$SPEC" == dflash2 && "$Q4_LANES" != 1 ]]; then
      printf 'NINFER_SPEC=dflash2 drafts for one request at a time on Qwen4-35B-A3B: use NINFER_SPEC=mtp with NINFER_CONCURRENCY=%s\n' \
        "$Q4_LANES" >&2
      exit 2
    fi
    if [[ "$SPEC" == dflash2 && ! -f "$q4_dflash2/model.safetensors" ]]; then
      printf 'Missing DFlash2 drafter: %s\n' "$q4_dflash2" >&2
      printf 'Download it with the model (./download-model.sh qwen4-35b-a3b), or point NINFER_DFLASH2_DIR at your copy.\n' >&2
      exit 2
    fi
    # MTP alone drafts 3: with Qwen's 2026-12-07 MTP weights MTP3 is 6-8% faster than MTP2 on the V100 (greedy
    # geomean 148.4 against 139.9 on the Q8_0 build), and with the earlier weights it was level (132.0 against 132.6).
    if [[ "$SPEC" == dflash2 ]]; then DRAFT_TOKENS="${NINFER_DRAFT_TOKENS:-7}"; else DRAFT_TOKENS="${NINFER_DRAFT_TOKENS:-3}"; fi
    spec_args=()
    case "$SPEC" in
      # Every MTP-only option rides with --spec mtp (or dflash2, whose rounds are MTP's), since the server
      # refuses them without it. Staged drafts and CPU-computed verification misses are on unless
      # NINFER_MTP_STAGED_DRAFTS=off or NINFER_CPU_VERIFY_MISSES=off.
      mtp|dflash2)
        if [[ "$SPEC" == dflash2 ]]; then
          spec_args=(--spec dflash2 --draft-model "$q4_dflash2" --draft-tokens "$DRAFT_TOKENS")
        else
          spec_args=(--spec mtp --draft-tokens "$DRAFT_TOKENS")
        fi
        spec_args+=(--mtp-joint-acceptance --gdn-async-commit)
        case "${NINFER_MTP_STAGED_DRAFTS:-on}" in
          on) spec_args+=(--mtp-staged-drafts) ;;
          off) ;;
          *) printf 'NINFER_MTP_STAGED_DRAFTS must be on or off, got %s\n' "$NINFER_MTP_STAGED_DRAFTS" >&2; exit 2 ;;
        esac
        case "${NINFER_CPU_VERIFY_MISSES:-on}" in
          on) spec_args+=(--cpu-verify-misses) ;;
          off) ;;
          *) printf 'NINFER_CPU_VERIFY_MISSES must be on or off, got %s\n' "$NINFER_CPU_VERIFY_MISSES" >&2; exit 2 ;;
        esac
        if [[ "$SPEC" == dflash2 ]]; then spec_label="DFlash2 + MTP, up to $DRAFT_TOKENS drafts"
        else spec_label="MTP, up to $DRAFT_TOKENS drafts"; fi ;;
      none) spec_label='no speculation' ;;
      *) printf 'NINFER_SPEC must be dflash2, mtp or none for Qwen4-35B-A3B, got %s\n' "$SPEC" >&2; exit 2 ;;
    esac
    # N-gram copies beside DFlash2 (text the request already holds, 7 tokens a round): on with DFlash2 unless
    # NINFER_NGRAM=off. V100, Q8_0: +18% and +29% on file edits, code and prose unchanged, output identical.
    q4_ngram_default=off
    [[ "$SPEC" == dflash2 ]] && q4_ngram_default=on
    case "${NINFER_NGRAM:-$q4_ngram_default}" in
      on)
        [[ "$SPEC" == dflash2 ]] || { printf 'NINFER_NGRAM=on needs NINFER_SPEC=dflash2\n' >&2; exit 2; }
        spec_args+=(--ngram-draft-tokens 15)
        spec_label="$spec_label + n-gram copies" ;;
      off) ;;
      *) printf 'NINFER_NGRAM must be on or off, got %s\n' "$NINFER_NGRAM" >&2; exit 2 ;;
    esac
    # Handled above, so the passthrough loop below does not pass the switch a second time.
    unset NINFER_MTP_STAGED_DRAFTS
    q4_vision_args=(--vision)
    q4_input='text and images'
    case "${NINFER_VISION:-on}" in
      on) ;;
      off) q4_vision_args=(); q4_input='text only' ;;
      *) printf 'NINFER_VISION must be on or off, got %s\n' "$NINFER_VISION" >&2; exit 2 ;;
    esac
    # Prefix reuse from the pinned Host tier, as for Flash-Next (NINFER_PREFIX_CACHE=off turns it off,
    # NINFER_HOST_CONTEXT_MIB sizes it); NINFER_CONTEXT_STORE keeps it across restarts.
    q4_cache_args=()
    q4_cache_label='prefix cache'
    case "${NINFER_PREFIX_CACHE:-on}" in
      on)
        [[ -z "${NINFER_HOST_CONTEXT_MIB:-}" ]] || q4_cache_args+=(--host-context-mib "$NINFER_HOST_CONTEXT_MIB")
        if [[ -n "${NINFER_CONTEXT_STORE:-}" ]]; then
          q4_cache_args+=(--context-store "$NINFER_CONTEXT_STORE")
          [[ -z "${NINFER_CONTEXT_STORE_MAX_GIB:-}" ]] || q4_cache_args+=(--context-store-max-gib "$NINFER_CONTEXT_STORE_MAX_GIB")
        fi ;;
      off) q4_cache_args=(--host-context-mib 0); q4_cache_label='no prefix cache' ;;
      *) printf 'NINFER_PREFIX_CACHE must be on or off, got %s\n' "$NINFER_PREFIX_CACHE" >&2; exit 2 ;;
    esac
    # About 32 GiB of experts are pinned in host RAM; see the Flash-Next note on the memory-lock limit.
    case "${NINFER_ALLOW_UNLOCKED_HOST_MEMORY:-off}" in
      on) q4_memlock_args=(--allow-unlocked-host-memory) ;;
      off) q4_memlock_args=() ;;
      *) printf 'NINFER_ALLOW_UNLOCKED_HOST_MEMORY must be on or off, got %s\n' \
           "$NINFER_ALLOW_UNLOCKED_HOST_MEMORY" >&2; exit 2 ;;
    esac
    # The volume is qwen4_35b_a3b_q8_0.ngram, not <model>.ngram, so it is always named: the copy
    # NINFER_NGRAM_VOLUME points at (a faster drive), else the one beside the model. A missing volume
    # is refused here with the download to run, rather than by the server after a long load.
    model_folder="$(dirname -- "$MODEL")"
    q4_volume="${NINFER_NGRAM_VOLUME:-$model_folder/qwen4_35b_a3b_q8_0.ngram}"
    if [[ -d "$q4_volume" ]]; then
      printf 'NINFER_NGRAM_VOLUME must name the .ngram file itself, not a folder: %s\n' "$q4_volume" >&2
      exit 2
    fi
    # (A missing model is reported below instead, with its own download line.)
    if [[ ! -f "$q4_volume" && -f "$MODEL" ]]; then
      printf 'Missing n-gram volume: %s\n' "$q4_volume" >&2
      printf 'Download it with the model (./download-model.sh qwen4-35b-a3b), or point NINFER_NGRAM_VOLUME at your copy.\n' >&2
      exit 2
    fi
    ngram_note="N-gram volume: $q4_volume"
    [[ -z "${NINFER_NGRAM_VOLUME:-}" ]] || ngram_note="$ngram_note  (NINFER_NGRAM_VOLUME)"
    # The serving defaults the router measured with; each NINFER_ variable overrides its value.
    NINFER_REASONING_LOOP="${NINFER_REASONING_LOOP:-conclude}"
    NINFER_DEFAULT_THINKING_BUDGET="${NINFER_DEFAULT_THINKING_BUDGET:-4096}"
    NINFER_TEMPERATURE="${NINFER_TEMPERATURE:-1.0}"
    NINFER_TOP_P="${NINFER_TOP_P:-0.95}"
    NINFER_TOP_K="${NINFER_TOP_K:-20}"
    reasoning_loop_guard
    fn_sampling=()
    [[ -z "${NINFER_MIN_P:-}" || "$NINFER_MIN_P" == 'default' ]] || fn_sampling+=(--min-p "$NINFER_MIN_P")
    [[ -z "${NINFER_PRESENCE_PENALTY:-}" || "$NINFER_PRESENCE_PENALTY" == 'default' ]] ||
      fn_sampling+=(--presence-penalty "$NINFER_PRESENCE_PENALTY")
    (( ${#fn_sampling[@]} == 0 )) || profile_args+=("${fn_sampling[@]}")
    fn_sampling_note="Sampling: temperature $NINFER_TEMPERATURE, top-p $NINFER_TOP_P, top-k $NINFER_TOP_K${fn_sampling[*]:+, ${fn_sampling[*]}}  (NINFER_TEMPERATURE, NINFER_TOP_P, NINFER_TOP_K)"
    profile_args=(
      --max-concurrency "$Q4_LANES" --max-context "$CONTEXT" --kv-capacity "$CONTEXT"
      ${spec_args[@]+"${spec_args[@]}"} ${q4_vision_args[@]+"${q4_vision_args[@]}"}
      ${q4_cache_args[@]+"${q4_cache_args[@]}"} ${q4_memlock_args[@]+"${q4_memlock_args[@]}"}
      --ngram-volume "$q4_volume"
      ${profile_args[@]+"${profile_args[@]}"}
    )
    label="$q4_lanes_label  |  context $CONTEXT  |  INT8 KV  |  $q4_input, $spec_label  |  $q4_cache_label"
    prefill_note='Loads in a few minutes: about 32 GiB of experts are pinned in host RAM. Measured on a Tesla V100 32 GB only (run-v100.sh); not run on an RTX 3090'
    profile='qwen4' ;;

  qwen38-27b/int8)
    # Every flag is in the file: one lane at 64K of INT8 KV, MTP3 and the draft head.
    use_profile qwen38-27b-int8
    label='one request  |  64K context  |  INT8 KV  |  MTP3, ReplaySSM' ;;

  qwen38-27b/c8)
    # Context cache sized per lane, so several agents rotating through the lanes find their own
    # conversation still cached instead of re-prefilling it: one checkpoint StateImage per lane on
    # the card beyond the active ones, and the same 8 GiB pinned Host context budget as `tuned` for
    # the conversations that leave the card. MEMORY COST: this profile keeps the GDN state in BF16,
    # so a StateImage is 147 MiB. The device slots take 8 x 147 MiB = 1.15 GiB of VRAM, the engine
    # default at eight lanes; the Host budget pins 8 GiB of RAM (StateImages, KV pages and pause
    # snapshots share it). Retention on the card is still bounded by the 16,384-token KV pool.
    # Every flag is in the file, which keeps --device-state-slots equal to --max-concurrency.
    use_profile qwen38-27b-c8
    label='up to eight requests  |  8K context  |  INT8 KV  |  MTP3, ReplaySSM' ;;

  *)
    printf 'Model %s has no profile %s\n' "$model_key" "$profile" >&2
    usage >&2
    exit 2 ;;
esac

# Only `tuned` carries vision and the sampling guard: the reference profiles are deliberately
# minimal. Vision stays on there -- overlay residency keeps the tower host-pinned and streams each
# image through a borrowed device window, so it costs about 10 MiB of runtime reservation.
if [[ "$profile" == 'tuned' ]]; then
  VISION="${NINFER_VISION:-on}"
  case "$VISION" in
    on)  vision_args=(--vision --vision-residency "${NINFER_VISION_RESIDENCY:-overlay}")
         vision_label="vision (${NINFER_VISION_RESIDENCY:-overlay})" ;;
    off) vision_args=(); vision_label='text only' ;;
    *) printf 'NINFER_VISION must be on or off, got %s\n' "$VISION" >&2; exit 2 ;;
  esac
  label="$label  |  $vision_label"
  # Pinned Host context budget, in MiB: one byte budget that retained StateImages (74.5 MiB each on
  # the 27B with the FP16 state), KV pages and pause snapshots share once they leave the card. It is
  # host RAM, not device memory, pinned in full at startup. Lower it if the box is short on RAM; 0
  # keeps everything on the card.
  HOST_CONTEXT_MIB="${NINFER_HOST_CONTEXT_MIB:-8192}"
  profile_args+=(${vision_args[@]+"${vision_args[@]}"})
  # --auto-host-cache sizes that budget from the RAM still free once the model has loaded, and
  # refuses --host-context-mib, so it is either/or: with it on, NINFER_HOST_CONTEXT_MIB (and the
  # host retry's smaller budget) is ignored.
  AUTO_HOST_CACHE="${NINFER_AUTO_HOST_CACHE:-off}"
  case "$AUTO_HOST_CACHE" in
    on)
      profile_args+=(--auto-host-cache)
      [[ -z "${NINFER_HOST_CACHE_PERCENT:-}" ]] || profile_args+=(--host-cache-percent "$NINFER_HOST_CACHE_PERCENT")
      [[ -z "${NINFER_HOST_CACHE_RESERVE_MIB:-}" ]] || profile_args+=(--host-cache-reserve-mib "$NINFER_HOST_CACHE_RESERVE_MIB")
      [[ -z "${NINFER_HOST_CACHE_MAX_MIB:-}" ]] || profile_args+=(--host-cache-max-mib "$NINFER_HOST_CACHE_MAX_MIB")
      cache_note='Context cache: sized automatically from free host RAM  (NINFER_AUTO_HOST_CACHE)' ;;
    off)
      if [[ -n "${NINFER_HOST_CACHE_PERCENT:-}${NINFER_HOST_CACHE_RESERVE_MIB:-}${NINFER_HOST_CACHE_MAX_MIB:-}" ]]; then
        printf 'NINFER_HOST_CACHE_* needs NINFER_AUTO_HOST_CACHE=on\n' >&2; exit 2
      fi
      profile_args+=(--host-context-mib "$HOST_CONTEXT_MIB")
      cache_note="Context cache: $HOST_CONTEXT_MIB MiB pinned host RAM  (NINFER_HOST_CONTEXT_MIB)" ;;
    *) printf 'NINFER_AUTO_HOST_CACHE must be on or off, got %s\n' "$AUTO_HOST_CACHE" >&2; exit 2 ;;
  esac
  # Opt-in serving knobs: each is appended only when set, so the defaults above are untouched.
  [[ -z "${NINFER_MAX_OUTPUT_TOKENS:-}" ]] || profile_args+=(--max-output-tokens "$NINFER_MAX_OUTPUT_TOKENS")
  case "${NINFER_MLP_A8_DECODE:-off}" in
    on) profile_args+=(--mlp-a8-decode) ;;
    off) ;;
    *) printf 'NINFER_MLP_A8_DECODE must be on or off, got %s\n' "$NINFER_MLP_A8_DECODE" >&2; exit 2 ;;
  esac
  case "${NINFER_NUMERIC_TRIPWIRE:-off}" in
    on) profile_args+=(--numeric-tripwire) ;;
    off) ;;
    *) printf 'NINFER_NUMERIC_TRIPWIRE must be on or off, got %s\n' "$NINFER_NUMERIC_TRIPWIRE" >&2; exit 2 ;;
  esac
  reasoning_loop_guard
  if [[ -n "${NINFER_CONTEXT_STORE:-}" ]]; then
    profile_args+=(--context-store "$NINFER_CONTEXT_STORE")
    [[ -z "${NINFER_CONTEXT_STORE_MAX_GIB:-}" ]] || profile_args+=(--context-store-max-gib "$NINFER_CONTEXT_STORE_MAX_GIB")
  elif [[ -n "${NINFER_CONTEXT_STORE_MAX_GIB:-}" ]]; then
    printf 'NINFER_CONTEXT_STORE_MAX_GIB needs NINFER_CONTEXT_STORE\n' >&2; exit 2
  fi
  # Loop guard for the small quant: a mild min-p trims the noisy token tail, and a mild presence
  # penalty breaks repetition loops in the reasoning and the answer. These are process-level
  # overrides, so they replace the registered presets in both thinking and non-thinking mode
  # (thinking presence 0, non-thinking 1.5); a request that sets its own value still wins. Kept
  # low because code legitimately repeats identifiers and syntax -- a penalty near 1.5 or any
  # frequency penalty damages generated code. Temperature, top-p and top-k stay at the registered
  # values. "default" omits the flag and leaves the registered preset in force.
  MIN_P="${NINFER_MIN_P:-0.03}"
  PRESENCE_PENALTY="${NINFER_PRESENCE_PENALTY:-0.5}"
  [[ "$MIN_P" == 'default' ]] || profile_args+=(--min-p "$MIN_P")
  [[ "$PRESENCE_PENALTY" == 'default' ]] || profile_args+=(--presence-penalty "$PRESENCE_PENALTY")
  # The profile's context is a ceiling unless the caller chose it: --fit-context lets the server
  # start at the largest context that fits the GPU memory free right now (never below the floor),
  # and say so. 32,768 tokens is the smallest context still worth serving; below it the server
  # stops and says how much memory is missing.
  FIT_FLOOR=32768
  # A pool sized to the card (SHARED POOL above) needs no fit: --kv-capacity auto already takes what
  # is free, and the server refuses the two together.
  if [[ "${NINFER_FALLBACK:-on}" != 'off' && -z "${NINFER_CONTEXT:-}${NINFER_KV_CAPACITY:-}" &&
        "${KV_CAPACITY:-}" != 'auto' ]]; then
    profile_args+=(--fit-context "$FIT_FLOOR")
    label="${label/context $CONTEXT/context up to $CONTEXT}"
  fi
fi

# Flags with no launcher variable of their own: NINFER_<FLAG> is passed straight through when set
# (see "EVERY OTHER ninfer-serve FLAG" above). A name the server does not know fails there, loudly.
passthrough_value_flags=(
  device-state-slots api-key model-id log-level log-stats-interval-ms request-log-jsonl device
  default-max-tokens default-thinking-budget reasoning-effort
  temperature top-p top-k frequency-penalty seed ngram-min-match
  max-request-mib media-cache-mib media-live-mib media-preprocess-threads vision-max-merged
  response-store-max-records response-store-max-mib context-cost-presets
  prefill-stall-budget-ms yield-long-prefill-ms prefill-decode-share prefill-layer-slices hot-embedding-rows
  cpu-verify-workers
  progress-anchor-tokens sleep-idle-seconds suspend-snapshot suspend-weights
  context-store-ttl-hours context-store-idle-seconds context-store-restore-seconds
  context-store-flush-seconds context-store-peer-poll-ms context-store-s3-endpoint
  context-store-s3-bucket context-store-s3-prefix context-store-s3-region
  context-store-s3-upload-delay-seconds prefill-order host-pause-reserve-mib
  lossy-prefill-min-tokens lossy-prefill-keep lossy-prefill-filter-layer lossy-prefill-block
  lossy-prefill-recent lossy-prefill-head lossy-prefill-query-rows lossy-prefill-pool-window
  lossy-prefill-skip lossy-prefill-strategy lossy-prefill-summary-max-tokens
  devices stage-layers expert-state vram-headroom-mib ram-headroom-mib expert-cache-mib
  context-nvme-dir prefill-cpu-all-columns prefill-cpu-max-columns prefill-cpu-share ngram-ram-mib
)
passthrough_switch_flags=(
  cors greedy no-thinking preserve-thinking tolerant-tool-calls no-cuda-graph no-prefix-reuse
  no-prefill-a8 no-prefill-cublas no-prefill-cublas-projections context-store-compress no-exit-on-engine-failure
  admission-fit-check progress-anchors-shared model-suspend no-auto-resume
  lm-head-q4 lm-head-q6 embedding-q4 embedding-q6 lossy-prefill-scout-a4 request-log-lossy-detail
  no-expert-state mtp-staged-drafts no-mtp-constrained
)
env_name_for_flag() { printf 'NINFER_%s' "$(printf '%s' "$1" | tr 'a-z-' 'A-Z_')"; }
for flag in "${passthrough_value_flags[@]}"; do
  var="$(env_name_for_flag "$flag")"
  [[ -z "${!var:-}" ]] || profile_args+=("--$flag" "${!var}")
done
for flag in "${passthrough_switch_flags[@]}"; do
  var="$(env_name_for_flag "$flag")"
  case "${!var:-off}" in
    on) profile_args+=("--$flag") ;;
    off) ;;
    *) printf '%s must be on or off, got %s\n' "$var" "${!var}" >&2; exit 2 ;;
  esac
done
# The qwen38-27b profiles keep only the token embedding's first 8,192 rows in VRAM (hot-embedding-rows in
# the profile file; NINFER_HOT_EMBEDDING_ROWS=0 keeps the whole table there). The server refuses it
# with a load-time embedding transcode or more than one device, so those turn it off unless the
# caller asked for both, which is refused here.
if [[ "${NINFER_EMBEDDING_Q4:-off}" == 'on' || "${NINFER_EMBEDDING_Q6:-off}" == 'on' ||
      "${NINFER_DEVICES:-}" == *,* ]]; then
  case "${NINFER_HOT_EMBEDDING_ROWS:-}" in
    '') profile_args+=(--hot-embedding-rows 0) ;;
    0) ;;
    *) printf 'NINFER_HOT_EMBEDDING_ROWS cannot be combined with NINFER_EMBEDDING_Q4/Q6 or several NINFER_DEVICES; set it to 0\n' >&2
       exit 2 ;;
  esac
fi

if [[ -n "${NINFER_CHAT_TEMPLATE:-}" ]]; then
  profile_args+=(--chat-template "$NINFER_CHAT_TEMPLATE")
fi
# Grafts: NINFER_GRAFT is one or more NAME=PATH entries separated by ';' (a path may hold spaces
# or commas), each passed as --graft; NINFER_DEFAULT_GRAFT is the selection requests get when they
# state none (--default-graft): one name, or a prompt graft and a control vector joined by '+'. A
# GGUF PATH is a control vector (a refusal-direction vector, say; on Qwen3.8-Flash-Next every
# graft is one), any other a phantom-kv prompt graft (docs/serving.md, "Control vectors");
# ninfer-serve checks each entry.
if [[ -n "${NINFER_GRAFT:-}" ]]; then
  IFS=';' read -r -a graft_entries <<< "$NINFER_GRAFT"
  for graft_entry in ${graft_entries[@]+"${graft_entries[@]}"}; do
    [[ -z "$graft_entry" ]] || profile_args+=(--graft "$graft_entry")
  done
fi
if [[ -n "${NINFER_DEFAULT_GRAFT:-}" ]]; then
  profile_args+=(--default-graft "$NINFER_DEFAULT_GRAFT")
fi
# LoRA adapters: NINFER_LORA is one or more NAME=PATH entries separated by ';' (PATH a PEFT adapter
# directory), each passed as --lora; NINFER_DEFAULT_LORA names the one requests get when they state
# none (--default-lora). docs/serving.md, "LoRA adapters", says which models take which targets;
# ninfer-serve checks each entry.
if [[ -n "${NINFER_LORA:-}" ]]; then
  IFS=';' read -r -a lora_entries <<< "$NINFER_LORA"
  for lora_entry in ${lora_entries[@]+"${lora_entries[@]}"}; do
    [[ -z "$lora_entry" ]] || profile_args+=(--lora "$lora_entry")
  done
fi
# glimmer15-uncensored: the adapter download-model.sh puts beside the model, as "uncensored", for every
# request that names no LoRA ("lora": "" gets the original model). NINFER_DEFAULT_LORA still wins.
uncensored_lora=''
if [[ "$model_key" == 'glimmer15-uncensored' ]]; then
  uncensored_lora="$(dirname -- "$MODEL")/glimmer15-uncensored-lora"
  profile_args+=(--lora "uncensored=$uncensored_lora")
  [[ -n "${NINFER_DEFAULT_LORA:-}" ]] || profile_args+=(--default-lora uncensored)
fi
if [[ -n "${NINFER_DEFAULT_LORA:-}" ]]; then
  profile_args+=(--default-lora "$NINFER_DEFAULT_LORA")
fi
# Names for the Host check (a DNS alias, a proxy's public name). ninfer-serve refuses a value that
# is not a plain host name or address, naming it, so nothing is checked here.
allowed_hosts=()
if [[ -n "${NINFER_ALLOWED_HOST:-}" ]]; then
  IFS=$', \t' read -r -a allowed_hosts <<< "$NINFER_ALLOWED_HOST"
  for allowed_name in ${allowed_hosts[@]+"${allowed_hosts[@]}"}; do
    [[ -z "$allowed_name" ]] || profile_args+=(--allowed-host "$allowed_name")
  done
fi

if [[ ! -x "$server" ]]; then
  printf 'Missing ninfer-serve (looked for %s)\n' "$server" >&2
  printf 'Build it first:  ./scripts/build.sh\n' >&2
  exit 1
fi
if [[ ! -f "$MODEL" ]]; then
  printf 'Missing model: %s\n' "$MODEL" >&2
  printf 'Download it first:  ./download-model.sh %s\n' "$model_key" >&2
  exit 1
fi
if [[ -n "$uncensored_lora" && ! ( -f "$uncensored_lora/adapter_config.json" &&
      -f "$uncensored_lora/adapter_model.safetensors" ) ]]; then
  printf 'Missing the uncensoring adapter: %s\n' "$uncensored_lora" >&2
  printf 'Download it first:  ./download-model.sh glimmer15-uncensored   (8 MB; the model itself is kept)\n' >&2
  exit 1
fi

printf '%s  |  %s\n' "$title" "$label"
[[ -z "${prefill_note:-}" ]] || printf '%s\n' "$prefill_note"
[[ -z "${ngram_note:-}" ]] || printf '%s\n' "$ngram_note"
if [[ "$profile" == 'tuned' ]]; then
  printf '%s\n' "$cache_note"
  printf 'Sampling guard: min-p %s, presence penalty %s  (NINFER_MIN_P, NINFER_PRESENCE_PENALTY; "default" = registered preset)\n' \
    "$MIN_P" "$PRESENCE_PENALTY"
fi
[[ -z "$fn_sampling_note" ]] || printf '%s\n' "$fn_sampling_note"
[[ -z "$loop_note" ]] || printf '%s\n' "$loop_note"
[[ -z "${NINFER_CHAT_TEMPLATE:-}" ]] || printf 'Chat template: %s\n' "$NINFER_CHAT_TEMPLATE"
[[ -z "$uncensored_lora" ]] ||
  printf 'Uncensored: requests use the "uncensored" adapter unless they ask for another; "lora": "" gets the original model\n'
(( ${#allowed_hosts[@]} == 0 )) || printf 'Allowed host names: %s\n' "$NINFER_ALLOWED_HOST"
[[ -z "${hint:-}" ]] || printf '%s\n' "$hint"
# The exact command, so a tuned setup can be copied into another launcher (llama-swap, a service).
printf 'Command:'
printf ' %q' "$server" "$MODEL" --host "$HOST" --port "$PORT" --config "$profile_file" \
  ${profile_args[@]+"${profile_args[@]}"}
printf '\n'
printf 'API: http://%s:%s/v1\n' "$HOST" "$PORT"
# The live dashboard (speed, lanes, memory, GPU). The key, when there is one, rides after the #, which
# the browser never sends to the server, so the page opens already signed in.
dash_host="$HOST"
case "$dash_host" in 0.0.0.0|'::'|'[::]') dash_host=127.0.0.1 ;; esac
dash_key=''
if [[ -n "${NINFER_API_KEY:-}" ]]; then
  dash_key="#key=$(
    LC_ALL=C
    key="$NINFER_API_KEY"
    for ((i = 0; i < ${#key}; i++)); do
      c="${key:i:1}"
      case "$c" in [A-Za-z0-9._~-]) printf '%s' "$c" ;; *) printf '%%%02X' "'$c" ;; esac
    done
  )"
fi
printf 'Dashboard: http://%s:%s/dashboard%s\n' "$dash_host" "$PORT" "$dash_key"
[[ "$dash_host" == "$HOST" ]] || printf '           (on another computer, use this machine'"'"'s address instead of %s)\n' "$dash_host"
printf '\n'

# Host retry eligibility. Only the tuned profile's default Host context budget may be
# second-guessed; a value the caller chose is theirs. A retry is a re-run of this script with a
# halved NINFER_HOST_CONTEXT_MIB, marked by NINFER_HOST_RETRY, so the settings are rebuilt by the
# same code as a first run.
host_retry=0
if [[ "$profile" == 'tuned' && "${NINFER_FALLBACK:-on}" != 'off' && "$AUTO_HOST_CACHE" == 'off' ]]; then
  if [[ -n "${NINFER_HOST_RETRY:-}" || -z "${NINFER_HOST_CONTEXT_MIB:-}" ]]; then host_retry=1; fi
fi
memory_advice() {
  printf '\n%s could not start: the graphics card does not have enough free memory, even for a\n' "$title"
  printf 'reduced context. Close other programs that use the GPU (games, video, other AI tools)\n'
  printf 'and run this again. `nvidia-smi` lists what is using it.\n'
}

# --host-context-mib 8192 really pins 8 GiB of host RAM, here and in run.bat alike (see
# docs/maintainer/launcher-profiles.md).
if [[ "$profile" != 'tuned' ]]; then
  exec "$server" "$MODEL" --host "$HOST" --port "$PORT" --config "$profile_file" \
    ${profile_args[@]+"${profile_args[@]}"}
fi

# Run the server with its output shown and kept, so a failure the launcher can explain or retry is
# told apart from any other. Only a failed host pin retries; a crash or a bad artifact does not.
server_log="$(mktemp)"
trap 'rm -f -- "$server_log"' EXIT
set +e
"$server" "$MODEL" --host "$HOST" --port "$PORT" --config "$profile_file" \
  ${profile_args[@]+"${profile_args[@]}"} 2>&1 | tee "$server_log"
status="${PIPESTATUS[0]}"
set -e
if (( status != 0 )) && grep -q 'not enough free GPU memory' "$server_log"; then
  memory_advice
elif (( status != 0 )) && grep -q 'minimum Engine runtime reservation requires' "$server_log"; then
  # Automatic sizing (the shared pool) could not fit even one request's context beside the weights.
  memory_advice
elif (( status != 0 )) && grep -q 'requested Engine runtime reservation requires' "$server_log"; then
  # A fixed context or KV pool was demanded and the card could not hold it beside the weights.
  # NINFER_CONTEXT, NINFER_KV_CAPACITY and NINFER_FALLBACK=off each turn the fit off (see FIT above),
  # so the advice names all of them rather than guessing which one was set. Only the "requested ..."
  # message means this: automatic sizing fails with "minimum Engine runtime reservation requires ...",
  # which is not a demand and needs different advice (free GPU memory), so it is matched by the
  # full wording.
  printf '\nThe context or KV pool this run asked for does not fit the free GPU memory next to the model at this concurrency.\n'
  printf 'NINFER_CONTEXT, NINFER_KV_CAPACITY and NINFER_FALLBACK=off each turn off the automatic fit. Any of these will work:\n'
  printf '  - unset NINFER_CONTEXT, NINFER_KV_CAPACITY and NINFER_FALLBACK, so the server picks the largest context that fits and says which\n'
  printf '  - lower NINFER_CONCURRENCY (each lane reserves memory), or lower the context or KV pool you set\n'
  printf '  - close other programs that use the GPU; `nvidia-smi` lists what is using it.\n'
elif (( status != 0 && host_retry && HOST_CONTEXT_MIB > 0 )) &&
     grep -q 'cudaMallocHost failed' "$server_log"; then
  next_host_mib=$(( HOST_CONTEXT_MIB > 2048 ? HOST_CONTEXT_MIB / 2 : 0 ))
  printf '\nCould not pin %s MiB of host RAM for the context cache. Retrying with %s MiB.\n' \
    "$HOST_CONTEXT_MIB" "$next_host_mib"
  printf 'Set NINFER_HOST_CONTEXT_MIB to choose your own, or NINFER_FALLBACK=off to fail instead.\n\n'
  exec env NINFER_HOST_CONTEXT_MIB="$next_host_mib" NINFER_HOST_RETRY=1 "$0" "$@"
fi
exit "$status"
