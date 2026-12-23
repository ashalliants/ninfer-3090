@echo off
setlocal
rem ---------------------------------------------------------------------------------------------
rem Serve a model on one RTX 3090.
rem
rem   run.bat [model] [profile]     (double-click it and it asks for the model)
rem
rem   model             profiles
rem   qwen38-27b        tuned (default), int8, c8   <- recommended
rem   qwen38-27b-qad    tuned (default)      <- NVIDIA's NVFP4 QAD build: higher accuracy, slower (preview)
rem   qwen36-35b-a3b    tuned (default)
rem   qwen38-flash-next tuned (default)      <- Qwen3.8-Flash-Next from the IQ2_XS GGUF (preview)
rem   qwen38-flash-next-iq3 tuned (default)  <- the same model from Unsloth's UD-IQ3_XXS GGUF (preview)
rem   glimmer15         tuned (default)      <- Meta's Muse Glimmer 1.5 30B (INT4 QAT): text only, one request (NINFER_CONCURRENCY=1-8: that many)
rem   glimmer15-uncensored tuned (default)   <- the same model and settings with an uncensoring LoRA applied to every request
rem   nemochonk         tuned (default)      <- Mistral 5 NemoChonk-Nano-95B-A7B, official MXFP4 (preview): four requests at once, text only
rem
rem Qwen4-35B-A3B (qwen4-35b-a3b, download-model.bat can fetch it) is not served here: it has been
rem measured on a Tesla V100 under Linux only (scripts/run-v100.sh), never on Windows or an RTX 3090,
rem so this launcher says so and stops rather than starting an untested setup.
rem
rem QWEN3.8-FLASH-NEXT-IQ3 is the same model quantized at 3 bits per routed weight (Unsloth Dynamic
rem v3.1 UD-IQ3_XXS). It reads better than the IQ2_XS build on every text measured, at a lower decode
rem speed, and needs the same 64 GB of RAM: its experts do not all fit beside Windows, so it runs with
rem --partial-ram-residency (the hottest experts live in VRAM, the rest pinned in RAM) and takes text
rem only. Everything below applies to both builds except the file names and images.
rem
rem QWEN3.8-FLASH-NEXT: one request at a time (NINFER_CONCURRENCY=N: N, up to 8), 32,768 tokens of context, INT8 KV, prefix reuse from
rem a 4 GiB Host cache (a conversation's next turn prefills only what is new; NINFER_PREFIX_CACHE=off
rem turns it off, NINFER_HOST_CONTEXT_MIB sizes it, NINFER_CONTEXT_NVME_MIB adds a disk tier,
rem NINFER_CONTEXT_STORE keeps it across restarts). MTP speculation (up to 3 drafts, 1.4x decode) is
rem on when the model is qwen4exp-iq2xs-mtp.ninfer or qwen4exp-iq2xs-mtp-vision.ninfer, preferred in
rem that order (vision first) when they sit beside the plain qwen4exp-iq2xs.ninfer; NINFER_SPEC=none
rem turns it off. Images are accepted with a -vision model (NINFER_VISION=off: text only). It pins all 33 GiB
rem of routed experts in host RAM and caches the most-used ones in VRAM; startup refuses, saying how
rem much is missing, when Windows cannot keep 2 GiB free beside them. The expert cache's state is
rem saved beside the model, so the second start is warm. NINFER_CONTEXT overrides the context.
rem The 29 GB n-gram volume (<model>.ngram) is read on every prompt, so keep it on the fastest drive:
rem with the model on a SATA SSD, a copy of only the volume on NVMe prefilled 1.1-1.4x faster.
rem Point NINFER_NGRAM_VOLUME at that copy (the 40 GB model can stay where it is):
rem
rem   set NINFER_NGRAM_VOLUME=C:\ninfer-models\qwen4exp\qwen4exp-iq2xs.ninfer.ngram
rem
rem One copy serves both the plain and the -mtp artifact when the -mtp one was converted with
rem --ngram-reuse, as docs\weight-conversion.md shows; the server refuses a volume from another
rem conversion.
rem
rem `tuned` is the recommended profile: rk4v4 KV, speculation plus the draft head, the memory
rem flags, vision in overlay residency, and an 8 GiB pinned Host context budget for the cache.
rem `int8` and `c8` are the older reference profiles for the 27B -- one user at 64K of INT8 KV
rem (the quality default), and eight lanes at 8K -- with every serving flag fixed.
rem
rem Every measurement behind these defaults, the memory model, and the reasoning for each flag are
rem in docs\maintainer\launcher-profiles.md. What follows is what you need to run it.
rem
rem PROFILE FILES. Each profile's fixed flags are a `ninfer-serve --config` file under profiles\
rem (profiles\<model>-<profile>[-<spec>].json), shared with run.sh, so Windows and Linux serve the
rem same flag set. What stays here is what differs between the two or is decided at start: the
rem context, KV pool and lanes of the `tuned` profiles, n-gram copies, vision, the Host context
rem budget, the sampling guard, the context fit and the host retry, and Flash-Next's speculation,
rem vision and cache. An environment override is passed after --config, where it wins over the file.
rem
rem QWEN3.8-27B, `tuned`: two flag sets, each measured (docs\performance.md, "Recommended
rem configurations"), chosen with NINFER_SPEC. The default is the fast one.
rem
rem   NINFER_SPEC=dflash2 (default): fastest at one stream, up to 188,416 tokens of context
rem     (profiles\qwen38-27b-tuned-dflash2.json, plus --ngram-draft-tokens 15 and vision)
rem
rem   NINFER_SPEC=mtp: the full 262,144-token native context, two lanes sharing it, still fast
rem     (profiles\qwen38-27b-tuned-mtp.json, plus vision)
rem
rem   set NINFER_SPEC=mtp && run.bat qwen38-27b
rem
rem   MTP accepts NINFER_DRAFT_TOKENS up to 15. Three suits chat and prose; for coding work that
rem   returns edited files, 11-15 decodes up to 1.85x faster (docs\performance.md has the table).
rem
rem rk4v4 KV (Lloyd-Max 4-bit keys) is 31%% smaller than rk8v4 at the same decode speed, for +0.10%%
rem perplexity over it. Measured on a desktop RTX 3090 (2026-10-02, 1.6 GiB held by the desktop), the
rem DFlash2 set starts at 188,416 tokens with 721 MiB to spare and is refused at 196,608; its draft
rem weights are why it stops short of 262,144. Re-measured 2026-11-26 with the desktop holding 1.5 GiB:
rem 188,416 starts with 1.48-1.61 GiB free with the hot embedding rows below and fits to 182,272
rem without them; 196,608 started once in two tries. The mtp set starts at 262,144 with two lanes and 1.90 GiB to spare. `none` is the mtp set without speculation.
rem
rem Every qwen38-27b profile but `none` (not qwen38-27b-qad: its embedding is Q8) keeps only the token embedding's first 8,192 rows in VRAM (hot-embedding-rows in
rem the profile file): the rest of the table is read from pinned RAM, with the same output bit for bit
rem and no measured speed change, and the 622 MiB freed goes to the KV cache. NINFER_HOT_EMBEDDING_ROWS=0
rem keeps the whole table in VRAM; NINFER_EMBEDDING_Q4/Q6 turn it off (the server refuses the pair).
rem
rem SHARED POOL. NINFER_SPEC=mtp with NINFER_CONCURRENCY=3 or more caps each request at 131,072 tokens
rem and sizes the lanes' shared KV pool to the card (--kv-capacity auto --device-state-slots 0), so
rem several long agent sessions run at once instead of queueing behind a pool of one context. One and
rem two lanes keep the pool of one context.
rem The qwen3_8_27b.ninfer that download-model.bat fetches is the DFlash2 bundle and carries the
rem MTP weights too, so one file serves both. It stores the embedding as Q4 and the head as Q6, so
rem the --embedding-q4 and --lm-head-q6 load-time transcodes the upstream file needed are not passed.
rem
rem OVERRIDES, from the environment. All profiles: NINFER_MODEL (artifact path), NINFER_MODEL_DIR,
rem NINFER_SERVER, NINFER_HOST, NINFER_PORT, NINFER_ALLOWED_HOST (more names the server answers to
rem without a key, e.g. "gpubox.lan,ninfer.example", comma- or space-separated; each becomes
rem --allowed-host), NINFER_GRAFT_DIR (phantom-kv graft directory),
rem NINFER_GRAFTS (set to "off" to disable graft loading), NINFER_DEFAULT_GRAFT (set to "on" to
rem apply the loaded graft to every request that names none, or to a graft selection, NAME or
rem NAME+NAME, passed as --default-graft), NINFER_GRAFT (one more graft as NAME=PATH, passed as
rem --graft: a GGUF control vector such as a refusal-direction vector, or a phantom-kv graft),
rem NINFER_LORA (a PEFT LoRA adapter as
rem NAME=PATH, PATH an adapter directory; passed as --lora, dense models only), NINFER_DEFAULT_LORA
rem (adapter name requests get when they state none, --default-lora), NINFER_CHAT_TEMPLATE (path to a local
rem Jinja file, passed straight to --chat-template; overrides the artifact's built-in template).
rem `tuned` also: NINFER_CONTEXT,
rem NINFER_CONCURRENCY, NINFER_KV_DTYPE, NINFER_SPEC, NINFER_DRAFT_TOKENS, NINFER_PREFILL_CHUNK,
rem NINFER_NGRAM (on^|off; n-gram copy drafting, on with DFlash2 at one or two lanes), NINFER_VISION (on^|off), NINFER_VISION_RESIDENCY, NINFER_HOST_CONTEXT_MIB (8192), NINFER_MIN_P (0.03) and
rem NINFER_PRESENCE_PENALTY (0.5), the loop guard ("default" keeps the registered preset).
rem
rem SERVING KNOBS, `tuned` only. Each is passed to ninfer-serve only when set, so leaving them all
rem unset keeps the profile exactly as measured; `ninfer-serve --help` says what each one does.
rem   NINFER_AUTO_HOST_CACHE=on           --auto-host-cache              size the Host context budget from free
rem                                                                      RAM instead of NINFER_HOST_CONTEXT_MIB
rem     NINFER_HOST_CACHE_PERCENT         --host-cache-percent N         share of free RAM to use (1-100)
rem     NINFER_HOST_CACHE_RESERVE_MIB     --host-cache-reserve-mib N     RAM to always leave free
rem     NINFER_HOST_CACHE_MAX_MIB         --host-cache-max-mib N         hard cap on pinned RAM
rem   NINFER_MAX_OUTPUT_TOKENS            --max-output-tokens N          cap every request's output budget
rem   NINFER_MLP_A8_DECODE=on             --mlp-a8-decode                INT8-activation MLP decode
rem   NINFER_NUMERIC_TRIPWIRE=on          --numeric-tripwire             debug: log the first NaN/Inf/overflow
rem                                                                      a decode round produces (off = free)
rem   NINFER_REASONING_LOOP=stop^|conclude --reasoning-loop MODE         end (stop) or close the thinking
rem                                                                      (conclude) when it keeps repeating
rem                                                                      whole passages; off (the default)
rem                                                                      leaves thinking unguarded
rem   NINFER_CONTEXT_STORE               --context-store DIR            keep the context cache across restarts
rem                                                                      and crashes (dflash2, mtp, none)
rem     NINFER_CONTEXT_STORE_MAX_GIB      --context-store-max-gib N      disk budget for the store
rem
rem EVERY OTHER ninfer-serve FLAG, all profiles. A flag with no launcher variable of its own is read
rem from NINFER_^<FLAG^>: the flag name upper-cased, dashes to underscores (--prefill-stall-budget-ms
rem is NINFER_PREFILL_STALL_BUDGET_MS). Each is passed only when set, so unset keeps the profile as
rem measured; `ninfer-serve --help` says what each one does. A flag the profile itself sets
rem (--max-concurrency, --kv-capacity, --gdn-state-fp16, ...) has its own variable above or none.
rem A variable here is appended after the profile's own arguments, so it wins over a value the profile
rem sets (the c8 profile's --device-state-slots).
rem   value:  DEVICE_STATE_SLOTS API_KEY MODEL_ID LOG_LEVEL LOG_STATS_INTERVAL_MS REQUEST_LOG_JSONL DEVICE
rem           DEFAULT_MAX_TOKENS DEFAULT_THINKING_BUDGET REASONING_EFFORT
rem           TEMPERATURE TOP_P TOP_K FREQUENCY_PENALTY SEED NGRAM_MIN_MATCH
rem           MAX_REQUEST_MIB MEDIA_CACHE_MIB MEDIA_LIVE_MIB MEDIA_PREPROCESS_THREADS VISION_MAX_MERGED
rem           RESPONSE_STORE_MAX_RECORDS RESPONSE_STORE_MAX_MIB CONTEXT_COST_PRESETS
rem           PREFILL_STALL_BUDGET_MS YIELD_LONG_PREFILL_MS PREFILL_DECODE_SHARE PREFILL_LAYER_SLICES
rem           HOT_EMBEDDING_ROWS (the qwen38-27b profiles keep 8192 of the token embedding's rows in VRAM; 0: all)
rem           PROGRESS_ANCHOR_TOKENS SLEEP_IDLE_SECONDS SUSPEND_SNAPSHOT SUSPEND_WEIGHTS
rem           CONTEXT_STORE_TTL_HOURS CONTEXT_STORE_IDLE_SECONDS CONTEXT_STORE_RESTORE_SECONDS
rem           CONTEXT_STORE_FLUSH_SECONDS CONTEXT_STORE_PEER_POLL_MS CONTEXT_STORE_S3_ENDPOINT
rem           CONTEXT_STORE_S3_BUCKET CONTEXT_STORE_S3_PREFIX CONTEXT_STORE_S3_REGION
rem           CONTEXT_STORE_S3_UPLOAD_DELAY_SECONDS PREFILL_ORDER HOST_PAUSE_RESERVE_MIB
rem           LOSSY_PREFILL_MIN_TOKENS (experimental; the model does not see part of a long cold
rem           prompt) and its tuning: LOSSY_PREFILL_KEEP _FILTER_LAYER _BLOCK _RECENT _HEAD
rem           _QUERY_ROWS _POOL_WINDOW _SKIP _STRATEGY _SUMMARY_MAX_TOKENS
rem           and for Qwen3.8-Flash-Next: DEVICES STAGE_LAYERS EXPERT_STATE VRAM_HEADROOM_MIB
rem           RAM_HEADROOM_MIB EXPERT_CACHE_MIB CONTEXT_NVME_DIR
rem   on^|off: CORS GREEDY NO_THINKING PRESERVE_THINKING TOLERANT_TOOL_CALLS NO_CUDA_GRAPH
rem           NO_PREFIX_REUSE NO_PREFILL_A8 NO_PREFILL_CUBLAS NO_PREFILL_CUBLAS_PROJECTIONS CONTEXT_STORE_COMPRESS
rem           NO_EXIT_ON_ENGINE_FAILURE ADMISSION_FIT_CHECK PROGRESS_ANCHORS_SHARED MODEL_SUSPEND
rem           NO_AUTO_RESUME LM_HEAD_Q4 LM_HEAD_Q6 EMBEDDING_Q4 EMBEDDING_Q6 NO_EXPERT_STATE LOSSY_PREFILL_SCOUT_A4
rem           REQUEST_LOG_LOSSY_DETAIL NO_MTP_CONSTRAINED
rem Not here: the repeatable --graft (see NINFER_GRAFTS, NINFER_GRAFT), --lora (see NINFER_LORA) and --context-store-peer, and router mode
rem (--models-*). The S3 store reads its credentials from the environment
rem (NINFER_S3_ACCESS_KEY_ID, NINFER_S3_SECRET_ACCESS_KEY), never from a flag.
rem Values are passed literally (percent signs, carets, ampersands and parentheses are safe); a value may
rem not contain a double quote.
rem
rem Each spec's defaults (context, lanes, chunk) are the ones measured to fit beside a desktop, which
rem holds roughly 1-1.5 GiB of the card.
rem
rem IF THE CARD IS BUSY. A desktop (or another job) holding VRAM can leave too little for the default
rem context. The `tuned` profiles' context is therefore a ceiling: the server is started with
rem --fit-context 32768 and, when the profile's context does not fit the GPU memory free at startup
rem with a 256 MiB safety margin, it starts at the largest context that does (a multiple of 1,024
rem tokens, at least 32,768) and prints one line saying so. If not even 32,768 tokens fit, it stops
rem and says how much memory is missing. Separately, if pinning the Host context budget fails (a
rem machine short of RAM), the launcher retries with half the budget, down to none. Values the
rem caller sets are honoured as given and fail loudly: an explicit NINFER_CONTEXT turns the fit off,
rem an explicit NINFER_HOST_CONTEXT_MIB (or NINFER_AUTO_HOST_CACHE=on) the host retry, and
rem NINFER_FALLBACK=off turns both off.
rem
rem Loopback by default. 0.0.0.0 publishes an unauthenticated OpenAI-compatible endpoint to every
rem network this machine is on, so it is opt-in per run rather than the shipped default:
rem
rem   set NINFER_HOST=0.0.0.0 && run.bat qwen38-27b
rem ---------------------------------------------------------------------------------------------

set "MODEL_KEY=%~1"
set "PROFILE=%~2"
rem Fit and host-retry eligibility, decided once on the first pass: only the tuned profile's
rem defaults may be second-guessed. A host-retry pass sets NINFER_HOST_CONTEXT_MIB itself and jumps
rem back to :model_known, so it must not count as the caller's choice.
if not defined NINFER_RUN_DECIDED (
  set "NINFER_RUN_DECIDED=1"
  set "HOST_RETRY=0"
  set "FIT=0"
  if "%NINFER_HOST_CONTEXT_MIB%"=="" if /i not "%NINFER_FALLBACK%"=="off" set "HOST_RETRY=1"
  if "%NINFER_CONTEXT%"=="" if /i not "%NINFER_FALLBACK%"=="off" set "FIT=1"
)
rem 32,768 tokens is the smallest context still worth serving; below it the server stops and says
rem how much memory is missing.
set "FIT_FLOOR=32768"
set "CONTEXT_WORD=context"
if "%FIT%"=="1" set "CONTEXT_WORD=context up to"
if "%PROFILE%"=="" set "PROFILE=tuned"
if "%MODEL_KEY%"=="" goto :choose_model
:model_resolve
if /i "%MODEL_KEY%"=="-h" goto :help
if /i "%MODEL_KEY%"=="--help" goto :help
if /i "%MODEL_KEY%"=="qwen38-27b" (
  set "ARTIFACT=qwen3_8_27b.ninfer"
  set "TITLE=Qwen3.8-27B"
  set "GRAFT_FILE=godmode_q38_trained.bin"
  goto :model_known
)
if /i "%MODEL_KEY%"=="qwen38-27b-qad" (
  set "ARTIFACT=qwen3_8_27b_nvfp4_qad.ninfer"
  set "TITLE=Qwen3.8-27B (NVIDIA NVFP4 QAD)"
  goto :model_known
)
if /i "%MODEL_KEY%"=="qwen36-35b-a3b" (
  set "ARTIFACT=qwen3_6_35b_a3b.ninfer"
  set "TITLE=Qwen3.6-35B-A3B"
  goto :model_known
)
if /i "%MODEL_KEY%"=="qwen38-flash-next" (
  set "ARTIFACT=qwen4exp-iq2xs.ninfer"
  set "TITLE=Qwen3.8-Flash-Next (IQ2_XS)"
  goto :model_known
)
if /i "%MODEL_KEY%"=="qwen38-flash-next-iq3" (
  set "ARTIFACT=qwen4exp-ud-iq3xxs-mtp-vision.ninfer"
  set "TITLE=Qwen3.8-Flash-Next (Unsloth UD-IQ3_XXS)"
  goto :model_known
)
if /i "%MODEL_KEY%"=="glimmer15" (
  set "ARTIFACT=glimmer15.ninfer"
  set "TITLE=Muse Glimmer 1.5 30B"
  goto :model_known
)
if /i "%MODEL_KEY%"=="glimmer15-uncensored" (
  set "ARTIFACT=glimmer15.ninfer"
  set "TITLE=Muse Glimmer 1.5 30B, uncensored"
  goto :model_known
)
if /i "%MODEL_KEY%"=="nemochonk" (
  set "ARTIFACT=nemochonk-mxfp4.ninfer"
  set "TITLE=NemoChonk-Nano-95B-A7B (Mistral 5 Nano)"
  goto :model_known
)
if /i "%MODEL_KEY%"=="qwen4-35b-a3b" goto :model_v100_only
echo Unknown model: %MODEL_KEY% 1>&2
call :usage 1>&2
exit /b 2

:model_v100_only
echo Qwen4-35B-A3B is not served by run.bat yet. It has been measured on a Tesla V100 under Linux 1>&2
echo only, and has not been run on Windows or an RTX 3090. Serve it on a Linux machine with a V100 1>&2
echo with:  scripts/run-v100.sh qwen4-35b-a3b 1>&2
exit /b 2

:choose_model
rem Double-clicked from Explorer there is no argument to give, so ask. choice exits 255 when it has
rem no console to read from; that must not silently pick a model.
echo Which model?
echo   1  Qwen3.8-27B  (recommended)
echo   2  Qwen3.6-35B-A3B
echo   3  Qwen3.8-Flash-Next  (preview: one request at a time, 32K context; NINFER_CONCURRENCY=2 to 8 for more)
echo   4  Qwen3.8-Flash-Next, Unsloth UD-IQ3_XXS  (preview: better text quality, about half the speed, no images)
echo   5  Qwen3.8-27B, NVIDIA NVFP4 QAD  (preview: closer to full precision, slower; not yet measured on the RTX 3090)
echo   6  Muse Glimmer 1.5 30B  (Meta's dense 30B: text only; NINFER_CONCURRENCY=1-8 for that many requests)
echo   7  Mistral 5 NemoChonk-Nano-95B-A7B  (preview: four requests at once, text only; keep the model on NVMe)
echo   8  Muse Glimmer 1.5 30B, uncensored  (the same model with an adapter that removes most refusals)
choice /c 12345678 /n /m "Choose 1-8: "
if errorlevel 255 exit /b 2
if errorlevel 8 (
  set "MODEL_KEY=glimmer15-uncensored"
) else if errorlevel 7 (
  set "MODEL_KEY=nemochonk"
) else if errorlevel 6 (
  set "MODEL_KEY=glimmer15"
) else if errorlevel 5 (
  set "MODEL_KEY=qwen38-27b-qad"
) else if errorlevel 4 (
  set "MODEL_KEY=qwen38-flash-next-iq3"
) else if errorlevel 3 (
  set "MODEL_KEY=qwen38-flash-next"
) else if errorlevel 2 (
  set "MODEL_KEY=qwen36-35b-a3b"
) else (
  set "MODEL_KEY=qwen38-27b"
)
goto :model_resolve

:help
call :usage
exit /b 0

:model_known
rem Two layouts share this launcher. In the release archive it sits at the archive root beside
rem models\, which is what download-model.bat writes to there. In a checkout it sits in scripts\,
rem one level under the repo root, and models\ (see .gitignore) is beside the repo root, not beside
rem this script -- a directory named scripts with a CMakeLists.txt above it tells the two apart (a
rem bare CMakeLists.txt probe would misfire on an archive unpacked beneath any source tree). This
rem must agree with download-model.bat's own default, which uses the same rule.
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
for %%I in ("%~dp0.") do set "SCRIPT_DIRNAME=%%~nxI"
set "MODEL_DIR=%~dp0models"
if /i "%SCRIPT_DIRNAME%"=="scripts" if exist "%ROOT%\CMakeLists.txt" set "MODEL_DIR=%ROOT%\models"
set "MODEL=%MODEL_DIR%\%ARTIFACT%"
rem An explicit NINFER_MODEL_DIR is taken verbatim and never probed, as in run.sh, so a model
rem downloaded there with download-model.bat is found here.
if not "%NINFER_MODEL_DIR%"=="" set "MODEL=%NINFER_MODEL_DIR%\%ARTIFACT%"
set "HOST=127.0.0.1"
set "PORT=8080"
rem The profile files sit beside this launcher in both layouts: scripts\profiles in a checkout, and
rem profiles\ at the root of the release archive.
set "PROFILES_DIR=%~dp0profiles"
if not "%NINFER_MODEL%"=="" set "MODEL=%NINFER_MODEL%"
if not "%NINFER_HOST%"=="" set "HOST=%NINFER_HOST%"
if not "%NINFER_PORT%"=="" set "PORT=%NINFER_PORT%"
rem Names for the Host check (a DNS alias, a proxy's public name), one --allowed-host each.
rem ninfer-serve refuses a value that is not a plain host name or address, naming it. A "*" or "?"
rem is refused here instead: "for" would treat it as a file pattern and silently drop it.
set "ALLOWED_HOST_ARGS="
if "%NINFER_ALLOWED_HOST%"=="" goto :allowed_host_done
echo(%NINFER_ALLOWED_HOST%| findstr /r "[*?]" >nul
if not errorlevel 1 (
  echo NINFER_ALLOWED_HOST takes plain host names, not wildcards: %NINFER_ALLOWED_HOST%
  exit /b 1
)
for %%H in (%NINFER_ALLOWED_HOST%) do call set "ALLOWED_HOST_ARGS=%%ALLOWED_HOST_ARGS%% --allowed-host %%H"
:allowed_host_done

set "SERVER=%ROOT%\build-ninja\apps\ninfer-serve.exe"
if not exist "%SERVER%" set "SERVER=%~dp0ninfer-serve.exe"
if not "%NINFER_SERVER%"=="" set "SERVER=%NINFER_SERVER%"

rem Phantom-KV graft: default directory is artifacts\grafts in this repo. The graft
rem file name is set per model key above. NINFER_GRAFTS=off disables graft loading entirely;
rem NINFER_GRAFT_DIR overrides where to look.
set "GRAFT_DIR=%ROOT%\artifacts\grafts"
if not "%NINFER_GRAFT_DIR%"=="" set "GRAFT_DIR=%NINFER_GRAFT_DIR%"

rem The profile fixes the whole serving shape. LABEL is the banner; PROFILE_FILE is the profile
rem file (--config) and PROFILE_ARGS everything after it on the command line. Values below use ^|
rem for the separator: a bare pipe inside an expanded variable would be parsed as a pipe when echoed.
set "LABEL="
set "PROFILE_FILE="
set "PROFILE_ARGS="
set "PREFILL_NOTE="
set "HINT="
set "NGRAM_VOLUME_ARGS="
set "NGRAM_VOLUME_NOTE="
rem Only Flash-Next has an n-gram volume, so refuse rather than ignore the variable elsewhere.
rem Branch with goto rather than a parenthesised block, so the variable's value never sits inside one.
if "%NINFER_NGRAM_VOLUME%"=="" goto :ngram_guard_done
if /i "%MODEL_KEY%"=="qwen38-flash-next" goto :ngram_guard_done
if /i "%MODEL_KEY%"=="qwen38-flash-next-iq3" goto :ngram_guard_done
echo NINFER_NGRAM_VOLUME is for the qwen38-flash-next models only; clear it to serve %MODEL_KEY% 1>&2
exit /b 2
:ngram_guard_done
set "REASONING_LOOP="
set "LOOP_NOTE="
set "FN_SAMPLING_ARGS="
if /i "%MODEL_KEY%/%PROFILE%"=="qwen38-27b/tuned" goto :profile_27b_tuned
if /i "%MODEL_KEY%/%PROFILE%"=="qwen38-27b-qad/tuned" goto :profile_27b_qad_tuned
if /i "%MODEL_KEY%/%PROFILE%"=="qwen36-35b-a3b/tuned" goto :profile_35b_tuned
if /i "%MODEL_KEY%/%PROFILE%"=="qwen38-flash-next/tuned" goto :profile_flash_next
if /i "%MODEL_KEY%/%PROFILE%"=="qwen38-flash-next-iq3/tuned" goto :profile_flash_next
if /i "%MODEL_KEY%/%PROFILE%"=="glimmer15/tuned" goto :profile_glimmer
if /i "%MODEL_KEY%/%PROFILE%"=="glimmer15-uncensored/tuned" goto :profile_glimmer
if /i "%MODEL_KEY%/%PROFILE%"=="nemochonk/tuned" goto :profile_nemochonk
if /i "%MODEL_KEY%/%PROFILE%"=="qwen38-27b/int8" goto :profile_27b_int8
if /i "%MODEL_KEY%/%PROFILE%"=="qwen38-27b/c8" goto :profile_27b_c8
echo Model %MODEL_KEY% has no profile %PROFILE% 1>&2
call :usage 1>&2
exit /b 2

:profile_27b_tuned
rem The speculative backend fixes everything that has to move with it, so each has its own file: the
rem prefill chunk (the cuBLAS route's workspace scales with it) and the draft count there, the
rem context that fits here (it is smaller than Linux's beside a desktop). The overrides are applied
rem after these defaults, so an explicit NINFER_CONTEXT or NINFER_PREFILL_CHUNK always wins.
set "SPEC=dflash2"
if not "%NINFER_SPEC%"=="" set "SPEC=%NINFER_SPEC%"
if /i "%SPEC%"=="dflash2" goto :spec_dflash2
if /i "%SPEC%"=="mtp" goto :spec_mtp
if /i "%SPEC%"=="none" goto :spec_none
echo NINFER_SPEC must be dflash2, mtp or none, got %SPEC% 1>&2
exit /b 2

:spec_dflash2
set "SPEC=dflash2"
set "CONTEXT=188416"
set "CONCURRENCY=1"
goto :spec_done

:spec_mtp
set "SPEC=mtp"
set "CONTEXT=262144"
set "CONCURRENCY=2"
goto :spec_done

:spec_none
set "SPEC=none"
set "CONTEXT=262144"
set "CONCURRENCY=2"

:spec_done
set "PROFILE_FILE=%PROFILES_DIR%\qwen38-27b-tuned-%SPEC%.json"
call :read_profile || exit /b 1
if not "%NINFER_DRAFT_TOKENS%"=="" set "DRAFT_TOKENS=%NINFER_DRAFT_TOKENS%"
if not "%NINFER_CONTEXT%"=="" set "CONTEXT=%NINFER_CONTEXT%"
if not "%NINFER_CONCURRENCY%"=="" set "CONCURRENCY=%NINFER_CONCURRENCY%"
if not "%NINFER_KV_DTYPE%"=="" set "KV_DTYPE=%NINFER_KV_DTYPE%"
if not "%NINFER_PREFILL_CHUNK%"=="" set "PREFILL_CHUNK=%NINFER_PREFILL_CHUNK%"
rem SHARED POOL: MTP at three or more lanes serves several long sessions at once. A pool of one context
rem runs only as many of them as fit it, so here each request is capped at 131,072 tokens and the pool
rem is sized to the card (--kv-capacity auto, with no device state slots beyond the active ones): four
rem agent sessions of 75-84K tokens all ran at once (docs\performance.md, "Shared KV pool"). It needs no
rem context fit (the server refuses --fit-context with an automatic pool). NINFER_CONTEXT sets the
rem per-request cap, NINFER_DEVICE_STATE_SLOTS the slots.
set "KV_CAPACITY=%CONTEXT%"
set "POOL_ARGS="
set "SHARED_POOL=0"
if /i "%SPEC%"=="mtp" if %CONCURRENCY% GEQ 3 set "SHARED_POOL=1"
if "%SHARED_POOL%"=="0" goto :shared_pool_done
if "%NINFER_CONTEXT%"=="" set "CONTEXT=131072"
set "KV_CAPACITY=auto"
set "POOL_ARGS= --device-state-slots 0"
set "FIT=0"
set "CONTEXT_WORD=context"
:shared_pool_done
rem N-gram copy drafting rides on DFlash2 and is on at one and two lanes: +42%% decode at one lane on
rem agent traffic that writes back files it has read, +15%% batch throughput at two, where a lane
rem without a copy is widened only as far as its own balance allows (about 3%% of its round time).
rem Three or more lanes never copy, so it stays off there unless NINFER_NGRAM=on.
set "NGRAM=off"
if /i "%SPEC%"=="dflash2" if "%CONCURRENCY%"=="1" set "NGRAM=on"
if /i "%SPEC%"=="dflash2" if "%CONCURRENCY%"=="2" set "NGRAM=on"
if not "%NINFER_NGRAM%"=="" set "NGRAM=%NINFER_NGRAM%"
if /i not "%NGRAM%"=="on" if /i not "%NGRAM%"=="off" (
  echo NINFER_NGRAM must be on or off, got %NGRAM% 1>&2
  exit /b 2
)
if /i "%NGRAM%"=="on" if /i not "%SPEC%"=="dflash2" (
  echo NINFER_NGRAM=on needs NINFER_SPEC=dflash2 1>&2
  exit /b 2
)
set "SPEC_ARGS="
if /i "%NGRAM%"=="on" set "SPEC_ARGS= --ngram-draft-tokens 15"
call :tuned_overrides
if /i "%SPEC%"=="dflash2" set "SPEC_LABEL=DFlash2 K=%DRAFT_TOKENS% + draft head"
if /i "%NGRAM%"=="on" set "SPEC_LABEL=%SPEC_LABEL% + n-gram copies"
if /i "%SPEC%"=="mtp" set "SPEC_LABEL=MTP%DRAFT_TOKENS% + draft head, full context"
if "%SHARED_POOL%"=="1" set "SPEC_LABEL=MTP%DRAFT_TOKENS% + draft head"
if /i "%SPEC%"=="none" set "SPEC_LABEL=no speculation"
set "PROFILE_ARGS=--max-concurrency %CONCURRENCY% --max-context %CONTEXT% --kv-capacity %KV_CAPACITY%%POOL_ARGS%%OVERRIDE_ARGS%%SPEC_ARGS%"
set "LABEL=C%CONCURRENCY%  ^|  %CONTEXT_WORD% %CONTEXT%  ^|  %KV_DTYPE% KV  ^|  %SPEC_LABEL%"
if "%SHARED_POOL%"=="1" set "LABEL=C%CONCURRENCY%  ^|  context %CONTEXT% per request, KV pool sized to the card  ^|  %KV_DTYPE% KV  ^|  %SPEC_LABEL%"
set "PREFILL_NOTE=Prefill: cuBLAS route, chunk %PREFILL_CHUNK%"
if /i "%SPEC%"=="dflash2" set "HINT=Need the full 262K context or a second lane? Set NINFER_SPEC=mtp: slower decode."
goto :profile_tuned_common

:profile_27b_qad_tuned
rem NVIDIA's quantization-aware-distilled NVFP4/FP8 weights: closer to BF16, slower to decode. MTP3 is
rem the default; since revision 2026-11-27 the artifact also carries the Q4/Q5 build's DFlash2 drafter
rem (NINFER_SPEC=dflash2: faster on code and JSON, slower on prose). Overlay vision borrows its window
rem from the speculative weights. Measured on the Tesla V100 only; not yet on the RTX 3090.
set "SPEC=mtp"
if not "%NINFER_SPEC%"=="" set "SPEC=%NINFER_SPEC%"
if /i not "%SPEC%"=="mtp" if /i not "%SPEC%"=="dflash2" (
  echo NINFER_SPEC must be mtp or dflash2 for qwen38-27b-qad, got %SPEC% 1>&2
  exit /b 2
)
set "CONTEXT=262144"
set "CONCURRENCY=2"
set "PROFILE_FILE=%PROFILES_DIR%\qwen38-27b-qad-tuned-%SPEC%.json"
call :read_profile || exit /b 1
if not "%NINFER_DRAFT_TOKENS%"=="" set "DRAFT_TOKENS=%NINFER_DRAFT_TOKENS%"
if not "%NINFER_CONTEXT%"=="" set "CONTEXT=%NINFER_CONTEXT%"
if not "%NINFER_CONCURRENCY%"=="" set "CONCURRENCY=%NINFER_CONCURRENCY%"
if not "%NINFER_KV_DTYPE%"=="" set "KV_DTYPE=%NINFER_KV_DTYPE%"
if not "%NINFER_PREFILL_CHUNK%"=="" set "PREFILL_CHUNK=%NINFER_PREFILL_CHUNK%"
rem As run.sh: n-gram copies ride on DFlash2, on at one and two lanes.
set "NGRAM=off"
if /i "%SPEC%"=="dflash2" if "%CONCURRENCY%"=="1" set "NGRAM=on"
if /i "%SPEC%"=="dflash2" if "%CONCURRENCY%"=="2" set "NGRAM=on"
if not "%NINFER_NGRAM%"=="" set "NGRAM=%NINFER_NGRAM%"
if /i not "%NGRAM%"=="on" if /i not "%NGRAM%"=="off" (
  echo NINFER_NGRAM must be on or off, got %NGRAM% 1>&2
  exit /b 2
)
if /i "%NGRAM%"=="on" if /i not "%SPEC%"=="dflash2" (
  echo NINFER_NGRAM=on needs NINFER_SPEC=dflash2 1>&2
  exit /b 2
)
set "SPEC_ARGS="
if /i "%NGRAM%"=="on" set "SPEC_ARGS= --ngram-draft-tokens 15"
call :tuned_overrides
if /i "%SPEC%"=="mtp" set "SPEC_LABEL=MTP%DRAFT_TOKENS% + draft head, full context"
if /i "%SPEC%"=="dflash2" set "SPEC_LABEL=DFlash2 K=%DRAFT_TOKENS% + draft head"
if /i "%NGRAM%"=="on" set "SPEC_LABEL=%SPEC_LABEL% + n-gram copies"
set "PROFILE_ARGS=--max-concurrency %CONCURRENCY% --max-context %CONTEXT% --kv-capacity %CONTEXT%%OVERRIDE_ARGS%%SPEC_ARGS%"
set "LABEL=C%CONCURRENCY%  ^|  %CONTEXT_WORD% %CONTEXT%  ^|  %KV_DTYPE% KV  ^|  %SPEC_LABEL%"
set "PREFILL_NOTE=Prefill: cuBLAS route, chunk %PREFILL_CHUNK%"
goto :profile_tuned_common

:profile_35b_tuned
rem rk4v4 KV fits the full native context with two lanes beside a desktop on the default prefill
rem route (three measured to start, 2026-09-24; rk8v4 managed 147,456 with one); the cuBLAS route
rem below trades some of it for prefill speed. DFlash2 is a 27B-only backend. Lanes share the
rem one --kv-capacity pool: any request may use all 262,144 tokens, but the lanes' requests together
rem hold at most that many at a time.
set "SPEC=mtp"
if not "%NINFER_SPEC%"=="" set "SPEC=%NINFER_SPEC%"
rem cuBLAS prefill at chunk 4096 (the profile file): 8,848 tok/s on a 4K prompt against 5,470 at the
rem old default-route chunk 512 (2026-10-02). Its larger runtime reservation is what costs context:
rem beside a desktop holding 1.3 GiB the old profile started at 262,144 with 154 MiB free, while this
rem one is refused at 229,376 (27 MB short) and starts at 212,992 with 220 MiB free, so that is the
rem default. For the full 262,144, set NINFER_PREFILL_CHUNK=1024 (7,140 tok/s, fits with 138 MiB free).
set "CONTEXT=212992"
set "CONCURRENCY=2"
rem DFlash2 is 27B-only and n-gram copy rounds ride on it, so refuse rather than ignore the flag.
if "%NINFER_NGRAM%"=="" goto :ngram35_done
if /i "%NINFER_NGRAM%"=="off" goto :ngram35_done
if /i "%NINFER_NGRAM%"=="on" (
  echo NINFER_NGRAM=on needs NINFER_SPEC=dflash2, which only qwen38-27b has 1>&2
  exit /b 2
)
echo NINFER_NGRAM must be on or off, got %NINFER_NGRAM% 1>&2
exit /b 2
:ngram35_done
if /i "%SPEC%"=="mtp" goto :spec35_mtp
if /i "%SPEC%"=="none" goto :spec35_none
echo NINFER_SPEC must be mtp or none, got %SPEC% 1>&2
exit /b 2
:spec35_mtp
set "SPEC=mtp"
set "SPEC_LABEL=MTP3 + draft head"
goto :spec35_done
:spec35_none
set "SPEC=none"
set "SPEC_LABEL=no speculation"
:spec35_done
set "PROFILE_FILE=%PROFILES_DIR%\qwen36-35b-a3b-tuned-%SPEC%.json"
call :read_profile || exit /b 1
if not "%NINFER_DRAFT_TOKENS%"=="" set "DRAFT_TOKENS=%NINFER_DRAFT_TOKENS%"
if not "%NINFER_CONTEXT%"=="" set "CONTEXT=%NINFER_CONTEXT%"
if not "%NINFER_CONCURRENCY%"=="" set "CONCURRENCY=%NINFER_CONCURRENCY%"
if not "%NINFER_KV_DTYPE%"=="" set "KV_DTYPE=%NINFER_KV_DTYPE%"
if not "%NINFER_PREFILL_CHUNK%"=="" set "PREFILL_CHUNK=%NINFER_PREFILL_CHUNK%"
call :tuned_overrides
if /i "%SPEC%"=="mtp" set "SPEC_LABEL=MTP%DRAFT_TOKENS% + draft head"
set "PROFILE_ARGS=--max-concurrency %CONCURRENCY% --max-context %CONTEXT% --kv-capacity %CONTEXT%%OVERRIDE_ARGS%"
set "LABEL=C%CONCURRENCY%  ^|  %CONTEXT_WORD% %CONTEXT%  ^|  %KV_DTYPE% KV  ^|  %SPEC_LABEL%"
goto :profile_tuned_common

:profile_flash_next
rem The serving shape this release supports: INT8 KV and one lane, or two (NINFER_CONCURRENCY=2: two
rem requests decode in the same rounds; docs\maintainer\flash-next-plan.md has the measurements). The
rem step-down ladder does not apply (its refusals are another model's); a refusal here says what to
rem change. PROFILE is renamed so the tuned profiles' cache and sampling notes are not printed for it.
set "LADDER=0"
set "PROFILE=flash-next"
rem Two builds share this block. The IQ2_XS build (the first, GSQ-RCO) pins all its experts in host RAM.
rem The Unsloth UD-IQ3_XXS build (qwen38-flash-next-iq3) is 3 bits per routed weight, so its experts do
rem not fit beside Windows on a 64 GB machine: --partial-ram-residency keeps the hottest in VRAM and
rem pins only the rest. That mode does not take images (--vision is refused with it), so the build runs
rem text only whatever the file carries, and its n-gram volume is the IQ2_XS build's (the same table).
set "FN_BASE=qwen4exp-iq2xs"
set "FN_IQ3=0"
set "FN_PARTIAL=0"
set "FN_PARTIAL_ARGS="
if /i "%MODEL_KEY%"=="qwen38-flash-next-iq3" set "FN_BASE=qwen4exp-ud-iq3xxs"
if /i "%MODEL_KEY%"=="qwen38-flash-next-iq3" set "FN_IQ3=1"
rem NINFER_PARTIAL_RAM_RESIDENCY=off pins every expert instead (the full 42.3 GiB bank: about 50 GiB of
rem available RAM), which takes images and a context above 32,768 tokens.
if /i "%MODEL_KEY%"=="qwen38-flash-next-iq3" set "FN_PARTIAL=1"
if /i "%MODEL_KEY%"=="qwen38-flash-next-iq3" if /i "%NINFER_PARTIAL_RAM_RESIDENCY%"=="off" set "FN_PARTIAL=0"
if "%FN_PARTIAL%"=="1" set "FN_PARTIAL_ARGS=--partial-ram-residency"
if /i "%MODEL_KEY%"=="qwen38-flash-next-iq3" if not "%NINFER_PARTIAL_RAM_RESIDENCY%"=="" if /i not "%NINFER_PARTIAL_RAM_RESIDENCY%"=="on" if /i not "%NINFER_PARTIAL_RAM_RESIDENCY%"=="off" (
  echo NINFER_PARTIAL_RAM_RESIDENCY must be on or off, got %NINFER_PARTIAL_RAM_RESIDENCY% 1>&2
  exit /b 2
)
rem The file holds the INT8 KV, the prefill chunk and the request queue; the rest is chosen below.
set "PROFILE_FILE=%PROFILES_DIR%\qwen38-flash-next-tuned.json"
call :read_profile || exit /b 1
set "CONTEXT=32768"
if not "%NINFER_CONTEXT%"=="" set "CONTEXT=%NINFER_CONTEXT%"
rem MTP speculation needs the artifact converted with the drafter (--mtp-gguf). Without an explicit
rem NINFER_MODEL, that artifact is preferred when it sits beside the plain one; speculation is on
rem when the model is it. NINFER_SPEC=none turns it off, NINFER_SPEC=mtp forces it (a plain artifact
rem then refuses at startup with the conversion to run). A ceiling of 3 drafts measured best or tied
rem at 1K-32K (docs\maintainer\flash-next-plan.md, PR 13); each round drafts what acceptance pays for.
rem Image input needs the artifact converted with the vision tower (--mmproj); the one with the
rem drafter and the tower (%FN_BASE%-mtp-vision.ninfer) is preferred over the drafter-only one,
rem and --vision is passed when the model is a -vision artifact (NINFER_VISION=off drops it).
for %%F in ("%MODEL%") do set "MODEL_FOLDER=%%~dpF"
if "%NINFER_MODEL%"=="" if exist "%MODEL_FOLDER%%FN_BASE%-mtp.ninfer" set "MODEL=%MODEL_FOLDER%%FN_BASE%-mtp.ninfer"
if "%NINFER_MODEL%"=="" if exist "%MODEL_FOLDER%%FN_BASE%-mtp-vision.ninfer" set "MODEL=%MODEL_FOLDER%%FN_BASE%-mtp-vision.ninfer"
set "SPEC=none"
set "FN_VISION=off"
for %%F in ("%MODEL%") do if /i "%%~nF"=="%FN_BASE%-mtp" set "SPEC=mtp"
for %%F in ("%MODEL%") do if /i "%%~nF"=="%FN_BASE%-mtp-vision" set "SPEC=mtp"
for %%F in ("%MODEL%") do if /i "%%~nF"=="%FN_BASE%-mtp-vision" set "FN_VISION=on"
for %%F in ("%MODEL%") do if /i "%%~nF"=="%FN_BASE%-vision" set "FN_VISION=on"
if not "%NINFER_SPEC%"=="" set "SPEC=%NINFER_SPEC%"
rem The file carries the vision tower, but --partial-ram-residency does not load it: images stay off then
rem unless asked for, and asking is an error.
if "%FN_PARTIAL%"=="1" set "FN_VISION=off"
if not "%NINFER_VISION%"=="" set "FN_VISION=%NINFER_VISION%"
if "%FN_PARTIAL%"=="1" if /i "%FN_VISION%"=="on" (
  echo The Unsloth UD-IQ3_XXS build runs with --partial-ram-residency, which does not take images; set NINFER_PARTIAL_RAM_RESIDENCY=off ^(needs about 50 GiB of available RAM^) or use qwen38-flash-next. 1>&2
  exit /b 2
)
if /i not "%FN_VISION%"=="on" if /i not "%FN_VISION%"=="off" (
  echo NINFER_VISION must be on or off, got %FN_VISION% 1>&2
  exit /b 2
)
set "FN_VISION_ARGS="
set "FN_INPUT=text only"
if /i "%FN_VISION%"=="on" set "FN_VISION_ARGS=--vision"
if /i "%FN_VISION%"=="on" set "FN_INPUT=text and images"
set "DRAFT_TOKENS=3"
if not "%NINFER_DRAFT_TOKENS%"=="" set "DRAFT_TOKENS=%NINFER_DRAFT_TOKENS%"
set "SPEC_ARGS="
set "SPEC_LABEL=no speculation"
rem The two MTP-only options of the tuned profile ride with --spec mtp: the server refuses them without it, so
rem they cannot sit in the profile file (NINFER_SPEC=none and a drafter-less artifact start).
if /i "%SPEC%"=="mtp" set "SPEC_ARGS=--spec mtp --draft-tokens %DRAFT_TOKENS% --mtp-joint-acceptance --gdn-async-commit"
if /i "%SPEC%"=="mtp" set "SPEC_LABEL=MTP, up to %DRAFT_TOKENS% drafts"
if /i not "%SPEC%"=="mtp" if /i not "%SPEC%"=="none" (
  echo NINFER_SPEC must be mtp or none for Qwen3.8-Flash-Next, got %SPEC% 1>&2
  exit /b 2
)
rem Prefix reuse (the context cache): checkpoints of the conversation in a pinned Host tier beside the
rem experts, 4 GiB by default; the server shrinks it to what its RAM ledger can spare (off below
rem 512 MiB) and says so. NINFER_PREFIX_CACHE=off turns it off; NINFER_HOST_CONTEXT_MIB sets its size.
set "FN_CACHE=on"
if not "%NINFER_PREFIX_CACHE%"=="" set "FN_CACHE=%NINFER_PREFIX_CACHE%"
if /i not "%FN_CACHE%"=="on" if /i not "%FN_CACHE%"=="off" (
  echo NINFER_PREFIX_CACHE must be on or off, got %FN_CACHE% 1>&2
  exit /b 2
)
set "FN_CACHE_ARGS="
set "FN_CACHE_LABEL=prefix cache"
if not "%NINFER_HOST_CONTEXT_MIB%"=="" set "FN_CACHE_ARGS=--host-context-mib %NINFER_HOST_CONTEXT_MIB%"
rem NINFER_CONTEXT_NVME_MIB=N also keeps checkpoints in a scratch file of up to N MiB beside the model
rem (deleted at exit), the host cache its RAM cache; with NINFER_HOST_CONTEXT_MIB=0, disk only.
if not "%NINFER_CONTEXT_NVME_MIB%"=="" set "FN_CACHE_ARGS=%FN_CACHE_ARGS% --context-nvme-mib %NINFER_CONTEXT_NVME_MIB%"
if not "%NINFER_CONTEXT_NVME_MIB%"=="" set "FN_CACHE_LABEL=prefix cache + disk"
if /i "%FN_CACHE%"=="off" set "FN_CACHE_ARGS=--host-context-mib 0"
if /i "%FN_CACHE%"=="off" set "FN_CACHE_LABEL=no prefix cache"
rem NINFER_CONTEXT_STORE=DIR keeps the conversations across restarts (--context-store); not with the
rem cache off. The unquoted set form keeps metacharacters in the path inert (as below).
set "STORE_ARGS="
if /i "%FN_CACHE%"=="on" if not "%NINFER_CONTEXT_STORE%"=="" set STORE_ARGS=--context-store "%NINFER_CONTEXT_STORE%"
if /i "%FN_CACHE%"=="on" if not "%NINFER_CONTEXT_STORE%"=="" if not "%NINFER_CONTEXT_STORE_MAX_GIB%"=="" set STORE_ARGS=%STORE_ARGS% --context-store-max-gib %NINFER_CONTEXT_STORE_MAX_GIB%
set "FN_LANES=1"
if not "%NINFER_CONCURRENCY%"=="" set "FN_LANES=%NINFER_CONCURRENCY%"
for %%L in (1 2 3 4 5 6 7 8) do if "%FN_LANES%"=="%%L" goto :flash_next_lanes_done
echo NINFER_CONCURRENCY must be 1 to 8 for Qwen3.8-Flash-Next, got %FN_LANES% 1>&2
exit /b 2
:flash_next_lanes_done
set "FN_LANES_LABEL=one request"
if not "%FN_LANES%"=="1" set "FN_LANES_LABEL=up to %FN_LANES% requests at once"
set "PROFILE_ARGS=--max-concurrency %FN_LANES% --max-context %CONTEXT% --kv-capacity %CONTEXT% %SPEC_ARGS% %FN_VISION_ARGS% %FN_PARTIAL_ARGS% %FN_CACHE_ARGS%"
set "LABEL=%FN_LANES_LABEL%  ^|  context %CONTEXT%  ^|  INT8 KV  ^|  %FN_INPUT%, %SPEC_LABEL%  ^|  %FN_CACHE_LABEL%"
if "%FN_PARTIAL%"=="0" if /i "%FN_VISION%"=="off" if "%NINFER_VISION%"=="" set "HINT=Images: convert with --mtp-gguf and --mmproj to %FN_BASE%-mtp-vision.ninfer (docs\weight-conversion.md); this launcher then uses it."
if "%FN_PARTIAL%"=="0" if /i "%FN_VISION%"=="off" if "%NINFER_VISION%"=="" if not "%NINFER_MODEL%"=="" if exist "%MODEL_FOLDER%%FN_BASE%-mtp-vision.ninfer" set "HINT=Images: %FN_BASE%-mtp-vision.ninfer is beside this model; clear NINFER_MODEL to use it."
if /i "%SPEC%"=="none" if exist "%MODEL%" for %%F in ("%MODEL%") do if /i not "%%~nF"=="%FN_BASE%-mtp" if /i not "%%~nF"=="%FN_BASE%-mtp-vision" set "HINT=Faster decode: convert with --mtp-gguf to %FN_BASE%-mtp.ninfer (docs\weight-conversion.md); this launcher then uses it."
if /i "%SPEC%"=="none" if not "%NINFER_MODEL%"=="" if exist "%MODEL_FOLDER%%FN_BASE%-mtp.ninfer" for %%F in ("%MODEL%") do if /i not "%%~nF"=="%FN_BASE%-mtp" if /i not "%%~nF"=="%FN_BASE%-mtp-vision" set "HINT=Faster decode: %FN_BASE%-mtp.ninfer is beside this model; clear NINFER_MODEL to use it."
set "PREFILL_NOTE=Loads in about 2 minutes: 33 GiB of experts are pinned in host RAM"
if "%FN_PARTIAL%"=="1" set "PREFILL_NOTE=Loads in 2-3 minutes: 36 GiB of experts are pinned in host RAM, the hottest 6,000 live in VRAM"
if "%FN_IQ3%"=="1" if "%FN_PARTIAL%"=="0" set "PREFILL_NOTE=Loads in about 3 minutes: all 42 GiB of experts are pinned in host RAM (NINFER_PARTIAL_RAM_RESIDENCY=off)"
rem The 29 GB n-gram volume is read unbuffered on every prompt, so its drive sets prefill speed while
rem the 40 GB artifact is read once at load. Measured 2026-10-12 with the artifact on a SATA SSD:
rem moving only the volume to NVMe made prefill 1.37x / 1.11x / 1.13x faster at 4K / 32K / 128K
rem (mean per-prompt ratio; docs\serving.md). NINFER_NGRAM_VOLUME points at such a copy; the server
rem checks it belongs to the model, so one copy serves the plain and the -mtp artifact alike when they
rem share a volume (--ngram-reuse). Not a parenthesised block: the path may contain ")".
set "NGRAM_VOLUME_NOTE=N-gram volume: beside the model. It is read on every prompt; if that is a SATA drive, a copy on NVMe (NINFER_NGRAM_VOLUME) prefills 1.1-1.4x faster"
if "%NINFER_NGRAM_VOLUME%"=="" goto :ngram_volume_done
if exist "%NINFER_NGRAM_VOLUME%\*" goto :ngram_volume_folder
if not exist "%NINFER_NGRAM_VOLUME%" goto :ngram_volume_missing
set NGRAM_VOLUME_ARGS=--ngram-volume "%NINFER_NGRAM_VOLUME%"
set NGRAM_VOLUME_NOTE=N-gram volume: "%NINFER_NGRAM_VOLUME%"  (NINFER_NGRAM_VOLUME)
goto :ngram_volume_done
:ngram_volume_folder
echo NINFER_NGRAM_VOLUME must name the .ngram file itself, not a folder: "%NINFER_NGRAM_VOLUME%" 1>&2
exit /b 2
:ngram_volume_missing
echo NINFER_NGRAM_VOLUME names a file that does not exist: "%NINFER_NGRAM_VOLUME%" 1>&2
echo Copy the model's .ngram file there, or clear NINFER_NGRAM_VOLUME to read the one beside the model. 1>&2
exit /b 2
:ngram_volume_done
rem The UD-IQ3_XXS build is bound to the IQ2_XS build's n-gram volume (the same table; download-model
rem fetches it once for both). Use it when it sits beside the model and nothing else was chosen.
if "%FN_IQ3%"=="1" if "%NGRAM_VOLUME_ARGS%"=="" if exist "%MODEL_FOLDER%qwen4exp-iq2xs-mtp-vision.ninfer.ngram" set NGRAM_VOLUME_ARGS=--ngram-volume "%MODEL_FOLDER%qwen4exp-iq2xs-mtp-vision.ninfer.ngram"
rem The reasoning-loop guard, and the sampling guard's two overrides, only when asked for. The 27B's
rem tuned profile defaults min-p and the presence penalty for its small quant; Flash-Next keeps its
rem registered presets unless one is set ("default" also leaves the preset). A presence penalty is
rem what broke the reasoning loops seen with a refusal-steering graft at temperature 0
rem (docs\tesla-v100.md, "Refusal steering").
call :reasoning_loop_guard || exit /b 2
if defined REASONING_LOOP set "PROFILE_ARGS=%PROFILE_ARGS% --reasoning-loop %REASONING_LOOP%"
if not "%NINFER_MIN_P%"=="" if /i not "%NINFER_MIN_P%"=="default" set "FN_SAMPLING_ARGS=--min-p %NINFER_MIN_P%"
if not "%NINFER_PRESENCE_PENALTY%"=="" if /i not "%NINFER_PRESENCE_PENALTY%"=="default" set "FN_SAMPLING_ARGS=%FN_SAMPLING_ARGS% --presence-penalty %NINFER_PRESENCE_PENALTY%"
if defined FN_SAMPLING_ARGS set "PROFILE_ARGS=%PROFILE_ARGS% %FN_SAMPLING_ARGS%"
goto :launch

:profile_glimmer
rem Muse Glimmer 1.5 (docs\maintainer\glimmer-model.md): BF16 KV (its D128 attention reads no other KV
rem format), text only. One request by default; NINFER_CONCURRENCY=N serves N at once, sharing one KV
rem pool (the context below) and batching their prefill and decode. DFlash2 with 15 drafts and an
rem adaptive window of 7 (the profile file) plus n-gram copies decodes one request fastest, at 65,536
rem tokens of context. Two requests keep 15/7 without copies; three or more draft 7 tokens a round,
rem whose verify batch (N x 8 columns) costs less than N x 16 at no loss of throughput, and five or
rem more prefill in 1,024-token chunks (below). NINFER_SPEC=none serves 262,144 as a ceiling, fitted to the card with 1 GiB of headroom (the
rem file), since without it the KV pool fills the card and spills into system RAM. Both files prefill
rem in 4,096-token chunks (the cuBLAS prefill route: 2.6k tok/s, 1.97k at 1,024, for 20K tokens of the
rem fitted context; NINFER_PREFILL_CHUNK overrides). Meta's sampling presets stay unless
rem NINFER_MIN_P or NINFER_PRESENCE_PENALTY is set. PROFILE is renamed so the tuned block's vision,
rem host cache and sampling guard are not applied.
set "PROFILE=glimmer"
set "SPEC=dflash2"
if not "%NINFER_SPEC%"=="" set "SPEC=%NINFER_SPEC%"
if /i "%SPEC%"=="dflash2" goto :glimmer_dflash2
if /i "%SPEC%"=="none" goto :glimmer_none
echo NINFER_SPEC must be dflash2 or none for glimmer15, got %SPEC% 1>&2
exit /b 2
:glimmer_dflash2
set "SPEC=dflash2"
set "CONTEXT=65536"
goto :glimmer_spec_done
:glimmer_none
set "SPEC=none"
set "CONTEXT=262144"
:glimmer_spec_done
set "CONCURRENCY=1"
if not "%NINFER_CONCURRENCY%"=="" set "CONCURRENCY=%NINFER_CONCURRENCY%"
set "GLIMMER_LANES="
set /a "GLIMMER_LANES=%CONCURRENCY%" 2>nul
if not "%GLIMMER_LANES%"=="%CONCURRENCY%" goto :glimmer_bad_lanes
if %GLIMMER_LANES% LSS 1 goto :glimmer_bad_lanes
if %GLIMMER_LANES% GTR 8 goto :glimmer_bad_lanes
goto :glimmer_lanes_done
:glimmer_bad_lanes
rem A dense target takes up to eight lanes (the engine refuses more at startup).
echo NINFER_CONCURRENCY must be a whole number of requests from 1 to 8 for glimmer15, got %CONCURRENCY% 1>&2
exit /b 2
:glimmer_lanes_done
set "NGRAM=off"
if /i "%SPEC%"=="dflash2" if "%CONCURRENCY%"=="1" set "NGRAM=on"
if "%NINFER_VISION%"=="" goto :glimmer_vision_done
if /i "%NINFER_VISION%"=="off" goto :glimmer_vision_done
if /i "%NINFER_VISION%"=="on" (
  echo glimmer15 is text only: this build has no vision tower for it ^(clear NINFER_VISION^) 1>&2
  exit /b 2
)
echo NINFER_VISION must be on or off, got %NINFER_VISION% 1>&2
exit /b 2
:glimmer_vision_done
if not "%NINFER_NGRAM%"=="" set "NGRAM=%NINFER_NGRAM%"
set "SPEC_ARGS="
if /i "%NGRAM%"=="off" goto :glimmer_ngram_done
if /i not "%NGRAM%"=="on" (
  echo NINFER_NGRAM must be on or off, got %NGRAM% 1>&2
  exit /b 2
)
if /i not "%SPEC%"=="dflash2" (
  echo NINFER_NGRAM=on needs NINFER_SPEC=dflash2 1>&2
  exit /b 2
)
set "SPEC_ARGS= --ngram-draft-tokens 15"
:glimmer_ngram_done
set "PROFILE_FILE=%PROFILES_DIR%\glimmer15-tuned-%SPEC%.json"
call :read_profile || exit /b 1
set "GLIMMER_DRAFT_ARGS="
set "ADAPTIVE_NOTE= (adaptive %ADAPTIVE_DRAFT_TOKENS%)"
if /i not "%SPEC%"=="dflash2" goto :glimmer_drafts_done
if %GLIMMER_LANES% LSS 3 goto :glimmer_drafts_done
set "GLIMMER_DRAFT_ARGS= --draft-tokens 7 --adaptive-draft-tokens 0"
set "DRAFT_TOKENS=7"
set "ADAPTIVE_NOTE="
if %GLIMMER_LANES% LSS 5 goto :glimmer_drafts_done
rem DFlash2's per-lane graphs and buffers grow with the lanes: on a 24 GB card six lanes no longer fit
rem beside 4,096-token prefill chunks, and eight fit only with 1,024-token chunks and a smaller context
rem (18,432 tokens). NINFER_PREFILL_CHUNK still overrides, for a card with room to spare.
if "%NINFER_PREFILL_CHUNK%"=="" set "GLIMMER_DRAFT_ARGS=%GLIMMER_DRAFT_ARGS% --prefill-chunk 1024"
set "FIT_FLOOR=16384"
:glimmer_drafts_done
if not "%NINFER_DRAFT_TOKENS%"=="" set "DRAFT_TOKENS=%NINFER_DRAFT_TOKENS%"
if not "%NINFER_CONTEXT%"=="" set "CONTEXT=%NINFER_CONTEXT%"
if not "%NINFER_KV_DTYPE%"=="" set "KV_DTYPE=%NINFER_KV_DTYPE%"
call :tuned_overrides
set "SPEC_LABEL=no speculation"
if /i "%SPEC%"=="dflash2" set "SPEC_LABEL=DFlash2 K=%DRAFT_TOKENS%%ADAPTIVE_NOTE%"
if /i "%NGRAM%"=="on" set "SPEC_LABEL=%SPEC_LABEL% + n-gram copies"
set "FIT_ARGS="
if "%FIT%"=="1" set "FIT_ARGS= --fit-context %FIT_FLOOR%"
set "PROFILE_ARGS=--max-concurrency %CONCURRENCY% --max-context %CONTEXT% --kv-capacity %CONTEXT%%GLIMMER_DRAFT_ARGS%%OVERRIDE_ARGS%%SPEC_ARGS%%FIT_ARGS%"
set "LABEL=C%CONCURRENCY%  ^|  %CONTEXT_WORD% %CONTEXT%  ^|  %KV_DTYPE% KV  ^|  %SPEC_LABEL%  ^|  text only"
if /i "%SPEC%"=="dflash2" set "HINT=Longer context? Set NINFER_SPEC=none: 262,144 tokens, slower decode."
call :reasoning_loop_guard || exit /b 2
if defined REASONING_LOOP set "PROFILE_ARGS=%PROFILE_ARGS% --reasoning-loop %REASONING_LOOP%"
if not "%NINFER_MIN_P%"=="" if /i not "%NINFER_MIN_P%"=="default" set "FN_SAMPLING_ARGS=--min-p %NINFER_MIN_P%"
if not "%NINFER_PRESENCE_PENALTY%"=="" if /i not "%NINFER_PRESENCE_PENALTY%"=="default" set "FN_SAMPLING_ARGS=%FN_SAMPLING_ARGS% --presence-penalty %NINFER_PRESENCE_PENALTY%"
if defined FN_SAMPLING_ARGS set "PROFILE_ARGS=%PROFILE_ARGS% %FN_SAMPLING_ARGS%"
goto :launch

:profile_nemochonk
rem Mistral 5 NemoChonk-Nano-95B-A7B (docs\maintainer\nemochonk-model.md), the official MXFP4 experts
rem unchanged. Its route decodes up to eight requests together (four here; NINFER_CONCURRENCY sets 1 to 8),
rem text only, FP8 attention stores and no speculation, and refuses every option it would ignore
rem (--fit-context among them), so the launcher passes only the lanes, the context, the KV pool equal to it
rem and the prompt chunk (2,048, the route's largest; the file). About 10 GB of dense weights live on the
rem card. The 44.6 GiB of routed experts are resident when the RAM can pin them: the hottest in VRAM, the
rem rest in pinned RAM (about 35 GiB), or as much as fits with the coldest read from the model file when
rem routed; otherwise they are read through a pinned RAM cache (8 GiB by default; NINFER_EXPERT_CACHE_MIB
rem sizes it). Each lane's 32,768 tokens of context cost about 0.17 GB; NINFER_CONTEXT changes it.
rem Mistral's sampling presets stay unless NINFER_MIN_P or NINFER_PRESENCE_PENALTY is set.
rem PROFILE is renamed so the tuned block's vision, host cache and sampling guard are not applied.
set "PROFILE=nemochonk"
set "SPEC=none"
if "%NINFER_SPEC%"=="" goto :nemochonk_spec_done
if /i "%NINFER_SPEC%"=="none" goto :nemochonk_spec_done
echo this launcher serves nemochonk without speculative decoding: clear NINFER_SPEC ^(got %NINFER_SPEC%^), or run ninfer-serve with --spec mtp --draft-tokens 2 1>&2
exit /b 2
:nemochonk_spec_done
set "LANES=4"
if "%NINFER_CONCURRENCY%"=="" goto :nemochonk_lanes_done
for %%L in (1 2 3 4 5 6 7 8) do if "%NINFER_CONCURRENCY%"=="%%L" (set "LANES=%%L" & goto :nemochonk_lanes_done)
echo nemochonk serves 1 to 8 requests at once: NINFER_CONCURRENCY must be 1 to 8, got %NINFER_CONCURRENCY% 1>&2
exit /b 2
:nemochonk_lanes_done
if "%NINFER_VISION%"=="" goto :nemochonk_vision_done
if /i "%NINFER_VISION%"=="off" goto :nemochonk_vision_done
if /i "%NINFER_VISION%"=="on" (
  echo nemochonk is text only: this build has no vision tower for it ^(clear NINFER_VISION^) 1>&2
  exit /b 2
)
echo NINFER_VISION must be on or off, got %NINFER_VISION% 1>&2
exit /b 2
:nemochonk_vision_done
rem The tuned block's variables would be dropped without a word here; the route refuses what they turn on
rem (plan_single_lane_options), so the launcher refuses them first. `if defined` leaves a path unexpanded.
for %%V in (NINFER_CONTEXT_STORE NINFER_CONTEXT_STORE_MAX_GIB NINFER_HOST_CONTEXT_MIB NINFER_HOST_CACHE_PERCENT NINFER_HOST_CACHE_RESERVE_MIB NINFER_HOST_CACHE_MAX_MIB NINFER_CONTEXT_NVME_MIB) do (
  if defined %%V (
    echo nemochonk has no context cache or context store: clear %%V 1>&2
    exit /b 2
  )
)
for %%V in (NINFER_AUTO_HOST_CACHE NINFER_MLP_A8_DECODE NINFER_NUMERIC_TRIPWIRE) do (
  if defined %%V call :nemochonk_off_only %%V || exit /b 2
)
set "PROFILE_FILE=%PROFILES_DIR%\nemochonk-tuned.json"
call :read_profile || exit /b 1
set "CONTEXT=32768"
if not "%NINFER_CONTEXT%"=="" set "CONTEXT=%NINFER_CONTEXT%"
if "%NINFER_KV_CAPACITY%"=="" goto :nemochonk_kv_done
if "%NINFER_KV_CAPACITY%"=="%CONTEXT%" goto :nemochonk_kv_done
echo nemochonk keeps one context a lane: NINFER_KV_CAPACITY must equal the context ^(%CONTEXT%^); set NINFER_CONTEXT instead 1>&2
exit /b 2
:nemochonk_kv_done
call :tuned_overrides
set "PROFILE_ARGS=--max-concurrency %LANES% --max-context %CONTEXT% --kv-capacity %CONTEXT%%OVERRIDE_ARGS%"
if not "%NINFER_MAX_OUTPUT_TOKENS%"=="" set "PROFILE_ARGS=%PROFILE_ARGS% --max-output-tokens %NINFER_MAX_OUTPUT_TOKENS%"
set "LABEL=%LANES% requests at once  ^|  context %CONTEXT% each  ^|  FP8 attention  ^|  no speculation  ^|  text only"
set "PREFILL_NOTE=Routed experts (44.6 GiB) are pinned in VRAM and RAM as far as the RAM allows (the startup log says how many); the rest are read from the model file when routed: keep the model on NVMe"
call :reasoning_loop_guard || exit /b 2
if defined REASONING_LOOP set "PROFILE_ARGS=%PROFILE_ARGS% --reasoning-loop %REASONING_LOOP%"
if not "%NINFER_MIN_P%"=="" if /i not "%NINFER_MIN_P%"=="default" set "FN_SAMPLING_ARGS=--min-p %NINFER_MIN_P%"
if not "%NINFER_PRESENCE_PENALTY%"=="" if /i not "%NINFER_PRESENCE_PENALTY%"=="default" set "FN_SAMPLING_ARGS=%FN_SAMPLING_ARGS% --presence-penalty %NINFER_PRESENCE_PENALTY%"
if defined FN_SAMPLING_ARGS set "PROFILE_ARGS=%PROFILE_ARGS% %FN_SAMPLING_ARGS%"
goto :launch

:profile_27b_int8
rem Every flag is in the file: one lane at 64K of INT8 KV, MTP3 and the draft head.
set "PROFILE_FILE=%PROFILES_DIR%\qwen38-27b-int8.json"
call :read_profile || exit /b 1
set "LABEL=one request  ^|  64K context  ^|  INT8 KV  ^|  MTP3, ReplaySSM"
goto :launch

:profile_27b_c8
rem Context cache sized per lane, so several agents rotating through the lanes find their own
rem conversation still cached instead of re-prefilling it: one checkpoint StateImage per lane on
rem the card beyond the active ones, and the same 8 GiB pinned Host context budget as `tuned` for
rem the conversations that leave the card. MEMORY COST: this profile keeps the GDN state in BF16, so
rem a StateImage is 147 MiB. The device slots take 8 x 147 MiB = 1.15 GiB of VRAM, the engine default
rem at eight lanes; the Host budget pins 8 GiB of RAM (StateImages, KV pages and pause snapshots
rem share it). Retention on the card is still bounded by the 16,384-token KV pool. Every flag is in
rem the file, which keeps --device-state-slots equal to --max-concurrency.
set "PROFILE_FILE=%PROFILES_DIR%\qwen38-27b-c8.json"
call :read_profile || exit /b 1
set "LABEL=up to eight requests  ^|  8K context  ^|  INT8 KV  ^|  MTP3, ReplaySSM"
goto :launch

:profile_tuned_common
rem Only `tuned` carries vision and the sampling guard: the reference profiles are deliberately
rem minimal. Vision stays on -- overlay residency keeps the tower host-pinned and streams each
rem image through a borrowed device window, so it costs about 10 MiB of runtime reservation.
set "VISION=on"
if not "%NINFER_VISION%"=="" set "VISION=%NINFER_VISION%"
set "VISION_RESIDENCY=overlay"
if not "%NINFER_VISION_RESIDENCY%"=="" set "VISION_RESIDENCY=%NINFER_VISION_RESIDENCY%"
set "VISION_ARGS="
rem Pinned Host context budget, in MiB: one byte budget that retained StateImages (74.5 MiB each on
rem the 27B with the FP16 state), KV pages and pause snapshots share once they leave the card. It is
rem host RAM, pinned in full at startup on Windows as on Linux -- current drivers no longer charge
rem pinned memory against free VRAM, so it costs no context. Lower it if the box is short on RAM;
rem 0 keeps everything on the card.
set "HOST_CONTEXT_MIB=8192"
if not "%NINFER_HOST_CONTEXT_MIB%"=="" set "HOST_CONTEXT_MIB=%NINFER_HOST_CONTEXT_MIB%"
if /i "%VISION%"=="on" (
  set "VISION_ARGS=--vision --vision-residency %VISION_RESIDENCY%"
  set "LABEL=%LABEL%  ^|  vision (%VISION_RESIDENCY%)"
  goto :vision_done
)
if /i "%VISION%"=="off" (
  set "LABEL=%LABEL%  ^|  text only"
  goto :vision_done
)
echo NINFER_VISION must be on or off, got %VISION% 1>&2
exit /b 2
:vision_done
rem Loop guard for the small quant: a mild min-p trims the noisy token tail, and a mild presence
rem penalty breaks repetition loops in the reasoning and the answer. These are process-level
rem overrides, so they replace the registered presets in both thinking and non-thinking mode
rem (thinking presence 0, non-thinking 1.5); a request that sets its own value still wins. Kept
rem low because code legitimately repeats identifiers and syntax -- a penalty near 1.5 or any
rem frequency penalty damages generated code. Temperature, top-p and top-k stay at the registered
rem values. "default" omits the flag and leaves the registered preset in force.
set "MIN_P=0.03"
if not "%NINFER_MIN_P%"=="" set "MIN_P=%NINFER_MIN_P%"
set "PRESENCE=0.5"
if not "%NINFER_PRESENCE_PENALTY%"=="" set "PRESENCE=%NINFER_PRESENCE_PENALTY%"
set "SAMPLING_ARGS="
if /i not "%MIN_P%"=="default" set "SAMPLING_ARGS=--min-p %MIN_P%"
if /i not "%PRESENCE%"=="default" set "SAMPLING_ARGS=%SAMPLING_ARGS% --presence-penalty %PRESENCE%"
rem --auto-host-cache sizes that budget from the RAM still free once the model has loaded, and
rem refuses --host-context-mib, so it is either/or: with it on, NINFER_HOST_CONTEXT_MIB (and the
rem host retry's smaller budget) is ignored.
set "AUTO_HOST_CACHE=off"
if not "%NINFER_AUTO_HOST_CACHE%"=="" set "AUTO_HOST_CACHE=%NINFER_AUTO_HOST_CACHE%"
set "CACHE_ARGS="
if /i "%AUTO_HOST_CACHE%"=="on" goto :cache_auto
if /i "%AUTO_HOST_CACHE%"=="off" goto :cache_fixed
echo NINFER_AUTO_HOST_CACHE must be on or off, got %AUTO_HOST_CACHE% 1>&2
exit /b 2
:cache_auto
set "CACHE_ARGS=--auto-host-cache"
set "HOST_RETRY=0"
if not "%NINFER_HOST_CACHE_PERCENT%"=="" set "CACHE_ARGS=%CACHE_ARGS% --host-cache-percent %NINFER_HOST_CACHE_PERCENT%"
if not "%NINFER_HOST_CACHE_RESERVE_MIB%"=="" set "CACHE_ARGS=%CACHE_ARGS% --host-cache-reserve-mib %NINFER_HOST_CACHE_RESERVE_MIB%"
if not "%NINFER_HOST_CACHE_MAX_MIB%"=="" set "CACHE_ARGS=%CACHE_ARGS% --host-cache-max-mib %NINFER_HOST_CACHE_MAX_MIB%"
set "CACHE_NOTE=Context cache: sized automatically from free host RAM  (NINFER_AUTO_HOST_CACHE)"
goto :cache_done
:cache_fixed
if not "%NINFER_HOST_CACHE_PERCENT%%NINFER_HOST_CACHE_RESERVE_MIB%%NINFER_HOST_CACHE_MAX_MIB%"=="" (
  echo NINFER_HOST_CACHE_* needs NINFER_AUTO_HOST_CACHE=on 1>&2
  exit /b 2
)
set "CACHE_ARGS=--host-context-mib %HOST_CONTEXT_MIB%"
set "CACHE_NOTE=Context cache: %HOST_CONTEXT_MIB% MiB pinned host RAM  (NINFER_HOST_CONTEXT_MIB)"
:cache_done
rem Opt-in serving knobs: each is appended only when set, so the defaults above are untouched.
set "KNOB_ARGS="
if not "%NINFER_MAX_OUTPUT_TOKENS%"=="" set "KNOB_ARGS=%KNOB_ARGS% --max-output-tokens %NINFER_MAX_OUTPUT_TOKENS%"
if /i "%NINFER_MLP_A8_DECODE%"=="on" set "KNOB_ARGS=%KNOB_ARGS% --mlp-a8-decode"
if not "%NINFER_MLP_A8_DECODE%"=="" if /i not "%NINFER_MLP_A8_DECODE%"=="on" if /i not "%NINFER_MLP_A8_DECODE%"=="off" (
  echo NINFER_MLP_A8_DECODE must be on or off, got %NINFER_MLP_A8_DECODE% 1>&2
  exit /b 2
)
if /i "%NINFER_NUMERIC_TRIPWIRE%"=="on" set "KNOB_ARGS=%KNOB_ARGS% --numeric-tripwire"
if not "%NINFER_NUMERIC_TRIPWIRE%"=="" if /i not "%NINFER_NUMERIC_TRIPWIRE%"=="on" if /i not "%NINFER_NUMERIC_TRIPWIRE%"=="off" (
  echo NINFER_NUMERIC_TRIPWIRE must be on or off, got %NINFER_NUMERIC_TRIPWIRE% 1>&2
  exit /b 2
)
call :reasoning_loop_guard || exit /b 2
if defined REASONING_LOOP set "KNOB_ARGS=%KNOB_ARGS% --reasoning-loop %REASONING_LOOP%"
rem The store directory is an arbitrary path: the unquoted `set NAME=value` form puts the quotes
rem around the expansion, as for CHAT_TEMPLATE_ARGS below, so metacharacters stay inert.
set "STORE_ARGS="
if not "%NINFER_CONTEXT_STORE%"=="" set STORE_ARGS=--context-store "%NINFER_CONTEXT_STORE%"
if not "%NINFER_CONTEXT_STORE%"=="" if not "%NINFER_CONTEXT_STORE_MAX_GIB%"=="" set STORE_ARGS=%STORE_ARGS% --context-store-max-gib %NINFER_CONTEXT_STORE_MAX_GIB%
if "%NINFER_CONTEXT_STORE%"=="" if not "%NINFER_CONTEXT_STORE_MAX_GIB%"=="" (
  echo NINFER_CONTEXT_STORE_MAX_GIB needs NINFER_CONTEXT_STORE 1>&2
  exit /b 2
)
rem The profile's context is a ceiling unless the caller chose it: --fit-context lets the server start
rem at the largest context that fits the GPU memory free right now (never below FIT_FLOOR) and say so.
set "FIT_ARGS="
if "%FIT%"=="1" set "FIT_ARGS= --fit-context %FIT_FLOOR%"
set "PROFILE_ARGS=%PROFILE_ARGS% %VISION_ARGS% %CACHE_ARGS%%KNOB_ARGS%%FIT_ARGS% %SAMPLING_ARGS%"

:launch
rem Flags with no launcher variable of their own: NINFER_^<FLAG^> is passed straight through when set
rem (see "EVERY OTHER ninfer-serve FLAG" above). A name the server does not know fails there, loudly.
set "EXTRA_ARGS="
set "EXTRA_FAIL="
call :pass_value DEVICE_STATE_SLOTS --device-state-slots
call :pass_value API_KEY --api-key
call :pass_value MODEL_ID --model-id
call :pass_value LOG_LEVEL --log-level
call :pass_value LOG_STATS_INTERVAL_MS --log-stats-interval-ms
call :pass_value REQUEST_LOG_JSONL --request-log-jsonl
call :pass_value DEVICE --device
call :pass_value DEFAULT_MAX_TOKENS --default-max-tokens
call :pass_value DEFAULT_THINKING_BUDGET --default-thinking-budget
call :pass_value REASONING_EFFORT --reasoning-effort
call :pass_value TEMPERATURE --temperature
call :pass_value TOP_P --top-p
call :pass_value TOP_K --top-k
call :pass_value FREQUENCY_PENALTY --frequency-penalty
call :pass_value SEED --seed
call :pass_value NGRAM_MIN_MATCH --ngram-min-match
call :pass_value MAX_REQUEST_MIB --max-request-mib
call :pass_value MEDIA_CACHE_MIB --media-cache-mib
call :pass_value MEDIA_LIVE_MIB --media-live-mib
call :pass_value MEDIA_PREPROCESS_THREADS --media-preprocess-threads
call :pass_value VISION_MAX_MERGED --vision-max-merged
call :pass_value RESPONSE_STORE_MAX_RECORDS --response-store-max-records
call :pass_value RESPONSE_STORE_MAX_MIB --response-store-max-mib
call :pass_value CONTEXT_COST_PRESETS --context-cost-presets
call :pass_value PREFILL_STALL_BUDGET_MS --prefill-stall-budget-ms
call :pass_value YIELD_LONG_PREFILL_MS --yield-long-prefill-ms
call :pass_value PREFILL_DECODE_SHARE --prefill-decode-share
call :pass_value PREFILL_LAYER_SLICES --prefill-layer-slices
call :pass_value HOT_EMBEDDING_ROWS --hot-embedding-rows
call :pass_value PROGRESS_ANCHOR_TOKENS --progress-anchor-tokens
call :pass_value SLEEP_IDLE_SECONDS --sleep-idle-seconds
call :pass_value SUSPEND_SNAPSHOT --suspend-snapshot
call :pass_value SUSPEND_WEIGHTS --suspend-weights
call :pass_value CONTEXT_STORE_TTL_HOURS --context-store-ttl-hours
call :pass_value CONTEXT_STORE_IDLE_SECONDS --context-store-idle-seconds
call :pass_value CONTEXT_STORE_RESTORE_SECONDS --context-store-restore-seconds
call :pass_value CONTEXT_STORE_FLUSH_SECONDS --context-store-flush-seconds
call :pass_value CONTEXT_STORE_PEER_POLL_MS --context-store-peer-poll-ms
call :pass_value CONTEXT_STORE_S3_ENDPOINT --context-store-s3-endpoint
call :pass_value CONTEXT_STORE_S3_BUCKET --context-store-s3-bucket
call :pass_value CONTEXT_STORE_S3_PREFIX --context-store-s3-prefix
call :pass_value CONTEXT_STORE_S3_REGION --context-store-s3-region
call :pass_value PREFILL_ORDER --prefill-order
call :pass_value HOST_PAUSE_RESERVE_MIB --host-pause-reserve-mib
call :pass_value CONTEXT_STORE_S3_UPLOAD_DELAY_SECONDS --context-store-s3-upload-delay-seconds
call :pass_value LOSSY_PREFILL_MIN_TOKENS --lossy-prefill-min-tokens
call :pass_value LOSSY_PREFILL_KEEP --lossy-prefill-keep
call :pass_value LOSSY_PREFILL_FILTER_LAYER --lossy-prefill-filter-layer
call :pass_value LOSSY_PREFILL_BLOCK --lossy-prefill-block
call :pass_value LOSSY_PREFILL_RECENT --lossy-prefill-recent
call :pass_value LOSSY_PREFILL_HEAD --lossy-prefill-head
call :pass_value LOSSY_PREFILL_QUERY_ROWS --lossy-prefill-query-rows
call :pass_value LOSSY_PREFILL_POOL_WINDOW --lossy-prefill-pool-window
call :pass_value LOSSY_PREFILL_SKIP --lossy-prefill-skip
call :pass_value LOSSY_PREFILL_STRATEGY --lossy-prefill-strategy
call :pass_value LOSSY_PREFILL_SUMMARY_MAX_TOKENS --lossy-prefill-summary-max-tokens
call :pass_value DEVICES --devices
call :pass_value STAGE_LAYERS --stage-layers
call :pass_value EXPERT_STATE --expert-state
call :pass_value VRAM_HEADROOM_MIB --vram-headroom-mib
call :pass_value RAM_HEADROOM_MIB --ram-headroom-mib
call :pass_value EXPERT_CACHE_MIB --expert-cache-mib
call :pass_value CONTEXT_NVME_DIR --context-nvme-dir
call :pass_switch CORS --cors
call :pass_switch GREEDY --greedy
call :pass_switch NO_THINKING --no-thinking
call :pass_switch PRESERVE_THINKING --preserve-thinking
call :pass_switch TOLERANT_TOOL_CALLS --tolerant-tool-calls
call :pass_switch NO_CUDA_GRAPH --no-cuda-graph
call :pass_switch NO_PREFIX_REUSE --no-prefix-reuse
call :pass_switch NO_PREFILL_A8 --no-prefill-a8
call :pass_switch NO_PREFILL_CUBLAS --no-prefill-cublas
call :pass_switch NO_PREFILL_CUBLAS_PROJECTIONS --no-prefill-cublas-projections
call :pass_switch CONTEXT_STORE_COMPRESS --context-store-compress
call :pass_switch NO_EXIT_ON_ENGINE_FAILURE --no-exit-on-engine-failure
call :pass_switch ADMISSION_FIT_CHECK --admission-fit-check
call :pass_switch PROGRESS_ANCHORS_SHARED --progress-anchors-shared
call :pass_switch MODEL_SUSPEND --model-suspend
call :pass_switch NO_AUTO_RESUME --no-auto-resume
call :pass_switch LM_HEAD_Q4 --lm-head-q4
call :pass_switch LM_HEAD_Q6 --lm-head-q6
call :pass_switch EMBEDDING_Q4 --embedding-q4
call :pass_switch EMBEDDING_Q6 --embedding-q6
call :pass_switch NO_EXPERT_STATE --no-expert-state
call :pass_switch LOSSY_PREFILL_SCOUT_A4 --lossy-prefill-scout-a4
call :pass_switch REQUEST_LOG_LOSSY_DETAIL --request-log-lossy-detail
call :pass_switch NO_MTP_CONSTRAINED --no-mtp-constrained
if defined EXTRA_FAIL exit /b 2
rem The qwen38-27b profiles keep only the token embedding's first 8,192 rows in VRAM (hot-embedding-rows in the
rem profile file; NINFER_HOT_EMBEDDING_ROWS=0 keeps the whole table there). The server refuses it with a
rem load-time embedding transcode or more than one device, so those turn it off unless the caller asked
rem for both, which is refused here. Branches use goto so no value sits inside a parenthesised block.
set "HOT_CONFLICT=0"
if /i "%NINFER_EMBEDDING_Q4%"=="on" set "HOT_CONFLICT=1"
if /i "%NINFER_EMBEDDING_Q6%"=="on" set "HOT_CONFLICT=1"
if not "%NINFER_DEVICES%"=="" echo(%NINFER_DEVICES%| findstr /c:"," >nul && set "HOT_CONFLICT=1"
if "%HOT_CONFLICT%"=="0" goto :hot_rows_done
if "%NINFER_HOT_EMBEDDING_ROWS%"=="0" goto :hot_rows_done
if not "%NINFER_HOT_EMBEDDING_ROWS%"=="" goto :hot_rows_refused
set "EXTRA_ARGS=%EXTRA_ARGS% --hot-embedding-rows 0"
goto :hot_rows_done
:hot_rows_refused
echo NINFER_HOT_EMBEDDING_ROWS cannot be combined with NINFER_EMBEDDING_Q4/Q6 or several NINFER_DEVICES; set it to 0 1>&2
exit /b 2
:hot_rows_done
set "GRAFT_ARGS="
if /i "%NINFER_GRAFTS%"=="off" goto :graft_done
if "%GRAFT_FILE%"=="" goto :graft_done
if exist "%GRAFT_DIR%\%GRAFT_FILE%" goto :graft_found
rem No parenthesised block here: GRAFT_DIR may contain ")" (e.g. "Program Files (x86)").
echo WARNING: graft file not found, serving without a graft: "%GRAFT_DIR%\%GRAFT_FILE%"
echo          Requests naming "godmode" will fail with unknown_graft.
goto :graft_done
:graft_found
set "GRAFT_ARGS=--graft "godmode=%GRAFT_DIR%\%GRAFT_FILE%""
rem Opt-in: NINFER_DEFAULT_GRAFT=on makes godmode apply to every request that states no graft
rem (--default-graft godmode); a request opts out with "graft": "". Only reached when a graft loaded.
if /i "%NINFER_DEFAULT_GRAFT%"=="on" set "GRAFT_ARGS=%GRAFT_ARGS% --default-graft godmode"
:graft_done
set "CHAT_TEMPLATE_ARGS="
rem The wrapping "set "VAR=..."" form closes its quoted span right before a spliced %VAR%, so cmd
rem would parse the expanded text unquoted and a value containing "&", "|", "<" or ">" could break
rem out of the statement and run as a separate command (delayed expansion would dodge that but
rem corrupts any "!" in every other %VAR% read later in the script -- see the prior round). The
rem unquoted `set NAME=value` form below avoids both: it opens its own quote immediately before
rem %NINFER_CHAT_TEMPLATE% and closes it right after, so the expansion lands inside a quoted span
rem (metacharacters inert) while still storing that literal pair of quotes around the path, same
rem as GRAFT_ARGS above.
if not "%NINFER_CHAT_TEMPLATE%"=="" set CHAT_TEMPLATE_ARGS=--chat-template "%NINFER_CHAT_TEMPLATE%"
rem LoRA adapter: one NAME=PATH (PATH a PEFT adapter directory), quoted the same way as
rem CHAT_TEMPLATE_ARGS. NINFER_DEFAULT_LORA names the adapter a request gets when it states none.
set "LORA_ARGS="
if not "%NINFER_LORA%"=="" set LORA_ARGS=--lora "%NINFER_LORA%"
rem glimmer15-uncensored: the adapter download-model.bat puts beside the model, as "uncensored", for every
rem request that names no LoRA ("lora": "" gets the original model). NINFER_DEFAULT_LORA still wins.
set "UNCENSORED_LORA="
if /i not "%MODEL_KEY%"=="glimmer15-uncensored" goto :uncensored_done
for %%I in ("%MODEL%") do set "UNCENSORED_LORA=%%~dpIglimmer15-uncensored-lora"
set LORA_ARGS=%LORA_ARGS% --lora "uncensored=%UNCENSORED_LORA%"
if "%NINFER_DEFAULT_LORA%"=="" set LORA_ARGS=%LORA_ARGS% --default-lora uncensored
:uncensored_done
if not "%NINFER_DEFAULT_LORA%"=="" set LORA_ARGS=%LORA_ARGS% --default-lora "%NINFER_DEFAULT_LORA%"
rem NINFER_GRAFT: one more graft as NAME=PATH (a GGUF control vector, or a phantom-kv graft), quoted
rem the same way as CHAT_TEMPLATE_ARGS. NINFER_DEFAULT_GRAFT other than "on" is the selection
rem requests get when they state none (--default-graft): one name, or a prompt graft and a vector
rem joined by "+"; a request opts out with "graft": "". NINFER_GRAFTS=off drops both, with godmode.
set "USER_GRAFT_ARGS="
if /i "%NINFER_GRAFTS%"=="off" goto :user_graft_done
if not "%NINFER_GRAFT%"=="" set USER_GRAFT_ARGS=--graft "%NINFER_GRAFT%"
if "%NINFER_DEFAULT_GRAFT%"=="" goto :user_graft_done
if /i "%NINFER_DEFAULT_GRAFT%"=="on" goto :user_graft_done
set USER_GRAFT_ARGS=%USER_GRAFT_ARGS% --default-graft "%NINFER_DEFAULT_GRAFT%"
:user_graft_done
if not exist "%SERVER%" (
  echo Missing %SERVER%
  echo Build it first:  .\scripts\build.ps1
  exit /b 1
)
if not exist "%MODEL%" (
  echo Missing model: %MODEL%
  echo Download it first:  download-model.bat %MODEL_KEY%
  exit /b 1
)
if not defined UNCENSORED_LORA goto :uncensored_found
if exist "%UNCENSORED_LORA%\adapter_config.json" if exist "%UNCENSORED_LORA%\adapter_model.safetensors" goto :uncensored_found
echo Missing the uncensoring adapter: "%UNCENSORED_LORA%"
echo Download it first:  download-model.bat glimmer15-uncensored   ^(8 MB; the model itself is kept^)
exit /b 1
:uncensored_found

echo %TITLE%  ^|  %LABEL%
if not "%PREFILL_NOTE%"=="" echo %PREFILL_NOTE%
if defined NGRAM_VOLUME_NOTE echo %NGRAM_VOLUME_NOTE%
if /i "%PROFILE%"=="tuned" echo %CACHE_NOTE%
if /i "%PROFILE%"=="tuned" echo Sampling guard: min-p %MIN_P%, presence penalty %PRESENCE%  (NINFER_MIN_P, NINFER_PRESENCE_PENALTY; "default" = registered preset)
if defined FN_SAMPLING_ARGS echo Sampling:%FN_SAMPLING_ARGS%  (NINFER_MIN_P, NINFER_PRESENCE_PENALTY)
if defined LOOP_NOTE echo %LOOP_NOTE%
rem GRAFT_ARGS carries literal embedded quotes (--graft "godmode=<path>"), so re-quoting it for a
rem string comparison here garbles the quoting and breaks the if statement. `defined` sidesteps
rem that: it tests the variable directly, with no substitution.
if defined GRAFT_ARGS echo Graft: godmode = %GRAFT_FILE%
if defined CHAT_TEMPLATE_ARGS echo Chat template: "%NINFER_CHAT_TEMPLATE%"
if defined USER_GRAFT_ARGS echo Graft: %USER_GRAFT_ARGS%
if not "%NINFER_LORA%"=="" echo LoRA: "%NINFER_LORA%"
if defined UNCENSORED_LORA echo Uncensored: requests use the "uncensored" adapter unless they ask for another; "lora": "" gets the original model
if defined ALLOWED_HOST_ARGS echo Allowed host names: %NINFER_ALLOWED_HOST%
if not "%HINT%"=="" echo %HINT%
rem The exact command, so a tuned setup can be copied into another launcher (llama-swap, a service).
echo Command: "%SERVER%" "%MODEL%" --host %HOST% --port %PORT% --config "%PROFILE_FILE%" %PROFILE_ARGS% %NGRAM_VOLUME_ARGS% %STORE_ARGS% %GRAFT_ARGS% %USER_GRAFT_ARGS% %LORA_ARGS% %CHAT_TEMPLATE_ARGS% %ALLOWED_HOST_ARGS% %EXTRA_ARGS%
echo API: http://%HOST%:%PORT%/v1
rem The live dashboard (speed, lanes, memory, GPU). The key, when there is one, rides after the #, which
rem the browser never sends to the server, so the page opens already signed in. PowerShell percent-encodes
rem the key, so any character in it is safe in a link.
set "DASH_HOST=%HOST%"
if "%HOST%"=="0.0.0.0" set "DASH_HOST=127.0.0.1"
set "DASH_KEY="
if defined NINFER_API_KEY for /f "usebackq delims=" %%K in (`powershell -NoProfile -Command "[uri]::EscapeDataString($env:NINFER_API_KEY)"`) do set "DASH_KEY=#key=%%K"
echo Dashboard: http://%DASH_HOST%:%PORT%/dashboard%DASH_KEY%
if not "%DASH_HOST%"=="%HOST%" echo            (on another computer, use this machine's address instead of %DASH_HOST%)
echo.

rem --host-context-mib 8192 really pins 8 GiB of host RAM here. Earlier builds clamped it on Windows
rem to (free VRAM - 1 GiB) / 2, which left ~4.6 GiB or less; that clamp was removed after measuring
rem that pinning no longer tracks free VRAM on current drivers. See
rem docs\maintainer\launcher-profiles.md.
rem Not a parenthesised block: NINFER_CHAT_TEMPLATE (like NINFER_GRAFT_DIR) is an arbitrary local
rem path and may contain ")" (e.g. "C:\templates\customer (v2)\chat.jinja"). Expanded inside a
rem "( ... )" command group, that character can be taken as the group's own closing paren and
rem break the batch parse, quoting notwithstanding -- so this invocation runs unparenthesised, with
rem goto standing in for the logged/unlogged branch instead.
if /i "%PROFILE%"=="tuned" goto :launch_logged
"%SERVER%" "%MODEL%" --host %HOST% --port %PORT% --config "%PROFILE_FILE%" %PROFILE_ARGS% %NGRAM_VOLUME_ARGS% %STORE_ARGS% %GRAFT_ARGS% %USER_GRAFT_ARGS% %LORA_ARGS% %CHAT_TEMPLATE_ARGS% %ALLOWED_HOST_ARGS% %EXTRA_ARGS%
endlocal
exit /b %ERRORLEVEL%

:launch_logged
rem Run the server with its output shown and kept, so a failure the launcher can explain or retry is
rem told apart from any other. Only a failed host pin retries; a crash or a bad artifact does not.
rem The log is written as ASCII on purpose: Tee-Object writes UTF-16, which findstr cannot search.
set "SERVER_LOG=%TEMP%\ninfer-run-%RANDOM%%RANDOM%.log"
"%SERVER%" "%MODEL%" --host %HOST% --port %PORT% --config "%PROFILE_FILE%" %PROFILE_ARGS% %NGRAM_VOLUME_ARGS% %STORE_ARGS% %GRAFT_ARGS% %USER_GRAFT_ARGS% %LORA_ARGS% %CHAT_TEMPLATE_ARGS% %ALLOWED_HOST_ARGS% %EXTRA_ARGS% 2>&1 | powershell -NoProfile -Command "$input | ForEach-Object { $_; Add-Content -LiteralPath '%SERVER_LOG%' -Value $_ -Encoding Ascii }"
findstr /c:"not enough free GPU memory" "%SERVER_LOG%" >nul 2>&1
if not errorlevel 1 goto :memory_advice
findstr /c:"requested Engine runtime reservation requires" "%SERVER_LOG%" >nul 2>&1
if not errorlevel 1 goto :reservation_advice
rem An automatic pool (the shared pool) that cannot fit one request's context: free GPU memory.
findstr /c:"minimum Engine runtime reservation requires" "%SERVER_LOG%" >nul 2>&1
if not errorlevel 1 goto :memory_advice
if not "%HOST_RETRY%"=="1" goto :server_done
if "%HOST_CONTEXT_MIB%"=="0" goto :server_done
findstr /c:"cudaMallocHost failed" "%SERVER_LOG%" >nul 2>&1
if errorlevel 1 goto :server_done
set "NEXT_HOST_MIB=0"
if %HOST_CONTEXT_MIB% GTR 2048 set /a NEXT_HOST_MIB=HOST_CONTEXT_MIB/2
echo.
echo Could not pin %HOST_CONTEXT_MIB% MiB of host RAM for the context cache. Retrying with %NEXT_HOST_MIB% MiB.
echo Set NINFER_HOST_CONTEXT_MIB to choose your own, or NINFER_FALLBACK=off to fail instead.
echo.
del "%SERVER_LOG%" >nul 2>&1
set "NINFER_HOST_CONTEXT_MIB=%NEXT_HOST_MIB%"
goto :model_known

:memory_advice
echo.
echo %TITLE% could not start: the graphics card does not have enough free memory, even for a
echo reduced context. Close other programs that use the GPU (games, video, other AI tools)
echo and run this again. `nvidia-smi` lists what is using it.

goto :server_done

:reservation_advice
rem A fixed context was demanded and the card could not hold it beside the weights. NINFER_CONTEXT and
rem NINFER_FALLBACK=off each turn the fit off (see FIT above), so the advice names both rather than
rem guessing which was set. Say what to change.
echo.
echo %TITLE% could not start: the context this run asked for does not fit the free graphics card memory
echo next to the model at this concurrency. NINFER_CONTEXT and NINFER_FALLBACK=off each turn off the
echo automatic fit. Any of these will work:
echo   - remove NINFER_CONTEXT and NINFER_FALLBACK, so the server picks the largest context that fits and says which
echo   - lower NINFER_CONCURRENCY (each lane reserves memory), or lower NINFER_CONTEXT
echo   - close other programs that use the GPU; `nvidia-smi` lists what is using it.

:server_done
rem The pipe hides the server's own exit status, so report failure from what it logged.
findstr /c:"FATAL" "%SERVER_LOG%" >nul 2>&1
set "SERVER_STATUS=0"
if not errorlevel 1 set "SERVER_STATUS=1"
del "%SERVER_LOG%" >nul 2>&1
endlocal & exit /b %SERVER_STATUS%

:read_profile
rem PROFILE_FILE's flags reach the server through --config. The banner shows a few of its values,
rem so they are read back here: every file under profiles\ holds one "key": value pair per line,
rem split at the colon, the comma and spaces, and the tilde modifier drops the quotes. The path is
rem only ever expanded inside quotes (it may contain ")"), and the existence check is not a
rem parenthesised block.
set "DRAFT_TOKENS="
set "ADAPTIVE_DRAFT_TOKENS="
set "PREFILL_CHUNK="
set "KV_DTYPE="
if exist "%PROFILE_FILE%" goto :read_profile_found
echo Missing launcher profile: "%PROFILE_FILE%" 1>&2
exit /b 1
:read_profile_found
for /f "usebackq tokens=1,2 delims=:, " %%A in ("%PROFILE_FILE%") do (
  if "%%~A"=="draft-tokens" set "DRAFT_TOKENS=%%~B"
  if "%%~A"=="adaptive-draft-tokens" set "ADAPTIVE_DRAFT_TOKENS=%%~B"
  if "%%~A"=="prefill-chunk" set "PREFILL_CHUNK=%%~B"
  if "%%~A"=="kv-dtype" set "KV_DTYPE=%%~B"
)
exit /b 0

:tuned_overrides
rem The environment's overrides of a tuned profile file's values, passed after --config so they win
rem over it. A draft count means nothing without speculation.
set "OVERRIDE_ARGS="
if not "%NINFER_KV_DTYPE%"=="" set "OVERRIDE_ARGS=%OVERRIDE_ARGS% --kv-dtype %NINFER_KV_DTYPE%"
if /i not "%SPEC%"=="none" if not "%NINFER_DRAFT_TOKENS%"=="" set "OVERRIDE_ARGS=%OVERRIDE_ARGS% --draft-tokens %NINFER_DRAFT_TOKENS%"
if not "%NINFER_PREFILL_CHUNK%"=="" set "OVERRIDE_ARGS=%OVERRIDE_ARGS% --prefill-chunk %NINFER_PREFILL_CHUNK%"
exit /b 0

:nemochonk_off_only
rem %1 names an on/off variable nemochonk does not support: off passes, anything else stops the launch.
call set "NEMOCHONK_SWITCH=%%%1%%"
if /i "%NEMOCHONK_SWITCH%"=="off" exit /b 0
echo nemochonk does not support %1 ^(got %NEMOCHONK_SWITCH%^): clear it 1>&2
exit /b 2

:reasoning_loop_guard
rem Reasoning-loop guard (--reasoning-loop): off unless asked for, on every model's tuned profile. It
rem has never fired on the 27B in the measurements behind it (#217: 21 requests, including one written
rem to make the model loop), and its thresholds come from other models, so turning it on by default
rem would trade an unmeasured false-positive risk for no observed benefit. `off` is the server's own
rem default and passes nothing. Sets REASONING_LOOP and LOOP_NOTE; exits 2 on an unknown mode.
set "REASONING_LOOP="
set "LOOP_NOTE="
if "%NINFER_REASONING_LOOP%"=="" exit /b 0
if /i "%NINFER_REASONING_LOOP%"=="off" (
  set "LOOP_NOTE=Reasoning-loop guard: off  (NINFER_REASONING_LOOP)"
  exit /b 0
)
if /i "%NINFER_REASONING_LOOP%"=="stop" (
  set "REASONING_LOOP=stop"
  set "LOOP_NOTE=Reasoning-loop guard: stop - a reply whose thinking keeps repeating itself ends early  (NINFER_REASONING_LOOP)"
  exit /b 0
)
if /i "%NINFER_REASONING_LOOP%"=="conclude" (
  set "REASONING_LOOP=conclude"
  set "LOOP_NOTE=Reasoning-loop guard: conclude - thinking that keeps repeating itself is closed and the model answers  (NINFER_REASONING_LOOP)"
  exit /b 0
)
echo NINFER_REASONING_LOOP must be off, stop or conclude, got %NINFER_REASONING_LOOP% 1>&2
exit /b 2

:usage
echo usage: run.bat ^<model^> [profile]
echo   qwen38-27b       tuned (default), int8, c8   (recommended)
echo   qwen38-27b-qad   tuned (default)   (NVIDIA NVFP4 QAD: higher accuracy, slower; preview)
echo   qwen36-35b-a3b   tuned (default)
echo   qwen38-flash-next tuned (default)   (preview)
echo   qwen38-flash-next-iq3 tuned (default)   (preview, Unsloth UD-IQ3_XXS)
echo   glimmer15        tuned (default)   (Muse Glimmer 1.5 30B: text only; NINFER_CONCURRENCY=1-8 for that many requests)
echo   glimmer15-uncensored tuned (default)   (the same model with an adapter that removes most refusals)
echo   nemochonk        tuned (default)   (Mistral 5 NemoChonk-Nano-95B-A7B, preview: one request, text only)
exit /b 0

:pass_value
rem call :pass_value NAME --flag -- appends --flag "<NINFER_NAME>" to EXTRA_ARGS when the variable is set.
rem The unquoted `set NAME=value` form keeps the expanded text inside its own quotes, so a path or key
rem with "&", "|" or ")" stays inert (see CHAT_TEMPLATE_ARGS above).
call :read_env %~1
if not defined PASS_VAL exit /b 0
set EXTRA_ARGS=%EXTRA_ARGS% %~2 "%PASS_VAL%"
exit /b 0

:pass_switch
rem call :pass_switch NAME --flag -- appends --flag when NINFER_NAME is on; off or unset passes nothing.
call :read_env %~1
if not defined PASS_VAL exit /b 0
if /i "%PASS_VAL%"=="on" goto :pass_switch_on
if /i "%PASS_VAL%"=="off" exit /b 0
rem The value is deliberately not echoed: an unquoted expansion on a command line would run
rem anything after an ampersand or pipe in it.
echo NINFER_%~1 must be on or off 1>&2
set "EXTRA_FAIL=1"
exit /b 0
:pass_switch_on
set EXTRA_ARGS=%EXTRA_ARGS% %~2
exit /b 0

:read_env
rem call :read_env NAME -- sets PASS_VAL to the value of NINFER_NAME, empty when unset. The value is read
rem through a FOR variable, which cmd substitutes after parsing, so percent signs, carets, ampersands
rem and pipes reach PASS_VAL literally; CALL SET would parse the value a second time. A double quote
rem cannot be carried inside the quoted argument built from it, so it is refused, not passed on mangled.
rem The redirects sit at the front of each command on purpose: after a \" cmd treats the rest of the line as
rem quoted, so a trailing >nul would reach findstr as a file name. There is no space before the first pipe,
rem because cmd rebuilds the left side with it and SET would then look for a name ending in a space.
set "PASS_VAL="
2>nul set NINFER_%~1| findstr /b /c:"NINFER_%~1=" | >nul findstr /c:"\""
if not errorlevel 1 goto :read_env_quote
for /f "tokens=1* delims==" %%A in ('set NINFER_%~1 2^>nul') do if /i "%%A"=="NINFER_%~1" set "PASS_VAL=%%B"
exit /b 0
:read_env_quote
echo NINFER_%~1 must not contain a double quote character 1>&2
set "EXTRA_FAIL=1"
exit /b 0
