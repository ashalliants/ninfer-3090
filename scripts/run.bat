@echo off
setlocal
rem ---------------------------------------------------------------------------------------------
rem Serve a model on one graphics card.
rem
rem   run.bat [model] [profile]     (double-click it and it asks for the model)
rem
rem   qwen38-27b             Qwen3.8-27B (recommended). Profiles: tuned (default), int8, c8
rem   qwen38-27b-qad         the same model from NVIDIA's NVFP4 QAD weights: closer to full precision, slower
rem   qwen36-35b-a3b         Qwen3.6-35B-A3B
rem   qwen38-flash-next      Qwen3.8-Flash-Next from the IQ2_XS GGUF (preview; pins 33 GiB of RAM)
rem   qwen38-flash-next-iq3  the same model from Unsloth's UD-IQ3_XXS GGUF (preview)
rem   glimmer15              Muse Glimmer 1.5 30B, text and images
rem   glimmer15-uncensored   the same model with an adapter that removes most refusals
rem   nemochonk              NemoChonk-Nano-95B-A7B (Mistral 5 Nano), text only (preview; keep it on NVMe)
rem
rem Qwen4-35B-A3B has been measured on a Tesla V100 under Linux only, so this launcher says so and stops.
rem
rem This script finds the server and the model file and passes on what you set. The settings themselves
rem are the server's: `tuned` is `ninfer-serve --profile tuned`, the lanes, context, KV format,
rem speculation, vision, host cache and sampling measured for that model on this card.
rem docs\maintainer\launcher-profiles.md has the values and the measurements. `int8` and `c8` are two
rem fixed sets for the 27B, --config files under profiles\: one request at 64K of INT8 KV, and eight
rem requests at 8K. To see what will be used, without loading the model:
rem
rem   set NINFER_PRINT_SETTINGS=on
rem   run.bat qwen38-27b
rem
rem SETTINGS come from environment variables, and one you set always wins. The ones people reach for:
rem
rem   NINFER_CONCURRENCY=4      requests served at once (the 27B on an RTX 3090 drafts with MTP from three)
rem   NINFER_CONTEXT=65536      context, in tokens
rem   NINFER_SPEC=mtp           speculation: dflash2, mtp or none, as the model has them
rem   NINFER_VISION=off         text only, for the models that take images
rem   NINFER_HOST=0.0.0.0       serve other machines too (set NINFER_API_KEY); default 127.0.0.1
rem   NINFER_PORT=8080
rem   NINFER_MODEL=FILE         the model file; NINFER_MODEL_DIR=DIR the folder to look in; NINFER_SERVER the server
rem
rem Every other ninfer-serve option is NINFER_^<OPTION^>, upper-cased with underscores: --prefill-chunk is
rem NINFER_PREFILL_CHUNK. profiles\launcher-flags.txt lists them, `ninfer-serve --help` explains them, and
rem a few have more to say:
rem
rem   NINFER_NGRAM=on^|off               copy text the request already holds as drafts (with DFlash2 or MTP)
rem   NINFER_PREFIX_CACHE=off           keep no conversations in host RAM (NINFER_HOST_CONTEXT_MIB=0)
rem   NINFER_FALLBACK=off               fail instead of fitting the context or the host cache to a busy machine
rem   NINFER_MIN_P, NINFER_PRESENCE_PENALTY   "default" leaves the model's own
rem   NINFER_ALLOWED_HOST="a.lan,b"     more names the server answers to without a key
rem   NINFER_GRAFT, NINFER_LORA         one NAME=PATH each (NINFER_DEFAULT_GRAFT, NINFER_DEFAULT_LORA)
rem   NINFER_GRAFTS=off                 load no graft, not even the 27B's "godmode" one, which is loaded when
rem                                     its file is in artifacts\grafts (or NINFER_GRAFT_DIR);
rem                                     NINFER_DEFAULT_GRAFT=on applies it to requests that name none
rem   NINFER_NGRAM_VOLUME=FILE          Flash-Next's 29 GB n-gram table, read on every prompt: a copy on NVMe
rem                                     prefills 1.1-1.4x faster than one on a SATA SSD
rem
rem Values are passed literally (percent signs, carets, ampersands and parentheses are safe); a value may
rem not contain a double quote.
rem
rem IF THE CARD IS BUSY the server starts at the largest context that fits the free memory, never below a
rem floor, and says so. If pinning the host cache fails, this script retries with half of it. A value you
rem set is used as given.
rem ---------------------------------------------------------------------------------------------

set "MODEL_KEY=%~1"
set "PROFILE=%~2"
if "%PROFILE%"=="" set "PROFILE=tuned"
set "GRAFT_FILE="
set "NOTE="
set "HOST_RETRYING=0"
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
  set "NOTE=Loads in about 2 minutes: 33 GiB of experts are pinned in host RAM"
  goto :model_known
)
if /i "%MODEL_KEY%"=="qwen38-flash-next-iq3" (
  set "ARTIFACT=qwen4exp-ud-iq3xxs-mtp-vision.ninfer"
  set "TITLE=Qwen3.8-Flash-Next (Unsloth UD-IQ3_XXS)"
  set "NOTE=Loads in 2-3 minutes: 36 GiB of experts are pinned in host RAM (42 GiB with NINFER_PARTIAL_RAM_RESIDENCY=off)"
  goto :model_known
)
if /i "%MODEL_KEY%"=="glimmer15" (
  set "ARTIFACT=glimmer15-vision.ninfer"
  set "TITLE=Muse Glimmer 1.5 30B"
  goto :model_known
)
if /i "%MODEL_KEY%"=="glimmer15-uncensored" (
  set "ARTIFACT=glimmer15-vision.ninfer"
  set "TITLE=Muse Glimmer 1.5 30B, uncensored"
  goto :model_known
)
if /i "%MODEL_KEY%"=="nemochonk" (
  set "ARTIFACT=nemochonk-mxfp4.ninfer"
  set "TITLE=NemoChonk-Nano-95B-A7B (Mistral 5 Nano)"
  set "NOTE=Experts that fit neither the card nor RAM are read from the model file while it answers: keep it on NVMe"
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
echo   3  Qwen3.8-Flash-Next  (preview: needs 64 GB of RAM)
echo   4  Qwen3.8-Flash-Next, Unsloth UD-IQ3_XXS  (preview: better text, about half the speed, no images)
echo   5  Qwen3.8-27B, NVIDIA NVFP4 QAD  (preview: closer to full precision, slower)
echo   6  Muse Glimmer 1.5 30B  (text and images)
echo   7  Mistral 5 NemoChonk-Nano-95B-A7B  (preview: text only; keep the model on NVMe)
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
rem An explicit NINFER_MODEL_DIR is taken verbatim and never probed, as in run.sh.
if not "%NINFER_MODEL_DIR%"=="" set "MODEL_DIR=%NINFER_MODEL_DIR%"
set "MODEL=%MODEL_DIR%\%ARTIFACT%"
rem Flash-Next: the build with the MTP drafter and the vision tower is preferred, then the one with the drafter.
if /i not "%MODEL_KEY%"=="qwen38-flash-next" goto :flash_next_file_done
if exist "%MODEL_DIR%\qwen4exp-iq2xs-mtp.ninfer" set "MODEL=%MODEL_DIR%\qwen4exp-iq2xs-mtp.ninfer"
if exist "%MODEL_DIR%\qwen4exp-iq2xs-mtp-vision.ninfer" set "MODEL=%MODEL_DIR%\qwen4exp-iq2xs-mtp-vision.ninfer"
:flash_next_file_done
rem Glimmer: without the build with the vision tower, the older text-only download still runs.
if /i not "%ARTIFACT%"=="glimmer15-vision.ninfer" goto :glimmer_file_done
if exist "%MODEL%" goto :glimmer_file_done
if not exist "%MODEL_DIR%\glimmer15.ninfer" goto :glimmer_file_done
set "MODEL=%MODEL_DIR%\glimmer15.ninfer"
if "%NINFER_MODEL%"=="" set "NOTE=This model file is text only. For images, get the new one: download-model.bat glimmer15"
:glimmer_file_done
if not "%NINFER_MODEL%"=="" set "MODEL=%NINFER_MODEL%"
set "HOST=127.0.0.1"
set "PORT=8080"
if not "%NINFER_HOST%"=="" set "HOST=%NINFER_HOST%"
if not "%NINFER_PORT%"=="" set "PORT=%NINFER_PORT%"
set "SERVER=%ROOT%\build-ninja\apps\ninfer-serve.exe"
if not exist "%SERVER%" set "SERVER=%~dp0ninfer-serve.exe"
if not "%NINFER_SERVER%"=="" set "SERVER=%NINFER_SERVER%"
rem profiles\ sits beside this launcher in both layouts.
set "PROFILES_DIR=%~dp0profiles"

rem ARGS is the server's command line after the model. Every value is added inside its own quotes with the
rem unquoted `set NAME=value` form, so a path with "&", "|" or ")" stays inert. No line that expands one
rem sits in a parenthesised block, where a ")" could end the block.
set ARGS=--host "%HOST%" --port "%PORT%"
if /i "%PROFILE%"=="tuned" goto :profile_tuned
if /i "%MODEL_KEY%/%PROFILE%"=="qwen38-27b/int8" goto :profile_file
if /i "%MODEL_KEY%/%PROFILE%"=="qwen38-27b/c8" goto :profile_file
echo Model %MODEL_KEY% has no profile %PROFILE% 1>&2
call :usage 1>&2
exit /b 2
:profile_file
set "PROFILE_FILE=%PROFILES_DIR%\%MODEL_KEY%-%PROFILE%.json"
set ARGS=%ARGS% --profile none --config "%PROFILE_FILE%"
if exist "%PROFILE_FILE%" goto :profile_done
echo Missing launcher profile: "%PROFILE_FILE%" 1>&2
exit /b 1
:profile_tuned
set ARGS=%ARGS% --profile tuned
:profile_done

rem Variables whose name or values differ from the option's.
set "FAIL="
call :read_env context
if defined PASS_VAL set ARGS=%ARGS% --max-context "%PASS_VAL%"
call :read_env concurrency
if defined PASS_VAL set ARGS=%ARGS% --max-concurrency "%PASS_VAL%"
call :read_switch ngram
if "%PASS_VAL%"=="on" set ARGS=%ARGS% --ngram-draft-tokens 15
if "%PASS_VAL%"=="off" set ARGS=%ARGS% --no-ngram-draft-tokens
call :read_switch fallback
set "FALLBACK=%PASS_VAL%"
if "%FALLBACK%"=="off" set ARGS=%ARGS% --no-fit-context
call :read_switch prefix-cache
if not "%PASS_VAL%"=="off" goto :prefix_cache_done
set "NINFER_HOST_CONTEXT_MIB=0"
set "NINFER_CONTEXT_STORE="
set "NINFER_CONTEXT_STORE_MAX_GIB="
set "NINFER_CONTEXT_NVME_MIB="
:prefix_cache_done
call :read_switch print-settings
set "PRINT_SETTINGS=%PASS_VAL%"
rem A draft count means nothing without speculation.
if /i "%NINFER_SPEC%"=="none" set "NINFER_DRAFT_TOKENS="

rem Every other option: NINFER_^<OPTION^>, by the kinds launcher-flags.txt explains.
set "KEY_ARG="
set "LAUNCHER_FLAGS=%PROFILES_DIR%\launcher-flags.txt"
if exist "%LAUNCHER_FLAGS%" goto :flags_found
echo Missing launcher flag list: "%LAUNCHER_FLAGS%" 1>&2
exit /b 1
:flags_found
for /f "usebackq eol=# tokens=1,2" %%A in ("%LAUNCHER_FLAGS%") do call :pass_%%A %%B

rem The 27B's own graft, "godmode": loaded when its file is there, applied only to requests that name it
rem unless NINFER_DEFAULT_GRAFT=on.
set "GODMODE="
if /i "%NINFER_GRAFTS%"=="off" goto :graft_done
if "%GRAFT_FILE%"=="" goto :own_graft_done
set "GRAFT_DIR=%ROOT%\artifacts\grafts"
if not "%NINFER_GRAFT_DIR%"=="" set "GRAFT_DIR=%NINFER_GRAFT_DIR%"
if exist "%GRAFT_DIR%\%GRAFT_FILE%" goto :own_graft_found
echo WARNING: graft file not found, serving without a graft: "%GRAFT_DIR%\%GRAFT_FILE%" 1>&2
echo          Requests naming "godmode" will fail with unknown_graft. 1>&2
goto :own_graft_done
:own_graft_found
set "GODMODE=1"
set ARGS=%ARGS% --graft "godmode=%GRAFT_DIR%\%GRAFT_FILE%"
if /i "%NINFER_DEFAULT_GRAFT%"=="on" set ARGS=%ARGS% --default-graft godmode
:own_graft_done
call :read_env graft
if defined PASS_VAL set ARGS=%ARGS% --graft "%PASS_VAL%"
call :read_env default-graft
if /i not "%PASS_VAL%"=="on" if defined PASS_VAL set ARGS=%ARGS% --default-graft "%PASS_VAL%"
:graft_done

call :read_env lora
if defined PASS_VAL set ARGS=%ARGS% --lora "%PASS_VAL%"
rem glimmer15-uncensored: the adapter download-model.bat puts beside the model, for every request that names no LoRA.
set "UNCENSORED_LORA="
call :read_env default-lora
if /i not "%MODEL_KEY%"=="glimmer15-uncensored" goto :uncensored_done
for %%I in ("%MODEL%") do set "UNCENSORED_LORA=%%~dpIglimmer15-uncensored-lora"
set ARGS=%ARGS% --lora "uncensored=%UNCENSORED_LORA%"
if not defined PASS_VAL set "PASS_VAL=uncensored"
:uncensored_done
if defined PASS_VAL set ARGS=%ARGS% --default-lora "%PASS_VAL%"

rem Names for the Host check (a DNS alias, a proxy's public name), one --allowed-host each. A "*" or "?" is
rem refused here: "for" would treat it as a file pattern and silently drop it.
if "%NINFER_ALLOWED_HOST%"=="" goto :allowed_host_done
echo(%NINFER_ALLOWED_HOST%| findstr /r "[*?]" >nul
if not errorlevel 1 (
  echo NINFER_ALLOWED_HOST takes plain host names, not wildcards: %NINFER_ALLOWED_HOST% 1>&2
  exit /b 1
)
for %%H in (%NINFER_ALLOWED_HOST%) do call :allow_host %%H
:allowed_host_done
if defined FAIL exit /b 2

if exist "%SERVER%" goto :server_found
echo Missing "%SERVER%" 1>&2
echo Build it first:  .\scripts\build.ps1 1>&2
exit /b 1
:server_found
if exist "%MODEL%" goto :model_found
echo Missing model: "%MODEL%" 1>&2
echo Download it first:  download-model.bat %MODEL_KEY% 1>&2
exit /b 1
:model_found
if not defined UNCENSORED_LORA goto :uncensored_found
if exist "%UNCENSORED_LORA%\adapter_config.json" if exist "%UNCENSORED_LORA%\adapter_model.safetensors" goto :uncensored_found
echo Missing the uncensoring adapter: "%UNCENSORED_LORA%" 1>&2
echo Download it first:  download-model.bat glimmer15-uncensored   ^(8 MB; the model itself is kept^) 1>&2
exit /b 1
:uncensored_found
rem The n-gram table is found here rather than by the server after a long load.
if "%NINFER_NGRAM_VOLUME%"=="" goto :volume_found
if exist "%NINFER_NGRAM_VOLUME%" if not exist "%NINFER_NGRAM_VOLUME%\" goto :volume_found
echo NINFER_NGRAM_VOLUME must name an .ngram file: "%NINFER_NGRAM_VOLUME%" 1>&2
echo Clear it to read the one beside the model. 1>&2
exit /b 2
:volume_found
set SHOWN_ARGS=%ARGS%
if not defined KEY_ARG goto :key_done
set SHOWN_ARGS=%BEFORE_KEY% --api-key "%%NINFER_API_KEY%%"%ARGS%
set ARGS=%BEFORE_KEY%%KEY_ARG%%ARGS%
:key_done

if not "%PRINT_SETTINGS%"=="on" goto :banner
"%SERVER%" "%MODEL%" %ARGS% --print-settings
exit /b %ERRORLEVEL%

:banner
echo %TITLE%
if defined NOTE echo %NOTE%
if /i not "%MODEL_KEY%"=="qwen38-flash-next" goto :flash_next_hint_done
for %%I in ("%MODEL%") do if /i "%%~nxI"=="qwen4exp-iq2xs.ninfer" echo Faster decode and images: download-model.bat qwen38-flash-next fetches qwen4exp-iq2xs-mtp-vision.ninfer; this launcher then uses it.
:flash_next_hint_done
if defined GODMODE echo Graft: godmode = %GRAFT_FILE%
if defined UNCENSORED_LORA echo Uncensored: requests use the "uncensored" adapter unless they ask for another; "lora": "" gets the original model
if not "%NINFER_ALLOWED_HOST%"=="" echo Allowed host names: %NINFER_ALLOWED_HOST%
rem The exact command, so a tuned setup can be copied into another launcher (llama-swap, a service).
rem The key is named, not written out.
echo Command: "%SERVER%" "%MODEL%" %SHOWN_ARGS%
echo API: http://%HOST%:%PORT%/v1
rem The live dashboard (speed, lanes, memory, GPU). The key, when there is one, rides after the #, which
rem the browser never sends to the server, so the page opens already signed in. PowerShell percent-encodes
rem the key, so any character in it is safe in a link. Only a console is shown the key: output that goes to a
rem file is kept, and read by others.
set "DASH_HOST=%HOST%"
if "%HOST%"=="0.0.0.0" set "DASH_HOST=127.0.0.1"
set "DASH_KEY="
set "DASH_SHOW_KEY="
if defined NINFER_API_KEY powershell -NoProfile -Command "exit [int][Console]::IsOutputRedirected" && set "DASH_SHOW_KEY=1"
if defined DASH_SHOW_KEY for /f "usebackq delims=" %%K in (`powershell -NoProfile -Command "[uri]::EscapeDataString($env:NINFER_API_KEY)"`) do set "DASH_KEY=#key=%%K"
echo Dashboard: http://%DASH_HOST%:%PORT%/dashboard%DASH_KEY%
if not "%DASH_HOST%"=="%HOST%" echo            (on another computer, use this machine's address instead of %DASH_HOST%)
echo.

if /i "%PROFILE%"=="tuned" goto :launch_logged
"%SERVER%" "%MODEL%" %ARGS%
exit /b %ERRORLEVEL%

:launch_logged
rem Run the server with its output shown and kept, so a failure this launcher can explain or retry is told
rem apart from any other. Only a failed host pin retries; a crash or a bad artifact does not.
rem The log is written as ASCII on purpose: Tee-Object writes UTF-16, which findstr cannot search.
set "SERVER_LOG=%TEMP%\ninfer-run-%RANDOM%%RANDOM%.log"
"%SERVER%" "%MODEL%" %ARGS% 2>&1 | powershell -NoProfile -Command "$input | ForEach-Object { $_; Add-Content -LiteralPath $env:SERVER_LOG -Value $_ -Encoding Ascii }"
rem The context fit, or a pool sized to the card, found no room for even its smallest.
findstr /c:"not enough free GPU memory" /c:"minimum Engine runtime reservation requires" "%SERVER_LOG%" >nul 2>&1
if not errorlevel 1 goto :memory_advice
rem A context or pool the caller fixed.
findstr /c:"requested Engine runtime reservation requires" "%SERVER_LOG%" >nul 2>&1
if not errorlevel 1 goto :reservation_advice
findstr /c:"cudaMallocHost failed" "%SERVER_LOG%" >nul 2>&1
if errorlevel 1 goto :server_done

rem Retry with half the host cache, for the models whose tuned settings pin one of 8 GiB
rem (serving_profile.cpp). A size the caller chose is theirs, but the last retry's is ours.
set "HOST_RETRY=0"
if /i "%MODEL_KEY%"=="qwen38-27b" set "HOST_RETRY=1"
if /i "%MODEL_KEY%"=="qwen38-27b-qad" set "HOST_RETRY=1"
if /i "%MODEL_KEY%"=="qwen36-35b-a3b" set "HOST_RETRY=1"
if "%FALLBACK%"=="off" set "HOST_RETRY=0"
if /i "%NINFER_AUTO_HOST_CACHE%"=="on" set "HOST_RETRY=0"
if not "%NINFER_HOST_CONTEXT_MIB%"=="" if "%HOST_RETRYING%"=="0" set "HOST_RETRY=0"
if "%HOST_RETRY%"=="0" goto :server_done
set "HOST_CONTEXT_MIB=8192"
if not "%NINFER_HOST_CONTEXT_MIB%"=="" set "HOST_CONTEXT_MIB=%NINFER_HOST_CONTEXT_MIB%"
if "%HOST_CONTEXT_MIB%"=="0" goto :server_done
set "NEXT_HOST_MIB=0"
if %HOST_CONTEXT_MIB% GTR 2048 set /a NEXT_HOST_MIB=HOST_CONTEXT_MIB/2
echo.
echo Could not pin %HOST_CONTEXT_MIB% MiB of host RAM for the context cache. Retrying with %NEXT_HOST_MIB% MiB.
echo Set NINFER_HOST_CONTEXT_MIB to choose your own, or NINFER_FALLBACK=off to fail instead.
echo.
del "%SERVER_LOG%" >nul 2>&1
set "HOST_RETRYING=1"
set "NINFER_HOST_CONTEXT_MIB=%NEXT_HOST_MIB%"
goto :model_known

:memory_advice
echo.
echo %TITLE% could not start: the graphics card does not have enough free memory, even for a
echo reduced context. Close other programs that use the GPU (games, video, other AI tools)
echo and run this again. `nvidia-smi` lists what is using it.
goto :server_done

:reservation_advice
echo.
echo The context or KV pool this run asked for does not fit the free GPU memory next to the model at this concurrency.
echo NINFER_CONTEXT, NINFER_KV_CAPACITY and NINFER_FALLBACK=off each turn off the automatic fit. Any of these will work:
echo   - clear them, so the server picks the largest context that fits and says which
echo   - lower NINFER_CONCURRENCY (each lane reserves memory), or lower the context or KV pool you set
echo   - close other programs that use the GPU; `nvidia-smi` lists what is using it.

:server_done
rem The pipe hides the server's own exit status, so report failure from what it logged.
findstr /c:"FATAL" "%SERVER_LOG%" >nul 2>&1
set "SERVER_STATUS=0"
if not errorlevel 1 set "SERVER_STATUS=1"
del "%SERVER_LOG%" >nul 2>&1
exit /b %SERVER_STATUS%

:usage
echo usage: run.bat ^<model^> [profile]
echo   qwen38-27b             Qwen3.8-27B (recommended). Profiles: tuned (default), int8, c8
echo   qwen38-27b-qad         the same model from NVIDIA NVFP4 QAD weights: more accurate, slower
echo   qwen36-35b-a3b         Qwen3.6-35B-A3B
echo   qwen38-flash-next      Qwen3.8-Flash-Next (preview)
echo   qwen38-flash-next-iq3  Qwen3.8-Flash-Next, Unsloth UD-IQ3_XXS (preview)
echo   glimmer15              Muse Glimmer 1.5 30B, text and images
echo   glimmer15-uncensored   the same model with an adapter that removes most refusals
echo   nemochonk              NemoChonk-Nano-95B-A7B, text only (preview)
exit /b 0

:allow_host
set ARGS=%ARGS% --allowed-host %~1
exit /b 0

:pass_value
call :read_env %~1
if defined PASS_VAL if "%~1"=="api-key" goto :pass_key
if defined PASS_VAL set ARGS=%ARGS% --%~1 "%PASS_VAL%"
exit /b 0

rem The key is kept apart from the other options until they have been printed.
:pass_key
set BEFORE_KEY=%ARGS%
set KEY_ARG= --api-key "%PASS_VAL%"
set "ARGS="
exit /b 0

:pass_prefer
call :read_env %~1
if defined PASS_VAL set ARGS=%ARGS% --prefer "%~1=%PASS_VAL%"
exit /b 0

:pass_prefer-switch
call :read_switch %~1
if "%PASS_VAL%"=="on" set ARGS=%ARGS% --prefer %~1
exit /b 0

:pass_preset
call :read_env %~1
if not defined PASS_VAL exit /b 0
if /i "%PASS_VAL%"=="default" goto :pass_no
set ARGS=%ARGS% --%~1 "%PASS_VAL%"
exit /b 0

:pass_switch
call :read_switch %~1
if "%PASS_VAL%"=="on" set ARGS=%ARGS% --%~1
exit /b 0

:pass_setting
call :read_switch %~1
if "%PASS_VAL%"=="on" set ARGS=%ARGS% --%~1
if not "%PASS_VAL%"=="off" exit /b 0
:pass_no
set ARGS=%ARGS% --no-%~1
exit /b 0

:read_switch
rem call :read_switch option -- like read_env, but PASS_VAL is "on", "off" or empty; anything else fails the launch.
call :read_env %~1
if not defined PASS_VAL exit /b 0
if /i "%PASS_VAL%"=="on" (
  set "PASS_VAL=on"
  exit /b 0
)
if /i "%PASS_VAL%"=="off" (
  set "PASS_VAL=off"
  exit /b 0
)
rem The value is deliberately not echoed: an unquoted expansion on a command line would run
rem anything after an ampersand or pipe in it.
echo %PASS_NAME% must be on or off 1>&2
set "PASS_VAL="
set "FAIL=1"
exit /b 0

:read_env
rem call :read_env option -- sets PASS_NAME to the option's variable and PASS_VAL to its value, empty when unset.
rem Variable names ignore case, so NINFER_log_level reads NINFER_LOG_LEVEL. The value is read
rem through a FOR variable, which cmd substitutes after parsing, so percent signs, carets, ampersands
rem and pipes reach PASS_VAL literally; CALL SET would parse the value a second time. A double quote
rem cannot be carried inside the quoted argument built from it, so it is refused, not passed on mangled.
rem The redirects sit at the front of each command on purpose: after a \" cmd treats the rest of the line as
rem quoted, so a trailing >nul would reach findstr as a file name. There is no space before the first pipe,
rem because cmd rebuilds the left side with it and SET would then look for a name ending in a space.
set "PASS_VAL="
set "PASS_NAME=%~1"
set "PASS_NAME=NINFER_%PASS_NAME:-=_%"
if not defined %PASS_NAME% exit /b 0
2>nul set %PASS_NAME%| findstr /b /i /c:"%PASS_NAME%=" | >nul findstr /c:"\""
if not errorlevel 1 goto :read_env_quote
for /f "tokens=1* delims==" %%A in ('set %PASS_NAME% 2^>nul') do if /i "%%A"=="%PASS_NAME%" (
  set "PASS_NAME=%%A"
  set "PASS_VAL=%%B"
)
exit /b 0
:read_env_quote
for /f "delims==" %%A in ('set %PASS_NAME% 2^>nul') do if /i "%%A"=="%PASS_NAME%" set "PASS_NAME=%%A"
echo %PASS_NAME% must not contain a double quote character 1>&2
set "FAIL=1"
exit /b 0
