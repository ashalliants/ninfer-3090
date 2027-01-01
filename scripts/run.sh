#!/usr/bin/env bash
# ------------------------------------------------------------------------------------------------
# Serve a model on one graphics card.
#
#   run.sh <model> [profile]                    e.g.  run.sh qwen38-27b
#
#   qwen38-27b             Qwen3.8-27B (recommended). Profiles: tuned (default), int8, c8
#   qwen38-27b-qad         the same model from NVIDIA's NVFP4 QAD weights: closer to full precision, slower
#   qwen36-35b-a3b         Qwen3.6-35B-A3B
#   qwen38-flash-next      Qwen3.8-Flash-Next from the IQ2_XS GGUF (preview; pins 33 GiB of RAM)
#   qwen38-flash-next-iq3  the same model from Unsloth's UD-IQ3_XXS GGUF (preview)
#   qwen4-35b-a3b          Qwen4-35B-A3B from Unsloth's Q8_0 GGUF (measured on a Tesla V100 only: run-v100.sh)
#   glimmer15              Muse Glimmer 1.5 30B, text and images
#   glimmer15-uncensored   the same model with an adapter that removes most refusals
#   nemochonk              NemoChonk-Nano-95B-A7B (Mistral 5 Nano), text only (preview; keep it on NVMe)
#
# This script finds the server and the model file and passes on what you set. The settings themselves are the
# server's: `tuned` is `ninfer-serve --profile tuned`, the lanes, context, KV format, speculation, vision, host
# cache and sampling measured for that model on this card. docs/maintainer/launcher-profiles.md has the values and
# the measurements. `int8` and `c8` are two fixed sets for the 27B, --config files under profiles/: one request at
# 64K of INT8 KV, and eight requests at 8K. To see what will be used, without loading the model:
#
#   NINFER_PRINT_SETTINGS=on ./run.sh qwen38-27b
#
# SETTINGS come from environment variables, and one you set always wins. The ones people reach for:
#
#   NINFER_CONCURRENCY=4      requests served at once (the 27B on an RTX 3090 drafts with MTP from three)
#   NINFER_CONTEXT=65536      context, in tokens
#   NINFER_SPEC=mtp           speculation: dflash2, mtp or none, as the model has them
#   NINFER_VISION=off         text only, for the models that take images
#   NINFER_HOST=0.0.0.0       serve other machines too (set NINFER_API_KEY); default 127.0.0.1
#   NINFER_PORT=8080
#   NINFER_OPEN_CHAT=off      do not open the chat page in your browser when the model is ready
#   NINFER_MODEL=FILE         the model file; NINFER_MODEL_DIR=DIR the folder to look in; NINFER_SERVER the server
#
# Every other ninfer-serve option is NINFER_<OPTION>, upper-cased with underscores: --prefill-chunk is
# NINFER_PREFILL_CHUNK. profiles/launcher-flags.txt lists them, `ninfer-serve --help` explains them, and a few have
# more to say:
#
#   NINFER_NGRAM=on|off                copy text the request already holds as drafts (with DFlash2 or MTP)
#   NINFER_PREFIX_CACHE=off            keep no conversations in host RAM (NINFER_HOST_CONTEXT_MIB=0)
#   NINFER_FALLBACK=off                fail instead of fitting the context or the host cache to a busy machine
#   NINFER_MIN_P, NINFER_PRESENCE_PENALTY, NINFER_REASONING_LOOP   "default" (or off) leaves the model's own
#   NINFER_ALLOWED_HOST="a.lan,b"      more names the server answers to without a key
#   NINFER_GRAFT, NINFER_LORA          NAME=PATH entries separated by ';' (NINFER_DEFAULT_GRAFT, NINFER_DEFAULT_LORA)
#   NINFER_DFLASH2_DIR=DIR             Qwen4-35B-A3B's DFlash2 drafter, when it is not beside the model
#   NINFER_NGRAM_VOLUME=FILE           the 29 GB n-gram table of Flash-Next and Qwen4-35B-A3B, read on every
#                                      prompt: a copy on NVMe prefills 1.1-1.4x faster than one on a SATA SSD
#   NINFER_ALLOW_UNLOCKED_HOST_MEMORY=on   those two models pin over 30 GiB of RAM; where a container caps the
#                                      memory-lock limit and you cannot raise it (ulimit -l unlimited), go on anyway
#
# IF THE CARD IS BUSY the server starts at the largest context that fits the free memory, never below a floor, and
# says so. If pinning the host cache fails, this script retries with half of it. A value you set is used as given.
# ------------------------------------------------------------------------------------------------
set -euo pipefail

usage() {
  printf 'usage: %s <model> [profile]\n' "${0##*/}"
  printf '  qwen38-27b             Qwen3.8-27B (recommended). Profiles: tuned (default), int8, c8\n'
  printf '  qwen38-27b-qad         the same model from NVIDIA NVFP4 QAD weights: more accurate, slower\n'
  printf '  qwen36-35b-a3b         Qwen3.6-35B-A3B\n'
  printf '  qwen38-flash-next      Qwen3.8-Flash-Next (preview)\n'
  printf '  qwen38-flash-next-iq3  Qwen3.8-Flash-Next, Unsloth UD-IQ3_XXS (preview)\n'
  printf '  qwen4-35b-a3b          Qwen4-35B-A3B (Tesla V100 only: serve it with run-v100.sh)\n'
  printf '  glimmer15              Muse Glimmer 1.5 30B, text and images\n'
  printf '  glimmer15-uncensored   the same model with an adapter that removes most refusals\n'
  printf '  nemochonk              NemoChonk-Nano-95B-A7B, text only (preview)\n'
}

model_key="${1:-}"
profile="${2:-tuned}"
note=''
case "$model_key" in
  -h|--help) usage; exit 0 ;;
  qwen38-27b)     artifact='qwen3_8_27b.ninfer';           title='Qwen3.8-27B' ;;
  qwen38-27b-qad) artifact='qwen3_8_27b_nvfp4_qad.ninfer'; title='Qwen3.8-27B (NVIDIA NVFP4 QAD)' ;;
  qwen36-35b-a3b) artifact='qwen3_6_35b_a3b.ninfer';       title='Qwen3.6-35B-A3B' ;;
  qwen38-flash-next)
    artifact='qwen4exp-iq2xs.ninfer'; title='Qwen3.8-Flash-Next (IQ2_XS)'
    note='Loads in about 2 minutes: 33 GiB of experts are pinned in host RAM' ;;
  qwen38-flash-next-iq3)
    artifact='qwen4exp-ud-iq3xxs-mtp-vision.ninfer'; title='Qwen3.8-Flash-Next (Unsloth UD-IQ3_XXS)'
    note='Loads in 2-3 minutes: 36 GiB of experts are pinned in host RAM (42 GiB with NINFER_PARTIAL_RAM_RESIDENCY=off)' ;;
  qwen4-35b-a3b)
    artifact='qwen4_35b_a3b_q8_0_vision.ninfer'; title='Qwen4-35B-A3B (Q8_0)'
    note='Loads in a few minutes: about 32 GiB of experts are pinned in host RAM. Measured on a Tesla V100 32 GB only (run-v100.sh)' ;;
  glimmer15)            artifact='glimmer15-vision.ninfer'; title='Muse Glimmer 1.5 30B' ;;
  glimmer15-uncensored) artifact='glimmer15-vision.ninfer'; title='Muse Glimmer 1.5 30B, uncensored' ;;
  nemochonk)
    artifact='nemochonk-mxfp4.ninfer'; title='NemoChonk-Nano-95B-A7B (Mistral 5 Nano)'
    note='Experts that fit neither the card nor RAM are read from the model file while it answers: keep it on NVMe' ;;
  '') usage >&2; exit 2 ;;
  *) printf 'Unknown model: %s\n' "$model_key" >&2; usage >&2; exit 2 ;;
esac
case "$model_key/$profile" in
  */tuned|qwen38-27b/int8|qwen38-27b/c8) ;;
  *) printf 'Model %s has no profile %s\n' "$model_key" "$profile" >&2; usage >&2; exit 2 ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/.." && pwd)"
# profiles/ sits beside this script in a checkout and in an unpacked release alike.
profiles_dir="$script_dir/profiles"
# A checkout keeps models/ and build-linux/ above this script; a release keeps models/ and ninfer-serve beside it.
# Look for the model itself, not for a models/ folder: a release may be unpacked below a folder that has one. A
# folder the caller named is never second-guessed.
if [[ -n "${NINFER_MODEL_DIR:-}" ]]; then
  model_dir="$NINFER_MODEL_DIR"
else
  model_dir="$root/models"
  [[ -f "$model_dir/$artifact" || ( "$artifact" == 'glimmer15-vision.ninfer' && -f "$model_dir/glimmer15.ninfer" ) ]] ||
    model_dir="$script_dir/models"
fi
MODEL="${NINFER_MODEL:-$model_dir/$artifact}"
if [[ -z "${NINFER_MODEL:-}" && "$model_key" == 'qwen38-flash-next' ]]; then
  # The build with the MTP drafter and the vision tower is preferred, then the one with the drafter.
  for candidate in qwen4exp-iq2xs-mtp-vision.ninfer qwen4exp-iq2xs-mtp.ninfer; do
    if [[ -f "$model_dir/$candidate" ]]; then MODEL="$model_dir/$candidate"; break; fi
  done
fi
# Glimmer: without the build with the vision tower, the older text-only download still runs.
if [[ -z "${NINFER_MODEL:-}" && "$artifact" == 'glimmer15-vision.ninfer' && ! -f "$MODEL" && -f "$model_dir/glimmer15.ninfer" ]]; then
  MODEL="$model_dir/glimmer15.ninfer"
  note='This model file is text only. For images, get the new one: download-model.sh glimmer15'
fi
model_folder="$(dirname -- "$MODEL")"
HOST="${NINFER_HOST:-127.0.0.1}"
PORT="${NINFER_PORT:-8080}"
server="${NINFER_SERVER:-$root/build-linux/apps/ninfer-serve}"
[[ -x "$server" ]] || server="$script_dir/ninfer-serve"

args=(--host "$HOST" --port "$PORT")
if [[ "$profile" == 'tuned' ]]; then
  args+=(--profile tuned)
else
  profile_file="$profiles_dir/$model_key-$profile.json"
  if [[ ! -f "$profile_file" ]]; then
    printf 'Missing launcher profile: %s\n' "$profile_file" >&2
    exit 1
  fi
  args+=(--profile none --config "$profile_file")
fi

# Variables whose name or values differ from the option's.
on_off() { # on_off <variable>: its value, "on", "off" or nothing
  case "${!1:-}" in
    ''|on|off) printf '%s' "${!1:-}" ;;
    *) printf '%s must be on or off, got %s\n' "$1" "${!1}" >&2; exit 2 ;;
  esac
}
# Once the model is ready the server opens the chat page, if someone at this screen started it.
open_chat="$(on_off NINFER_OPEN_CHAT)"
[[ "$open_chat" == 'off' ]] || args+=(--open-chat)
[[ -z "${NINFER_CONTEXT:-}" ]] || args+=(--max-context "$NINFER_CONTEXT")
[[ -z "${NINFER_CONCURRENCY:-}" ]] || args+=(--max-concurrency "$NINFER_CONCURRENCY")
ngram="$(on_off NINFER_NGRAM)"
[[ "$ngram" != 'on' ]] || args+=(--ngram-draft-tokens 15)
[[ "$ngram" != 'off' ]] || args+=(--no-ngram-draft-tokens)
fallback="$(on_off NINFER_FALLBACK)"
[[ "$fallback" != 'off' ]] || args+=(--no-fit-context)
prefix_cache="$(on_off NINFER_PREFIX_CACHE)"
if [[ "$prefix_cache" == 'off' ]]; then
  export NINFER_HOST_CONTEXT_MIB=0
  unset NINFER_CONTEXT_STORE NINFER_CONTEXT_STORE_MAX_GIB NINFER_CONTEXT_NVME_MIB
fi
# A draft count means nothing without speculation, and a drafter nothing to another kind of it.
[[ "${NINFER_SPEC:-}" != 'none' ]] || unset NINFER_DRAFT_TOKENS
if [[ -n "${NINFER_DFLASH2_DIR:-}" && "$model_key" == 'qwen4-35b-a3b' ]]; then
  if [[ "${NINFER_SPEC:-dflash2}" == 'dflash2' && "${NINFER_CONCURRENCY:-1}" == '1' ]]; then
    args+=(--draft-model "$NINFER_DFLASH2_DIR")
  fi
fi

# Every other option: NINFER_<OPTION>, by the kinds launcher-flags.txt explains.
launcher_flags="$profiles_dir/launcher-flags.txt"
if [[ ! -f "$launcher_flags" ]]; then
  printf 'Missing launcher flag list: %s\n' "$launcher_flags" >&2
  exit 1
fi
while read -r kind flag; do
  case "$kind" in value|preset|switch|setting|prefer|prefer-switch) ;; *) continue ;; esac
  var="NINFER_${flag^^}"
  var="${var//-/_}"
  value="${!var:-}"
  [[ -n "$value" ]] || continue
  case "$kind" in
    value) args+=("--$flag" "$value") ;;
    prefer) args+=(--prefer "$flag=$value") ;;
    prefer-switch)
      value="$(on_off "$var")"
      [[ "$value" != 'on' ]] || args+=(--prefer "$flag") ;;
    preset) if [[ "$value" == 'default' ]]; then args+=("--no-$flag"); else args+=("--$flag" "$value"); fi ;;
    *)
      value="$(on_off "$var")"
      if [[ "$value" == 'on' ]]; then args+=("--$flag")
      elif [[ "$kind" == 'setting' ]]; then args+=("--no-$flag"); fi ;;
  esac
done < "$launcher_flags"

# NAME=PATH entries separated by ';' (a path may hold spaces or commas), each passed on its own.
entries() { # entries <option> <list>
  local entry list
  IFS=';' read -r -a list <<< "$2"
  for entry in ${list[@]+"${list[@]}"}; do
    [[ -z "$entry" ]] || args+=("$1" "$entry")
  done
}
entries --graft "${NINFER_GRAFT:-}"
[[ -z "${NINFER_DEFAULT_GRAFT:-}" ]] || args+=(--default-graft "$NINFER_DEFAULT_GRAFT")
entries --lora "${NINFER_LORA:-}"
# glimmer15-uncensored: the adapter download-model.sh puts beside the model, for every request that names no LoRA.
uncensored_lora=''
if [[ "$model_key" == 'glimmer15-uncensored' ]]; then
  uncensored_lora="$model_folder/glimmer15-uncensored-lora"
  args+=(--lora "uncensored=$uncensored_lora")
  NINFER_DEFAULT_LORA="${NINFER_DEFAULT_LORA:-uncensored}"
fi
[[ -z "${NINFER_DEFAULT_LORA:-}" ]] || args+=(--default-lora "$NINFER_DEFAULT_LORA")
IFS=$', \t' read -r -a allowed_hosts <<< "${NINFER_ALLOWED_HOST:-}"
for allowed_name in ${allowed_hosts[@]+"${allowed_hosts[@]}"}; do
  [[ -z "$allowed_name" ]] || args+=(--allowed-host "$allowed_name")
done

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
if [[ -n "${NINFER_DFLASH2_DIR:-}" && ! -f "$NINFER_DFLASH2_DIR/model.safetensors" ]]; then
  printf 'NINFER_DFLASH2_DIR holds no DFlash2 drafter (model.safetensors): %s\n' "$NINFER_DFLASH2_DIR" >&2
  exit 2
fi
# The n-gram table is found here rather than by the server after a long load.
if [[ -n "${NINFER_NGRAM_VOLUME:-}" && ! -f "$NINFER_NGRAM_VOLUME" ]]; then
  printf 'NINFER_NGRAM_VOLUME must name an .ngram file: %s\n' "$NINFER_NGRAM_VOLUME" >&2
  printf 'Clear it to read the one beside the model.\n' >&2
  exit 2
fi
if [[ "$model_key" == 'qwen4-35b-a3b' && -z "${NINFER_NGRAM_VOLUME:-}" &&
      ! -f "$model_folder/qwen4_35b_a3b_q8_0.ngram" ]]; then
  printf 'Missing n-gram volume: %s\n' "$model_folder/qwen4_35b_a3b_q8_0.ngram" >&2
  printf 'Download it with the model (./download-model.sh qwen4-35b-a3b), or point NINFER_NGRAM_VOLUME at your copy.\n' >&2
  exit 2
fi

print_settings="$(on_off NINFER_PRINT_SETTINGS)"
if [[ "$print_settings" == 'on' ]]; then
  exec "$server" "$MODEL" "${args[@]}" --print-settings
fi

printf '%s\n' "$title"
[[ -z "$note" ]] || printf '%s\n' "$note"
if [[ "$model_key" == 'qwen38-flash-next' && "$MODEL" == */qwen4exp-iq2xs.ninfer ]]; then
  printf 'Faster decode and images: ./download-model.sh qwen38-flash-next fetches qwen4exp-iq2xs-mtp-vision.ninfer; this launcher then uses it.\n'
fi
[[ -z "$uncensored_lora" ]] ||
  printf 'Uncensored: requests use the "uncensored" adapter unless they ask for another; "lora": "" gets the original model\n'
(( ${#allowed_hosts[@]} == 0 )) || printf 'Allowed host names: %s\n' "$NINFER_ALLOWED_HOST"
# The exact command, so a tuned setup can be copied into another launcher (llama-swap, a service).
printf 'Command:'
printf ' %q' "$server" "$MODEL" "${args[@]}"
printf '\n'
# An IPv6 address takes brackets in a link.
url_host="$HOST"
case "$url_host" in '['*) ;; *:*) url_host="[$url_host]" ;; esac
printf 'API: http://%s:%s/v1\n' "$url_host" "$PORT"
# The browser pages: chat, and the live dashboard (speed, lanes, memory, GPU). The key, when there is one, rides after the #, which
# the browser never sends to the server, so the page opens already signed in.
dash_host="$url_host"
case "$dash_host" in 0.0.0.0|'[::]') dash_host=127.0.0.1 ;; esac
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
printf 'Chat: http://%s:%s/chat%s\n' "$dash_host" "$PORT" "$dash_key"
printf 'Dashboard: http://%s:%s/dashboard%s\n' "$dash_host" "$PORT" "$dash_key"
[[ "$dash_host" == "$url_host" ]] || printf '           (on another computer, use this machine'"'"'s address instead of %s)\n' "$dash_host"
printf '\n'

# The server's own default for these models' host cache (serving_profile.cpp), which a retry halves.
HOST_CONTEXT_MIB="${NINFER_HOST_CONTEXT_MIB:-8192}"
host_retry=0
case "$model_key/$profile" in
  qwen38-27b/tuned|qwen38-27b-qad/tuned|qwen36-35b-a3b/tuned)
    # A size the caller chose is theirs. A retry runs this script again with NINFER_HOST_RETRY and the smaller size.
    if [[ "$fallback" != 'off' && "${NINFER_AUTO_HOST_CACHE:-off}" == 'off' &&
          ( -n "${NINFER_HOST_RETRY:-}" || -z "${NINFER_HOST_CONTEXT_MIB:-}" ) ]]; then
      host_retry=1
    fi ;;
  *) exec "$server" "$MODEL" "${args[@]}" ;;
esac

# Run the server with its output shown and kept, so a failure this script can explain or retry is told apart from
# any other. Only a failed host pin retries.
server_log="$(mktemp)"
trap 'rm -f -- "$server_log"' EXIT
set +e
"$server" "$MODEL" "${args[@]}" 2>&1 | tee "$server_log"
status="${PIPESTATUS[0]}"
set -e
if (( status != 0 )) && grep -qE 'not enough free GPU memory|minimum Engine runtime reservation requires' "$server_log"; then
  # The context fit, or a pool sized to the card, found no room for even its smallest.
  printf '\n%s could not start: the graphics card does not have enough free memory, even for a\n' "$title"
  printf 'reduced context. Close other programs that use the GPU (games, video, other AI tools)\n'
  printf 'and run this again. `nvidia-smi` lists what is using it.\n'
elif (( status != 0 )) && grep -q 'requested Engine runtime reservation requires' "$server_log"; then
  # A context or pool the caller fixed.
  printf '\nThe context or KV pool this run asked for does not fit the free GPU memory next to the model at this concurrency.\n'
  printf 'NINFER_CONTEXT, NINFER_KV_CAPACITY and NINFER_FALLBACK=off each turn off the automatic fit. Any of these will work:\n'
  printf '  - unset them, so the server picks the largest context that fits and says which\n'
  printf '  - lower NINFER_CONCURRENCY (each lane reserves memory), or lower the context or KV pool you set\n'
  printf '  - close other programs that use the GPU; `nvidia-smi` lists what is using it.\n'
elif (( status != 0 && host_retry && HOST_CONTEXT_MIB > 0 )) && grep -q 'cudaMallocHost failed' "$server_log"; then
  next_host_mib=$(( HOST_CONTEXT_MIB > 2048 ? HOST_CONTEXT_MIB / 2 : 0 ))
  printf '\nCould not pin %s MiB of host RAM for the context cache. Retrying with %s MiB.\n' \
    "$HOST_CONTEXT_MIB" "$next_host_mib"
  printf 'Set NINFER_HOST_CONTEXT_MIB to choose your own, or NINFER_FALLBACK=off to fail instead.\n\n'
  exec env NINFER_HOST_CONTEXT_MIB="$next_host_mib" NINFER_HOST_RETRY=1 "$0" "$@"
fi
exit "$status"
