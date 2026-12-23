#!/usr/bin/env bash
# ------------------------------------------------------------------------------------------------
# Serve a model on one Tesla V100 (sm_70): run.sh with the V100's own defaults.
#
#   run-v100.sh <model> [profile]          e.g.  run-v100.sh qwen38-flash-next
#                                                run-v100.sh qwen36-35b-a3b
#                                                run-v100.sh qwen4-35b-a3b
#
# Every run.sh variable (NINFER_*) still applies and wins over what this script picks; run.sh's
# header documents them. What this adds:
#
#   - the server listens on every interface (NINFER_HOST=0.0.0.0; run.sh's default is 127.0.0.1),
#     so other machines on the network reach it at http://<this machine's IP or name>:8080
#     (NINFER_HOST=127.0.0.1 keeps it local). Set NINFER_API_KEY too: without a key anyone who can
#     reach the port can use the model, and the server says so at startup;
#   - the sm_70 server: NINFER_SERVER, else the first ninfer-serve found in build-v100/ beside the
#     checkout, in ../build-v100/, or in /workspace/build-v100/ (scripts/v100_build.sh's default);
#   - the settings are the sm_70 server's own (`--profile tuned` in that build): MTP3 with INT8 KV for the
#     27B, two lanes and a resident vision tower for the 35B, and for Flash-Next a 262,144-token context (32,768
#     for the UD-IQ3_XXS build), staged drafts, verification misses and part of prefill on the CPU, and the n-gram
#     table in spare RAM. docs/maintainer/launcher-profiles.md ("The V100") has each with its measurement;
#   - Flash-Next keeps its context cache on disk across restarts (--context-store,
#     NINFER_CONTEXT_STORE) in ${XDG_CACHE_HOME:-~/.cache}/ninfer/context-store/<model>, created
#     when missing and bounded at 4 GiB (NINFER_CONTEXT_STORE_MAX_GIB; a 128K-token conversation is
#     ~2 GiB). Without it a restart loses every cached prompt and a long conversation's next turn
#     prefills from scratch (112K tokens, ~5 minutes). NINFER_CONTEXT_STORE=DIR moves it,
#     NINFER_CONTEXT_STORE=off keeps the cache in RAM only;
#   - the memory-lock limit: Flash-Next pins 33 GiB of experts. When `ulimit -l` is below that and
#     cannot be raised here, NINFER_ALLOW_UNLOCKED_HOST_MEMORY=on is set (the server then continues
#     and still fails loudly if the pin itself fails). To lift the limit for good, as root:
#       printf '%s - memlock unlimited\n' "$USER" > /etc/security/limits.d/90-ninfer-memlock.conf
#     then log in again;
#   - Flash-Next runs prefill's BF16 and GGML linears and prompt attention on the FP16 tensor cores
#     (NINFER_SM70_TENSOR_CORES=1; =0 turns it off): a 3.9K-token prompt 6.9 -> 6.0 s, close to but
#     not bit for bit the plain server's output (docs/maintainer/volta-port.md "Flash-Next: the
#     tensor-core route");
#   - Qwen4-35B-A3B gets the same three: the tensor cores, the on-disk context store, and the memory-lock limit for
#     its ~32 GiB of pinned experts;
#   - checks before starting: the card is a V100 (a warning otherwise), no other process is on it
#     (a warning: the server sizes itself to the free memory), and the power limit (the card's
#     default is 250 W; a lower cap slows decode, which is clock-bound on Volta).
#
# Temperatures: a passive V100 needs real airflow. Sustained prefill holds it at its power cap;
# watch `nvidia-smi -l 1` the first time on a new cooling setup.
# ------------------------------------------------------------------------------------------------
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/.." && pwd)"
model_key="${1:-}"
v100_pinned_title=''

if [[ -z "${NINFER_SERVER:-}" ]]; then
  # scripts/v100_build.sh's tree: BUILD_DIR, else its default build-v100/ inside the checkout; then
  # ~/build-v100 (that script's old default), build-v100/ above the checkout, and a rented box's
  # /workspace.
  # The release archive keeps ninfer-serve in the same directory as this script.
  for candidate in "$script_dir/ninfer-serve" ${BUILD_DIR:+"$BUILD_DIR/apps/ninfer-serve"} "$root/build-v100/apps/ninfer-serve" \
                   "$HOME/build-v100/apps/ninfer-serve" "$root/../build-v100/apps/ninfer-serve" \
                   "/workspace/build-v100/apps/ninfer-serve"; do
    if [[ -x "$candidate" ]]; then
      NINFER_SERVER="$(cd -- "$(dirname -- "$candidate")" && pwd)/ninfer-serve"
      break
    fi
  done
  if [[ -z "${NINFER_SERVER:-}" ]]; then
    printf 'No sm_70 ninfer-serve found (looked in $BUILD_DIR, build-v100/ in the checkout, ~/build-v100,\n' >&2
    printf 'build-v100/ above the checkout, and /workspace/build-v100/). Build one with scripts/v100_build.sh, or\n' >&2
    printf 'set NINFER_SERVER (or BUILD_DIR).\n' >&2
    exit 1
  fi
  export NINFER_SERVER
fi

# Serve the network as well as this machine (see the header); NINFER_HOST overrides it.
export NINFER_HOST="${NINFER_HOST:-0.0.0.0}"
if [[ "$NINFER_HOST" != 127.0.0.1 && "$NINFER_HOST" != localhost && "$NINFER_HOST" != ::1 && -z "${NINFER_API_KEY:-}" ]]; then
  printf 'Note: listening on %s without NINFER_API_KEY; anyone who can reach the port can use the model.\n' "$NINFER_HOST" >&2
fi

# What each of these pins in host RAM, in GiB: the experts, and with their neighbours.
case "$model_key" in
  qwen38-flash-next)     v100_pinned_title='Flash-Next'; v100_experts_gib=33; v100_pin_gib=36 ;;
  qwen38-flash-next-iq3) v100_pinned_title='Flash-Next'; v100_experts_gib=42; v100_pin_gib=42
                         [[ "${NINFER_PARTIAL_RAM_RESIDENCY:-on}" == 'on' ]] || v100_pin_gib=46 ;;
  qwen4-35b-a3b)         v100_pinned_title='Qwen4-35B-A3B'; v100_experts_gib=32; v100_pin_gib=36 ;;
esac

# The qwen4exp models (Flash-Next and Qwen4-35B-A3B) pin their experts in host RAM and keep a context
# cache there; the steps below are theirs.
if [[ -n "${v100_pinned_title:-}" ]]; then
  # Prefill's BF16 and GGML linears (cuBLAS) and prompt attention (native m8n8k4) on the FP16 tensor cores instead of
  # emulated Ampere MMA: a 3.9K-token prompt 6.9 -> 6.0 s, more accurate per op, not bit for bit the same output.
  export NINFER_SM70_TENSOR_CORES="${NINFER_SM70_TENSOR_CORES:-1}"
  # The context cache is kept on disk as well as in RAM, so a restart does not make every
  # conversation prefill again from scratch (a 112K-token prompt is ~5 minutes on this card).
  # Each build gets its own directory, created here; NINFER_CONTEXT_STORE=off keeps the cache in
  # RAM only, and NINFER_CONTEXT_STORE_MAX_GIB bounds the disk it uses (a 128K-token
  # conversation is ~2 GiB). With NINFER_PREFIX_CACHE=off there is no cache to keep, so no store
  # is chosen or created (run.sh passes none then either).
  if [[ "${NINFER_CONTEXT_STORE:-}" == 'off' || "${NINFER_PREFIX_CACHE:-on}" == 'off' ]]; then
    unset NINFER_CONTEXT_STORE NINFER_CONTEXT_STORE_MAX_GIB
  else
    export NINFER_CONTEXT_STORE="${NINFER_CONTEXT_STORE:-${XDG_CACHE_HOME:-$HOME/.cache}/ninfer/context-store/$model_key}"
    export NINFER_CONTEXT_STORE_MAX_GIB="${NINFER_CONTEXT_STORE_MAX_GIB:-4}"
    if ! mkdir -p -- "$NINFER_CONTEXT_STORE"; then
      printf 'Cannot create the context store %s (NINFER_CONTEXT_STORE=off skips it).\n' "$NINFER_CONTEXT_STORE" >&2
      exit 1
    fi
  fi
  lock_kib="$(ulimit -l)"
  need_kib=$(( v100_pin_gib * 1024 * 1024 ))
  if [[ "$lock_kib" != 'unlimited' ]] && (( lock_kib < need_kib )); then
    if ulimit -l unlimited 2>/dev/null || ulimit -l "$need_kib" 2>/dev/null; then
      :
    elif [[ -z "${NINFER_ALLOW_UNLOCKED_HOST_MEMORY:-}" ]]; then
      printf 'Memory-lock limit is %s KiB, below the %s GiB %s pins; continuing with\n' "$lock_kib" "$v100_experts_gib" "$v100_pinned_title" >&2
      printf 'NINFER_ALLOW_UNLOCKED_HOST_MEMORY=on (see the top of this script to lift the limit).\n' >&2
      export NINFER_ALLOW_UNLOCKED_HOST_MEMORY=on
    fi
  fi
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
  case "$gpu_name" in
    *V100*) ;;
    '') printf 'Warning: nvidia-smi lists no GPU.\n' >&2 ;;
    *) printf 'Warning: this launcher is for a Tesla V100; the GPU is %s (use run.sh).\n' "$gpu_name" >&2 ;;
  esac
  others="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
  if [[ -n "$others" ]]; then
    printf 'Warning: other processes are using the GPU; the server sizes itself to what is left:\n%s\n' "$others" >&2
  fi
  power="$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
  if [[ -n "$power" ]] && awk -v p="$power" 'BEGIN { exit !(p < 249) }'; then
    printf 'Note: the power limit is %s W (the V100 default is 250 W; raise it with sudo nvidia-smi -pl 250\n' "$power" >&2
    printf 'if the card is cooled for it).\n' >&2
  fi
fi

exec "$script_dir/run.sh" "$@"
