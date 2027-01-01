#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT

for script in "$root"/*.sh; do
  bash -n "$script"
done

# CRLF in a shell script is not cosmetic. Inside a `case` block the stray CR becomes part of the
# `in` token and Linux bash refuses the file outright -- which is exactly what happened to the two
# launchers the README recommended as the Linux entry point. `bash -n` above catches that particular shape, but a CRLF
# script without a `case` parses and then misbehaves at runtime instead, so check the bytes.
#
# -U forces binary matching. Without it, Git Bash's grep translates CR away and reports every file
# clean on a Windows checkout, which is how this survived as long as it did.
#
# Scoped to the whole repository rather than scripts/, because .gitattributes states the policy
# repository-wide and eval/ already holds three shell scripts that a scripts/-only check would
# never look at. Driven off `git ls-files` so a new directory is covered the day it appears
# instead of the day someone remembers to add a glob here.
repo_root="$(git -C "$root" rev-parse --show-toplevel 2>/dev/null || printf '%s' "$root/..")"
crlf=''
while IFS= read -r candidate; do
  [[ -f "$repo_root/$candidate" ]] || continue
  if LC_ALL=C grep -qU $'\r' "$repo_root/$candidate"; then
    crlf+="  $candidate"$'\n'
  fi
done < <(git -C "$repo_root" ls-files '*.sh' '*.bash' 2>/dev/null)

if [[ -n "$crlf" ]]; then
  printf 'Shell scripts with CRLF line endings (must be LF; see .gitattributes):\n%s' "$crlf" >&2
  printf 'Linux bash rejects these outright inside a `case` block.\n' >&2
  exit 1
fi
# Every Windows script needs a Bash sibling. There used to be an exemption list here; the
# counterpart was written instead, so the list is gone rather than empty. An exemption list is where the next Windows-only script quietly goes.
#
# Accumulate rather than exiting on the first miss. This loop used to `exit 1` immediately, and
# because it was failing on a cosmetic counterpart rule, none of the downloader coverage below it
# ran at all -- which is how the curl fixture further down went stale unnoticed. A guard that
# stops at its first complaint disables everything after it.
missing=''
for windows_script in "$root"/*.bat "$root"/*.ps1; do
  counterpart="${windows_script%.*}.sh"
  [[ -f "$counterpart" ]] || missing+="  $(basename -- "$counterpart")"$'
'
done
if [[ -n "$missing" ]]; then
  printf 'Missing Bash counterpart for a Windows script:
%s' "$missing" >&2
  exit 1
fi

# The executable bit, read from the index rather than the filesystem. On a Windows checkout every
# file looks executable to bash, and under WSL /mnt/c reports 777 for everything, so `-x` on the
# working tree cannot see a mode-644 script here at all -- while a real Linux checkout gets a file
# that will not run. A release's Linux packager once sat at 644 for exactly that reason. `git ls-files -s` reports what is committed, which is the thing
# that actually reaches a Linux user.
not_executable=''
while IFS= read -r entry; do
  mode="${entry%% *}"
  path="${entry#*$'	'}"
  [[ "$mode" == '100755' ]] || not_executable+="  $path (mode $mode)"$'
'
done < <(git -C "$repo_root" ls-files -s '*.sh' '*.bash' 2>/dev/null)
if [[ -n "$not_executable" ]]; then
  printf 'Shell scripts committed without the executable bit:
%s' "$not_executable" >&2
  printf 'Fix with: git update-index --chmod=+x <path>
' >&2
  exit 1
fi

cat > "$tmp/ninfer-serve" <<'SERVER'
#!/usr/bin/env bash
printf '%s\n' "$@" > "$NINFER_TEST_ARGS"
SERVER
chmod +x "$tmp/ninfer-serve"
touch "$tmp/qwen3_8_27b.ninfer" "$tmp/qwen3_8_27b_nvfp4_qad.ninfer" "$tmp/qwen3_6_35b_a3b.ninfer" "$tmp/qwen4exp-iq2xs.ninfer" \
  "$tmp/qwen4_35b_a3b_q8_0_vision.ninfer" "$tmp/qwen4_35b_a3b_q8_0.ngram" "$tmp/glimmer15.ninfer" \
  "$tmp/nemochonk-mxfp4.ninfer"

# Hermetic fixtures. A developer's shell may already export NINFER_MODEL, NINFER_HOST and friends
# -- the machine this was written on exports both -- and inheriting them makes every assertion below
# describe that box rather than the layout under test. The first draft of the archive case failed
# exactly that way, against a NINFER_MODEL naming a directory that no longer exists. Clear every
# NINFER_* and pass back only what a case sets deliberately.
ninfer_clear=()
while IFS= read -r name; do
  ninfer_clear+=(-u "$name")
done < <(env | sed -n 's/^\(NINFER_[A-Za-z0-9_]*\)=.*/\1/p')
clear_env() { env ${ninfer_clear[@]+"${ninfer_clear[@]}"} "$@"; }

# What run.sh hands to ninfer-serve. The settings behind `--profile tuned` are the server's, pinned whole for every
# model by tests/test_serving_profile.cpp; tests/tools/test-run-bat.ps1 makes these checks of run.bat.
run_args="$tmp/run.args"
run_sh() { # run_sh [NAME=value ...] -- <run.sh arguments>
  local assignments=()
  while [[ "$1" != '--' ]]; do assignments+=("$1"); shift; done
  shift
  rm -f -- "$run_args"
  clear_env NINFER_SERVER="$tmp/ninfer-serve" NINFER_TEST_ARGS="$run_args" NINFER_MODEL_DIR="$tmp" \
    ${assignments[@]+"${assignments[@]}"} "$root/run.sh" "$@"
}
expect_args() { # expect_args <label> <word>...: exactly these reached the server
  local label="$1"; shift
  [[ "$(cat -- "$run_args")" == "$(printf '%s\n' "$@")" ]] && return 0
  printf 'run.sh (%s): wrong arguments (< expected, > got):\n%s\n' "$label" \
    "$(diff <(printf '%s\n' "$@") "$run_args")" >&2
  exit 1
}
adds() { # adds <word>... [: NAME=value ...]: qwen38-27b with these variables passes the tuned settings and these words
  local words=()
  while [[ $# -gt 0 && "$1" != ':' ]]; do words+=("$1"); shift; done
  shift
  run_sh "$@" -- qwen38-27b > /dev/null
  expect_args "$*" "$tmp/qwen3_8_27b.ninfer" "${tuned[@]}" ${words[@]+"${words[@]}"}
}
expect_exit() { # expect_exit <status> <message> [NAME=value ...] -- <run.sh arguments>: refused before a server starts
  local want="$1" message="$2" got=0 out; shift 2
  out="$(run_sh "$@" 2>&1)" || got=$?
  [[ "$got" == "$want" && "$out" == *"$message"* && ! -e "$run_args" ]] && return 0
  printf 'run.sh (%s) exited %s, expected %s with "%s":\n%s\n' "$*" "$got" "$want" "$message" "$out" >&2
  exit 1
}
tuned=(--host 127.0.0.1 --port 8080 --profile tuned --open-chat)

# Every model finds its file and adds nothing of its own.
touch "$tmp/qwen4exp-ud-iq3xxs-mtp-vision.ninfer"
for entry in qwen38-27b:qwen3_8_27b qwen38-27b-qad:qwen3_8_27b_nvfp4_qad qwen36-35b-a3b:qwen3_6_35b_a3b \
             qwen38-flash-next:qwen4exp-iq2xs qwen38-flash-next-iq3:qwen4exp-ud-iq3xxs-mtp-vision \
             qwen4-35b-a3b:qwen4_35b_a3b_q8_0_vision glimmer15:glimmer15 nemochonk:nemochonk-mxfp4; do
  run_sh -- "${entry%%:*}" > /dev/null
  expect_args "${entry%%:*}" "$tmp/${entry#*:}.ninfer" "${tuned[@]}"
done
for set in int8 c8; do
  run_sh -- qwen38-27b "$set" > /dev/null
  expect_args "27B $set" "$tmp/qwen3_8_27b.ninfer" --host 127.0.0.1 --port 8080 --profile none \
    --config "$root/profiles/qwen38-27b-$set.json" --open-chat
done
# Flash-Next prefers the build with the drafter, then the one with vision too.
mkdir -- "$tmp/fn"
for build in qwen4exp-iq2xs qwen4exp-iq2xs-mtp qwen4exp-iq2xs-mtp-vision; do
  touch "$tmp/fn/$build.ninfer"
  run_sh NINFER_MODEL_DIR="$tmp/fn" -- qwen38-flash-next > /dev/null
  expect_args "Flash-Next $build" "$tmp/fn/$build.ninfer" "${tuned[@]}"
done
# Glimmer: the text-only build served above gives way to the one with the vision tower.
touch "$tmp/glimmer15-vision.ninfer"
run_sh -- glimmer15 > /dev/null
expect_args 'Glimmer with vision' "$tmp/glimmer15-vision.ninfer" "${tuned[@]}"
# glimmer15-uncensored: the adapter beside the model, applied unless a request says otherwise.
expect_exit 1 'Missing the uncensoring adapter' -- glimmer15-uncensored
mkdir -- "$tmp/glimmer15-uncensored-lora"
touch "$tmp/glimmer15-uncensored-lora/adapter_config.json" "$tmp/glimmer15-uncensored-lora/adapter_model.safetensors"
run_sh -- glimmer15-uncensored > /dev/null
expect_args 'Glimmer uncensored' "$tmp/glimmer15-vision.ninfer" "${tuned[@]}" \
  --lora "uncensored=$tmp/glimmer15-uncensored-lora" --default-lora uncensored

# Every option of profiles/launcher-flags.txt reaches the server when its variable is set.
if grep -vE '^(#.*|(value|preset|switch|setting|prefer|prefer-switch) [a-z0-9-]+)?$' "$root/profiles/launcher-flags.txt" >&2; then
  printf 'profiles/launcher-flags.txt: the lines above are not "value|preset|switch|setting|prefer|prefer-switch OPTION"\n' >&2; exit 1
fi
flag_env=() flag_words=()
while read -r kind flag; do
  name="NINFER_${flag^^}"; name="${name//-/_}"
  case "$kind" in
    switch|setting) flag_env+=("$name=on"); flag_words+=("--$flag") ;;
    prefer) flag_env+=("$name=x-$flag"); flag_words+=(--prefer "$flag=x-$flag") ;;
    prefer-switch) flag_env+=("$name=on"); flag_words+=(--prefer "$flag") ;;
    value|preset)
      value="x-$flag"
      [[ "$flag" != ngram-volume ]] || value="$tmp/qwen4_35b_a3b_q8_0.ngram"
      flag_env+=("$name=$value"); flag_words+=("--$flag" "$value") ;;
  esac
done < "$root/profiles/launcher-flags.txt"
(( ${#flag_env[@]} >= 50 )) || { printf 'only %s launcher options read\n' "${#flag_env[@]}" >&2; exit 1; }
adds "${flag_words[@]}" : "${flag_env[@]}"

# Options with launcher logic of their own, and the kinds that can turn a tuned setting off.
adds --max-context 65536 --max-concurrency 4 : NINFER_CONTEXT=65536 NINFER_CONCURRENCY=4
adds --ngram-draft-tokens 15 : NINFER_NGRAM=on
adds --no-ngram-draft-tokens : NINFER_NGRAM=off
adds --no-fit-context : NINFER_FALLBACK=off
adds : NINFER_FALLBACK=on
adds --host-context-mib 0 : NINFER_PREFIX_CACHE=off NINFER_CONTEXT_STORE=/s NINFER_CONTEXT_STORE_MAX_GIB=4
adds --prefer spec=none : NINFER_SPEC=none NINFER_DRAFT_TOKENS=5
adds : NINFER_MODEL_SUSPEND=off
adds --no-vision : NINFER_VISION=off
adds --vision : NINFER_VISION=on
adds --no-min-p --no-presence-penalty : NINFER_MIN_P=default NINFER_PRESENCE_PENALTY=default
adds : NINFER_CORS=off
adds --chat-template '/t/a b;$(x)&"q".jinja' : NINFER_CHAT_TEMPLATE='/t/a b;$(x)&"q".jinja'
adds --graft 'v=/v/a b,c.gguf' --graft other=/v/o.gguf --default-graft v : \
  NINFER_GRAFT='v=/v/a b,c.gguf;;other=/v/o.gguf' NINFER_DEFAULT_GRAFT=v
adds --lora 'pi=/m/pi adapted,1' --lora other=/m/o --default-lora pi : \
  NINFER_LORA='pi=/m/pi adapted,1;;other=/m/o' NINFER_DEFAULT_LORA=pi
adds --allowed-host gpubox.lan --allowed-host ninfer.example --allowed-host box2 : \
  NINFER_ALLOWED_HOST='gpubox.lan, ninfer.example,,box2'
mkdir -- "$tmp/drafter"; touch "$tmp/drafter/model.safetensors"
run_sh NINFER_DFLASH2_DIR="$tmp/drafter" -- qwen4-35b-a3b > /dev/null
expect_args 'Qwen4-35B drafter' "$tmp/qwen4_35b_a3b_q8_0_vision.ninfer" "${tuned[@]}" --draft-model "$tmp/drafter"
# It drafts for one request at a time.
run_sh NINFER_DFLASH2_DIR="$tmp/drafter" NINFER_CONCURRENCY=2 -- qwen4-35b-a3b > /dev/null
expect_args 'Qwen4-35B drafter, two lanes' "$tmp/qwen4_35b_a3b_q8_0_vision.ninfer" "${tuned[@]}" --max-concurrency 2

# The chat page opens by itself unless told not to.
run_sh NINFER_OPEN_CHAT=off -- qwen38-27b > /dev/null
expect_args 'no chat page' "$tmp/qwen3_8_27b.ninfer" --host 127.0.0.1 --port 8080 --profile tuned

# The settings come out alone, so they can be saved to a file.
[[ -z "$(run_sh NINFER_PRINT_SETTINGS=on -- qwen38-27b)" ]] || { printf 'run.sh printed more than the settings\n' >&2; exit 1; }
expect_args 'print settings' "$tmp/qwen3_8_27b.ninfer" "${tuned[@]}" --print-settings

# Bad input is refused, with a reason, rather than served some other way.
expect_exit 2 'usage: run.sh' --
expect_exit 2 'Unknown model: qwen3_8' -- qwen3_8
expect_exit 2 'has no profile int8' -- glimmer15 int8
expect_exit 0 'usage: run.sh' -- --help
expect_exit 2 'NINFER_CORS must be on or off' NINFER_CORS=yes -- qwen38-27b
expect_exit 2 'NINFER_NGRAM must be on or off' NINFER_NGRAM=yes -- qwen38-27b
expect_exit 2 'must name an .ngram file' NINFER_NGRAM_VOLUME="$tmp/nope.ngram" -- qwen38-flash-next
expect_exit 2 'holds no DFlash2 drafter' NINFER_DFLASH2_DIR="$tmp" -- qwen4-35b-a3b
mkdir -- "$tmp/q4-alone"; touch "$tmp/q4-alone/qwen4_35b_a3b_q8_0_vision.ninfer"
expect_exit 2 'Missing n-gram volume' NINFER_MODEL_DIR="$tmp/q4-alone" -- qwen4-35b-a3b
banner="$(run_sh NINFER_HOST=0.0.0.0 NINFER_API_KEY='a b/c' -- qwen38-27b)"
[[ "$banner" == *'Chat: http://127.0.0.1:8080/chat#key=a%20b%2Fc'* &&
   "$banner" == *'Dashboard: http://127.0.0.1:8080/dashboard#key=a%20b%2Fc'* && "$banner" == *'--profile tuned'* ]] || {
  printf 'run.sh banner lacks the chat link, the dashboard link or the command:\n%s\n' "$banner" >&2; exit 1
}
for pair in '::1 [::1]' '[::1] [::1]' ':: 127.0.0.1' '192.168.1.20 192.168.1.20'; do
  banner="$(run_sh NINFER_HOST="${pair% *}" -- qwen38-27b)"
  [[ "$banner" == *"Chat: http://${pair#* }:8080/chat"* && "$banner" == *"Dashboard: http://${pair#* }:8080/dashboard"* ]] || {
    printf 'run.sh printed links that do not open for host %s:\n%s\n' "${pair% *}" "$banner" >&2; exit 1
  }
done

# Host retry. A machine short of RAM can fail to pin the tuned 8 GiB host cache; run.sh then halves it, down to none.
# The stub refuses with the engine's own message until the size fits, and logs the size of every attempt.
cat > "$tmp/ninfer-serve-tight" <<'TIGHT'
#!/usr/bin/env bash
host=8192; template=''
while [[ $# -gt 0 ]]; do
  case "$1" in --host-context-mib) host="$2" ;; --chat-template) template="+$2" ;; esac
  shift
done
printf '%s ' "$host$template" >> "$NINFER_TEST_LOG"
if [[ -n "${NINFER_TEST_FAILURE:-}" ]] || (( host > NINFER_TEST_FITS )); then
  echo "FATAL server failed during startup | ${NINFER_TEST_FAILURE:-cudaMallocHost failed to pin 8589934592 bytes}"
  exit 1
fi
TIGHT
chmod +x "$tmp/ninfer-serve-tight"
attempts() { # attempts <fits> <expected sizes> <expected status> [NAME=value ...]; leaves the output in $retry_out
  local fits="$1" want="$2" want_status="$3" status=0 log="$tmp/retry.log"; shift 3
  : > "$log"
  retry_out="$(clear_env NINFER_SERVER="$tmp/ninfer-serve-tight" NINFER_MODEL_DIR="$tmp" NINFER_TEST_LOG="$log" \
    NINFER_TEST_FITS="$fits" "$@" "$root/run.sh" qwen38-27b "${retry_profile:-tuned}" 2>&1)" || status=$?
  [[ "$(cat -- "$log")" == "$want " && "$status" == "$want_status" ]] && return 0
  printf 'run.sh retry (%s): got "%s" and exit %s, expected "%s" and %s\n' "$*" "$(cat -- "$log")" "$status" \
    "$want" "$want_status" >&2
  exit 1
}
advises() { # advises <text>
  [[ "$retry_out" == *"$1"* ]] || { printf 'run.sh did not advise "%s":\n%s\n' "$1" "$retry_out" >&2; exit 1; }
}
attempts 2048 '8192 4096 2048' 0
attempts -1 '8192 4096 2048 0' 1
attempts 4096 '8192+/t.jinja 4096+/t.jinja' 0 NINFER_CHAT_TEMPLATE=/t.jinja
# A size the caller chose is theirs, NINFER_FALLBACK=off turns the retry off, and other failures are not a size's fault.
attempts 0 8192 1 NINFER_HOST_CONTEXT_MIB=8192
attempts 0 8192 1 NINFER_FALLBACK=off
attempts 0 8192 1 NINFER_AUTO_HOST_CACHE=on
attempts 0 8192 1 NINFER_TEST_FAILURE='artifact is corrupt'
retry_profile=c8 attempts 0 8192 1
# A card without room gets advice in plain words, once; a context the caller chose gets different advice.
attempts 0 8192 1 NINFER_TEST_FAILURE='not enough free GPU memory to start: ...'
advises 'Close other programs that use the GPU'
attempts 0 8192 1 NINFER_TEST_FAILURE='minimum Engine runtime reservation requires 2443684608 bytes'
advises 'Close other programs that use the GPU'
attempts 0 8192 1 NINFER_TEST_FAILURE='requested Engine runtime reservation requires 2443684608 bytes'
advises 'does not fit the free GPU memory'

# run.sh ships *inside* the release archive as well as living here, and README calls it the Linux
# entry point. It once resolved both the server and the artifact from `dirname(script)/..` -- the
# archive's parent once packaged -- so the documented quick start exited before serving, with a
# "Missing ninfer-serve" naming a path outside the archive. Nothing tested that, because every case
# above hands the launcher an explicit NINFER_SERVER and model directory.
#
# So drive it the way a user does: unpack and run, flat layout, no environment overrides beyond the
# stub hook. The launcher must find the binary beside itself and the artifact under its own
# models/, not one directory up.
archive="$tmp/archive"
mkdir -- "$archive" "$archive/models"
cp -- "$tmp/ninfer-serve" "$archive/ninfer-serve"
cp -- "$root/run.sh" "$archive/run.sh"
cp -R -- "$root/profiles" "$archive/profiles"
for entry in 'qwen38-27b:qwen3_8_27b.ninfer' 'qwen36-35b-a3b:qwen3_6_35b_a3b.ninfer'; do
  IFS=: read -r key model <<< "$entry"
  : > "$archive/models/$model"
  args="$tmp/run.$key.archive.args"
  ( cd -- "$archive" && clear_env NINFER_TEST_ARGS="$args" ./run.sh "$key" >/dev/null )
  if ! grep -Fx -- "$archive/models/$model" "$args" >/dev/null; then
    printf 'run.sh %s did not resolve its artifact inside the archive: %s\n' "$key" "$(head -1 -- "$args")" >&2
    exit 1
  fi
done

# The probe must select the candidate that holds the artifact, not the first models/ directory that
# happens to exist. An archive unpacked below a directory with its own (empty) models/ would
# otherwise stop at the parent and fail while its own artifact sat beside the launcher.
decoy="$tmp/decoy"
mkdir -p -- "$decoy/models" "$decoy/inner/models"
cp -- "$tmp/ninfer-serve" "$decoy/inner/ninfer-serve"
: > "$decoy/inner/models/qwen3_8_27b.ninfer"
cp -- "$root/run.sh" "$decoy/inner/run.sh"
cp -R -- "$root/profiles" "$decoy/inner/profiles"
args="$tmp/run.decoy.args"
( cd -- "$decoy/inner" && clear_env NINFER_TEST_ARGS="$args" ./run.sh qwen38-27b >/dev/null )
if ! grep -Fx -- "$decoy/inner/models/qwen3_8_27b.ninfer" "$args" >/dev/null; then
  printf 'run.sh stopped at an empty parent models/: %s\n' "$(head -1 -- "$args")" >&2
  exit 1
fi

# An explicit NINFER_MODEL_DIR must be honoured verbatim, never probed past. The two-candidate
# fallback above is for when the caller said nothing; applying it to a directory the caller *named*
# reports a missing artifact under a path they never mentioned, and hides their typo. Assert the
# error names the directory that was actually asked for.
err="$tmp/explicit-dir.err"
if ( cd -- "$archive" && clear_env NINFER_MODEL_DIR="$tmp/nope" NINFER_TEST_ARGS="$tmp/unused.args" \
       ./run.sh qwen38-27b >/dev/null 2>"$err" ); then
  printf 'run.sh accepted a nonexistent NINFER_MODEL_DIR\n' >&2
  exit 1
fi
if ! grep -Fq -- "$tmp/nope/qwen3_8_27b.ninfer" "$err"; then
  printf 'run.sh ignored an explicit NINFER_MODEL_DIR: %s\n' "$(head -1 -- "$err")" >&2
  exit 1
fi

# The other half of the two-candidate lookup: a checkout must still prefer its own build tree and
# models/ directory. This is the case that regresses if someone "simplifies" the fallback away.
checkout="$tmp/checkout"
mkdir -p -- "$checkout/scripts" "$checkout/build-linux/apps" "$checkout/models"
cp -- "$tmp/ninfer-serve" "$checkout/build-linux/apps/ninfer-serve"
: > "$checkout/models/qwen3_8_27b.ninfer"
cp -- "$root/run.sh" "$checkout/scripts/run.sh"
cp -R -- "$root/profiles" "$checkout/scripts/profiles"
args="$tmp/run.checkout.args"
( cd -- "$checkout" && clear_env NINFER_TEST_ARGS="$args" ./scripts/run.sh qwen38-27b >/dev/null )
if ! grep -Fx -- "$checkout/models/qwen3_8_27b.ninfer" "$args" >/dev/null; then
  printf 'run.sh did not resolve the checkout artifact: %s\n' "$(head -1 -- "$args")" >&2
  exit 1
fi
# Both layouts read the profile files beside the launcher: scripts/profiles/ here, profiles/ at the
# archive root (package-release.sh ships them there).
for home in "$checkout/scripts" "$archive"; do
  ( cd -- "$home" && clear_env NINFER_TEST_ARGS="$args" ./run.sh qwen38-27b int8 >/dev/null )
  if ! grep -Fx -- "$home/profiles/qwen38-27b-int8.json" "$args" >/dev/null; then
    printf 'run.sh did not read the profile beside it: %s\n' "$(tr '\n' ' ' < "$args")" >&2
    exit 1
  fi
done
# A launcher without its profiles refuses to start, naming the file, rather than serving defaults.
rm -r -- "$checkout/scripts/profiles"
err="$tmp/no-profiles.err"
status=0
( cd -- "$checkout" && clear_env NINFER_TEST_ARGS="$tmp/unused.args" ./scripts/run.sh qwen38-27b int8 \
    >/dev/null 2>"$err" ) || status=$?
if [[ "$status" != 1 ]] || ! grep -Fq -- "$checkout/scripts/profiles/qwen38-27b-int8.json" "$err"; then
  printf 'run.sh without profiles/ exited %s: %s\n' "$status" "$(cat -- "$err")" >&2
  exit 1
fi


mkdir -- "$tmp/bin" "$tmp/models"
# Everything below drives download-model.sh. Run it as a user with no Hugging Face login, so the
# optional graft fetch after a model is in place has no token to use whatever this machine holds.
unset HF_TOKEN HF_TOKEN_PATH HF_HOME XDG_CACHE_HOME
mkdir -- "$tmp/no-login-home"
export HOME="$tmp/no-login-home"
# NINFER_TEST_FAKE_SIZE makes the fixture produce a file of exactly the pinned downloaders'
# expected_size (via truncate, so this stays instant regardless of how large the real artifact
# is) instead of an empty one: download-model.sh verifies size (and, unless
# NINFER_SKIP_SHA256=1, sha256) before promoting the file, so an empty fixture output fails
# verification and never reaches the file-existence assertions below.
# NINFER_TEST_FAKE_SIZES ("name=size ...") sizes each file by the name the URL ends in, for a model
# that fetches several files; a name it does not list gets NINFER_TEST_FAKE_SIZE, else stays empty.
cat > "$tmp/bin/curl" <<'CURL'
#!/usr/bin/env bash
url=''
while (( $# )); do
  if [[ "$1" == '--output' ]]; then
    output="$2"
    shift 2
  else
    [[ "$1" == https://* ]] && url="$1"
    shift
  fi
done
: > "$output"
size="${NINFER_TEST_FAKE_SIZE:-}"
for entry in ${NINFER_TEST_FAKE_SIZES:-}; do
  [[ "${url##*/}" == "${entry%%=*}" ]] && size="${entry#*=}"
done
if [[ -n "$size" ]]; then
  truncate -s "$size" "$output"
fi
CURL
chmod +x "$tmp/bin/curl"
# download-model.sh prefers aria2c over curl when aria2c is on PATH, and GitHub's hosted runner
# image ships aria2c -- so without a stub here, every case below that reaches the fetch branch
# would download the real multi-GB artifact from Hugging Face instead of exercising the fixture,
# which is what made this suite take minutes instead of seconds. -d/-o mirror aria2c's own flags
# (see download-model.sh's invocation), not curl's --output.
cat > "$tmp/bin/aria2c" <<'ARIA2C'
#!/usr/bin/env bash
dir='.' out='' url=''
while (( $# )); do
  case "$1" in
    -d) dir="$2"; shift 2 ;;
    -o) out="$2"; shift 2 ;;
    https://*) url="$1"; shift ;;
    *) shift ;;
  esac
done
output="$dir/$out"
: > "$output"
size="${NINFER_TEST_FAKE_SIZE:-}"
for entry in ${NINFER_TEST_FAKE_SIZES:-}; do
  [[ "${url##*/}" == "${entry%%=*}" ]] && size="${entry#*=}"
done
if [[ -n "$size" ]]; then
  truncate -s "$size" "$output"
fi
ARIA2C
chmod +x "$tmp/bin/aria2c"
# Stubs sha256sum for the checksum-rejection fixture below. verify() hashes whatever it is given,
# and a real sha256sum reads every logical byte even of a sparse file -- tens of GB per downloader,
# which is instant to allocate but not free to read, and turned this fixture into a multi-minute
# hash of empty space. The stub returns a fixed value that cannot match any pinned expected_sha256
# without reading the file at all, which is enough to exercise verify()'s mismatch-rejection branch
# -- the property under test is the script's response to a failed comparison, not whether
# sha256sum itself hashes correctly.
cat > "$tmp/bin/sha256sum" <<'HASH'
#!/usr/bin/env bash
printf -v hash '%064d' 0
printf '%s  %s\n' "$hash" "${*: -1}"
HASH
chmod +x "$tmp/bin/sha256sum"
# One downloader serves every model and pins each one's revision, size and sha256 in a case block,
# verifying size and sha256 before promoting. Every model is driven the same way: hand the fixture the
# model's own expected_size and skip the hash, which proves the promotion path without needing a real
# 19 GB payload.
downloader="$root/download-model.sh"
models=(qwen38-27b qwen38-27b-qad qwen36-27b qwen36-35b-a3b glimmer15)
artifact_of() {
  case "$1" in
    glimmer15) printf 'glimmer15-vision.ninfer' ;;
    qwen38-27b) printf 'qwen3_8_27b.ninfer' ;;
    qwen38-27b-qad) printf 'qwen3_8_27b_nvfp4_qad.ninfer' ;;
    qwen36-27b) printf 'qwen3_6_27b.ninfer' ;;
    qwen36-35b-a3b) printf 'qwen3_6_35b_a3b.ninfer' ;;
  esac
}
# The pin lives in download-model.sh's `  <model>)` block, so read it from there rather than repeating it.
expected_size_of() {
  sed -n "/^  $1)\$/,/^    ;;\$/ s/^ *expected_size=\\([0-9]\\+\\)\$/\\1/p" "$downloader"
}
for key in "${models[@]}"; do
  model="$(artifact_of "$key")"
  size="$(expected_size_of "$key")"
  if [[ -z "$size" ]]; then
    printf 'download-model.sh has no expected_size to verify %s against\n' "$key" >&2
    exit 1
  fi
  PATH="$tmp/bin:$PATH" NINFER_MODEL_DIR="$tmp/models" NINFER_SKIP_SHA256=1 \
    NINFER_TEST_FAKE_SIZE="$size" "$downloader" "$key" >/dev/null
  if [[ ! -f "$tmp/models/$model" ]]; then
    printf 'download-model.sh %s did not promote a payload matching its pin to %s\n' "$key" "$model" >&2
    exit 1
  fi
done

# A model name is required and must be one of the pinned ones. Neither case may touch the network or
# the models directory: exit 2 with a usage message that names every model, before any curl or
# aria2c runs.
# The models directory it is pointed at does not exist, so creating it would be caught below.
for bad in '' 'qwen38-27' 'qwen3_8_27b'; do
  if [[ -z "$bad" ]]; then bad_args=(); else bad_args=("$bad"); fi
  status=0
  usage_output="$(PATH="$tmp/bin:$PATH" NINFER_MODEL_DIR="$tmp/never-created" "$downloader" \
    ${bad_args[@]+"${bad_args[@]}"} 2>&1 >/dev/null)" || status=$?
  if [[ "$status" != 2 ]]; then
    printf 'download-model.sh %s exited %s, expected 2\n' "${bad:-<no model>}" "$status" >&2
    exit 1
  fi
  for key in "${models[@]}" qwen38-flash-next qwen4-35b-a3b qwen4-35b-a3b-q4-k-xl qwen4-35b-a3b-iq4-xs glimmer15-uncensored nemochonk; do
    if [[ "$usage_output" != *"$key"* ]]; then
      printf 'download-model.sh usage for %s omits %s\n' "${bad:-<no model>}" "$key" >&2
      exit 1
    fi
  done
  if [[ -e "$tmp/never-created" ]]; then
    printf 'download-model.sh created the model directory before validating its argument\n' >&2
    exit 1
  fi
done

# An artifact that already verifies is left alone: no download, not even an attempted one. Both
# stubs in this directory fail every call, so a script that fetched again -- via either path --
# would exit non-zero instead of quietly reaching the real network.
mkdir -- "$tmp/failing-curl"
printf '#!/usr/bin/env bash\nexit 22\n' > "$tmp/failing-curl/curl"
chmod +x "$tmp/failing-curl/curl"
cp -- "$tmp/failing-curl/curl" "$tmp/failing-curl/aria2c"
for key in "${models[@]}"; do
  model="$(artifact_of "$key")"
  size="$(expected_size_of "$key")"
  # Sparse, like the fixture's own payloads: instant to allocate whatever the pinned size.
  truncate -s "$size" "$tmp/models/$model"
  # Capture rather than pipe into grep -q: the script prints more after this line, and a reader that
  # exits at the first match would hand it SIGPIPE, failing the pipeline under pipefail.
  present_output="$(PATH="$tmp/failing-curl:$PATH" NINFER_MODEL_DIR="$tmp/models" NINFER_SKIP_SHA256=1 \
    "$downloader" "$key" 2>&1)" || present_output=''
  if [[ "$present_output" != *'Model already present'* ]]; then
    printf 'download-model.sh %s did not accept an artifact that already verifies\n' "$key" >&2
    exit 1
  fi
done

# The opposite: a file at the final path that does not verify is replaced, not trusted. An empty
# file is the wrong size, so the script must fetch (the fixture supplies a payload of the pinned
# size) and end with the pinned-size artifact rather than the corrupt one.
for key in "${models[@]}"; do
  model="$(artifact_of "$key")"
  size="$(expected_size_of "$key")"
  : > "$tmp/models/$model"
  PATH="$tmp/bin:$PATH" NINFER_MODEL_DIR="$tmp/models" NINFER_SKIP_SHA256=1 \
    NINFER_TEST_FAKE_SIZE="$size" "$downloader" "$key" >/dev/null 2>&1
  if [[ "$(wc -c < "$tmp/models/$model" | tr -d '[:space:]')" != "$size" ]]; then
    printf 'download-model.sh %s kept a corrupt artifact instead of re-fetching it\n' "$key" >&2
    exit 1
  fi
done

# The other half of the contract. Above proves a payload matching the pin is promoted; this proves
# one that does not is refused, which is the property the staging and checksum work exists for and
# the one a regression would silently remove. Without NINFER_TEST_FAKE_SIZE the fixture writes an
# empty file, so every pinned model should be rejected, leave the real artifact path alone, and
# keep the revision-scoped .part it was told to delete.
rm -f -- "$tmp/models"/*.ninfer
for key in "${models[@]}"; do
  model="$(artifact_of "$key")"

  if PATH="$tmp/bin:$PATH" NINFER_MODEL_DIR="$tmp/models" \
       "$downloader" "$key" >/dev/null 2>&1; then
    printf 'download-model.sh %s accepted a payload that does not match its pin\n' "$key" >&2
    exit 1
  fi
  if [[ -e "$tmp/models/$model" ]]; then
    printf 'download-model.sh %s promoted an unverified payload to %s\n' "$key" "$model" >&2
    exit 1
  fi
  if ! compgen -G "$tmp/models/$model."*".part" >/dev/null; then
    printf 'download-model.sh %s did not stage its download under a revision-scoped name\n' "$key" >&2
    exit 1
  fi
  rm -f -- "$tmp/models/$model."*".part"
done

# The size check alone is not the checksum contract: a payload of the right size but wrong content
# must be rejected too, and every case above either skips the hash (NINFER_SKIP_SHA256=1) or never
# reaches it (wrong size fails first). Drive the fixture with the correct size and the hash check
# left on -- the stubbed sha256sum above always returns a value that cannot match a real pinned
# hash, so this exercises verify()'s mismatch-rejection branch without hashing tens of GB of
# logical (sparse) data to get there.
for key in "${models[@]}"; do
  model="$(artifact_of "$key")"
  size="$(expected_size_of "$key")"

  if PATH="$tmp/bin:$PATH" NINFER_MODEL_DIR="$tmp/models" NINFER_TEST_FAKE_SIZE="$size" \
       "$downloader" "$key" >/dev/null 2>&1; then
    printf 'download-model.sh %s accepted a size-correct payload with the wrong checksum\n' "$key" >&2
    exit 1
  fi
  if [[ -e "$tmp/models/$model" ]]; then
    printf 'download-model.sh %s promoted a payload that failed checksum verification to %s\n' "$key" "$model" >&2
    exit 1
  fi
  rm -f -- "$tmp/models/$model."*".part"
done

# qwen38-flash-next fetches three pinned files through the same verify-then-promote routine: the model
# and its .part-0001 into the models folder, and the n-gram volume into NINFER_NGRAM_DIR (with no
# terminal to ask on and no NINFER_NGRAM_DIR, the models folder). The fixture serves each file at its
# own pinned size, read from the downloader's block like the others. Every run has stdin closed, so the
# script must never wait on its question.
fn_fail() {
  printf 'download-model.sh qwen38-flash-next: %s\n' "$1" >&2
  exit 1
}
fn_artifact='qwen4exp-iq2xs-mtp-vision.ninfer'
fn_part="$fn_artifact.part-0001"
fn_ngram="$fn_artifact.ngram"
fn_block="$(sed -n '/^  qwen38-flash-next)$/,/^    ;;$/p' "$downloader")"
fn_size="$(expected_size_of qwen38-flash-next)"
fn_part_size="$(sed -n 's/^ *part_sizes=(\([0-9]\+\))$/\1/p' <<<"$fn_block")"
fn_ngram_size="$(sed -n 's/^ *ngram_size=\([0-9]\+\)$/\1/p' <<<"$fn_block")"
if [[ -z "$fn_size" || -z "$fn_part_size" || -z "$fn_ngram_size" ]] ||
   ! grep -q "^ *artifact='$fn_artifact'\$" <<<"$fn_block" || ! grep -q "^ *ngram_name='$fn_ngram'\$" <<<"$fn_block"; then
  fn_fail 'its block no longer pins the model, one part and the volume this check expects'
fi
fn_sizes="$fn_artifact=$fn_size $fn_part=$fn_part_size $fn_ngram=$fn_ngram_size"
fn_size_ok() { [[ -f "$1" && "$(wc -c < "$1" | tr -d '[:space:]')" == "$2" ]]; }
fn_models="$tmp/fn-models"
fn_volumes="$tmp/fn-volumes"
fn_run() {  # PATH directory, then extra environment; prints the output, returns the status
  local stubs="$1"
  shift
  PATH="$stubs:$PATH" NINFER_MODEL_DIR="$fn_models" NINFER_NGRAM_DIR="$fn_volumes" NINFER_SKIP_SHA256=1 \
    "$@" "$downloader" qwen38-flash-next 2>&1 </dev/null
}

# A fresh fetch promotes all three at their pinned sizes, the volume into its own folder only, and the
# closing lines tell the server where the volume is.
fn_output="$(fn_run "$tmp/bin" env NINFER_TEST_FAKE_SIZES="$fn_sizes")" || fn_fail "a fresh fetch failed: $fn_output"
fn_size_ok "$fn_models/$fn_artifact" "$fn_size" || fn_fail 'did not promote the model at its pinned size'
fn_size_ok "$fn_models/$fn_part" "$fn_part_size" || fn_fail 'did not promote the part at its pinned size'
fn_size_ok "$fn_volumes/$fn_ngram" "$fn_ngram_size" || fn_fail 'did not promote the volume into NINFER_NGRAM_DIR'
[[ -e "$fn_models/$fn_ngram" ]] && fn_fail 'also put the volume beside the model'
[[ "$fn_output" == *"--ngram-volume \"$fn_volumes/$fn_ngram\""* ]] ||
  fn_fail "did not name the volume outside the model folder: $fn_output"
compgen -G "$fn_models/*.part" >/dev/null && fn_fail 'left a staged .part behind after promoting'

# Everything present and verifying: kept, each reported, and nothing fetched (both stubs fail).
fn_output="$(fn_run "$tmp/failing-curl" env)" || fn_fail "re-fetched files that already verify: $fn_output"
[[ "$fn_output" == *"Model already present: $fn_models/$fn_artifact"* &&
   "$fn_output" == *"Already present: $fn_models/$fn_part"* &&
   "$fn_output" == *"Already present: $fn_volumes/$fn_ngram"* ]] ||
  fn_fail "did not report all three files present: $fn_output"

# A corrupt (empty) part is fetched again; the verified model and volume are kept.
: > "$fn_models/$fn_part"
fn_output="$(fn_run "$tmp/bin" env NINFER_TEST_FAKE_SIZES="$fn_sizes")" || fn_fail "did not replace a corrupt part: $fn_output"
fn_size_ok "$fn_models/$fn_part" "$fn_part_size" || fn_fail 'kept a corrupt part'
[[ "$fn_output" == *'Model already present'* && "$fn_output" == *"Already present: $fn_volumes/$fn_ngram"* ]] ||
  fn_fail "fetched the verified model or volume again: $fn_output"

# A part that does not match its pin (the fixture leaves it empty) fails the run, is not promoted, and
# stays staged under its revision-scoped name for the next run.
rm -f -- "$fn_models/$fn_part"
if fn_output="$(fn_run "$tmp/bin" env NINFER_TEST_FAKE_SIZES="$fn_artifact=$fn_size $fn_ngram=$fn_ngram_size")"; then
  fn_fail "accepted a part that does not match its pin: $fn_output"
fi
[[ -e "$fn_models/$fn_part" ]] && fn_fail 'promoted a part that does not match its pin'
compgen -G "$fn_models/$fn_part.*.part" >/dev/null || fn_fail 'did not stage the part under a revision-scoped name'
rm -f -- "$fn_models/$fn_part."*".part"

# A size-correct model with the wrong checksum is refused (hashing on; the stub sha256sum never matches
# a real pin): the run fails at the model, promotes nothing and fetches nothing after it.
fn_models="$tmp/fn-models-hash"
fn_volumes="$tmp/fn-volumes-hash"
if fn_output="$(PATH="$tmp/bin:$PATH" NINFER_MODEL_DIR="$fn_models" NINFER_NGRAM_DIR="$fn_volumes" \
     NINFER_TEST_FAKE_SIZES="$fn_sizes" "$downloader" qwen38-flash-next 2>&1 </dev/null)"; then
  fn_fail "accepted a model whose checksum does not match: $fn_output"
fi
[[ -e "$fn_models/$fn_artifact" ]] && fn_fail 'promoted a model that failed its checksum'
[[ -e "$fn_models/$fn_part" || -e "$fn_volumes/$fn_ngram" ]] && fn_fail 'kept fetching after the model failed its checksum'

# With no terminal and no NINFER_NGRAM_DIR the volume goes beside the model, and no override is printed.
fn_models="$tmp/fn-models-beside"
fn_output="$(PATH="$tmp/bin:$PATH" NINFER_MODEL_DIR="$fn_models" NINFER_SKIP_SHA256=1 \
  NINFER_TEST_FAKE_SIZES="$fn_sizes" "$downloader" qwen38-flash-next 2>&1 </dev/null)" ||
  fn_fail "a fetch with no volume folder failed: $fn_output"
fn_size_ok "$fn_models/$fn_ngram" "$fn_ngram_size" || fn_fail 'did not put the volume beside the model by default'
[[ "$fn_output" == *'--ngram-volume'* ]] && fn_fail "printed a volume override for a volume beside the model: $fn_output"

# qwen4-35b-a3b goes through the same three-file path: its model, part and volume (its own name, not
# <model>.ngram) at their pinned sizes, the volume into NINFER_NGRAM_DIR, and closing lines that name
# its V100 launcher and, for a volume elsewhere, NINFER_NGRAM_VOLUME rather than Flash-Next's run.bat line.
q4_fail() { printf 'download-model.sh qwen4-35b-a3b: %s\n' "$1" >&2; exit 1; }
q4_block="$(sed -n '/^  qwen4-35b-a3b)$/,/^    ;;$/p' "$downloader")"
q4_artifact='qwen4_35b_a3b_q8_0_vision.ninfer'
q4_part="$q4_artifact.part-0001"
q4_ngram='qwen4_35b_a3b_q8_0.ngram'
q4_size="$(expected_size_of qwen4-35b-a3b)"
q4_part_size="$(sed -n 's/^ *part_sizes=(\([0-9]\+\))$/\1/p' <<<"$q4_block")"
q4_ngram_size="$(sed -n 's/^ *ngram_size=\([0-9]\+\)$/\1/p' <<<"$q4_block")"
if [[ -z "$q4_size" || -z "$q4_part_size" || -z "$q4_ngram_size" ]] ||
   ! grep -q "^ *artifact='$q4_artifact'\$" <<<"$q4_block" || ! grep -q "^ *ngram_name='$q4_ngram'\$" <<<"$q4_block"; then
  q4_fail 'its block no longer pins the model, one part and the volume this check expects'
fi
grep -q 'draft_vocab=' <<<"$q4_block" && q4_fail 'fetches a draft vocabulary it does not have'
grep -q '^ *dflash2=qwen4$' <<<"$q4_block" || q4_fail "no longer fetches RadixArk's DFlash2 drafter"
q4_sizes="$q4_artifact=$q4_size $q4_part=$q4_part_size $q4_ngram=$q4_ngram_size config.json=2072 model.safetensors=790326352"
q4_output="$(PATH="$tmp/bin:$PATH" NINFER_MODEL_DIR="$tmp/q4-models" NINFER_NGRAM_DIR="$tmp/q4-volumes" \
  NINFER_SKIP_SHA256=1 NINFER_TEST_FAKE_SIZES="$q4_sizes" "$downloader" qwen4-35b-a3b 2>&1 </dev/null)" ||
  q4_fail "a fresh fetch failed: $q4_output"
fn_size_ok "$tmp/q4-models/$q4_artifact" "$q4_size" || q4_fail 'did not promote the model at its pinned size'
fn_size_ok "$tmp/q4-models/$q4_part" "$q4_part_size" || q4_fail 'did not promote the part at its pinned size'
fn_size_ok "$tmp/q4-volumes/$q4_ngram" "$q4_ngram_size" || q4_fail 'did not promote the volume into NINFER_NGRAM_DIR'
fn_size_ok "$tmp/q4-models/qwen4-35b-a3b-dflash2/model.safetensors" 790326352 &&
  fn_size_ok "$tmp/q4-models/qwen4-35b-a3b-dflash2/config.json" 2072 ||
  q4_fail 'did not put the DFlash2 drafter in qwen4-35b-a3b-dflash2/ beside the model'
[[ "$q4_output" == *'run-v100.sh qwen4-35b-a3b'* &&
   "$q4_output" == *"NINFER_NGRAM_VOLUME=\"$tmp/q4-volumes/$q4_ngram\""* &&
   "$q4_output" == *'n-gram volume (20.3 GiB)'* && "$q4_output" != *'run.bat'* ]] ||
  q4_fail "closing lines do not name its launcher and volume: $q4_output"

# The qwen38-27b godmode graft is fetched best-effort after the model is in place. It is a pair the
# launcher trusts by the .bin alone and the loader needs whole with its .json, so the contract is
# all-or-nothing: whatever happens, a failed fetch must leave a whole verified pair or neither file,
# and must never fail the model download. These cases run the real fetch_graft against a stub curl
# that serves tiny payloads (the model itself is a sparse file that already verifies, so nothing
# large is fetched) and a stub sha256sum that recognises those payloads; no network is touched.
# The graft's two pins sit in fetch_graft; the model pins earlier in the file are different hashes.
graft_shas="$(sed -n '/^fetch_graft() {$/,/^}$/p' "$downloader" | grep -oE '[0-9a-f]{64}')"
graft_bin_sha="$(sed -n 1p <<<"$graft_shas")"
graft_json_sha="$(sed -n 2p <<<"$graft_shas")"
if [[ -z "$graft_bin_sha" || -z "$graft_json_sha" ]]; then
  printf 'download-model.sh has no graft pins to verify against\n' >&2
  exit 1
fi
mkdir -- "$tmp/graft-bin" "$tmp/graft-home" "$tmp/graft-models"
cat > "$tmp/graft-bin/curl" <<'CURL'
#!/usr/bin/env bash
# NINFER_TEST_GRAFT_MODE: ok (default), deny_json (the sidecar request is refused) or bad_json
# (the sidecar arrives with the wrong content). Authorization headers are logged to GRAFT_LOG.
header='' output='' url=''
while (( $# )); do
  case "$1" in
    -H) header="$2"; shift 2 ;;
    --output) output="$2"; shift 2 ;;
    -*) shift ;;
    *) url="$1"; shift ;;
  esac
done
# A token given as an argument is logged as such, which no test below accepts.
if [[ "$header" == '@-' ]]; then header="$(cat)"; else header="on the command line: $header"; fi
printf '%s %s\n' "$header" "$url" >> "$GRAFT_LOG"
if [[ "${NINFER_TEST_GRAFT_MODE:-ok}" == deny_json && "$url" == *.json ]]; then exit 22; fi
if [[ "${NINFER_TEST_GRAFT_MODE:-ok}" == bad_json && "$url" == *.json ]]; then printf 'bad' > "$output"; exit 0; fi
printf 'good' > "$output"
CURL
cat > "$tmp/graft-bin/sha256sum" <<HASH
#!/usr/bin/env bash
file="\${*: -1}"
if [[ "\$(cat "\$file")" == good ]]; then
  case "\${file%.part}" in
    *.bin) printf '%s  %s\n' '$graft_bin_sha' "\$file" ;;
    *) printf '%s  %s\n' '$graft_json_sha' "\$file" ;;
  esac
else
  printf '%064d  %s\n' 0 "\$file"
fi
HASH
chmod +x "$tmp/graft-bin/curl" "$tmp/graft-bin/sha256sum"
graft_size="$(expected_size_of qwen38-27b)"
truncate -s "$graft_size" "$tmp/graft-models/$(artifact_of qwen38-27b)"
gdir="$tmp/graft-dir"
export GRAFT_LOG="$tmp/graft.log"

# Runs the downloader for qwen38-27b with no token configured anywhere unless the caller adds one.
run_graft() {
  env -u HF_TOKEN -u HF_TOKEN_PATH -u HF_HOME -u XDG_CACHE_HOME -u NINFER_GRAFTS \
    HOME="$tmp/graft-home" PATH="$tmp/graft-bin:$PATH" NINFER_MODEL_DIR="$tmp/graft-models" \
    NINFER_SKIP_SHA256=1 NINFER_GRAFT_DIR="$gdir" "$@" "$downloader" qwen38-27b 2>&1
}
graft_files() { (cd "$gdir" 2>/dev/null && ls -A | tr '\n' ' '); }
graft_fail() { printf 'download-model.sh graft: %s\n' "$1" >&2; exit 1; }
graft_reset() { rm -rf -- "$gdir"; : > "$GRAFT_LOG"; }
pair='godmode_q38_trained.bin godmode_q38_trained.json '

# No token anywhere: nothing is fetched, a lone half or a staged .part is dropped, and the model
# download still succeeds.
graft_reset; mkdir -- "$gdir"; printf 'good' > "$gdir/godmode_q38_trained.bin"; printf 'x' > "$gdir/godmode_q38_trained.json.part"
out="$(run_graft)" || graft_fail 'a missing token failed the model download'
[[ "$out" == *'no Hugging Face token'* ]] || graft_fail 'a missing token was not reported'
[[ -s "$GRAFT_LOG" ]] && graft_fail 'a missing token still reached curl'
[[ -z "$(graft_files)" ]] || graft_fail "a missing token left a broken pair behind: $(graft_files)"
# A whole pair that does not match the pinned hashes may be the user's own; without a token it stays.
printf 'mine' > "$gdir/godmode_q38_trained.bin"; printf 'mine' > "$gdir/godmode_q38_trained.json"
run_graft >/dev/null || graft_fail 'a missing token failed the model download'
[[ "$(graft_files)" == "$pair" ]] || graft_fail 'a whole unverified pair was deleted without a token'

# Token discovery follows huggingface_hub: HF_TOKEN, HF_TOKEN_PATH, HF_HOME/token, then
# XDG_CACHE_HOME/huggingface/token. Each must be honoured, and the pair installs whole.
mkdir -p -- "$tmp/graft-tokens/home" "$tmp/graft-tokens/xdg/huggingface"
printf 'tok-path\n' > "$tmp/graft-tokens/path-token"
printf 'tok-home\n' > "$tmp/graft-tokens/home/token"
printf 'tok-xdg\n' > "$tmp/graft-tokens/xdg/huggingface/token"
check_token() { # <expected token> <env assignment>...
  local expected="$1"; shift
  graft_reset
  out="$(run_graft "$@")" || graft_fail "the download failed with $*"
  grep -q "^Authorization: Bearer $expected " "$GRAFT_LOG" || graft_fail "token $expected was not used with $*"
  [[ "$(graft_files)" == "$pair" ]] || graft_fail "no whole pair after $*: $(graft_files)"
  [[ "$out" == *'Graft ready'* ]] || graft_fail "graft not reported ready with $*"
}
check_token env-token HF_TOKEN=env-token HF_TOKEN_PATH="$tmp/graft-tokens/path-token"
check_token tok-path HF_TOKEN_PATH="$tmp/graft-tokens/path-token" HF_HOME="$tmp/graft-tokens/home"
check_token tok-home HF_HOME="$tmp/graft-tokens/home" XDG_CACHE_HOME="$tmp/graft-tokens/xdg"
check_token tok-xdg XDG_CACHE_HOME="$tmp/graft-tokens/xdg"

# A verified pair is accepted without any fetch, and a second run is idempotent.
: > "$GRAFT_LOG"
out="$(run_graft HF_TOKEN=t)" || graft_fail 'a verified pair failed the model download'
[[ "$out" == *'Graft ready'* && ! -s "$GRAFT_LOG" ]] || graft_fail 'a verified pair was fetched again'

# Access denied for the second file, with a stale lone .bin on disk: neither file remains.
graft_reset; mkdir -- "$gdir"; printf 'stale' > "$gdir/godmode_q38_trained.bin"
out="$(run_graft HF_TOKEN=t NINFER_TEST_GRAFT_MODE=deny_json)" || graft_fail 'a denied sidecar failed the model download'
[[ "$out" == *'no access'* ]] || graft_fail 'a denied sidecar was not reported'
[[ -z "$(graft_files)" ]] || graft_fail "a denied sidecar left files behind: $(graft_files)"

# A sidecar with the wrong hash is not installed, and the binary that arrived first goes with it.
graft_reset
out="$(run_graft HF_TOKEN=t NINFER_TEST_GRAFT_MODE=bad_json)" || graft_fail 'a bad sidecar hash failed the model download'
[[ "$out" == *'failed sha256 verification'* ]] || graft_fail 'a bad sidecar hash was not reported'
[[ -z "$(graft_files)" ]] || graft_fail "a bad sidecar hash left files behind: $(graft_files)"

# A mismatched pair already on disk is replaced by the verified one.
graft_reset; mkdir -- "$gdir"; printf 'old' > "$gdir/godmode_q38_trained.bin"; printf 'old' > "$gdir/godmode_q38_trained.json"
run_graft HF_TOKEN=t >/dev/null || graft_fail 'replacing a mismatched pair failed the model download'
[[ "$(graft_files)" == "$pair" && "$(cat "$gdir/godmode_q38_trained.bin")" == good ]] || graft_fail 'a mismatched pair was not replaced'

# A directory that cannot be created skips the graft; the model download result is unchanged.
: > "$tmp/graft-afile"
out="$(run_graft HF_TOKEN=t NINFER_GRAFT_DIR="$tmp/graft-afile/sub")" || graft_fail 'an uncreatable graft directory failed the model download'
[[ "$out" == *'cannot create'* ]] || graft_fail 'an uncreatable graft directory was not reported'

# NINFER_GRAFTS=off skips the graft entirely.
graft_reset
run_graft HF_TOKEN=t NINFER_GRAFTS=off >/dev/null || graft_fail 'NINFER_GRAFTS=off failed the model download'
[[ ! -s "$GRAFT_LOG" && ! -e "$gdir" ]] || graft_fail 'NINFER_GRAFTS=off still fetched'

# scripts/run-v100.sh finds the server scripts/v100_build.sh built: in BUILD_DIR when it is set,
# else in that script's default, build-v100/ in the checkout (not created here), then the old
# default $HOME/build-v100, wherever the checkout is.
v100_fail() { printf 'run-v100.sh: %s\n' "$1" >&2; exit 1; }
for layout in build-dir home; do
  v100_home="$tmp/v100-$layout-home"; v100_tree="$tmp/v100-$layout-tree"
  [[ "$layout" == home ]] && v100_tree="$v100_home/build-v100"
  mkdir -p -- "$v100_home" "$v100_tree/apps"
  printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$0" > "$NINFER_TEST_WHO"\nprintf "%%s\\n" "$@" > "$NINFER_TEST_ARGS"\n' \
    > "$v100_tree/apps/ninfer-serve"
  chmod +x "$v100_tree/apps/ninfer-serve"
  v100_build=(); [[ "$layout" == build-dir ]] && v100_build=(BUILD_DIR="$v100_tree")
  clear_env HOME="$v100_home" NINFER_TEST_WHO="$tmp/v100.who" NINFER_TEST_ARGS="$tmp/v100.args" \
    NINFER_MODEL_DIR="$tmp" ${v100_build[@]+"${v100_build[@]}"} "$root/run-v100.sh" qwen38-27b \
    >/dev/null 2>&1 || v100_fail "($layout) did not start the server it built"
  [[ "$(cat -- "$tmp/v100.who")" == "$v100_tree/apps/ninfer-serve" ]] ||
    v100_fail "($layout) started $(cat -- "$tmp/v100.who"), not $v100_tree/apps/ninfer-serve"
done

# run-v100.sh gives Flash-Next a context store under ~/.cache/ninfer (created) with a 4 GiB bound;
# NINFER_CONTEXT_STORE=DIR moves it; =off, or NINFER_PREFIX_CACHE=off, leaves it out (nothing created).
v100_home="$tmp/v100-build-dir-home"; v100_tree="$tmp/v100-build-dir-tree"
v100_store="$v100_home/.cache/ninfer/context-store/qwen38-flash-next"
run_v100_fn() {
  clear_env HOME="$v100_home" NINFER_TEST_WHO="$tmp/v100.who" NINFER_TEST_ARGS="$tmp/v100.args" \
    NINFER_MODEL_DIR="$tmp" BUILD_DIR="$v100_tree" NINFER_ALLOW_UNLOCKED_HOST_MEMORY=on "$@" \
    "$root/run-v100.sh" qwen38-flash-next >/dev/null 2>&1
}
v100_arg_pair() { grep -qxF -- "$1" "$tmp/v100.args" && grep -A1 -xF -- "$1" "$tmp/v100.args" | tail -1; }
run_v100_fn || v100_fail 'Flash-Next did not start'
[[ -d "$v100_store" ]] || v100_fail "Flash-Next did not create $v100_store"
[[ "$(v100_arg_pair --context-store)" == "$v100_store" ]] || v100_fail 'Flash-Next did not pass the default --context-store'
[[ "$(v100_arg_pair --context-store-max-gib)" == 4 ]] || v100_fail 'Flash-Next did not bound the store at 4 GiB'
run_v100_fn NINFER_CONTEXT_STORE="$tmp/v100-store/a" NINFER_CONTEXT_STORE_MAX_GIB=9 || v100_fail 'Flash-Next with a store dir did not start'
[[ -d "$tmp/v100-store/a" && "$(v100_arg_pair --context-store)" == "$tmp/v100-store/a" &&
   "$(v100_arg_pair --context-store-max-gib)" == 9 ]] || v100_fail 'NINFER_CONTEXT_STORE / _MAX_GIB were not honoured'
run_v100_fn NINFER_CONTEXT_STORE=off NINFER_CONTEXT_STORE_MAX_GIB=9 || v100_fail 'NINFER_CONTEXT_STORE=off did not start'
! grep -q -- '--context-store' "$tmp/v100.args" || v100_fail 'NINFER_CONTEXT_STORE=off still passed a store'
rm -rf -- "$v100_home/.cache"
run_v100_fn NINFER_PREFIX_CACHE=off || v100_fail 'NINFER_PREFIX_CACHE=off did not start'
! grep -q -- '--context-store' "$tmp/v100.args" || v100_fail 'NINFER_PREFIX_CACHE=off still passed a store'
[[ ! -e "$v100_home/.cache/ninfer/context-store" ]] || v100_fail 'NINFER_PREFIX_CACHE=off still created the store'

# run-v100.sh serves Qwen4-35B-A3B with the FP16 tensor-core route in the server's
# environment, and Flash-Next's context store under ~/.cache/ninfer; the stub records that variable too.
mkdir -p -- "$tmp/q4-v100"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@" > "$NINFER_TEST_ARGS"\nprintf "%%s\\n" "${NINFER_SM70_TENSOR_CORES:-unset}" > "$NINFER_TEST_WHO"\n' \
  > "$tmp/q4-v100/ninfer-serve"
chmod +x "$tmp/q4-v100/ninfer-serve"
run_v100_q4() {
  clear_env HOME="$v100_home" NINFER_TEST_WHO="$tmp/v100.who" NINFER_TEST_ARGS="$tmp/v100.args" \
    NINFER_MODEL_DIR="$tmp" NINFER_SERVER="$tmp/q4-v100/ninfer-serve" "$@" "$root/run-v100.sh" qwen4-35b-a3b
}
run_v100_q4 >/dev/null 2>&1 || v100_fail 'Qwen4-35B-A3B did not start'
[[ "$(cat -- "$tmp/v100.who")" == 1 ]] || v100_fail 'Qwen4-35B-A3B did not turn on NINFER_SM70_TENSOR_CORES'
[[ "$(v100_arg_pair --context-store)" == "$v100_home/.cache/ninfer/context-store/qwen4-35b-a3b" ]] ||
  v100_fail 'Qwen4-35B-A3B did not pass the default --context-store'
[[ -z "$(run_v100_q4 NINFER_PRINT_SETTINGS=on 2>/dev/null)" ]] || v100_fail 'printed more than the settings'
run_v100_q4 NINFER_SM70_TENSOR_CORES=0 >/dev/null 2>&1 || v100_fail 'Qwen4-35B-A3B with the tensor cores off did not start'
[[ "$(cat -- "$tmp/v100.who")" == 0 ]] || v100_fail 'Qwen4-35B-A3B overrode NINFER_SM70_TENSOR_CORES=0'

# package-release.sh ships the CLI as a link to ninfer-serve when the server runs as the CLI under the name
# `ninfer` (apps/serve/main.cpp), and a separate `ninfer` binary otherwise. Exercise both on fake build trees in a
# throwaway copy of the packager's inputs, so nothing lands in the real dist/.
pkg_fail() { printf 'package-release.sh: %s\n' "$1" >&2; exit 1; }
pkg="$tmp/pkgrepo"
mkdir -p -- "$pkg/scripts" "$pkg/docs/release-notes" "$pkg/src/runtime/engine/compaction"
cp -- "$root/package-release.sh" "$root/run.sh" "$root/download-model.sh" "$root/run-v100.sh" "$pkg/scripts/"
cp -R -- "$root/profiles" "$pkg/scripts/profiles"
cp -- "$repo_root/LICENSE" "$pkg/LICENSE"
cp -- "$repo_root/src/runtime/engine/compaction/NOTICE" "$pkg/src/runtime/engine/compaction/NOTICE"
cp -- "$repo_root/docs/release-archive-linux.md" "$repo_root/docs/release-archive-v100.md" "$pkg/docs/"
printf '9.9.9-test\n' > "$pkg/VERSION"
printf 'notes\n' > "$pkg/docs/release-notes/RELEASE_NOTES_9.9.9.md"
# package-release.sh checks the server for the right card's machine code whenever cuobjdump is on PATH. A stub
# keeps this test the same on a box with the CUDA toolkit and one without, and lets it prove the check refuses
# a tree built for the other card.
stubbin="$tmp/stubbin"
mkdir -p -- "$stubbin"
cat > "$stubbin/cuobjdump" <<'STUB'
#!/usr/bin/env bash
echo "ELF file    1: fake.${FAKE_ARCH}.cubin"
STUB
chmod +x "$stubbin/cuobjdump"
fake_tree() {  # fake_tree <dir> multicall|legacy
  mkdir -p -- "$1/apps" "$1/bench"
  if [[ "$2" == multicall ]]; then
    printf '#!/usr/bin/env bash\ncase "$(basename "$0")" in ninfer) echo "ninfer 9.9.9";; *) echo "ninfer-serve 9.9.9";; esac\n' > "$1/apps/ninfer-serve"
  else
    printf '#!/usr/bin/env bash\necho "ninfer-serve 9.9.9"\n' > "$1/apps/ninfer-serve"
    printf '#!/usr/bin/env bash\necho "ninfer 9.9.9"\n' > "$1/apps/ninfer"
    chmod +x "$1/apps/ninfer"
  fi
  printf '#!/usr/bin/env bash\necho bench\n' > "$1/bench/ninfer_bench"
  chmod +x "$1/apps/ninfer-serve" "$1/bench/ninfer_bench"
}
unpack_archive() {  # unpack_archive <target> <tree> -> prints the unpacked directory
  rm -rf -- "$pkg/dist" "$tmp/unpacked"; mkdir -p -- "$tmp/unpacked"
  local arch=sm_86; [[ "$1" == v100 ]] && arch=sm_70
  PATH="$stubbin:$PATH" FAKE_ARCH="$arch" NINFER_PACKAGE_TARGET="$1" NINFER_BUILD_ROOT="$2" \
    "$pkg/scripts/package-release.sh" >/dev/null 2>"$tmp/pkg.err" || pkg_fail "failed for $1: $(cat -- "$tmp/pkg.err")"
  tar -xzf "$pkg"/dist/*.tar.gz -C "$tmp/unpacked"
  printf '%s\n' "$tmp"/unpacked/*/
}
for target in rtx3090 v100; do
  fake_tree "$tmp/pkgtree-multi" multicall
  out="$(unpack_archive "$target" "$tmp/pkgtree-multi")"
  [[ -L "${out}ninfer" && "$(readlink -- "${out}ninfer")" == ninfer-serve ]] || pkg_fail "$target: ninfer is not a link to ninfer-serve"
  [[ "$("${out}ninfer" --version)" == 'ninfer 9.9.9' ]] || pkg_fail "$target: the linked ninfer does not run as the CLI"
  [[ "$("${out}ninfer-serve" --version)" == 'ninfer-serve 9.9.9' ]] || pkg_fail "$target: ninfer-serve stopped being the server"
  [[ -x "${out}ninfer_bench" ]] || pkg_fail "$target: ninfer_bench is missing"
  grep -Eq '  \./ninfer$' "${out}SHA256SUMS.txt" || pkg_fail "$target: SHA256SUMS.txt omits the ninfer link"
  ( cd -- "$out" && sha256sum -c --quiet SHA256SUMS.txt ) >/dev/null 2>&1 || pkg_fail "$target: SHA256SUMS.txt does not verify"

  fake_tree "$tmp/pkgtree-legacy" legacy
  out="$(unpack_archive "$target" "$tmp/pkgtree-legacy")"
  [[ -f "${out}ninfer" && ! -L "${out}ninfer" ]] || pkg_fail "$target: a build without the CLI mode did not get its own ninfer"
  [[ "$("${out}ninfer" --version)" == 'ninfer 9.9.9' ]] || pkg_fail "$target: the fallback ninfer is the wrong binary"
done
# VERSION names what the packager deletes and writes, so a path in it is refused before anything is touched.
for tag in '9.9.9-x/../../../victim' '../9.9.9' '9.9.9-' "9.9.9-a'b" '9.9.9 -test' $'9.9.9\n-test' $'9.9.9-test\n'; do
  printf '%s\n' "$tag" > "$pkg/VERSION"
  if NINFER_BUILD_ROOT="$tmp/pkgtree-multi" "$pkg/scripts/package-release.sh" >/dev/null 2>"$tmp/pkg.err"; then
    pkg_fail "VERSION '$tag' was packaged"
  fi
  grep -q 'is not a release tag' "$tmp/pkg.err" || pkg_fail "VERSION '$tag' was refused for another reason: $(cat -- "$tmp/pkg.err")"
done
printf '9.9.9-test\n' > "$pkg/VERSION"
# A tree built for the other card is refused, not packaged.
fake_tree "$tmp/pkgtree-multi" multicall
if PATH="$stubbin:$PATH" FAKE_ARCH=sm_70 NINFER_PACKAGE_TARGET=rtx3090 NINFER_BUILD_ROOT="$tmp/pkgtree-multi" \
     "$pkg/scripts/package-release.sh" >/dev/null 2>"$tmp/pkg.err"; then
  pkg_fail 'an sm_70 tree was packaged as the RTX 3090 archive'
fi
grep -q 'holds no sm_86 code' "$tmp/pkg.err" || pkg_fail "the wrong-card refusal did not say why: $(cat -- "$tmp/pkg.err")"

# Release trees carry no -lineinfo, and the V100 tree no PTX: package-release.sh reads both from the tree's
# CMakeCache.txt the way CMake's if(<variable>) does. First its reader, against what CMake itself makes of each
# value (tests/release/cmake-truth-values.txt, generated with `cmake -P`).
(
  build_root="$tmp/cachetree"; mkdir -p -- "$build_root"
  eval "$(sed -n '/^cache_option_on() {/,/^}/p' "$root/package-release.sh")"
  declare -F cache_option_on >/dev/null || pkg_fail 'cache_option_on is missing from package-release.sh'
  while IFS=$'\t' read -r want value; do
    [[ "$want" == '#'* ]] && continue
    printf 'NINFER_CUDA_LINEINFO:BOOL=%s\n' "$value" > "$build_root/CMakeCache.txt"
    if cache_option_on NINFER_CUDA_LINEINFO; then got=on; else got=off; fi
    [[ "$got" == "$want" ]] || pkg_fail "the cache reader says '$value' is $got; CMake says $want"
  done < "$repo_root/tests/release/cmake-truth-values.txt"
  printf 'FOO:BOOL=OFF\nNINFER_CUDA_LINEINFO:STRING=TRUE\nBAR:BOOL=ON\n' > "$build_root/CMakeCache.txt"
  cache_option_on NINFER_CUDA_LINEINFO || pkg_fail 'the cache reader missed a STRING entry among others'
  printf 'NINFER_CUDA_LINEINFO_X:BOOL=ON\n' > "$build_root/CMakeCache.txt"
  ! cache_option_on NINFER_CUDA_LINEINFO || pkg_fail 'the cache reader matched a longer name with the same prefix'
  printf 'ninfer_cuda_lineinfo:BOOL=ON\n' > "$build_root/CMakeCache.txt"
  ! cache_option_on NINFER_CUDA_LINEINFO || pkg_fail 'the cache reader matched the name in another case'
  rm -f -- "$build_root/CMakeCache.txt"
  ! cache_option_on NINFER_CUDA_LINEINFO || pkg_fail 'the cache reader counted a tree with no cache as on'
  rm -rf -- "$build_root"
) || exit 1
# Then the refusals themselves, on fake trees: nothing may reach dist/.
pkg_cache() {  # pkg_cache <target> <cache lines...>: package a fake multicall tree with that CMakeCache.txt
  local target="$1" arch=sm_86; shift; [[ "$target" == v100 ]] && arch=sm_70
  rm -rf -- "$pkg/dist" "$tmp/pkgtree-cache"; fake_tree "$tmp/pkgtree-cache" multicall
  printf '%s\n' "$@" > "$tmp/pkgtree-cache/CMakeCache.txt"
  PATH="$stubbin:$PATH" FAKE_ARCH="$arch" NINFER_PACKAGE_TARGET="$target" NINFER_BUILD_ROOT="$tmp/pkgtree-cache" \
    "$pkg/scripts/package-release.sh" >/dev/null 2>"$tmp/pkg.err"
}
for target in rtx3090 v100; do
  ! pkg_cache "$target" 'NINFER_CUDA_LINEINFO:BOOL=TRUE' || pkg_fail "$target: a -lineinfo tree (=TRUE) was packaged"
  grep -q 'NINFER_CUDA_LINEINFO on' "$tmp/pkg.err" || pkg_fail "$target: the -lineinfo refusal did not say why: $(cat -- "$tmp/pkg.err")"
  [[ ! -e "$pkg/dist" ]] || pkg_fail "$target: the -lineinfo refusal wrote to dist/ first"
done
! pkg_cache v100 'NINFER_CUDA_LINEINFO:BOOL=OFF' 'NINFER_CUDA_PTX:STRING=ON' 'NINFER_CUDA_PTX_EFFECTIVE:INTERNAL=ON' ||
  pkg_fail 'v100: a tree with PTX was packaged'
grep -q 'NINFER_CUDA_PTX on' "$tmp/pkg.err" || pkg_fail "v100: the PTX refusal did not say why: $(cat -- "$tmp/pkg.err")"
[[ ! -e "$pkg/dist" ]] || pkg_fail 'v100: the PTX refusal wrote to dist/ first'
pkg_cache rtx3090 'NINFER_CUDA_LINEINFO:BOOL=OFF' 'NINFER_CUDA_PTX:STRING=AUTO' 'NINFER_CUDA_PTX_EFFECTIVE:INTERNAL=ON' ||
  pkg_fail "rtx3090: a tree with PTX (which it keeps) was refused: $(cat -- "$tmp/pkg.err")"
pkg_cache v100 'NINFER_CUDA_LINEINFO:BOOL=OFF' 'NINFER_CUDA_PTX:STRING=AUTO' 'NINFER_CUDA_PTX_EFFECTIVE:INTERNAL=OFF' ||
  pkg_fail "v100: a machine-code-only tree was refused: $(cat -- "$tmp/pkg.err")"
rm -rf -- "$tmp/pkgtree-cache"
rm -rf -- "$pkg/dist" "$tmp/unpacked" "$tmp/pkgtree-multi" "$tmp/pkgtree-legacy"

# v100_build.sh turns the benchmarks on when ninfer_bench is asked for (the release builds it) and leaves the
# setting alone otherwise. Stub cmake and ninja to read the configure line.
cat > "$stubbin/cmake" <<'STUB'
#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
STUB
printf '#!/usr/bin/env bash\nexit 0\n' > "$stubbin/ninja"
chmod +x "$stubbin/cmake" "$stubbin/ninja"
for targets in 'ninfer-serve ninfer_bench' 'ninfer-serve'; do
  : > "$tmp/stub.log"
  # shellcheck disable=SC2086
  PATH="$stubbin:$PATH" STUB_LOG="$tmp/stub.log" BUILD_DIR="$tmp/v100build" JOBS=2 "$root/v100_build.sh" $targets \
    >/dev/null 2>&1 || pkg_fail "v100_build.sh $targets failed"
  if [[ "$targets" == *ninfer_bench* ]]; then
    grep -q -- -DNINFER_BUILD_BENCHMARKS=ON "$tmp/stub.log" || pkg_fail "v100_build.sh $targets did not configure the benchmarks"
  elif grep -q -- NINFER_BUILD_BENCHMARKS "$tmp/stub.log"; then
    pkg_fail "v100_build.sh $targets touched the benchmarks setting"
  fi
done
rm -f -- "$stubbin/cmake" "$stubbin/ninja"

# The build scripts note a build tree whose real location is not directly inside the checkout (ccache
# cannot share it with other worktrees). Checked on the helper both scripts call after their options.
# shellcheck source=scripts/lib/build-dir-note.sh
. "$root/lib/build-dir-note.sh"
mkdir -p "$tmp/note-checkout/inside" "$tmp/note-elsewhere"
ln -s "$tmp/note-elsewhere" "$tmp/note-checkout/linked"
note_fail() { printf 'build-dir note: %s\n' "$1" >&2; exit 1; }
note_case() { # expect(yes|no) build_dir
  local out
  out="$(note_build_dir_outside_checkout "$2" "$tmp/note-checkout" BUILD_DIR build-v100 2>&1)"
  if [[ "$1" == yes && "$out" != note:* ]]; then note_fail "none for $2"; fi
  if [[ "$1" == no && -n "$out" ]]; then note_fail "unexpected for $2: $out"; fi
}
note_case no "$tmp/note-checkout/inside"
note_case no "$tmp/note-checkout/not-created-yet"
note_case yes "$tmp/note-elsewhere"
note_case yes "$tmp/note-checkout/nested/build-v100"
note_case yes "$tmp/note-checkout/linked"
ln -s "$tmp/note-not-created" "$tmp/note-checkout/dangling"
note_case yes "$tmp/note-checkout/dangling"
# build.sh resolves a relative --build-dir against the repo root (where cmake runs), not the caller's
# directory: started from elsewhere with --build-dir build-linux, it builds and notes nothing.
cat > "$stubbin/cmake" <<'STUB'
#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
STUB
printf '#!/usr/bin/env bash\nexit 0\n' > "$stubbin/ninja"
chmod +x "$stubbin/cmake" "$stubbin/ninja"
: > "$tmp/stub.log"
out="$(cd "$tmp" && PATH="$stubbin:$PATH" STUB_LOG="$tmp/stub.log" CUDACXX="$(command -v true)" \
  "$root/build.sh" --build-dir build-linux 2>&1)" || note_fail "build.sh --build-dir build-linux failed: $out"
if [[ "$out" == *"note: the build tree"* ]]; then note_fail "relative --build-dir was checked against the caller's directory"; fi
grep -q -- "-B $(cd "$root/.." && pwd)/build-linux " "$tmp/stub.log" ||
  note_fail "relative --build-dir did not configure <repo>/build-linux: $(cat -- "$tmp/stub.log")"
rm -f -- "$stubbin/cmake" "$stubbin/ninja"
rm -rf -- "$tmp/note-checkout" "$tmp/note-elsewhere"

printf '%s\n' 'Linux script checks passed.'
