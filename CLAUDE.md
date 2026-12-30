@AGENTS.md

# Working on this machine

`AGENTS.md` (imported above) holds the rules for any contributor. This file covers the maintainer's
machine: one RTX 3090 shared by many sessions at once.

## GPU lock

Hold the lock for **anything that touches CUDA**: a server for its whole lifetime, benches,
perplexity, `nsys`/`ncu`, GPU tests, Strata. Two processes on the card spoil each other's
measurements and can run out of VRAM. Compiling, CPU-only conversions, reading logs and `cpu`-labelled
tests don't need it.

```powershell
. tools/gpu-lock.ps1
Invoke-WithGpuLock { ... GPU work ... }       # waits, runs, always releases, warns on VRAM spill
```

- **Take the lock and do the work in one tool call.** The lock is an open file handle, so it is gone
  when that PowerShell process exits.
- **Never create or delete `%TEMP%\ninfer-gpu.lock` yourself.** The file always exists; holding it open is
  the lock.
- **Hold it briefly.** Keep each A/B (ABBA) set inside one hold, and release between phases.
- **Waiting can take hours.** Run the script with `run_in_background` rather than polling.
- **The user's own server, games and desktop apps don't take the lock.** If the card is busy while the
  lock is free, wait, and say so if it blocks you. Don't stop the user's processes, WSL or Docker.
- **A `GPU SPILL:` warning means the timings are wrong.** Discard the run and use less memory.
- **WSL can't take the lock.** Hold it from Windows around GPU work launched in WSL.

Checking a holder that looks stuck, planning memory, and the hand-written form of the lock:
[docs/maintainer/shared-gpu.md](docs/maintainer/shared-gpu.md).

## Tests

```powershell
pwsh tools/run-tests.ps1 -CpuOnly                     # no GPU, no lock; always fine to run
pwsh tools/run-tests.ps1 -GpuOnly -Regex '<area>'     # takes the lock one test at a time
```

- Run the GPU tests for the area you changed (`ctest -N -R <area>` lists them), through this runner and
  not a bare `ctest`, which would run without the lock.
- Run the full GPU suite only for a change to code everything links (`src/core`,
  `include/ninfer/types.h`, shared op or kernel routing, CMake, test infrastructure), for a release, or
  when the user asks. Skip slow tests you can't have affected:
  `-Exclude 'softmax_attention|kv_materialize'`.
- Never hold the lock across a whole suite. The runner releases it between tests so others get a turn.

## Builds

- **Build only the targets you will run.** A full CUDA build loads the machine for up to an hour while
  others are timing. Which target to build for which change is in `AGENTS.md`, "Building".
- **Don't compile while another session is timing on the GPU.** Look for `ninfer-serve` or
  `ninfer_bench` first.
- The compiler setup for this machine is in
  [docs/maintainer/windows-dev-machine.md](docs/maintainer/windows-dev-machine.md).

## Waiting on a background job

Use the harness's own notification where there is one. Otherwise wait on the PID, with an upper bound:

```bash
some_long_job & pid=$!
timeout 3600 bash -c "while kill -0 $pid 2>/dev/null; do sleep 20; done"
```

Don't loop on `pgrep -f "<string>"`: the waiting shell's own command line contains the string, so the
loop never ends. If you have no PID, match the program name (`pgrep -x ninfer-serve`). Before you hand
back, check that no loop, sampler or server of yours is still running.
