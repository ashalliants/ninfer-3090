# Sharing the RTX 3090 between sessions

The maintainer's machine has one RTX 3090 and often several sessions working at once. `AGENTS.md` and
`CLAUDE.md` have the rules; this page explains the lock and what to do when something looks wrong.

## How the lock works

`%TEMP%\ninfer-gpu.lock` is **an open file handle with no sharing**, not the file's existence. Whoever
holds a handle opened with `FileShare.None` owns the GPU, and every other open fails until it closes.
Windows closes it when the process exits, so a crashed holder can't leave the lock stuck. The file itself
stays on disk: a session that created or deleted it as the lock once stalled another for about five hours.

Dot-source `tools/gpu-lock.ps1` and use `Invoke-WithGpuLock`. A script that can't do that can take the lock by
hand, without the VRAM spill watch. The Claude Code guard below only accepts the helper, so this form is for
scripts run outside Claude Code:

```powershell
$lockPath = Join-Path $env:TEMP 'ninfer-gpu.lock'
$lock = $null
while (-not $lock) {
  try   { $lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None') }
  catch [System.IO.IOException] { Start-Sleep -Milliseconds 500 }   # someone else holds it
}
try { <# GPU work #> } finally { $lock.Dispose() }
```

- Poll about every 0.5 s. There is no queue: the first waiter to retry gets the lock, and one polling
  every 15 s waited hours behind faster ones.
- For a server, keep the handle open until the server process exits, not just until it starts.
- The lock is Windows-only. Share modes don't carry over to WSL `flock`.

## The Claude Code guard

`.claude/hooks/gpu_lock_guard.py` runs from `.claude/settings.json`. Explore and Plan subagents don't load
`CLAUDE.md`, so wording alone can't reach every agent.

- When a subagent starts, it adds the lock rule to that subagent's context.
- Before a Bash or PowerShell command, it refuses one that starts a GPU program without the lock, and says how
  to take it. It also reads a script the command names.
- For a command that mentions a GPU program but never uses the card, set `CUDA_VISIBLE_DEVICES=-1`.

It refuses a command that mentions a GPU program and that it can't parse, such as one with an unclosed quote.
It still can't see everything, for example a script that calls another script. It works on Windows only, where the lock is, and needs `python` on `PATH`;
if the hook itself fails, the command still runs. After changing it, run
`python .claude/hooks/test_gpu_lock_guard.py`.

## Is the holder really working?

```powershell
try { $h = [IO.File]::Open("$env:TEMP\ninfer-gpu.lock", 'OpenOrCreate', 'ReadWrite', 'None'); $h.Dispose(); 'lock free' } catch { 'lock held' }
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
Get-Process ninfer*, nsys* -ErrorAction SilentlyContinue | Select-Object Id, ProcessName, StartTime, CPU
```

- **Working:** 250-310 W and high utilization. Flash-Next first spends about a minute near 40 W, reading
  the model into RAM, and some tests spend most of their time on the CPU.
- **Stuck:** a held lock, an idle GPU and no `ninfer*` process. Find the holder by command line
  (`Get-CimInstance Win32_Process`).

## Tests

`tools/run-tests.ps1` runs `cpu` tests in parallel with the GPU hidden and no lock, then takes the lock for
each `gpu` test in turn. One bare `ctest` over the full suite held the card for over 40 minutes while it was
mostly idle.

The slowest tests hold the lock for their whole run. Measured on an idle machine:

| Test | Time |
|---|---:|
| `ninfer_softmax_attention_int8_prompt_test` | 290 s |
| `ninfer_context_kv_materialize_test` | about 258 s (2026-10-06) |
| `ninfer_softmax_attention_test` | 188 s |
| `ninfer_softmax_attention_dflash2_test` | 49 s |

The attention tests build long caches and the FP64 reference on up to 12 CPU threads, so a busy machine
slows them down. The `*_real_test` family skips without `NINFER_TEST_ARTIFACT`.

## VRAM spill

The Windows driver lets CUDA allocations that don't fit the card fall back to system RAM. Nothing
fails: the process runs several times slower and every timing is wrong. One probe spilled 1.5 GB and
crawled at 176 W instead of 315 W until someone noticed.

- Every hold taken through `tools/gpu-lock.ps1` is watched, and prints `GPU SPILL:` on stderr when a process
  starts spilling and again on release. Discard that run's timings, then run fewer programs at once or
  use a smaller context or batch.
- `pwsh tools/gpu-spill-watch.ps1 -Once` checks on demand.
- Spill is a full card *and* a process holding shared GPU memory. Pinned host memory, such as the server's
  host KV tier, is shared memory too. On a nearly full card that can raise a false warning: it is the host
  tier if the shared figure is the same before and after the work, or drops with `--host-context-mib 0`.
- Plan the memory before running several programs or engines in one process (KLD harnesses, A/B pairs):
  the 27B or Inkling-2 weights leave only a few GB for everything else.
