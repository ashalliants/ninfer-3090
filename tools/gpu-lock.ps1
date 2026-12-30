<#
The shared GPU lock, as one reusable helper (rules: CLAUDE.md, "GPU lock"; how it works: docs/maintainer/shared-gpu.md).

  . "$PSScriptRoot\gpu-lock.ps1"            # from another script
  Invoke-WithGpuLock { ...GPU work... }     # wait, run the block, always release
  $lock = Enter-GpuLock; try { ... } finally { Exit-GpuLock $lock }
  Test-GpuLockFree                          # a peek; the answer can change a moment later

The lock is an open file handle with no sharing, not the file's existence. The file stays on disk
for good: open it with OpenOrCreate and FileShare.None, never create it fresh and never delete it.
Windows closes the handle when its process exits, so a killed holder cannot leave it stuck.
Acquire and release inside ONE script run: a handle opened in one tool call is gone by the next.
Hold it for as short a time as the work allows. A suite of unit tests is many short jobs, not one
long one, so take it per test (tools/run-tests.ps1 does) and let other waiters in between.

Every hold is watched for VRAM spill (tools/gpu-spill-watch.ps1): a process that overflows the card
into system RAM runs several times slower with no error. The watch warns on stderr as it happens,
and the release repeats it with Write-Warning. NINFER_GPU_SPILL_WATCH=0 turns the watch off. Every
script in the tree that takes the lock does so through this helper, so every hold is watched; a new
one should too, rather than opening the file itself.
#>

# %TEMP%, exactly as every other holder opens it (not GetTempPath(), which prefers %TMP%); a temp folder only
# where TEMP is unset (the Linux runner of tests/tools/test-gpu-lock.ps1).
$script:GpuTemp = if ($env:TEMP) { $env:TEMP } else { [IO.Path]::GetTempPath() }
$script:GpuLockPath = Join-Path $script:GpuTemp 'ninfer-gpu.lock'
$script:GpuSpillWatcher = Join-Path $PSScriptRoot 'gpu-spill-watch.ps1'
$script:GpuSpillWatches = @{}   # lock handle -> its watch process and flag file

function Enter-GpuLock {
  param(
    [int] $PollMilliseconds = 500,   # the lock has no queue; a slow poller loses to a fast one
    [scriptblock] $OnWait            # called once, when the first attempt finds it held
  )
  $told = $false
  while ($true) {
    try {
      $lock = [IO.File]::Open($script:GpuLockPath, 'OpenOrCreate', 'ReadWrite', 'None')
    } catch [System.IO.IOException] {
      if (-not $told -and $OnWait) { & $OnWait; $told = $true }
      Start-Sleep -Milliseconds $PollMilliseconds
      continue
    }
    # Held: a watch that fails to start costs the warning, never the lock.
    try { Start-GpuSpillWatch $lock } catch { Write-Warning "GPU spill watch not started: $_" }
    return $lock
  }
}

function Exit-GpuLock {
  param($Lock)
  if ($Lock) {
    # The release happens whatever the watch's cleanup does.
    try { Stop-GpuSpillWatch $Lock } catch { Write-Warning "GPU spill watch cleanup failed: $_" } finally { $Lock.Dispose() }
  }
}

# The spill watch of one hold: a separate pwsh that polls until this process exits or the hold ends.
function Start-GpuSpillWatch($Lock) {
  if ($env:NINFER_GPU_SPILL_WATCH -eq '0') { return }
  if (-not (Test-Path -LiteralPath $script:GpuSpillWatcher)) { return }
  $flag = Join-Path $script:GpuTemp ("ninfer-gpu-spill-{0}-{1}.log" -f $PID, [guid]::NewGuid().ToString('N').Substring(0, 8))
  # One command line, the paths quoted: Start-Process joins an argument array with spaces, so a path with a
  # space in it (a user profile's temp folder) would split.
  $arguments = "-NoProfile -File `"$script:GpuSpillWatcher`" -Watch $PID -Flag `"$flag`""
  $process = Start-Process pwsh -NoNewWindow -PassThru -ArgumentList $arguments
  $script:GpuSpillWatches[$Lock] = @{ Process = $process; Flag = $flag }
}

function Stop-GpuSpillWatch($Lock) {
  $watch = $script:GpuSpillWatches[$Lock]
  if (-not $watch) { return }
  $script:GpuSpillWatches.Remove($Lock)
  # The watch is this hold's own child, stopped through the handle Start-Process returned. Kill() returns
  # before the child has gone: wait, so its flag file is complete and closed before it is read and removed.
  if (-not $watch.Process.HasExited) {
    $watch.Process.Kill()
    $null = $watch.Process.WaitForExit(10000)
  }
  if (Test-Path -LiteralPath $watch.Flag) {
    foreach ($line in Get-Content -LiteralPath $watch.Flag) { Write-Warning $line }
    Write-Warning 'GPU work in this lock hold spilled out of VRAM: its timings are not valid.'
    Remove-Item -LiteralPath $watch.Flag
  }
}

function Invoke-WithGpuLock {
  param([Parameter(Mandatory)] [scriptblock] $Script, [scriptblock] $OnWait)
  $lock = Enter-GpuLock -OnWait $OnWait
  try { & $Script } finally { Exit-GpuLock $lock }
}

function Test-GpuLockFree {
  try {
    $probe = [IO.File]::Open($script:GpuLockPath, 'OpenOrCreate', 'ReadWrite', 'None')
    $probe.Dispose()
    return $true
  } catch [System.IO.IOException] { return $false }
}
