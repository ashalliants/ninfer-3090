<#
The shared GPU lock, as one reusable helper (protocol and reasons: CLAUDE.md, "GPU lock").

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
and the release repeats it with Write-Warning. NINFER_GPU_SPILL_WATCH=0 turns the watch off.
#>

$script:GpuLockPath = Join-Path $env:TEMP 'ninfer-gpu.lock'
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
      Start-GpuSpillWatch $lock
      return $lock
    } catch [System.IO.IOException] {
      if (-not $told -and $OnWait) { & $OnWait; $told = $true }
      Start-Sleep -Milliseconds $PollMilliseconds
    }
  }
}

function Exit-GpuLock {
  param($Lock)
  if ($Lock) {
    Stop-GpuSpillWatch $Lock
    $Lock.Dispose()
  }
}

# The spill watch of one hold: a separate pwsh that polls until this process exits or the hold ends.
function Start-GpuSpillWatch($Lock) {
  if ($env:NINFER_GPU_SPILL_WATCH -eq '0') { return }
  $watcher = Join-Path $PSScriptRoot 'gpu-spill-watch.ps1'
  if (-not (Test-Path $watcher)) { return }
  $flag = Join-Path $env:TEMP ("ninfer-gpu-spill-{0}-{1}.log" -f $PID, [guid]::NewGuid().ToString('N').Substring(0, 8))
  $process = Start-Process pwsh -NoNewWindow -PassThru -ArgumentList @(
    '-NoProfile', '-File', $watcher, '-Watch', $PID, '-Flag', $flag)
  $script:GpuSpillWatches[$Lock] = @{ Process = $process; Flag = $flag }
}

function Stop-GpuSpillWatch($Lock) {
  $watch = $script:GpuSpillWatches[$Lock]
  if (-not $watch) { return }
  $script:GpuSpillWatches.Remove($Lock)
  # The watch is this hold's own child, stopped through the handle Start-Process returned.
  if (-not $watch.Process.HasExited) { $watch.Process.Kill() }
  if (Test-Path $watch.Flag) {
    foreach ($line in Get-Content $watch.Flag) { Write-Warning $line }
    Write-Warning 'GPU work in this lock hold spilled out of VRAM: its timings are not valid.'
    Remove-Item $watch.Flag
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
