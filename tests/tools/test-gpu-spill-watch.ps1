# Tests the VRAM spill alarm (tools/gpu-spill-watch.ps1) and its lifecycle in the GPU lock
# (tools/gpu-lock.ps1) on made-up readings and a stand-in watcher. Needs no GPU or Windows machine:
#
#   pwsh tests/tools/test-gpu-spill-watch.ps1
#
# Exits non-zero on the first failed assertion.
$ErrorActionPreference = 'Stop'

# Temp paths with a space and wildcard brackets, as a user profile can have: the watcher must survive them.
$root = Join-Path ([System.IO.Path]::GetTempPath()) ("ninfer spill [test] " + [guid]::NewGuid())
New-Item -ItemType Directory -Path $root | Out-Null
$savedTemp = $env:TEMP
$env:TEMP = $root
$checks = 0
function Assert-True([bool]$Ok, [string]$What) {
    $script:checks++
    if (-not $Ok) { throw "FAIL: $What" }
}

try {
    # Dot-sourced, its parameters ($Watch, $Flag, ...) become variables here: names below avoid them.
    . (Join-Path $PSScriptRoot '../../tools/gpu-spill-watch.ps1')

    # ---- Select-Spill: card full AND >= 256 MiB shared AND >= 1 GiB dedicated.
    $usage = @{ 101 = @{ SharedMiB = 256; DedicatedMiB = 20000 }   # spills
                102 = @{ SharedMiB = 255; DedicatedMiB = 20000 }   # below the shared threshold
                103 = @{ SharedMiB = 900; DedicatedMiB = 1023 } }  # a desktop app with pinned memory
    $full = @(Select-Spill -CardUsedMiB 23808 -CardTotalMiB 24576 -Usage $usage)   # exactly the 768 MiB margin
    Assert-True ($full.Count -eq 1 -and $full[0].Id -eq 101) 'a full card: only the compute process at the shared threshold spills'
    Assert-True (@(Select-Spill -CardUsedMiB 23807 -CardTotalMiB 24576 -Usage $usage).Count -eq 0) 'a card with room past the margin: shared usage is not spill'
    Assert-True (@(Select-Spill -CardUsedMiB 24576 -CardTotalMiB 24576 -Usage @{}).Count -eq 0) 'no processes: no spill'

    # ---- Update-SpillReport: warn on start, again per 512 MiB of growth; forget a process that stops.
    $t0 = [datetime]'2026-12-03T10:00:00'
    $spill = { param($id, $mib, $started) [pscustomobject]@{ Id = $id; Started = $started; SharedMiB = $mib } }
    $reported = @{}
    Assert-True (@(Update-SpillReport -Reported $reported -Spills @(& $spill 7 300 $t0)).Count -eq 1) 'the first reading of a spill warns'
    Assert-True (@(Update-SpillReport -Reported $reported -Spills @(& $spill 7 811 $t0)).Count -eq 0) 'growth under 512 MiB does not warn again'
    Assert-True (@(Update-SpillReport -Reported $reported -Spills @(& $spill 7 812 $t0)).Count -eq 1) '512 MiB of growth warns again'
    Assert-True (@(Update-SpillReport -Reported $reported -Spills @()).Count -eq 0 -and $reported.Count -eq 0) 'a reading without the spill forgets it'
    Assert-True (@(Update-SpillReport -Reported $reported -Spills @(& $spill 7 300 $t0)).Count -eq 1) 'a spill that comes back warns again'
    $reuse = @(Update-SpillReport -Reported $reported -Spills @(& $spill 7 300 $t0.AddMinutes(5)))
    Assert-True ($reuse.Count -eq 1 -and $reported.Count -eq 1) 'a new process reusing the pid warns, and the old one is forgotten'

    # ---- The lock's watch lifecycle, with a stand-in watcher that reports a spill at once and then waits.
    . (Join-Path $PSScriptRoot '../../tools/gpu-lock.ps1')
    Assert-True ($script:GpuLockPath -eq (Join-Path $root 'ninfer-gpu.lock')) 'the lock lives in %TEMP%'
    $fake = Join-Path $root 'fake watch.ps1'
    Set-Content -LiteralPath $fake -Value @(
        'param([int] $Watch, [string] $Flag)',
        'Add-Content -LiteralPath $Flag -Value "[00:00:00] GPU SPILL: stand-in"',
        'while ($true) { Start-Sleep -Milliseconds 200 }')
    $script:GpuSpillWatcher = $fake

    $lock = Enter-GpuLock
    $hold = $script:GpuSpillWatches[$lock]
    Assert-True ($null -ne $hold) 'a hold starts a watch'
    $deadline = (Get-Date).AddSeconds(30)
    while (-not (Test-Path -LiteralPath $hold.Flag) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 100 }
    Assert-True (Test-Path -LiteralPath $hold.Flag) 'the watch got its script and flag paths, spaces and all'
    $warned = @(Exit-GpuLock $lock 3>&1 | ForEach-Object { "$_" })   # the warning stream
    Assert-True (($warned -join "`n") -match 'GPU SPILL: stand-in' -and ($warned -join "`n") -match 'timings are not valid') 'the release replays the spill'
    Assert-True ($hold.Process.HasExited) 'the release stops the watch before it returns'
    Assert-True (-not (Test-Path -LiteralPath $hold.Flag)) 'the release removes the flag file'
    Assert-True ($script:GpuSpillWatches.Count -eq 0) 'the release forgets the watch'
    Assert-True (Test-GpuLockFree) 'the release frees the lock'

    # A hold with no spill releases quietly.
    Set-Content -LiteralPath $fake -Value @('param([int] $Watch, [string] $Flag)', 'while ($true) { Start-Sleep -Milliseconds 200 }')
    $lock = Enter-GpuLock
    Start-Sleep -Milliseconds 500
    $quiet = @(Exit-GpuLock $lock 3>&1 | ForEach-Object { "$_" })   # the warning stream
    Assert-True ($quiet.Count -eq 0 -and (Test-GpuLockFree)) 'a hold without spill releases without a warning'

    # A watch whose cleanup fails still releases the lock.
    $lock = Enter-GpuLock
    $script:GpuSpillWatches[$lock].Process.Kill()
    $null = $script:GpuSpillWatches[$lock].Process.WaitForExit(10000)
    $script:GpuSpillWatches[$lock] = @{ Process = $null; Flag = $null }   # Kill() on null throws
    $failed = @(Exit-GpuLock $lock 3>&1 | ForEach-Object { "$_" })   # the warning stream
    Assert-True (($failed -join "`n") -match 'cleanup failed' -and (Test-GpuLockFree)) 'a failed watch cleanup still releases the lock'

    # NINFER_GPU_SPILL_WATCH=0: no watch at all.
    $env:NINFER_GPU_SPILL_WATCH = '0'
    $lock = Enter-GpuLock
    Assert-True ($script:GpuSpillWatches.Count -eq 0) 'NINFER_GPU_SPILL_WATCH=0 starts no watch'
    Exit-GpuLock $lock
    Remove-Item Env:NINFER_GPU_SPILL_WATCH
} finally {
    $env:TEMP = $savedTemp
    Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue
}
"ok: $checks checks"
