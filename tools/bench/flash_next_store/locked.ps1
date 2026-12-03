# Runs a script block file under the shared GPU lock (CLAUDE.md protocol): acquire, run, release.
param([Parameter(Mandatory = $true)][string]$Script, [string]$Log)
. (Join-Path $PSScriptRoot '../../gpu-lock.ps1')   # the shared GPU lock (Enter-GpuLock, Exit-GpuLock), spill-watched
$lock = $null
$waitStart = Get-Date
$lock = Enter-GpuLock
"lock acquired after $([int]((Get-Date) - $waitStart).TotalSeconds) s at $(Get-Date -Format o)"
try {
  $ram = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
  "free RAM $ram GiB; GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader)"
  & $Script
} finally {
  Exit-GpuLock $lock
  "lock released at $(Get-Date -Format o)"
}
