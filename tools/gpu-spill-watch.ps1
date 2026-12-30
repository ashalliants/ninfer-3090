<#
Warns when a GPU process has spilled out of VRAM into system RAM (docs/maintainer/shared-gpu.md).

On Windows the NVIDIA driver's "CUDA - Sysmem Fallback Policy" lets an allocation that does not fit
the card land in system RAM instead of failing. Nothing errors: the process keeps running, a few
times slower, and every timing it produces is wrong. On 2026-12-03 a KLD probe running five
programs at once filled the 24 GB card and spilled 1.5 GB; it ran at 176 W instead of 315 W, and
the slowdown went unnoticed until someone looked at Task Manager.

Spill shows as the process's "GPU Process Memory\Shared Usage" counter while the card's dedicated
memory is full. Shared usage alone is not spill: pinned host buffers (cudaHostAlloc, ninfer-serve's
host KV tier) count there too on a card with room to spare, so both conditions must hold.

  pwsh tools/gpu-spill-watch.ps1 -Once          # check now: prints every spilling process, exit 1 if any
  pwsh tools/gpu-spill-watch.ps1 -Watch PID      # until PID exits: warn on stderr when spill starts or grows

tools/gpu-lock.ps1 runs the -Watch form for the whole of every lock hold, so anything run through
Invoke-WithGpuLock, Enter-GpuLock or tools/run-tests.ps1 is watched without asking.

Dot-sourced (. tools/gpu-spill-watch.ps1) it only defines its functions: tests/tools/test-gpu-spill-watch.ps1
checks the decisions (Select-Spill, Update-SpillReport) on made-up readings, with no GPU.
#>
param(
  [switch] $Once,
  [int] $Watch = 0,                 # the process whose lifetime bounds the watch (the lock holder)
  [int] $IntervalSeconds = 5,
  [int] $SharedMiB = 256,           # spill below this is ignored (driver bookkeeping)
  [int] $FullMarginMiB = 768,       # the card counts as full within this much of its capacity
  [string] $Flag                    # a file this watch writes each warning to, for the lock to report
)

# The spilling processes in one reading. Usage: pid -> @{ SharedMiB; DedicatedMiB }. A process spills when
# the card is full (within FullMarginMiB of its total), it holds SharedMiB or more in system RAM, and it is a
# compute process (1 GiB or more on the card; desktop apps hold little and are not what slows a run).
function Select-Spill {
  param([int] $CardUsedMiB, [int] $CardTotalMiB, [hashtable] $Usage, [int] $SharedMiB = 256, [int] $FullMarginMiB = 768)
  if ($CardUsedMiB -lt $CardTotalMiB - $FullMarginMiB) { return }   # room on the card: shared usage is not spill
  foreach ($id in $Usage.Keys) {
    $u = $Usage[$id]
    if ($u.SharedMiB -lt $SharedMiB -or $u.DedicatedMiB -lt 1024) { continue }
    [pscustomobject]@{ Id = [int]$id; Name = '?'; Started = $null; SharedMiB = [int]$u.SharedMiB; DedicatedMiB = [int]$u.DedicatedMiB
                       CardUsedMiB = $CardUsedMiB; CardTotalMiB = $CardTotalMiB }
  }
}

# The warnings one reading earns, updating Reported (process key -> the shared MiB last warned about): a
# process warns when it starts spilling and again each time it grows by another 512 MiB. A process missing
# from the reading has stopped spilling (or exited) and is forgotten, so its next spill warns afresh. The key
# is pid and start time, so a new process that reuses a pid is a new process.
function Update-SpillReport {
  param([hashtable] $Reported, [object[]] $Spills)
  $keys = @{}
  foreach ($s in $Spills) {
    $key = "$($s.Id)@$($s.Started)"
    $keys[$key] = $true
    if ($Reported.ContainsKey($key) -and $s.SharedMiB -lt $Reported[$key] + 512) { continue }
    $Reported[$key] = $s.SharedMiB
    $s
  }
  foreach ($key in @($Reported.Keys)) { if (-not $keys.ContainsKey($key)) { $Reported.Remove($key) } }
}

function Format-Spill($s) {
  "GPU SPILL: pid $($s.Id) ($($s.Name)) has $($s.SharedMiB) MiB in system RAM beside $($s.DedicatedMiB) MiB on the card " +
  "($($s.CardUsedMiB)/$($s.CardTotalMiB) MiB used). It runs several times slower and its timings are invalid: " +
  "run fewer programs at once, or a smaller context or batch (docs/maintainer/shared-gpu.md)."
}

# One reading of this machine: nvidia-smi for the card, the GPU Process Memory counters per process.
function Get-SpillingProcess {
  $smi = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
  if (-not $smi) { return }
  $used, $total = ($smi -split ',') | ForEach-Object { [int]$_.Trim() }
  if ($used -lt $total - $FullMarginMiB) { return }   # skip the counters when the card has room
  $samples = (Get-Counter '\GPU Process Memory(*)\Shared Usage', '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
  $usage = @{}
  foreach ($s in $samples) {
    if ($s.InstanceName -notmatch '^pid_(\d+)_') { continue }
    $id = [int]$Matches[1]
    if (-not $usage.ContainsKey($id)) { $usage[$id] = @{ SharedMiB = 0.0; DedicatedMiB = 0.0 } }
    if ($s.Path -like '*shared usage') { $usage[$id].SharedMiB += $s.CookedValue / 1MB } else { $usage[$id].DedicatedMiB += $s.CookedValue / 1MB }
  }
  foreach ($s in @(Select-Spill -CardUsedMiB $used -CardTotalMiB $total -Usage $usage -SharedMiB $SharedMiB -FullMarginMiB $FullMarginMiB)) {
    $p = Get-Process -Id $s.Id -ErrorAction SilentlyContinue
    if ($p) { $s.Name = $p.ProcessName; $s.Started = $p.StartTime }
    $s
  }
}

if ($MyInvocation.InvocationName -eq '.') { return }   # dot-sourced: the functions only

if ($Once) {
  $found = @(Get-SpillingProcess)
  foreach ($s in $found) { Format-Spill $s }
  if ($found.Count -eq 0) { 'no GPU process has spilled into system RAM' }
  exit ([int]($found.Count -gt 0))
}

if ($Watch -le 0) { throw 'pass -Once, or -Watch <pid>' }
$reported = @{}
while (Get-Process -Id $Watch -ErrorAction SilentlyContinue) {
  foreach ($s in @(Update-SpillReport -Reported $reported -Spills @(Get-SpillingProcess))) {
    $line = "[{0:HH:mm:ss}] {1}" -f (Get-Date), (Format-Spill $s)
    # The flag first: the lock replays it at release, and a watch stopped between the two writes must not
    # have shown a warning it then fails to replay.
    if ($Flag) { Add-Content -LiteralPath $Flag -Value $line }
    [Console]::Error.WriteLine($line)
  }
  Start-Sleep -Seconds $IntervalSeconds
}
