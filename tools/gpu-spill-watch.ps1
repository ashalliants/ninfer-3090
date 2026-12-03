<#
Warns when a GPU process has spilled out of VRAM into system RAM (CLAUDE.md, "VRAM spill").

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
Invoke-WithGpuLock or tools/run-tests.ps1 is watched without asking.
#>
param(
  [switch] $Once,
  [int] $Watch = 0,                 # the process whose lifetime bounds the watch (the lock holder)
  [int] $IntervalSeconds = 5,
  [int] $SharedMiB = 256,           # spill below this is ignored (driver bookkeeping)
  [int] $FullMarginMiB = 768,       # the card counts as full within this much of its capacity
  [string] $Flag                    # a file this watch writes each warning to, for the lock to report
)

function Get-SpillingProcesses {
  $smi = & nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1
  if (-not $smi) { return @() }
  $used, $total = ($smi -split ',') | ForEach-Object { [int]$_.Trim() }
  if ($used -lt $total - $FullMarginMiB) { return @() }   # room on the card: shared usage is not spill
  $samples = (Get-Counter '\GPU Process Memory(*)\Shared Usage', '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
  $byPid = @{}
  foreach ($s in $samples) {
    if ($s.InstanceName -notmatch '^pid_(\d+)_') { continue }
    $id = [int]$Matches[1]
    if (-not $byPid.ContainsKey($id)) { $byPid[$id] = @{ Shared = 0.0; Dedicated = 0.0 } }
    if ($s.Path -like '*shared usage') { $byPid[$id].Shared += $s.CookedValue } else { $byPid[$id].Dedicated += $s.CookedValue }
  }
  foreach ($id in $byPid.Keys) {
    $shared = [math]::Round($byPid[$id].Shared / 1MB)
    $dedicated = [math]::Round($byPid[$id].Dedicated / 1MB)
    # A compute process holds GBs of VRAM; desktop apps hold little and are not what slows a run.
    if ($shared -lt $SharedMiB -or $dedicated -lt 1024) { continue }
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    [pscustomobject]@{ Id = $id; Name = $(if ($p) { $p.ProcessName } else { '?' }); SharedMiB = $shared; DedicatedMiB = $dedicated; CardUsedMiB = $used; CardTotalMiB = $total }
  }
}

function Format-Spill($s) {
  "GPU SPILL: pid $($s.Id) ($($s.Name)) has $($s.SharedMiB) MiB in system RAM beside $($s.DedicatedMiB) MiB on the card " +
  "($($s.CardUsedMiB)/$($s.CardTotalMiB) MiB used). It runs several times slower and its timings are invalid: " +
  "run fewer programs at once, or a smaller context or batch (CLAUDE.md, 'VRAM spill')."
}

if ($Once) {
  $found = @(Get-SpillingProcesses)
  foreach ($s in $found) { Format-Spill $s }
  if ($found.Count -eq 0) { 'no GPU process has spilled into system RAM' }
  exit ([int]($found.Count -gt 0))
}

if ($Watch -le 0) { throw 'pass -Once, or -Watch <pid>' }
$reported = @{}   # pid -> the shared MiB last warned about
while (Get-Process -Id $Watch -ErrorAction SilentlyContinue) {
  foreach ($s in @(Get-SpillingProcesses)) {
    # Warn when a process starts spilling, and again each time it grows by another 512 MiB.
    if ($reported.ContainsKey($s.Id) -and $s.SharedMiB -lt $reported[$s.Id] + 512) { continue }
    $reported[$s.Id] = $s.SharedMiB
    $line = "[{0:HH:mm:ss}] {1}" -f (Get-Date), (Format-Spill $s)
    [Console]::Error.WriteLine($line)
    if ($Flag) { Add-Content -Path $Flag -Value $line }
  }
  Start-Sleep -Seconds $IntervalSeconds
}
