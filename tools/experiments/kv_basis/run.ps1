param([string]$KvxFile,[string]$KvxArgs="")
Set-Location C:\ninfer-fork\ninfer-3090\.claude\worktrees\humble-humming-deer
. tools/gpu-lock.ps1
Set-Location tmp\kvx
$kvxList = @($KvxFile) + @($KvxArgs -split ' ' | Where-Object { $_ })
Invoke-WithGpuLock { & C:\ninfer-fork\venv-cuda\Scripts\python.exe @kvxList 2>&1 }
