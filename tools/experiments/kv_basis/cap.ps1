param([string]$Name)
Set-Location C:\ninfer-fork\ninfer-3090\.claude\worktrees\humble-humming-deer
. tools/gpu-lock.ps1
$d="$PWD\tmp\kvx\dump-$Name"; New-Item -ItemType Directory -Force $d | Out-Null; $env:NINFER_KV_DUMP=$d
$o="tmp\kvx\out-cap-$Name"; if(Test-Path $o){ Remove-Item -Recurse $o }
Invoke-WithGpuLock { & build-ninja\apps\ninfer-perplexity.exe C:\ninfer-fork\ninfer-3090\models\qwen3_8_27b.ninfer --text "tmp\kvx\$Name.txt" --context 32769 --stride 32768 --kv-dtype bf16 --kv-value-means off --output $o 2>&1 | Select-Object -Last 3 }
