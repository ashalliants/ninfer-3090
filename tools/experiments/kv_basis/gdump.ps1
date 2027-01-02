Set-Location C:\ninfer-fork\ninfer-3090\.claude\worktrees\humble-humming-deer
. tools/gpu-lock.ps1
New-Item -ItemType Directory -Force tmp\kvx\dump-g | Out-Null; $env:NINFER_KV_DUMP="$PWD\tmp\kvx\dump-g"
Invoke-WithGpuLock { & build-ninja\apps\ninfer-perplexity.exe C:\ninfer-fork\ninfer-3090\models\glimmer15-vision.ninfer --text tmp\kvx\gcal.txt --context 4096 --stride 4095 --kv-dtype bf16 --output tmp\kvx\out-g 2>&1 | Select-Object -Last 3 }
Get-ChildItem tmp\kvx\dump-g\?0.bf16 | Select-Object Name,Length
