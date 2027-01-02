Set-Location C:\ninfer-fork\ninfer-3090\.claude\worktrees\humble-humming-deer
. tools/gpu-lock.ps1
$kx="$PWD\tmp\kvx"; $pexe='build-ninja\apps\ninfer-perplexity.exe'; $mdl='C:\ninfer-fork\ninfer-3090\models\qwen3_8_27b.ninfer'
Invoke-WithGpuLock {
  $env:NINFER_KV_BASIS="$kx\h4.basis"; $out="$kx\out-ref-basis4"; if(Test-Path $out){ Remove-Item -Recurse $out }
  & $pexe $mdl --kld-base "$kx\ref.kld" --chunks 8 --decode-window 8 --kv-dtype rk4v4 --kv-value-means off --output $out 2>&1 | Select-String 'kld|top-1|ppl|error' | Select-Object -Last 6
}
