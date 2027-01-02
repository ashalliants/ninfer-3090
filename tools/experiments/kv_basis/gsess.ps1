# sess.ps1 -Ids "0 1 2 3" -Arms "today:rk4v4 old:rk4v4:old.basis"  -> one 32K chunk per session; reference, then arms, then the reference is deleted.
param([string]$Ids,[string]$Arms,[int]$Ctx=32768,[int]$Chunks=1,[string]$Pre="gsess",[switch]$Keep)
Set-Location C:\ninfer-fork\ninfer-3090\.claude\worktrees\humble-humming-deer
. tools/gpu-lock.ps1
$kx="$PWD\tmp\kvx"; $pexe='build-ninja\apps\ninfer-perplexity.exe'; $mdl='C:\ninfer-fork\ninfer-3090\models\glimmer15-vision.ninfer'
foreach($i in $Ids -split ' '){ Invoke-WithGpuLock {
  $ref="$kx\r$Pre$i.kld"; Remove-Item Env:NINFER_KV_SIM -ErrorAction SilentlyContinue
  if(-not (Test-Path $ref)){ $o="$kx\out-r$Pre$i"; if(Test-Path $o){Remove-Item -Recurse $o}
    & $pexe $mdl --text "$kx\$Pre$i.txt" --context $Ctx --chunks $Chunks --decode-window 8 --kv-dtype bf16 --kv-value-means off --kld-write $ref --output $o 2>&1 | Select-String error }
  foreach($a in $Arms -split ' '){ $n,$kv,$f=$a -split ':'; $out="$kx\out-$Pre$i-$n"; if(Test-Path $out){ Remove-Item -Recurse $out }
    if($f){ $env:NINFER_KV_SIM="$kx\$f"; $mm='off' } else { Remove-Item Env:NINFER_KV_SIM -ErrorAction SilentlyContinue; $mm='auto' }
    $t=Get-Date; $r=& $pexe $mdl --kld-base $ref --chunks $Chunks --decode-window 8 --kv-dtype $kv --kv-value-means $mm --output $out 2>&1
    "$Pre$i $n $([int]((Get-Date)-$t).TotalSeconds)s " + (($r | Select-String 'kld.*mean|ppl|error' | Select-Object -Last 3 | ForEach-Object { "$_".Trim() }) -join ' | ') }
  if(-not $Keep){ Remove-Item $ref } } }
