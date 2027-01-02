# kld.ps1 "name:kvdtype:simfile ..."; the first run writes the BF16 reference if it is missing.
param([string]$Arms,[string]$Base="ref",[string]$Text="kld.txt",[int]$Ctx=4096,[int]$Chunks=8,[int]$Win=8,[string]$Model="qwen3_8_27b.ninfer")
Set-Location C:\ninfer-fork\ninfer-3090\.claude\worktrees\humble-humming-deer
. tools/gpu-lock.ps1
$kx="$PWD\tmp\kvx"; $pexe='build-ninja\apps\ninfer-perplexity.exe'; $mdl="C:\ninfer-fork\ninfer-3090\models\$Model"
Invoke-WithGpuLock {
  if(-not (Test-Path "$kx\$Base.kld")){
    if(Test-Path "$kx\out-$Base"){ Remove-Item -Recurse "$kx\out-$Base" }
    Remove-Item Env:NINFER_KV_SIM -ErrorAction SilentlyContinue
    & $pexe $mdl --text "$kx\$Text" --context $Ctx --chunks $Chunks --decode-window $Win --kv-dtype bf16 --kv-value-means off --kld-write "$kx\$Base.kld" --output "$kx\out-$Base" 2>&1 | Select-Object -Last 3
  }
  foreach($a in $Arms -split ' '){
    $n,$kv,$f=$a -split ':'; $out="$kx\out-$Base-$n"; if(Test-Path $out){ Remove-Item -Recurse $out }
    if($f){ $env:NINFER_KV_SIM="$kx\$f"; $mm='off' } else { Remove-Item Env:NINFER_KV_SIM -ErrorAction SilentlyContinue; $mm='auto' }
    $t=Get-Date; $r=& $pexe $mdl --kld-base "$kx\$Base.kld" --chunks $Chunks --decode-window $Win --kv-dtype $kv --kv-value-means $mm --output $out 2>&1
    "$n  $([int]((Get-Date)-$t).TotalSeconds)s  " + (($r | Select-String 'kld|top-1|ppl' | Select-Object -Last 5 | ForEach-Object { "$_".Trim() }) -join ' | ')
  }
}
