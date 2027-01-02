param([string]$Spec='none',[string]$Tests='-p 8192 -n 256',[string]$Extra='',[string]$Order='A B B A')
Set-Location C:\ninfer-fork\ninfer-3090\.claude\worktrees\humble-humming-deer
. tools/gpu-lock.ps1
$mdl='C:\ninfer-fork\ninfer-3090\models\qwen3_8_27b.ninfer'
Invoke-WithGpuLock {
  foreach($arm in $Order -split ' '){
    if($arm -eq 'B'){ $env:NINFER_KV_BASIS="$PWD\tmp\kvx\h4.basis" } else { Remove-Item Env:NINFER_KV_BASIS -ErrorAction SilentlyContinue }
    $argv=@('--weights',$mdl,'--kv-dtype','rk4v4','--spec',$Spec,'-r','3','-o','csv')+($Tests -split ' ')+@($Extra -split ' ' | Where-Object {$_})
    "== $arm $Spec $Tests $Extra"; & build-ninja\bench\ninfer_bench.exe @argv 2>&1 | Select-Object -Last 4
  }
}
