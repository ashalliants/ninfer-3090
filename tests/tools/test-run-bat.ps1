# Tests what scripts/run.bat hands to ninfer-serve, with a stand-in server that records its arguments.
# Windows only: cmd.exe parses the launcher.
#
#   pwsh tests/tools/test-run-bat.ps1
#
# scripts/check-linux-scripts.sh makes the same checks of run.sh. Exits non-zero on the first failure.
[CmdletBinding()]
param([string]$Launcher = (Join-Path $PSScriptRoot '..\..\scripts\run.bat'))
$ErrorActionPreference = 'Stop'

$work = Join-Path ([IO.Path]::GetTempPath()) "ninfer-run-bat-$PID"
New-Item -ItemType Directory -Path (Join-Path $work 'archive\models') -Force | Out-Null
try {
    # The release layout: the launcher, its profiles and the server side by side.
    $archive = Join-Path $work 'archive'
    Copy-Item -LiteralPath $Launcher -Destination $archive
    Copy-Item -LiteralPath (Join-Path (Split-Path $Launcher) 'profiles') -Destination $archive -Recurse
    Set-Content -LiteralPath (Join-Path $archive 'models\qwen3_8_27b.ninfer') -Value ''
    $recorded = Join-Path $work 'args.txt'
    # An executable, not a script: a script would have cmd parse the arguments a second time. Windows
    # PowerShell builds it, because Add-Type in PowerShell 7 cannot write one.
    $source = Join-Path $work 'server.cs'
    Set-Content -LiteralPath $source -Value @'
class Server { static void Main(string[] args) {
    System.IO.File.WriteAllLines(System.Environment.GetEnvironmentVariable("NINFER_TEST_ARGS"), args); } }
'@
    & powershell.exe -NoProfile -Command "Add-Type -Path '$source' -OutputType ConsoleApplication -OutputAssembly '$archive\ninfer-serve.exe'"
    if ($LASTEXITCODE -ne 0) { throw 'could not build the stand-in server' }

    # Runs `run.bat qwen38-27b int8` with only these NINFER_ variables set.
    function Invoke-Launcher([hashtable]$Variables) {
        Remove-Item -LiteralPath $recorded -ErrorAction Ignore
        $start = [Diagnostics.ProcessStartInfo]::new('cmd.exe', '/d /c .\run.bat qwen38-27b int8')
        $start.WorkingDirectory = $archive
        $start.RedirectStandardError = $true
        $start.RedirectStandardOutput = $true
        foreach ($name in @($start.Environment.Keys | Where-Object { $_ -like 'NINFER_*' })) { $null = $start.Environment.Remove($name) }
        $start.Environment['NINFER_TEST_ARGS'] = $recorded
        $start.Environment['NINFER_GRAFTS'] = 'off'
        foreach ($name in $Variables.Keys) { $start.Environment[$name] = $Variables[$name] }
        $process = [Diagnostics.Process]::Start($start)
        $output = $process.StandardOutput.ReadToEndAsync()
        $errors = $process.StandardError.ReadToEnd()
        $process.WaitForExit()
        [pscustomobject]@{
            Status = $process.ExitCode
            Errors = $errors
            Output = $output.Result
            Args   = @(if (Test-Path -LiteralPath $recorded) { Get-Content -LiteralPath $recorded })
        }
    }
    function Assert-Same($Actual, $Expected, [string]$What) {
        $a = @($Actual) -join "`n"
        $e = @($Expected) -join "`n"
        if ($a -cne $e) { throw "FAIL: $What`n--- expected`n$e`n--- actual`n$a" }
    }
    function Assert-Refused($Run, [int]$Status, [string]$Message, [string]$What) {
        if ($Run.Status -ne $Status -or -not $Run.Errors.Contains($Message) -or $Run.Args.Count -ne 0) {
            throw "FAIL: $What`nexit $($Run.Status), server started: $($Run.Args.Count -ne 0)`n$($Run.Errors)"
        }
    }

    $list = Join-Path $archive 'profiles\launcher-flags.txt'
    $entries = @(Get-Content -LiteralPath $list | Where-Object { $_ -and -not $_.StartsWith('#') })
    if ($entries.Count -lt 50) { throw "only $($entries.Count) entries read from $list" }

    $plain = Invoke-Launcher @{}
    if ($plain.Status -ne 0) { throw "FAIL: the int8 profile did not start (exit $($plain.Status))`n$($plain.Output)`n$($plain.Errors)" }

    # Every listed flag reaches the server when its variable is set, after the profile's own arguments.
    $variables = @{}
    $expected = @($plain.Args)
    foreach ($entry in $entries) {
        $kind, $flag = $entry -split ' '
        # 0 is the one row count a load-time embedding transcode (also switched on here) allows.
        $value = if ($kind -eq 'switch') { 'on' } elseif ($flag -eq 'hot-embedding-rows') { '0' } else { "x-$flag" }
        $variables['NINFER_' + $flag.ToUpperInvariant().Replace('-', '_')] = $value
        $expected += "--$flag"
        if ($kind -eq 'value') { $expected += $value }
    }
    Assert-Same (Invoke-Launcher $variables).Args $expected 'every listed flag is passed'

    # cmd's special characters arrive as written.
    $literal = 'a%PATH%b & c | d) ^e'
    Assert-Same (Invoke-Launcher @{ NINFER_MODEL_ID = $literal }).Args (@($plain.Args) + '--model-id' + $literal) 'a value is passed literally'
    Assert-Same (Invoke-Launcher @{ NINFER_CORS = 'off' }).Args $plain.Args 'a switch set to off passes nothing'

    Assert-Refused (Invoke-Launcher @{ NINFER_CORS = 'yes' }) 2 'NINFER_CORS must be on or off' 'a switch takes on or off'
    Assert-Refused (Invoke-Launcher @{ NINFER_MODEL_ID = 'a"b' }) 2 'NINFER_MODEL_ID must not contain a double quote' 'a quote is refused'
    Remove-Item -LiteralPath $list
    Assert-Refused (Invoke-Launcher @{}) 1 'Missing launcher flag list' 'a missing flag list stops the launch'
    "PASS: $($entries.Count) flags"
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}
