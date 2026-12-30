# Tests how scripts/download-model.bat fetches a private graft: the Hugging Face token goes to curl on its input,
# never on a command line, where any program on the machine can read it.
# Windows only: cmd.exe parses the downloader.
#
#   pwsh tests/tools/test-download-model-bat.ps1
#
# Runs the script's own :graft_fetch and what follows it, with a stand-in curl.exe that records what it is given.
# scripts/check-linux-scripts.sh makes the same check of download-model.sh. Exits non-zero on the first failure.
[CmdletBinding()]
param([string]$Downloader = (Join-Path $PSScriptRoot '..\..\scripts\download-model.bat'))
$ErrorActionPreference = 'Stop'

$work = Join-Path ([IO.Path]::GetTempPath()) "ninfer-download-bat-$PID"
New-Item -ItemType Directory -Path $work -Force | Out-Null
try {
    $source = Join-Path $work 'curl.cs'
    Set-Content -LiteralPath $source -Value @'
using System;
using System.IO;
class Curl { static int Main(string[] args) {
    File.WriteAllText("curl-args.txt", string.Join("\n", args));
    File.WriteAllText("curl-input.txt", Array.IndexOf(args, "@-") < 0 ? "" : Console.In.ReadToEnd());
    if (Environment.GetEnvironmentVariable("CURL_FAILS") != null) { return 22; }
    File.WriteAllText(args[Array.IndexOf(args, "--output") + 1], "graft");
    return 0; } }
'@
    # Windows PowerShell builds it: Add-Type in PowerShell 7 cannot write a program.
    & powershell.exe -NoProfile -Command "Add-Type -Path '$source' -OutputType ConsoleApplication -OutputAssembly '$work\curl.exe'"
    if ($LASTEXITCODE -ne 0) { throw 'could not build the stand-in curl' }

    $text = (Get-Content -LiteralPath $Downloader -Raw) -replace "`r`n", "`n"
    $at = $text.IndexOf("`n:graft_fetch`n")
    if ($at -lt 0) { throw 'download-model.bat has no :graft_fetch' }
    $good = (Get-FileHash -InputStream ([IO.MemoryStream]::new([Text.Encoding]::ASCII.GetBytes('graft'))) -Algorithm SHA256).Hash
    $head = "@echo off`nsetlocal EnableDelayedExpansion`nset `"G_DIR=%CD%`"`nset `"G_REPO=owner/repo`"`nset `"G_REV=main`"`n" +
        "set `"G_STOP=`"`ncall :graft_fetch graft.bin %1`necho STOP=!G_STOP!`nexit /b 0"
    [IO.File]::WriteAllText((Join-Path $work 'fetch.bat'), ($head + $text.Substring($at)).Replace("`n", "`r`n"))

    $token = 'hf_test&token^1'
    function Invoke-Fetch([string]$Hash, [switch]$Fails) {
        $env:G_TOKEN = $token
        $env:CURL_FAILS = if ($Fails) { '1' } else { $null }
        $path = $env:PATH
        $env:PATH = "$work;$path"
        Push-Location $work
        try { (& cmd.exe /d /c ".\fetch.bat $Hash" 2>&1 | Out-String) }
        finally { Pop-Location; $env:PATH = $path; $env:G_TOKEN = $null; $env:CURL_FAILS = $null }
    }
    function Assert-That([bool]$Condition, [string]$What) { if (-not $Condition) { throw "FAIL: $What" } }

    $output = Invoke-Fetch $good
    $arguments = Get-Content -LiteralPath (Join-Path $work 'curl-args.txt') -Raw
    $given = Get-Content -LiteralPath (Join-Path $work 'curl-input.txt') -Raw
    Assert-That ($output -match '(?m)^STOP=\s*$') "a good download was refused:`n$output"
    Assert-That ($arguments -notmatch 'hf_test|Bearer') "the token is on curl's command line:`n$arguments"
    Assert-That ($arguments -match '(?m)^@-$') 'curl was not told to read the header from its input'
    Assert-That ($given.Trim() -ceq "Authorization: Bearer $token") "curl was given another header: $given"
    Assert-That ((Invoke-Fetch $good -Fails) -match '(?m)^STOP=1') 'a refused download did not stop the fetch'
    Assert-That ((Invoke-Fetch ('0' * 64)) -match '(?m)^STOP=1') 'a damaged download did not stop the fetch'
    'PASS: the token reaches curl on its input only'
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}
