# Tests which VERSION files scripts/package-release.ps1 accepts. The tag names what it deletes and writes.
#
#   pwsh tests/tools/test-package-release-version.ps1
#
# scripts/check-linux-scripts.sh makes the same checks of package-release.sh. An accepted tag gets as far as its
# missing release notes, which come before anything is written. Exits non-zero on the first failure.
$ErrorActionPreference = 'Stop'
$work = Join-Path ([IO.Path]::GetTempPath()) "ninfer-package-version-$PID"
$null = New-Item -ItemType Directory -Path (Join-Path $work 'scripts') -Force
try {
    $packager = Join-Path $work 'scripts/package-release.ps1'
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../../scripts/package-release.ps1') -Destination $packager
    function Assert-Version([string]$Content, [string]$Message) {
        [IO.File]::WriteAllText((Join-Path $work 'VERSION'), $Content)
        $failure = ''
        try { & $packager } catch { $failure = "$_" }
        if (-not $failure.Contains($Message)) {
            throw "FAIL: VERSION $($Content | ConvertTo-Json) gave '$failure', wanted '$Message'"
        }
    }
    foreach ($good in "9.9.9-test`n", "9.9.9-test`r`n", '9.9.9-test') { Assert-Version $good 'write the release notes for 9.9.9-test' }
    foreach ($bad in "9.9.9-test`n`n", "9.9.9 -test`n", " 9.9.9`n", "9.9.9`n-test`n", "../9.9.9`n", "9.9.9-x\..\y`n", "9.9.9-`n") {
        Assert-Version $bad 'is not a release tag'
    }
    Assert-Version '' 'is empty'
    'PASS: package-release.ps1 takes only a release tag'
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}
