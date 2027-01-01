# Tests what scripts/run.bat hands to ninfer-serve, with a stand-in server that records its arguments.
# Windows only: cmd.exe parses the launcher.
#
#   pwsh tests/tools/test-run-bat.ps1
#
# scripts/check-linux-scripts.sh makes the same checks of run.sh; tests/test_serving_profile.cpp pins the settings
# themselves. Exits non-zero on the first failure.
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
    # An executable, not a script: a script would have cmd parse the arguments a second time. Windows
    # PowerShell builds it, because Add-Type in PowerShell 7 cannot write one. It records each start (its
    # arguments, then an empty line), and fails like the engine does when NINFER_TEST_FAILURE says so or the
    # host cache is larger than NINFER_TEST_FITS MiB.
    $source = Join-Path $work 'server.cs'
    Set-Content -LiteralPath $source -Value @'
using System;
class Server { static int Main(string[] args) {
    System.IO.File.AppendAllText(Environment.GetEnvironmentVariable("NINFER_TEST_ARGS"), string.Join("\n", args) + "\n\n");
    string failure = Environment.GetEnvironmentVariable("NINFER_TEST_FAILURE");
    string fits = Environment.GetEnvironmentVariable("NINFER_TEST_FITS");
    int at = Array.IndexOf(args, "--host-context-mib");
    if (failure == null && fits != null && (at < 0 ? 8192 : int.Parse(args[at + 1])) > int.Parse(fits)) {
        failure = "cudaMallocHost failed to pin";
    }
    if (failure != null) { Console.WriteLine("FATAL server failed during startup | " + failure); return 1; }
    if (Array.IndexOf(args, "--print-settings") >= 0) { Console.WriteLine("{\"settings\": 1}"); }
    return 0; } }
'@
    & powershell.exe -NoProfile -Command "Add-Type -Path '$source' -OutputType ConsoleApplication -OutputAssembly '$archive\ninfer-serve.exe'"
    if ($LASTEXITCODE -ne 0) { throw 'could not build the stand-in server' }

    # Starts run.bat with only these NINFER_ variables set, in a temp folder of its own so that runs can overlap.
    $script:runs = 0
    function Start-Launcher([hashtable]$Variables, [string]$Model = 'qwen38-27b') {
        $temp = Join-Path $work "run-$(($script:runs++))"
        $null = New-Item -ItemType Directory -Path $temp
        $recorded = Join-Path $temp 'args.txt'
        $start = [Diagnostics.ProcessStartInfo]::new('cmd.exe', "/d /c .\run.bat $Model")
        $start.WorkingDirectory = $archive
        $start.RedirectStandardError = $true
        $start.RedirectStandardOutput = $true
        foreach ($name in @($start.Environment.Keys | Where-Object { $_ -like 'NINFER_*' })) { $null = $start.Environment.Remove($name) }
        $start.Environment['NINFER_TEST_ARGS'] = $recorded
        $start.Environment['NINFER_GRAFTS'] = 'off'
        $start.Environment['TEMP'] = $temp
        foreach ($name in $Variables.Keys) { $start.Environment[$name] = $Variables[$name] }
        $process = [Diagnostics.Process]::Start($start)
        [pscustomobject]@{ Process = $process; Recorded = $recorded
            Output = $process.StandardOutput.ReadToEndAsync(); Errors = $process.StandardError.ReadToEndAsync() }
    }
    # Waits for it. Args is the last server start's; Starts holds every one.
    function Receive-Launcher($Run) {
        $Run.Process.WaitForExit()
        $recorded = $Run.Recorded
        $starts = @(if (Test-Path -LiteralPath $recorded) { (Get-Content -LiteralPath $recorded -Raw).TrimEnd("`n") -split "`n`n" })
        [pscustomobject]@{
            Status = $Run.Process.ExitCode
            Errors = $Run.Errors.Result
            Output = $Run.Output.Result
            Starts = $starts
            Args   = @(if ($starts.Count) { $starts[-1] -split "`n" })
        }
    }
    function Invoke-Launcher([hashtable]$Variables, [string]$Model = 'qwen38-27b') { Receive-Launcher (Start-Launcher $Variables $Model) }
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

    # The settings are the server's (tests/test_serving_profile.cpp): with nothing set, the launcher adds none.
    $file = Join-Path $archive 'models\qwen3_8_27b.ninfer'
    $plain = Invoke-Launcher @{}
    if ($plain.Status -ne 0) { throw "FAIL: the 27B did not start (exit $($plain.Status))`n$($plain.Output)`n$($plain.Errors)" }
    $address = '--host', '127.0.0.1', '--port', '8080'
    Assert-Same $plain.Args (@($file) + $address + '--profile' + 'tuned' + '--open-chat') 'the defaults are the server''s'
    foreach ($set in 'int8', 'c8') {
        Assert-Same (Invoke-Launcher @{} "qwen38-27b $set").Args (@($file) + $address + '--profile' + 'none' + '--config' +
            (Join-Path $archive "profiles\qwen38-27b-$set.json") + '--open-chat') "the $set set is its file"
    }

    Assert-Same (Invoke-Launcher @{ NINFER_OPEN_CHAT = 'off' }).Args $plain.Args[0..6] 'the chat page is not opened when turned off'
    if (-not (Invoke-Launcher @{ NINFER_HOST = '0.0.0.0'; NINFER_API_KEY = 'a b/c' }).Output.Contains('Chat: http://127.0.0.1:8080/chat#key=a%20b%2Fc')) {
        throw 'FAIL: no chat link that carries the key'
    }
    foreach ($pair in @('::1', '[::1]'), @('[::1]', '[::1]'), @('::', '127.0.0.1'), @('192.168.1.20', '192.168.1.20')) {
        $output = (Invoke-Launcher @{ NINFER_HOST = $pair[0] }).Output
        if (-not $output.Contains("Chat: http://$($pair[1]):8080/chat") -or -not $output.Contains("Dashboard: http://$($pair[1]):8080/dashboard")) {
            throw "FAIL: links that do not open for host $($pair[0])`n$output"
        }
    }

    # Every listed option reaches the server when its variable is set.
    $variables = @{}
    $expected = @($plain.Args)
    foreach ($entry in $entries) {
        $kind, $flag = $entry -split ' '
        $value = if ($kind -in 'switch', 'setting', 'prefer-switch') { 'on' } else { "x-$flag" }
        $variables['NINFER_' + $flag.ToUpperInvariant().Replace('-', '_')] = $value
        $expected += switch ($kind) {
            'prefer' { '--prefer', "$flag=$value" }
            'prefer-switch' { '--prefer', $flag }
            { $_ -in 'value', 'preset' } { "--$flag", $value }
            default { "--$flag" }
        }
    }
    $volume = Join-Path $work 'table.ngram'
    Set-Content -LiteralPath $volume -Value ''
    $variables['NINFER_NGRAM_VOLUME'] = $volume
    $expected = $expected -creplace '^x-ngram-volume$', $volume.Replace('$', '$$')
    Assert-Same (Invoke-Launcher $variables).Args $expected 'every listed option is passed'

    # Options with launcher logic of their own, and the kinds that can turn a tuned setting off.
    $cases = @(
        @(@{ NINFER_CONTEXT = '65536'; NINFER_CONCURRENCY = '4' }, @('--max-context', '65536', '--max-concurrency', '4')),
        @(@{ NINFER_NGRAM = 'on' }, @('--ngram-draft-tokens', '15')),
        @(@{ NINFER_NGRAM = 'off' }, @('--no-ngram-draft-tokens')),
        @(@{ NINFER_FALLBACK = 'off' }, @('--no-fit-context')),
        @(@{ NINFER_FALLBACK = 'on' }, @()),
        @(@{ NINFER_PREFIX_CACHE = 'off'; NINFER_CONTEXT_STORE = 'C:\s' }, @('--host-context-mib', '0')),
        @(@{ NINFER_SPEC = 'none'; NINFER_DRAFT_TOKENS = '5' }, @('--prefer', 'spec=none')),
        @(@{ NINFER_MODEL_SUSPEND = 'off' }, @()),
        @(@{ NINFER_VISION = 'off' }, @('--no-vision')),
        @(@{ NINFER_VISION = 'ON' }, @('--vision')),
        @(@{ NINFER_MIN_P = 'default' }, @('--no-min-p')),
        @(@{ NINFER_CORS = 'off' }, @()),
        @(@{ NINFER_GRAFTS = 'on'; NINFER_GRAFT = 'v=C:\a & b (1)\v.gguf'; NINFER_DEFAULT_GRAFT = 'v' },
            @('--graft', 'v=C:\a & b (1)\v.gguf', '--default-graft', 'v')),
        @(@{ NINFER_GRAFT = 'v=C:\v.gguf'; NINFER_DEFAULT_GRAFT = 'v' }, @()),
        @(@{ NINFER_LORA = 'pi=C:\l (x86)\pi, 1'; NINFER_DEFAULT_LORA = 'pi' },
            @('--lora', 'pi=C:\l (x86)\pi, 1', '--default-lora', 'pi')),
        @(@{ NINFER_ALLOWED_HOST = 'a.lan,b.example c' },
            @('--allowed-host', 'a.lan', '--allowed-host', 'b.example', '--allowed-host', 'c')),
        # cmd's special characters arrive as written, whatever is added after them.
        @(@{ NINFER_CHAT_TEMPLATE = 'a%PATH%b & c | d) ^e !f!'; NINFER_CORS = 'on'; NINFER_LORA = 'x=C:\a&b' },
            @('--chat-template', 'a%PATH%b & c | d) ^e !f!', '--cors', '--lora', 'x=C:\a&b')))
    $started = @($cases | ForEach-Object { Start-Launcher $_[0] })
    foreach ($i in 0..($cases.Count - 1)) {
        $case = $cases[$i]
        Assert-Same (Receive-Launcher $started[$i]).Args (@($plain.Args) + $case[1]) ($case[0] | ConvertTo-Json -Compress)
    }

    # Each model finds its own file; Flash-Next and Glimmer prefer the fuller builds.
    foreach ($pair in @('qwen38-27b-qad', 'qwen3_8_27b_nvfp4_qad'), @('qwen36-35b-a3b', 'qwen3_6_35b_a3b'), @('glimmer15', 'glimmer15'), @('glimmer15', 'glimmer15-vision'),
        @('nemochonk', 'nemochonk-mxfp4'), @('qwen38-flash-next-iq3', 'qwen4exp-ud-iq3xxs-mtp-vision'), @('qwen38-flash-next', 'qwen4exp-iq2xs'),
        @('qwen38-flash-next', 'qwen4exp-iq2xs-mtp'), @('qwen38-flash-next', 'qwen4exp-iq2xs-mtp-vision')) {
        $path = Join-Path $archive "models\$($pair[1]).ninfer"
        Set-Content -LiteralPath $path -Value ''
        Assert-Same (Invoke-Launcher @{} $pair[0]).Args (@($path) + $plain.Args[1..7]) "$($pair[0]) serves $($pair[1])"
    }
    Assert-Refused (Invoke-Launcher @{} 'glimmer15-uncensored') 1 'Missing the uncensoring adapter' 'the adapter is required'
    $adapter = Join-Path $archive 'models\glimmer15-uncensored-lora'
    New-Item -ItemType Directory -Path $adapter | Out-Null
    'adapter_config.json', 'adapter_model.safetensors' | ForEach-Object { Set-Content -LiteralPath (Join-Path $adapter $_) -Value '' }
    Assert-Same (Invoke-Launcher @{} 'glimmer15-uncensored').Args (@(Join-Path $archive 'models\glimmer15-vision.ninfer') + $plain.Args[1..7] +
        '--lora' + "uncensored=$adapter" + '--default-lora' + 'uncensored') 'the uncensored model applies its adapter'

    # The settings come out alone, so they can be saved to a file.
    $printed = Invoke-Launcher @{ NINFER_PRINT_SETTINGS = 'on'; NINFER_GRAFTS = 'on' }
    if ($printed.Output.Trim() -cne '{"settings": 1}' -or $printed.Args[-1] -cne '--print-settings') { throw "FAIL: print settings`n$($printed.Output)" }

    # A failed host pin retries with half the cache, unless the size or the failure is the caller's to handle.
    function Assert-Starts($Started, [string[]]$Sizes, [int]$Status, [string]$What) {
        $run = Receive-Launcher $Started
        $sizes = @($run.Starts | ForEach-Object { if ($_ -match '--host-context-mib\n(\d+)') { $Matches[1] } else { 'tuned' } })
        Assert-Same $sizes $Sizes $What
        if ($run.Status -ne $Status) { throw "FAIL: $What`nexit $($run.Status)`n$($run.Output)" }
        $run.Output
    }
    $retries = @(
        @(@{ NINFER_TEST_FITS = '2048' }, @('tuned', '4096', '2048'), 0, 'the host cache halves until it pins'),
        @(@{ NINFER_TEST_FITS = '-1' }, @('tuned', '4096', '2048', '0'), 1, 'the host cache stops at none'),
        @(@{ NINFER_TEST_FITS = '0'; NINFER_HOST_CONTEXT_MIB = '4096' }, @('4096'), 1, 'a chosen size is not second-guessed'),
        @(@{ NINFER_TEST_FITS = '0'; NINFER_FALLBACK = 'off' }, @('tuned'), 1, 'NINFER_FALLBACK=off does not retry'),
        @(@{ NINFER_TEST_FITS = '0'; NINFER_AUTO_HOST_CACHE = 'on' }, @('tuned'), 1, 'an automatic size does not retry'),
        @(@{ NINFER_TEST_FAILURE = 'artifact is corrupt' }, @('tuned'), 1, 'other failures do not retry'))
    $started = @($retries | ForEach-Object { Start-Launcher $_[0] })
    foreach ($i in 0..($retries.Count - 1)) { $null = Assert-Starts $started[$i] $retries[$i][1] $retries[$i][2] $retries[$i][3] }
    foreach ($advice in @('not enough free GPU memory to start', 'Close other programs that use the GPU'),
        @('minimum Engine runtime reservation requires 1 bytes', 'Close other programs that use the GPU'),
        @('requested Engine runtime reservation requires 1 bytes', 'does not fit the free GPU memory')) {
        $output = Assert-Starts (Start-Launcher @{ NINFER_TEST_FAILURE = $advice[0] }) @('tuned') 1 $advice[0]
        if (-not $output.Contains($advice[1])) { throw "FAIL: no advice for '$($advice[0])'`n$output" }
    }

    $refusals = @(
        @(@{ NINFER_CORS = 'yes' }, 'qwen38-27b', 2, 'NINFER_CORS must be on or off', 'a switch takes on or off'),
        @(@{ NINFER_NGRAM = 'yes' }, 'qwen38-27b', 2, 'NINFER_NGRAM must be on or off', 'NINFER_NGRAM takes on or off'),
        @(@{ NINFER_MODEL_ID = 'a"b' }, 'qwen38-27b', 2, 'NINFER_MODEL_ID must not contain a double quote', 'a quote is refused'),
        @(@{ NINFER_ALLOWED_HOST = '*' }, 'qwen38-27b', 1, 'not wildcards', 'a wildcard host is refused'),
        @(@{ NINFER_NGRAM_VOLUME = 'C:\nope.ngram' }, 'qwen38-27b', 2, 'must name an .ngram file', 'a missing n-gram table is refused'),
        @(@{ NINFER_MODEL_DIR = 'C:\nope (1)' }, 'qwen38-27b', 1, 'C:\nope (1)\qwen3_8_27b.ninfer', 'a named folder is not second-guessed'),
        @(@{}, 'qwen3_8', 2, 'Unknown model: qwen3_8', 'an unknown model is refused'),
        @(@{}, 'glimmer15 int8', 2, 'has no profile int8', 'an unknown profile is refused'),
        @(@{}, 'qwen4-35b-a3b', 2, 'run-v100.sh', 'the V100 model is refused'))
    $started = @($refusals | ForEach-Object { Start-Launcher $_[0] $_[1] })
    foreach ($i in 0..($refusals.Count - 1)) { Assert-Refused (Receive-Launcher $started[$i]) $refusals[$i][2] $refusals[$i][3] $refusals[$i][4] }
    Remove-Item -LiteralPath $list
    Assert-Refused (Invoke-Launcher @{}) 1 'Missing launcher flag list' 'a missing flag list stops the launch'
    "PASS: $($entries.Count) options"
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}
