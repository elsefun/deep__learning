param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RunnerArgs
)

$ErrorActionPreference = "Stop"
$engine = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $env:PYTHONUTF8) { $env:PYTHONUTF8 = "1" }
if (-not $env:PYTHONIOENCODING) { $env:PYTHONIOENCODING = "utf-8" }
try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false) } catch { }

if (-not $env:REMOTE_HIVE_BIN) { $env:REMOTE_HIVE_BIN = "/app/hive/bin/hive" }
if (-not $env:PIPELINE_EXECUTOR) { $env:PIPELINE_EXECUTOR = "ssh" }

$python = $env:PYTHON_BIN
if (-not $python) {
    $candidate = Join-Path $engine "..\..\..\..\venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $candidate) {
        $python = (Resolve-Path -LiteralPath $candidate).Path
    } else {
        $python = "python"
    }
}

$runner = Join-Path $engine "toolbox\pipeline_runner.py"
& $python $runner --root $engine --executor ssh @RunnerArgs
exit $LASTEXITCODE
