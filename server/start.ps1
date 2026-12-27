# Start the SASH API with the same host, port and idle defaults as start.sh.
[CmdletBinding()]
param(
    [string]$ModelPath = $env:MODEL_PATH,
    [string]$ServerHost = $(if ($env:SERVER_HOST) { $env:SERVER_HOST } else { '0.0.0.0' }),
    [ValidateRange(1, 65535)][int]$Port = $(if ($env:PORT) { $env:PORT } else { 8000 }),
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$ServerArgs = @()
)
$ErrorActionPreference = 'Stop'
$settings = Join-Path $PSScriptRoot '.install-cache\windows\launch.env'
if (-not $ModelPath -and (Test-Path -LiteralPath $settings -PathType Leaf)) {
    $ModelPath = (Get-Content -Raw -Encoding UTF8 -LiteralPath $settings | ConvertFrom-Json).modelPath
}
if (-not $ModelPath) { throw 'Supply -ModelPath <checkpoint-directory>, set MODEL_PATH, or pass -ModelPath to install.ps1 once.' }
$checkpoint = (Resolve-Path -LiteralPath $ModelPath).ProviderPath
if (-not (Test-Path -LiteralPath (Join-Path $checkpoint 'config.json') -PathType Leaf)) {
    throw "No config.json in $checkpoint"
}
$index = Join-Path $checkpoint 'model.safetensors.index.json'
if (Test-Path -LiteralPath $index -PathType Leaf) {
    $weights = (Get-Content -Raw -Encoding UTF8 -LiteralPath $index | ConvertFrom-Json).weight_map
    foreach ($shard in ($weights.PSObject.Properties.Value | Sort-Object -Unique)) {
        if (-not (Test-Path -LiteralPath (Join-Path $checkpoint $shard) -PathType Leaf)) {
            throw "Incomplete checkpoint in $checkpoint. Missing $shard"
        }
    }
} elseif (-not (Get-ChildItem -LiteralPath $checkpoint -Filter '*.safetensors' -File)) {
    throw "No safetensors model weights in $checkpoint"
}
$venv = Join-Path $PSScriptRoot '.venv-windows'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venv)) {
    # Earlier native installations used .venv. A Linux venv has no Scripts/python.exe.
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $python)) { throw 'Run server/install.ps1 first.' }
$previousModelPath = $env:MODEL_PATH
. (Join-Path $PSScriptRoot 'windows-runtime.ps1')
try {
    $env:MODEL_PATH = $checkpoint
    Invoke-WithWindowsCaches {
        & $python -X utf8 -m sash.server --host $ServerHost --port $Port @ServerArgs
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
    }
} finally {
    $env:MODEL_PATH = $previousModelPath
}
