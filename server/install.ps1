# Install the native Windows x64 server with the CUDA build of PyTorch.
[CmdletBinding()]
param([string]$ModelPath = $env:MODEL_PATH)
$ErrorActionPreference = 'Stop'
if (-not [Environment]::Is64BitOperatingSystem -or $env:OS -ne 'Windows_NT') {
    throw 'This installer requires 64-bit Windows.'
}

$uv = (Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $uv) { throw 'Install uv (winget install --id astral-sh.uv), reopen PowerShell and rerun this script.' }
$checkpoint = $null
if ($ModelPath) {
    $checkpoint = (Resolve-Path -LiteralPath $ModelPath).ProviderPath
    if (-not (Test-Path -LiteralPath (Join-Path $checkpoint 'config.json') -PathType Leaf)) {
        throw "No config.json in $checkpoint"
    }
}
. (Join-Path $PSScriptRoot 'windows-runtime.ps1')
Invoke-WithWindowsCaches {
    $venv = Join-Path $PSScriptRoot '.venv-windows'
    $python = Join-Path $venv 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        if (Test-Path -LiteralPath $venv) { throw 'server/.venv-windows already exists but is not a Windows environment.' }
        & $uv venv --python 3.13 $venv
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
    }
    & $python -c "import platform,sys,sysconfig; sys.exit(0 if sys.version_info[:2] == (3,13) and platform.machine() == 'AMD64' and not sysconfig.get_config_var('Py_GIL_DISABLED') else 'Expected standard CPython 3.13 x64 in server/.venv-windows')"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }

    & $uv pip install --python $python --index-url https://download.pytorch.org/whl/cu130 'torch==2.12.0+cu130' 'torchvision==0.27.0+cu130'
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    $checkGpu = @'
import sys
import torch

if not torch.cuda.is_available():
    sys.exit("CUDA is unavailable. Check the NVIDIA Windows driver and its CUDA 13.0 support.")
major, minor = torch.cuda.get_device_capability()
print(f"Detected {torch.cuda.get_device_name()} (CUDA compute capability {major}.{minor})")
if (major, minor) < (8, 9):
    sys.exit("This FP8 inference engine requires CUDA compute capability 8.9 or later.")
'@
    $checkGpu | & $python -
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $uv pip install --python $python --editable $PSScriptRoot
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $python -X utf8 -m sash.check_install --smoke
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
if ($checkpoint) {
    $folder = [IO.Directory]::CreateDirectory((Join-Path $PSScriptRoot '.install-cache\windows')).FullName
    $settings = Join-Path $folder 'launch.env'
    $temp = Join-Path $folder ([IO.Path]::GetRandomFileName())
    try {
        [IO.File]::WriteAllText($temp, (@{modelPath=$checkpoint} | ConvertTo-Json -Compress))
        try { [IO.File]::Move($temp, $settings) }
        catch [IO.IOException] {
            if (-not [IO.File]::Exists($settings)) { throw }
            [IO.File]::Replace($temp, $settings, [NullString]::Value)
        }
    } finally { [IO.File]::Delete($temp) }
}
Write-Host 'GPU smoke test passed. Run .\start.ps1, or add -ModelPath <checkpoint-directory> to select a model.'
