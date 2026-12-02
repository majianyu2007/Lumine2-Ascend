# 客户端安装：对应根 README「快速开始 › 3. 安装 Client 并运行游戏测试」；在 Windows PowerShell 执行。
# Client installation: root README "Quick Start › 3. Install Client and Run a Game Test"; run in Windows PowerShell.
# 流程：准备 Python 环境 → 安装客户端 → 检查启动入口。
# Steps: prepare Python → install Client → check the entry point.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'Run client/install.ps1 in Windows PowerShell.' }

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed (exit $LASTEXITCODE). Fix the error above and rerun install.ps1." }
}

# 数据目录跟随项目；只修改本次安装进程，退出时恢复。
# Keep data beside the project; restore process settings on exit.
$cache = Join-Path $PSScriptRoot '.install-cache'
$storage = @{
    UV_PYTHON_INSTALL_DIR = (Join-Path $cache 'python')
    UV_CACHE_DIR = (Join-Path $cache 'uv-cache')
    PIP_CACHE_DIR = (Join-Path $cache 'pip')
    TEMP = (Join-Path $cache 'tmp')
    TMP = (Join-Path $cache 'tmp')
}
$previousStorage = @{}
foreach ($name in $storage.Keys) {
    $previousStorage[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
$previousManagedPython = $env:UV_MANAGED_PYTHON
try {
    foreach ($name in $storage.Keys) {
        New-Item -ItemType Directory -Force -Path $storage[$name] | Out-Null
        [Environment]::SetEnvironmentVariable($name, $storage[$name], 'Process')
    }
    $env:UV_MANAGED_PYTHON = '1'
    $clientPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    # 1/3 · 准备 Python 环境 / Prepare Python
    # 使用 uv 自动准备 Python 3.13；复用已有的有效 Windows 环境，不与 WSL2 共用。
    # Use uv to prepare Python 3.13, or reuse a valid Windows environment; never share it with WSL2.
    Write-Host '[1/3] 准备 Python 环境 / Preparing a Windows Python environment'
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.venv'))) {
        $uvCommand = Get-Command uv -ErrorAction SilentlyContinue
        if ($uvCommand) {
            $uv = $uvCommand.Source
        } else {
            # 将引导工具放在本地缓存中，不修改用户的 PATH 设置。
            # Keep bootstrap tools in a local cache without modifying the user's PATH.
            $cache = Join-Path $PSScriptRoot '.install-cache'
            New-Item -ItemType Directory -Force -Path $cache | Out-Null
            $installer = Join-Path $cache 'install-uv.ps1'
            Invoke-WebRequest 'https://astral.sh/uv/install.ps1' -UseBasicParsing -OutFile $installer
            $oldInstallDir = $env:UV_INSTALL_DIR
            $oldNoModifyPath = $env:UV_NO_MODIFY_PATH
            try {
                $env:UV_INSTALL_DIR = Join-Path $cache 'uv'
                $env:UV_NO_MODIFY_PATH = '1'
                Invoke-Checked powershell.exe @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $installer)
                $uv = Join-Path $env:UV_INSTALL_DIR 'uv.exe'
            } finally {
                $env:UV_INSTALL_DIR = $oldInstallDir
                $env:UV_NO_MODIFY_PATH = $oldNoModifyPath
            }
        }
        Invoke-Checked $uv @('venv', '--python', '3.13', '--seed', (Join-Path $PSScriptRoot '.venv'))
    }
    if (-not (Test-Path -LiteralPath $clientPython)) {
        throw 'client/.venv is not a Windows environment. Move it aside and rerun install.ps1.'
    }
    Invoke-Checked $clientPython @('-c', "import sys; assert sys.platform == 'win32' and sys.version_info >= (3, 10), 'Windows Python 3.10+ required'")
    # 2/3 · 安装客户端 / Install Client
    # 在 client/.venv 安装依赖与本地包；任一命令失败即停止，修复后可重新运行。
    # Install dependencies and the local package in client/.venv; stop on failure and allow a rerun.
    Write-Host '[2/3] 安装客户端 / Installing the client'
    Invoke-Checked $clientPython @('-m', 'pip', 'install', '--upgrade', 'pip')
    Invoke-Checked $clientPython @('-m', 'pip', 'install', '-e', $PSScriptRoot)
    # 3/3 · 检查启动入口 / Check the entry point
    # 验证客户端可显示帮助；成功后先启动服务端，再按根 README「快速开始 › 3. 安装 Client 并运行游戏测试」运行 Python 命令。
    # Verify client help; then start Server and follow the Python command in root README "Quick Start › 3. Install Client and Run a Game Test".
    Write-Host '[3/3] 检查启动入口 / Checking the client entry point'
    Invoke-Checked $clientPython @('-m', 'lumine2_client', '--help')
    Write-Host '客户端安装完成 / Client installation complete. Start Server and open your game.'
    Write-Host '在 client/ 目录执行 / From client/: .\.venv\Scripts\python.exe run.py --game <game> --instruction <task> --process-name <game.exe>'
} finally {
    foreach ($name in $previousStorage.Keys) {
        if ($null -eq $previousStorage[$name]) {
            Remove-Item "Env:$name" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($name, $previousStorage[$name], 'Process')
        }
    }
    $env:UV_MANAGED_PYTHON = $previousManagedPython
}
