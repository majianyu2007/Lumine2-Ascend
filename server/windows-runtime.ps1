# Project-local Windows caches, shared by the installer and the server.
function Invoke-WithWindowsCaches([scriptblock]$Action) {
    $defaults = @{
        TRITON_CACHE_DIR = 'triton'; TORCH_EXTENSIONS_DIR = 'torch-extensions'
        HF_HOME = 'huggingface'; CUDA_CACHE_PATH = 'cuda'; UV_CACHE_DIR = 'uv'
        XDG_CACHE_HOME = 'xdg'; UV_PYTHON_INSTALL_DIR = 'python'
    }
    $added = @()
    Push-Location -LiteralPath $PSScriptRoot
    try {
        foreach ($name in $defaults.Keys) {
            if ([Environment]::GetEnvironmentVariable($name)) { continue }
            $relative = Join-Path '.install-cache\windows' $defaults[$name]
            $path = [IO.Directory]::CreateDirectory((Join-Path $PSScriptRoot $relative)).FullName
            # Triton for Windows reads some cache variables through a narrow C API.
            # The child starts in the server directory, including for Unicode checkouts.
            if ($path -cmatch '[^\x00-\x7F]' -and $name -in @('TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR')) {
                $path = $relative
            }
            [Environment]::SetEnvironmentVariable($name, $path)
            $added += $name
        }
        & $Action
    } finally {
        foreach ($name in $added) { [Environment]::SetEnvironmentVariable($name, $null) }
        Pop-Location
    }
}
