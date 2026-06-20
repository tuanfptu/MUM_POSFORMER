$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$python = "python"

if (Test-Path "D:\anacoda\python.exe") {
    $python = "D:\anacoda\python.exe"
}

& $python (Join-Path $PSScriptRoot "package_gpu_bundle.py")
