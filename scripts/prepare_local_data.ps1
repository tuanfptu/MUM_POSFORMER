$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$sourceRoot = "D:\FPT Uni\SUMMER 2026\CAPSTONE\UNIMUMER\PosFormer-inspect\data\data"
$sourceCheckpoint = "D:\FPT Uni\SUMMER 2026\CAPSTONE\UNIMUMER\PosFormer-inspect\lightning_logs\version_0\checkpoints\best.ckpt"

$targetDataRoot = Join-Path $repoRoot "data\CROHME"
$targetCheckpointDir = Join-Path $repoRoot "checkpoints\posformer_baseline"

New-Item -ItemType Directory -Force -Path $targetDataRoot | Out-Null
New-Item -ItemType Directory -Force -Path $targetCheckpointDir | Out-Null

foreach ($split in @("train", "2014", "2016", "2019")) {
    $src = Join-Path $sourceRoot $split
    $dst = Join-Path $targetDataRoot $split

    if (!(Test-Path $src)) {
        throw "Missing source split: $src"
    }

    Write-Host "Copying $split -> $dst"
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    Get-ChildItem -LiteralPath $src -Force | Copy-Item -Destination $dst -Recurse -Force
}

if (Test-Path $sourceCheckpoint) {
    Write-Host "Copying baseline checkpoint"
    Copy-Item -LiteralPath $sourceCheckpoint -Destination (Join-Path $targetCheckpointDir "best.ckpt") -Force
} else {
    Write-Warning "Baseline checkpoint not found: $sourceCheckpoint"
}

Write-Host "Done."
Write-Host "Data root: $targetDataRoot"
Write-Host "Checkpoint: $(Join-Path $targetCheckpointDir 'best.ckpt')"
