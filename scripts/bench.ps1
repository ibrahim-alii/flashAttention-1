param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Label,
    [string]$Csv = "results/bench.csv",
    [string]$Preset = "default"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$header = "kernel,B,H,N,d,causal,dtype,warmup_iters,benchmark_iters,median_ms,min_ms,p90_ms,gflops,max_abs_error,max_rel_error,checksum,gpu,cuda_version,git_commit,label"
if (Test-Path -LiteralPath $Csv) {
    $firstLine = Get-Content -LiteralPath $Csv -TotalCount 1
    if ($firstLine -ne $header) {
        $legacy = "$Csv.legacy"
        if (Test-Path -LiteralPath $legacy) {
            throw "Legacy benchmark CSV exists at $Csv and $legacy already exists; move one before re-baselining."
        }
        Move-Item -LiteralPath $Csv -Destination $legacy
        Write-Host "Moved incompatible benchmark data to $legacy"
    }
}

cmake --preset $Preset
cmake --build --preset $Preset

$binary = Join-Path $root "build/Release/flashattn.exe"
if (-not (Test-Path -LiteralPath $binary)) {
    throw "flashattn executable not found at $binary"
}

$locked = $false
try {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $maxClock = (& nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits 2>$null | Select-Object -First 1).Trim()
        if ($maxClock -match '^\d+$') {
            $targetClock = [math]::Floor([int]$maxClock * 0.8)
            & nvidia-smi "--lock-gpu-clocks=$targetClock,$targetClock" *> $null
            if ($LASTEXITCODE -eq 0) {
                $locked = $true
                Write-Host "Locked SM clock to $targetClock MHz"
            } else {
                Write-Warning "Could not lock GPU clocks; run an elevated PowerShell for lower-noise results."
            }
        }
    }
    & $binary --suite --csv $Csv --label $Label
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    if ($locked) {
        & nvidia-smi --reset-gpu-clocks *> $null
        Write-Host "Restored GPU clocks"
    }
}

Write-Host "Compare with: python scripts/compare.py <old-label> $Label"
