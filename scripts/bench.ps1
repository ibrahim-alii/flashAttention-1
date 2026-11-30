param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')]
    [string]$Label,
    [string]$Csv = "results/bench.csv",
    [string]$Preset = "default",
    [ValidateRange(1, 10000)]
    [int]$ClockMHz = 900,
    [ValidateSet('00_baseline', '01_register_residency', '02_online_softmax', '03_register_tiling', '04_causal_tile_skipping', '05_double_buffering', '06_warp_all_reduce', '07_base2_softmax', '08_subwarp_tiling')]
    [string]$Fa2Stage = "08_subwarp_tiling"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$runDir = Join-Path $root "results/$Label"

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
    elseif (Import-Csv -LiteralPath $Csv | Where-Object label -eq $Label) {
        throw "Label $Label already exists; use a fresh label."
    }
}

New-Item -ItemType Directory -Force -Path $runDir | Out-Null
cmake --preset $Preset "-DFA2_STAGE=$Fa2Stage" 2>&1 | Tee-Object -FilePath "$runDir/build.txt"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed." }
cmake --build --preset $Preset 2>&1 | Tee-Object -FilePath "$runDir/build.txt" -Append
if ($LASTEXITCODE -ne 0) { throw "Build failed; refusing to time an older binary." }
ctest --preset $Preset --output-log "$runDir/ctest.txt"
if ($LASTEXITCODE -ne 0) { throw "Correctness or benchmark contract tests failed." }
Copy-Item -LiteralPath build/Testing/Temporary/LastTest.log -Destination "$runDir/correctness-details.txt"

$binary = Join-Path $root "build/Release/flashattn.exe"
if (-not (Test-Path -LiteralPath $binary)) {
    throw "flashattn executable not found at $binary"
}
$Fa2Stage | Out-File "$runDir/fa2-stage.txt" -Encoding utf8
git rev-parse HEAD | Out-File "$runDir/commit.txt" -Encoding utf8
git diff HEAD | Out-File "$runDir/source.patch" -Encoding utf8
Get-FileHash $binary, src/*.cu, src/fa2/*.cu, include/*.h, CMakeLists.txt, CMakePresets.json, scripts/*.py, scripts/bench.ps1 |
    ConvertTo-Json | Out-File "$runDir/hashes.json" -Encoding utf8
nvcc --version | Out-File "$runDir/toolchain.txt" -Encoding utf8

$locked = $false
$clockMessage = "nvidia-smi unavailable."
$sampler = $null
try {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $clockOutput = & nvidia-smi "--lock-gpu-clocks=$ClockMHz,$ClockMHz" 2>&1
        $clockExit = $LASTEXITCODE
        $clockMessage = "exit=$clockExit; $($clockOutput -join ' ')"
        $clockMessage | Out-File "$runDir/clock-lock.txt" -Encoding utf8
        if ($clockExit -eq 0 -and $clockMessage -notmatch 'not supported|permission|insufficient') {
            $locked = $true
            Write-Host "Locked SM clock to $ClockMHz MHz"
        } else {
            Write-Warning "GPU clock lock failed: $clockMessage"
        }
    }
    if (-not $locked) {
        throw "A locked run is required. $clockMessage Run from Administrator Developer PowerShell."
    }
    "locked=$locked; target_clock_mhz=$ClockMHz; utc=$([DateTime]::UtcNow.ToString('o'))" |
        Out-File "$runDir/clock-policy.txt" -Encoding utf8
    @{
        gpu_identity = (& nvidia-smi --query-gpu=uuid,driver_version,power.default_limit --format=csv,noheader) -join "`n"
        cuda_compiler = (& nvcc --version) -join "`n"
        host_compiler = (Get-Command cl).Source
        cuda_architectures = (Select-String -LiteralPath build/CMakeCache.txt -Pattern '^CMAKE_CUDA_ARCHITECTURES:').Line
        configuration = 'Release'
        sm_clock_mhz = $ClockMHz
        clock_lock_accepted = $locked
    } | ConvertTo-Json | Out-File "$runDir/environment.json" -Encoding utf8
    nvidia-smi -q | Out-File "$runDir/gpu-before.txt" -Encoding utf8
    $sampler = Start-Process -FilePath (Get-Command nvidia-smi).Source -WindowStyle Hidden -PassThru -ArgumentList @(
        '--query-gpu=timestamp,clocks.current.sm,clocks.current.memory,pstate,temperature.gpu,power.draw,power.limit,utilization.gpu',
        '--format=csv', '--loop=1'
    ) -RedirectStandardOutput "$runDir/gpu-samples.csv" -RedirectStandardError "$runDir/gpu-samples-error.txt"
    & $binary --suite --csv $Csv --label $Label 2>&1 | Tee-Object -FilePath "$runDir/benchmark.txt"
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed; this label is incomplete." }
    if ($sampler -and -not $sampler.HasExited) { Stop-Process -Id $sampler.Id }
    $sampler = $null
    python scripts/compare.py --validate $Label --csv $Csv
    if ($LASTEXITCODE -ne 0) { throw "Benchmark suite contract failed." }
    Import-Csv -LiteralPath $Csv | Where-Object label -eq $Label |
        Export-Csv -NoTypeInformation -Encoding utf8 -LiteralPath "$runDir/bench.csv"
} finally {
    try {
        if ($sampler -and -not $sampler.HasExited) { Stop-Process -Id $sampler.Id }
        nvidia-smi -q | Out-File "$runDir/gpu-after.txt" -Encoding utf8
    } finally {
        if ($locked) {
            $resetOutput = & nvidia-smi --reset-gpu-clocks 2>&1
            $resetExit = $LASTEXITCODE
            $resetOutput | Tee-Object -FilePath "$runDir/clock-reset.txt"
            if ($resetExit -ne 0) { throw "Could not restore GPU clocks: $($resetOutput -join ' ')" }
            Write-Host "Restored GPU clocks"
        }
    }
}

Write-Host "Compare with: python scripts/compare.py <old-label> $Label"
