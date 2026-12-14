param(
    [string]$Sizes = "56,120,136,256,264,384,512,520,768,1024,1032,1536,2048,3072,4096,6144,8192",
    [string]$Variants = "auto",
    [int]$Rounds = 9,
    [double]$TargetMs = 35.0,
    [string]$Csv = "final_square_benchmark.csv"
)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if (-not (Test-Path "base_runner.obj")) {
        Write-Host "[1/3] Compiling read-only baseline wrapper (base_runner.cu)..."
        & nvcc -O3 -std=c++17 -arch=sm_120a -lineinfo -Xcompiler /utf-8 -c base_runner.cu -o base_runner.obj
        if ($LASTEXITCODE -ne 0) { throw "base_runner compilation failed." }
    }
    Write-Host "[2/3] Compiling optimized square GEMM (gemm_sq_tma.cuh + bench_square.cu)..."
    & nvcc -O3 -std=c++17 -arch=sm_120a -lineinfo -Xcompiler /utf-8 -Xptxas -v -c bench_square.cu -o bench_square.obj 2>&1 | Out-File -Encoding utf8 build_ptxas_final.log
    if ($LASTEXITCODE -ne 0) { throw "bench_square compilation failed." }
    & nvcc -arch=sm_120a base_runner.obj bench_square.obj -lcublas -o bench_square.exe
    if ($LASTEXITCODE -ne 0) { throw "Linking bench_square.exe failed." }

    Write-Host "[3/3] Running square SGEMM benchmark..."
    & .\bench_square.exe --sizes $Sizes --variants $Variants --rounds $Rounds --ms $TargetMs --csv $Csv
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed." }
} finally {
    Pop-Location
}
