param([switch]$Run, [string]$Baseline, [string]$Plan)
$ErrorActionPreference = 'Stop'
$baselinePath = if ($Baseline) { (Resolve-Path -LiteralPath $Baseline).Path }
$planPath = if ($Plan) { (Resolve-Path -LiteralPath $Plan).Path }
Push-Location $PSScriptRoot
try {
    & nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo -Xcompiler /utf-8 benchmark_gemm.cu -lcublas -o benchmark_gemm.exe
    if ($LASTEXITCODE -ne 0) { throw 'CUDA compilation failed.' }
    if ($Run) {
        $benchArgs = @('--deepbench-all', '--csv', 'benchmark_results.csv')
        if ($baselinePath) { $benchArgs += @('--baseline', $baselinePath) }
        if ($planPath) { $benchArgs += @('--plan', $planPath) }
        & .\benchmark_gemm.exe @benchArgs
        if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed.' }
    }
} finally {
    Pop-Location
}
