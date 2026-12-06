$ErrorActionPreference = "Stop"

$work = "F:\workplaces\cuda_workplace\gemm\kernel14_cuda\cutlass_profiler_square_bench"
$exe = Join-Path $work "cutlass_profiler_k14.exe"
$rawDir = Join-Path $work "raw_csv"
New-Item -ItemType Directory -Force -Path $rawDir | Out-Null

$dims = @(
    @{ N =   56; Warmup = 50; Iters = 300 },
    @{ N =  120; Warmup = 50; Iters = 300 },
    @{ N =  136; Warmup = 50; Iters = 300 },
    @{ N =  256; Warmup = 30; Iters = 200 },
    @{ N =  264; Warmup = 30; Iters = 200 },
    @{ N =  512; Warmup = 20; Iters = 100 },
    @{ N =  520; Warmup = 20; Iters = 100 },
    @{ N = 1024; Warmup = 10; Iters =  50 },
    @{ N = 1032; Warmup = 10; Iters =  50 },
    @{ N = 4096; Warmup =  5; Iters =  15 },
    @{ N = 8192; Warmup =  3; Iters =   8 }
)

$rounds = 3
$totalSw = [System.Diagnostics.Stopwatch]::StartNew()

foreach ($d in $dims) {
    $N = $d.N
    $w = $d.Warmup
    $it = $d.Iters
    $dimSw = [System.Diagnostics.Stopwatch]::StartNew()
    for ($r = 1; $r -le $rounds; $r++) {
        $outBase = Join-Path $rawDir ("n{0}_r{1}" -f $N, $r)
        $outFile = "$outBase.gemm.csv"
        if (Test-Path $outFile) { Remove-Item $outFile -Force }
        & $exe --operation=Gemm --m=$N --n=$N --k=$N --alpha=1 --beta=0 `
            --A=f32:col --B=f32:col --C=f32:col --D=f32:col `
            --verification-enabled=false `
            --warmup-iterations=$w --profiling-iterations=$it `
            --verbose=false `
            --output=$outBase | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "CUTLASS Profiler returned exit code $LASTEXITCODE at N=$N round=$r"
        }
    }
    $dimSw.Stop()
    Write-Host ("[DONE] N={0,4} ({1} rounds, warmup={2}, iters={3}) elapsed={4:F2}s" -f $N, $rounds, $w, $it, $dimSw.Elapsed.TotalSeconds)
}

$totalSw.Stop()
Write-Host ("All {0} square dimensions completed in {1:F2}s." -f $dims.Count, $totalSw.Elapsed.TotalSeconds)
