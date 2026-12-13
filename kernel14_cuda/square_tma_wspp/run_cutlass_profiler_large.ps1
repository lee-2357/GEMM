$ErrorActionPreference = "Stop"

$work = $PSScriptRoot
$exe = Join-Path $work "cutlass_profiler_sq_tma.exe"
$rawDir = Join-Path $work "cutlass_profiler_raw"
New-Item -ItemType Directory -Force -Path $rawDir | Out-Null

# All 13 official CUTLASS Profiler square dimensions (8 .. 16384) + 10 extended large/ultra-large dimensions
$dims = @(
    @{ N =     8; Warmup = 50; Iters = 300; Ws = 0 },
    @{ N =    56; Warmup = 50; Iters = 300; Ws = 0 },
    @{ N =   120; Warmup = 50; Iters = 300; Ws = 0 },
    @{ N =   136; Warmup = 50; Iters = 300; Ws = 0 },
    @{ N =   256; Warmup = 30; Iters = 200; Ws = 0 },
    @{ N =   264; Warmup = 30; Iters = 200; Ws = 0 },
    @{ N =   512; Warmup = 20; Iters = 100; Ws = 0 },
    @{ N =   520; Warmup = 20; Iters = 100; Ws = 0 },
    @{ N =  1024; Warmup = 10; Iters =  50; Ws = 0 },
    @{ N =  1032; Warmup = 10; Iters =  50; Ws = 0 },
    @{ N =  1536; Warmup =  8; Iters =  30; Ws = 0 },
    @{ N =  2048; Warmup =  6; Iters =  20; Ws = 0 },
    @{ N =  2056; Warmup =  6; Iters =  20; Ws = 0 },
    @{ N =  3072; Warmup =  5; Iters =  15; Ws = 0 },
    @{ N =  4096; Warmup =  4; Iters =  10; Ws = 1 },
    @{ N =  4104; Warmup =  4; Iters =  10; Ws = 1 },
    @{ N =  6144; Warmup =  2; Iters =   6; Ws = 1 },
    @{ N =  8192; Warmup =  2; Iters =   4; Ws = 1 },
    @{ N = 10240; Warmup =  1; Iters =   3; Ws = 1 },
    @{ N = 12288; Warmup =  1; Iters =   3; Ws = 1 },
    @{ N = 14336; Warmup =  1; Iters =   2; Ws = 1 },
    @{ N = 16384; Warmup =  1; Iters =   2; Ws = 1 },
    @{ N = 16392; Warmup =  1; Iters =   2; Ws = 1 }
)

$rounds = 3
$totalSw = [System.Diagnostics.Stopwatch]::StartNew()

foreach ($d in $dims) {
    $N = $d.N
    $w = $d.Warmup
    $it = $d.Iters
    $ws = $d.Ws
    $dimSw = [System.Diagnostics.Stopwatch]::StartNew()
    for ($r = 1; $r -le $rounds; $r++) {
        $outBase = Join-Path $rawDir ("n{0}_r{1}" -f $N, $r)
        $outFile = "$outBase.gemm.csv"
        if (Test-Path $outFile) { Remove-Item $outFile -Force }
        $args = @(
            "--operation=Gemm", "--m=$N", "--n=$N", "--k=$N", "--alpha=1", "--beta=0",
            "--A=f32:col", "--B=f32:col", "--C=f32:col", "--D=f32:col",
            "--verification-enabled=false",
            "--warmup-iterations=$w", "--profiling-iterations=$it",
            "--verbose=false",
            "--output=$outBase"
        )
        if ($ws -gt 0) { $args += "--workspace-count=$ws" }
        & $exe @args | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "CUTLASS Profiler returned exit code $LASTEXITCODE at N=$N round=$r"
        }
    }
    $dimSw.Stop()
    Write-Host ("[DONE] N={0,5} ({1} rounds, warmup={2}, iters={3}, ws={4}) elapsed={5:F2}s" -f $N, $rounds, $w, $it, $ws, $dimSw.Elapsed.TotalSeconds)
}

$totalSw.Stop()
Write-Host ("All {0} CUTLASS Profiler square dimensions completed in {1:F2}s." -f $dims.Count, $totalSw.Elapsed.TotalSeconds)
