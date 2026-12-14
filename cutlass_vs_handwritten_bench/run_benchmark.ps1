$ErrorActionPreference = "Stop"

$work = $PSScriptRoot
$exe = Join-Path $work "cutlass_profiler_compare.exe"
$rawDir = Join-Path $work "raw_csv"
New-Item -ItemType Directory -Force -Path $rawDir | Out-Null

# 25 square matrix sizes (256 .. 19456), focused heavily on large & ultra-large matrices up to 8GB VRAM ceiling
$dims = @(
    @{ N =   256; Warmup = 20; Iters = 100; Ws = 0; Rounds = 3 },
    @{ N =   512; Warmup = 15; Iters =  80; Ws = 0; Rounds = 3 },
    @{ N =  1024; Warmup = 10; Iters =  40; Ws = 0; Rounds = 3 },
    @{ N =  1536; Warmup =  6; Iters =  25; Ws = 0; Rounds = 3 },
    @{ N =  2048; Warmup =  5; Iters =  15; Ws = 0; Rounds = 3 },
    @{ N =  3072; Warmup =  4; Iters =  10; Ws = 0; Rounds = 3 },
    @{ N =  4096; Warmup =  3; Iters =   8; Ws = 1; Rounds = 3 },
    @{ N =  4104; Warmup =  3; Iters =   8; Ws = 1; Rounds = 3 },
    @{ N =  5120; Warmup =  3; Iters =   6; Ws = 1; Rounds = 3 },
    @{ N =  6144; Warmup =  2; Iters =   5; Ws = 1; Rounds = 3 },
    @{ N =  7168; Warmup =  2; Iters =   4; Ws = 1; Rounds = 3 },
    @{ N =  8192; Warmup =  2; Iters =   4; Ws = 1; Rounds = 3 },
    @{ N =  8200; Warmup =  2; Iters =   4; Ws = 1; Rounds = 3 },
    @{ N =  9216; Warmup =  1; Iters =   3; Ws = 1; Rounds = 3 },
    @{ N = 10240; Warmup =  1; Iters =   3; Ws = 1; Rounds = 3 },
    @{ N = 11264; Warmup =  1; Iters =   3; Ws = 1; Rounds = 3 },
    @{ N = 12288; Warmup =  1; Iters =   3; Ws = 1; Rounds = 2 },
    @{ N = 13312; Warmup =  1; Iters =   3; Ws = 1; Rounds = 2 },
    @{ N = 14336; Warmup =  1; Iters =   2; Ws = 1; Rounds = 2 },
    @{ N = 15360; Warmup =  1; Iters =   2; Ws = 1; Rounds = 2 },
    @{ N = 16384; Warmup =  1; Iters =   2; Ws = 1; Rounds = 2 },
    @{ N = 16392; Warmup =  1; Iters =   2; Ws = 1; Rounds = 2 },
    @{ N = 17408; Warmup =  1; Iters =   2; Ws = 1; Rounds = 2 },
    @{ N = 18432; Warmup =  1; Iters =   2; Ws = 1; Rounds = 2 },
    @{ N = 19456; Warmup =  1; Iters =   2; Ws = 1; Rounds = 2 }
)

Write-Host ("=== Starting CUTLASS Profiler Square Matrix Sweep ({0} sizes: 256 .. 19456) ===" -f $dims.Count)
$totalSw = [System.Diagnostics.Stopwatch]::StartNew()
foreach ($d in $dims) {
    $N = $d.N
    $w = $d.Warmup
    $it = $d.Iters
    $ws = $d.Ws
    $rounds = $d.Rounds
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
    Write-Host ("[DONE] N={0,5} (rounds={1}, warmup={2}, iters={3}, ws={4}) elapsed={5:F2}s" -f $N, $rounds, $w, $it, $ws, $dimSw.Elapsed.TotalSeconds)
}
$totalSw.Stop()
Write-Host ("All {0} square dimensions completed in {1:F2}s." -f $dims.Count, $totalSw.Elapsed.TotalSeconds)
