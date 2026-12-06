$ErrorActionPreference = "Stop"

$work = "F:\workplaces\cuda_workplace\gemm\kernel14_cuda\cutlass_profiler_square_bench"
$cutlass = "F:\workplaces\cuda_workplace\cutlass"
$objDir = Join-Path $work "obj"
New-Item -ItemType Directory -Force -Path $objDir | Out-Null

$inc = @(
    "-I$cutlass\include",
    "-I$cutlass\tools\util\include",
    "-I$cutlass\tools\library\include",
    "-I$cutlass\tools\library\src",
    "-I$cutlass\tools\profiler\include"
)

$defs = @(
    "-DCUTLASS_ENABLE_CUBLAS=1",
    "-DCUTLASS_ENABLE_CUDNN=0",
    "-DNOMINMAX"
)

$nvccCommon = @(
    "-O3",
    "-std=c++20",
    "-x", "cu",
    "-gencode", "arch=compute_120a,code=sm_120a",
    "--expt-relaxed-constexpr",
    "-Xcompiler", "/utf-8",
    "-Xcompiler", "/bigobj",
    "-Xcompiler", "/Zc:preprocessor"
) + $inc + $defs

$sources = @(
    "$cutlass\tools\library\src\manifest.cpp",
    "$cutlass\tools\library\src\singleton.cu",
    "$cutlass\tools\library\src\util.cu",
    "$cutlass\tools\library\src\operation_table.cu",
    "$cutlass\tools\library\src\handle.cu",
    "$cutlass\tools\profiler\src\enumerated_types.cpp",
    "$cutlass\tools\profiler\src\gpu_timer.cpp",
    "$cutlass\tools\profiler\src\problem_space.cpp",
    "$cutlass\tools\profiler\src\performance_report.cpp",
    "$cutlass\tools\profiler\src\options.cu",
    "$cutlass\tools\profiler\src\device_allocation.cu",
    "$cutlass\tools\profiler\src\device_context.cu",
    "$cutlass\tools\profiler\src\cublas_helpers.cu",
    "$cutlass\tools\profiler\src\operation_profiler.cu",
    "$cutlass\tools\profiler\src\gemm_operation_profiler.cu",
    "$work\k14_cutlass_profiler.cu"
)

$objs = @()
foreach ($src in $sources) {
    $base = [System.IO.Path]::GetFileNameWithoutExtension($src)
    $obj = Join-Path $objDir "$base.obj"
    $objs += $obj
    if (!(Test-Path $obj) -or ((Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime)) {
        Write-Host "[NVCC] Compiling $base..."
        & nvcc @nvccCommon -c $src -o $obj
        if ($LASTEXITCODE -ne 0) {
            throw "Failed compiling $src"
        }
    } else {
        Write-Host "[SKIP] Up-to-date: $base.obj"
    }
}

$exe = Join-Path $work "cutlass_profiler_k14.exe"
Write-Host "[LINK] Linking $exe..."
& nvcc -O3 -std=c++20 -gencode arch=compute_120a,code=sm_120a @objs -lcublas -lcublasLt -lcuda -o $exe
if ($LASTEXITCODE -ne 0) {
    throw "Failed linking $exe"
}
Write-Host "[DONE] Built $exe"
