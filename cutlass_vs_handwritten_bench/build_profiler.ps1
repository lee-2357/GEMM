$ErrorActionPreference = "Stop"

$work = $PSScriptRoot
$cutlass = "F:\workplaces\cuda_workplace\cutlass"
$objDir = Join-Path $work "obj"
New-Item -ItemType Directory -Force -Path $objDir | Out-Null

$inc = @(
    "-I$work",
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
    "$work\cutlass_profiler_compare.cu"
)

$objs = @()
foreach ($src in $sources) {
    $base = [System.IO.Path]::GetFileNameWithoutExtension($src)
    $obj = Join-Path $objDir "$base.obj"
    $objs += $obj
    $needsBuild = !(Test-Path $obj) -or ((Get-Item $src).LastWriteTime -gt (Get-Item $obj).LastWriteTime)
    if ($base -eq "cutlass_profiler_compare") {
        foreach ($hdr in @("cutlass_gemm13.cuh", "gemm_sq_tma.cuh")) {
            $hp = Join-Path $work $hdr
            if ((Test-Path $obj) -and ((Get-Item $hp).LastWriteTime -gt (Get-Item $obj).LastWriteTime)) {
                $needsBuild = $true
            }
        }
    }
    if ($needsBuild) {
        Write-Host "[NVCC] Compiling $base..."
        if ($base -eq "cutlass_profiler_compare") {
            & nvcc @nvccCommon -lineinfo -Xptxas -v -c $src -o $obj 2>&1 | Tee-Object -FilePath (Join-Path $work "build_ptxas.log")
        } else {
            & nvcc @nvccCommon -c $src -o $obj
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Failed compiling $src"
        }
    } else {
        Write-Host "[SKIP] Up-to-date: $base.obj"
    }
}

$exe = Join-Path $work "cutlass_profiler_compare.exe"
Write-Host "[LINK] Linking $exe..."
& nvcc -O3 -std=c++20 -gencode arch=compute_120a,code=sm_120a @objs -lcublas -lcublasLt -lcuda -o $exe
if ($LASTEXITCODE -ne 0) {
    throw "Failed linking $exe"
}
Write-Host "[DONE] Built $exe"
