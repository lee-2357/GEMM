param([switch]$Tune,[switch]$Run)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 if(!(Test-Path cutlass/include/cutlass/cutlass.h)){throw 'CUTLASS missing. Restore the commit specified in cutlass_commit.txt under cutlass/.'}
 & nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo --expt-relaxed-constexpr -Xcompiler /utf-8 -Xcompiler /Zc:preprocessor -I cutlass/include benchmark_gemm.cu -lcublas -o benchmark_gemm.exe > build.log 2>&1
 if($LASTEXITCODE -ne 0){throw 'Compilation failed; see build.log'}
 if($Tune){$env:CUTLASS13_TUNE='1'}else{Remove-Item Env:CUTLASS13_TUNE -ErrorAction SilentlyContinue}
 Remove-Item Env:METHOD_SMOKE -ErrorAction SilentlyContinue
 if($Run -or $Tune){$file=if($Tune){'retune_results.csv'}else{'benchmark_results.csv'};& .\benchmark_gemm.exe --deepbench-all --csv $file > run.log; if($LASTEXITCODE -ne 0){throw 'Numerical/runtime failure; see run.log'}}
}finally{Remove-Item Env:CUTLASS13_TUNE -ErrorAction SilentlyContinue;Pop-Location}
