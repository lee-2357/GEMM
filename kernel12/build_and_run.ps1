param([switch]$Run)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 foreach($name in @('kernel9','kernel12')){
  $flags=@('-O3','-std=c++17','-arch=sm_120','-lineinfo','-Xcompiler','/utf-8','-Xptxas=-v')
  if($name -eq 'kernel9'){$flags+='-DREFERENCE9'}
  & nvcc @flags benchmark_gemm.cu -lcublas -o "benchmark_$name.exe" > "build_$name.log" 2>&1
  if($LASTEXITCODE -ne 0){throw "Compile failed: $name"}
 }
 if($Run){Remove-Item Env:METHOD_SMOKE -ErrorAction SilentlyContinue
  foreach($name in @('kernel9','kernel12')){& ".\benchmark_$name.exe" --deepbench-all --csv "results_$name.csv" > "run_$name.log";if($LASTEXITCODE -ne 0){throw "Validation failed: $name"}}
 }
} finally {Pop-Location}
