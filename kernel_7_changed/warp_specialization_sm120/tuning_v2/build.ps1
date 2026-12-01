$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 nvcc -O3 -std=c++17 -arch=sm_120 -allow-unsupported-compiler -Xcompiler /utf-8 -Xcompiler /Zc:preprocessor -Xptxas=-v benchmark_final.cu -lcublas -o benchmark_final.exe *> build_final.log
 if($LASTEXITCODE -ne 0){Get-Content build_final.log;throw 'Build failed'}
} finally {Pop-Location}
