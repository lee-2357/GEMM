$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 nvcc -O3 -std=c++17 -arch=sm_120 -allow-unsupported-compiler -Xcompiler /utf-8 -Xcompiler /Zc:preprocessor -Xptxas=-v benchmark.cu -lcublas -o benchmark.exe *> build.log
 if($LASTEXITCODE -ne 0){Get-Content build.log;throw 'Build failed'}
} finally {Pop-Location}
