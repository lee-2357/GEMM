$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 nvcc -O3 -std=c++17 -arch=sm_120 -allow-unsupported-compiler -Xcompiler /utf-8 benchmark.cu -lcublas -o original.exe
 if($LASTEXITCODE -ne 0){throw 'Build failed'}
 nvcc -O3 -std=c++17 -arch=sm_120 -allow-unsupported-compiler -Xcompiler /utf-8 -DPIPELINE benchmark.cu -lcublas -o pipeline.exe
 if($LASTEXITCODE -ne 0){throw 'Build failed'}
 nvcc -O3 -std=c++17 -arch=sm_120 -allow-unsupported-compiler -Xcompiler /utf-8 confirmation.cu -lcublas -o confirmation.exe
 if($LASTEXITCODE -ne 0){throw 'Build failed'}
} finally {Pop-Location}
