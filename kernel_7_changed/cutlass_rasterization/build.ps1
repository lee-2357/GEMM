$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 foreach($w in @(0,1,2,4,8)) {
  $original = [int]($w -eq 0)
  $width = [Math]::Max(1,$w)
  nvcc -O3 -std=c++17 -arch=sm_120 -allow-unsupported-compiler -Xcompiler /utf-8 "-DTEST_ORIGINAL=$original" "-DRASTER_WIDTH=$width" benchmark_rasterization.cu -lcublas -o "benchmark_w$w.exe"
  if($LASTEXITCODE -ne 0){throw "Build failed width $w"}
 }
} finally { Pop-Location }
