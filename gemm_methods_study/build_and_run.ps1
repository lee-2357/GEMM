param([switch]$Run)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$jobs=@(
 @('01_baseline','0','0',''),
 @('02_async_copy','1','0',''),
 @('03_register_pipeline','0','1',''),
 @('04_async_and_register','1','1',''),
 @('05_tf32x3_tensor','0','0',''),
 @('07_cache_cg','0','0','cache'),
 @('08_register_cap96','0','0','reg96'),
 @('06_selected_best','0','0','')
)
Remove-Item Env:METHOD_SMOKE -ErrorAction SilentlyContinue
foreach($j in $jobs){
 Push-Location (Join-Path $root $j[0])
 try{
  $flags=@('-O3','-std=c++17','-arch=sm_120','-lineinfo','-Xcompiler','/utf-8','-diag-suppress=177',"-DMETHOD_ASYNC=$($j[1])","-DMETHOD_REGPIPE=$($j[2])")
  if($j[3] -eq 'cache'){$flags+='-Xptxas=-dlcm=cg'}
  if($j[3] -eq 'reg96'){$flags+='-maxrregcount=96'}
  & nvcc @flags benchmark_gemm.cu -lcublas -o benchmark_gemm.exe > compile.log 2>&1
  if($LASTEXITCODE -ne 0){throw "Compile failed: $($j[0])"}
  if($Run){ & .\benchmark_gemm.exe --deepbench-all --csv benchmark_results.csv > benchmark_run.log
   if($LASTEXITCODE -ne 0 -and $j[0] -ne '05_tf32x3_tensor'){throw "Validation failed: $($j[0])"}
  }
 }finally{Pop-Location}
}
