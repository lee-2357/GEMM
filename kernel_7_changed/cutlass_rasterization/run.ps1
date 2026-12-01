$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 foreach($w in @(0,1,2,4,8)) {
  & ".\benchmark_w$w.exe" --deepbench-all --csv "results_w$w.csv" 2>&1 | Tee-Object -FilePath "run_w$w.log"
  if($LASTEXITCODE -ne 0){if($LASTEXITCODE -ne 2){throw "Runtime failure width $w"}; Write-Warning "Width $w has numerical validation failures; see CSV"}
 }
} finally { Pop-Location }
