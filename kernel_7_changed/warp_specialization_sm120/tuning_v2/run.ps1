param([switch]$Smoke)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 $options=@('--prefix','final')
 if($Smoke){$options=@('--smoke','--check-only','--prefix','final_smoke')}
 & .\benchmark_final.exe @options *> run_final.log
 $result=$LASTEXITCODE
 Get-Content run_final.log -Tail 2
 if($result -eq 2){Write-Warning 'Numerical tolerance failures recorded; examine CSV.'}
 elseif($result -ne 0){throw "Benchmark failed $result"}
} finally {Pop-Location}
