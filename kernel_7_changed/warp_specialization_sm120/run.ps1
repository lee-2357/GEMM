param([switch]$Smoke)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 $options=@('--prefix','full')
 if($Smoke){$options=@('--smoke','--check-only','--prefix','smoke')}
 & .\benchmark.exe @options *> run.log
 $result=$LASTEXITCODE
 Get-Content run.log -Tail 2
 if($result -eq 2){Write-Warning 'Numerical tolerance failures recorded in CSV.'}
 elseif($result -ne 0){throw "Benchmark failed: $result"}
} finally {Pop-Location}
