param([switch]$Smoke)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (!(Test-Path .\benchmark.exe)) { & .\build.ps1 }
    $options = @()
    if ($Smoke) { $options += '--smoke' }
    & .\benchmark.exe @options 2>&1 | Tee-Object -FilePath benchmark_run.log
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed: $LASTEXITCODE" }
} finally { Pop-Location }
