$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        if (!(Test-Path $vswhere)) { throw 'Run this script in an x64 Visual Studio Developer PowerShell.' }
        $vsRoot = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        $vcvars = Join-Path $vsRoot 'VC\Auxiliary\Build\vcvars64.bat'
        & $env:ComSpec /d /s /c "`"`"$vcvars`" >nul && set`"" | ForEach-Object {
            if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
        }
    }
    # sm_120 matches the RTX 5060 Laptop. Change this when targeting another GPU.
    # CUDA 13.5 predates installed MSVC 14.52; the local build needs this override.
    nvcc -O3 -std=c++17 -arch=sm_120 -allow-unsupported-compiler -Xcompiler /utf-8 benchmark.cu -o benchmark.exe -lcublas -lcublasLt
    if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
} finally { Pop-Location }
