$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
 foreach($name in @('original','pipeline')){
  & ".\$name.exe" --deepbench-all --csv "$name.csv" *> "$name.log"
  if($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 2){throw 'Runtime failed'}
 }
 .\confirmation.exe *> confirmation.log
 if($LASTEXITCODE -ne 0){throw 'Confirmation failed'}
} finally {Pop-Location}
