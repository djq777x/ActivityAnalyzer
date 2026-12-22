param([Parameter(Mandatory=$true)][string]$InputDir,[Parameter(Mandatory=$true)][string]$FFBin,[Parameter(Mandatory=$true)][string]$ClipWeight,[string]$Modules="")
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:SHEEP_INPUT=$InputDir
$env:FFBIN=$FFBin
$env:CLIP_WEIGHT=$ClipWeight
$env:PYTHONUTF8=1
$env:OMP_NUM_THREADS=2
$env:OPENBLAS_NUM_THREADS=1
if($Modules){$env:PYTHONPATH=$Modules+";"+$env:PYTHONPATH}
if(-not(Test-Path -LiteralPath 'local_checks/source_check_local.csv')){
 python -B (Join-Path $InputDir 'check_inputs.py') --project (Join-Path $InputDir 'sheep_project(16).json') --out (Join-Path $PSScriptRoot 'local_checks') --ffprobe (Join-Path $FFBin 'ffprobe.exe')
 if($LASTEXITCODE){throw "input check failed"}
}
foreach($stage in @('continue_run.py','recover.py','choose.py','evaluate.py','validate.py','tables.py','diagnose.py')){
 python -Bu $stage
 if($LASTEXITCODE){throw $stage}
}

