param(
    [string]$Writer,
    [string]$Session,
    [ValidateSet('S','G','R','T','UNKNOWN')][string]$Label='S',
    [ValidateSet('manual','gesture')][string]$Mode='manual',
    [string]$Source='0',
    [switch]$Help
)
$ErrorActionPreference='Stop'
$localPython=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$preparedPython=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\work\toolchain\python\python.exe'))
$pythonExe=$null
if (Test-Path -LiteralPath $localPython) { $pythonExe=$localPython }
elseif (Test-Path -LiteralPath $preparedPython) { $pythonExe=$preparedPython }
else { throw 'Create a Python environment and install .[vision] as described in README.md.' }
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:MPLCONFIGDIR=Join-Path $PSScriptRoot 'runs\matplotlib-cache'
    if ($Help) { & $pythonExe -m airwrite.collection.cli --help; exit $LASTEXITCODE }
    if (-not $Writer -or -not $Session) { throw 'Specify -Writer member01 -Session day01.' }
    & $pythonExe -m airwrite.collection.cli --writer $Writer --session $Session --label $Label --mode $Mode --source $Source
    exit $LASTEXITCODE
} finally { Pop-Location }
