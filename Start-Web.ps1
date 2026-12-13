param([ValidateRange(1024,65535)][int]$Port=8765)
$ErrorActionPreference='Stop'
$localPython=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$preparedPython=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\work\toolchain\python\python.exe'))
if(Test-Path -LiteralPath $localPython){$pythonExe=$localPython}
elseif(Test-Path -LiteralPath $preparedPython){$pythonExe=$preparedPython}
else{throw 'Create a Python environment and install .[vision] as described in README.md.'}
Push-Location -LiteralPath $PSScriptRoot
try{
  $env:MPLCONFIGDIR=Join-Path $PSScriptRoot 'runs\matplotlib-cache'
  Write-Host "Open http://127.0.0.1:$Port in Chrome or Edge. Ctrl-C stops this server."
  & $pythonExe -m airwrite.collection.web --port $Port
}finally{Pop-Location}
