param([ValidateRange(1024,65535)][int]$Port=8766)
$ErrorActionPreference='Stop'
$localPython=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$preparedPython=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\work\toolchain\python\python.exe'))
if(Test-Path -LiteralPath $localPython){$pythonExe=$localPython}
elseif(Test-Path -LiteralPath $preparedPython){$pythonExe=$preparedPython}
else{throw 'Create an environment and install .[vision,ml] as described in README.md.'}
Push-Location -LiteralPath $PSScriptRoot
try{
  $env:MPLCONFIGDIR=Join-Path $PSScriptRoot 'runs\matplotlib-cache'
  Write-Host "Open http://127.0.0.1:$Port in Chrome or Edge. Ctrl-C stops this server."
  & $pythonExe -u -m airwrite.recognition_web --port $Port
}finally{Pop-Location}
