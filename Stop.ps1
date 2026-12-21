$ErrorActionPreference = "Stop"

$App = Join-Path $PSScriptRoot "08_Sistema\RadiologyConsultAI"
$Script = Join-Path $App "Stop_System.ps1"

if (-not (Test-Path $Script -PathType Leaf)) {
    throw "System shutdown script not found."
}

Push-Location $App

try {
    & $Script
}
finally {
    Pop-Location
}
