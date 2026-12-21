param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$App = Join-Path $PSScriptRoot "08_Sistema\RadiologyConsultAI"
$Script = Join-Path $App "Start_System.ps1"

if (-not (Test-Path $Script -PathType Leaf)) {
    throw "System startup script not found."
}

$env:EnableProjectDataOnBuild = "false"

Push-Location $App

try {
    & $Script -NoBrowser:$NoBrowser
}
finally {
    Pop-Location
}
