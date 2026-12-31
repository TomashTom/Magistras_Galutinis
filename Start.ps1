param(
    [ValidateSet("V6", "V7")]
    [string]$Version = "V7",

    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$App = Join-Path $PSScriptRoot "08_Sistema\RadiologyConsultAI"

$Name = if ($Version -eq "V7") {
    "Start_System_V7.ps1"
}
else {
    "Start_System.ps1"
}

$Script = Join-Path $App $Name

if (-not (Test-Path $Script -PathType Leaf)) {
    throw "System startup script not found."
}

$PreviousBuildFlag = $env:EnableProjectDataOnBuild

Push-Location $App

try {
    $env:EnableProjectDataOnBuild = "false"
    & $Script -NoBrowser:$NoBrowser
}
finally {
    $env:EnableProjectDataOnBuild = $PreviousBuildFlag
    Pop-Location
}
