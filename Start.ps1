param(
    [ValidateSet("V6", "V7")]
    [string]$Version = "V7",

    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$App = Join-Path $PSScriptRoot "08_Sistema\RadiologyConsultAI"


$DeviceConfig = Join-Path $App "system_runtime\device_config.json"

if ($Version -eq "V6" -and (Test-Path $DeviceConfig)) {

    $Device = (Get-Content $DeviceConfig -Raw | ConvertFrom-Json).device

    if ($Device -eq "cpu") {
        throw "CPU mode currently supports Full Fusion V7. V6 requires CUDA."
    }
}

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
