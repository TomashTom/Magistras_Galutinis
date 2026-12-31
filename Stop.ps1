$ErrorActionPreference = "Stop"

$App = Join-Path $PSScriptRoot "08_Sistema\RadiologyConsultAI"

$Registry = Join-Path $App "system_runtime\system_processes.json"

if (-not (Test-Path $Registry -PathType Leaf)) {
    throw "System registry not found."
}

$State = Get-Content $Registry -Raw | ConvertFrom-Json

if ($State.status -eq "STOPPED") {
    Write-Host "System already stopped."
    return
}

if ($State.status -ne "RUNNING") {
    throw "Unexpected system registry status."
}

$Name = if ($State.deployment_version -eq "7.0") {
    "Stop_System_V7.ps1"
}
elseif (
    -not $State.deployment_version -or
    $State.deployment_version -eq "6.0"
) {
    "Stop_System.ps1"
}
else {
    throw "Unsupported running system version."
}

$Script = Join-Path $App $Name

Push-Location $App

try {
    & $Script
}
finally {
    Pop-Location
}
