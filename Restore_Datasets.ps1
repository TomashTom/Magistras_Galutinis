param(
    [string]$Packages = "",
    [string]$Output = "",
    [string]$Python = "",
    [ValidateSet("ALL", "CLASSIFICATION", "TRAINING", "TEST")]
    [string]$Group = "ALL",
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

if (-not $Packages) {
    $Packages = Join-Path $Root "results\zenodo_packages"
}

if (-not $Output) {
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
    $Output = Join-Path $Root "results\restored_datasets_$Stamp"
}

if (-not $Python) {
    $LocalPython = Join-Path $Root "08_Sistema\RadiologyConsultAI\ai-service\.venv\Scripts\python.exe"

    if (Test-Path $LocalPython) {
        $Python = $LocalPython
    }
    else {
        $Python = (Get-Command python -ErrorAction Stop).Source
    }
}

$ManifestPath = Join-Path $Root "reproduce\datasets\packaged_dataset_manifest.json"
$Manifest = Get-Content $ManifestPath -Raw | ConvertFrom-Json

foreach ($Record in $Manifest.packages) {

    $PackagePath = Join-Path $Packages $Record.filename

    if (-not (Test-Path $PackagePath -PathType Leaf)) {
        throw "Required package missing: $($Record.filename)"
    }

    $ActualSize = (Get-Item $PackagePath).Length

    if ($ActualSize -ne $Record.bytes) {
        throw "Package size mismatch: $($Record.filename)"
    }

    $ActualHash = (Get-FileHash $PackagePath -Algorithm SHA256).Hash

    if ($ActualHash -ne $Record.sha256) {
        throw "Package SHA256 mismatch: $($Record.filename)"
    }

    Write-Host "Package integrity PASS: $($Record.filename)"
}

$Program = Join-Path $Root "reproduce\restore_packaged_datasets.py"

$Arguments = @(
    "-X", "utf8",
    $Program,
    "--packages", $Packages,
    "--output", $Output,
    "--group", $Group
)

if ($VerifyOnly) {
    $Arguments += "--verify-only"
}

& $Python @Arguments

if ($LASTEXITCODE -ne 0) {
    throw "Dataset restoration failed."
}
