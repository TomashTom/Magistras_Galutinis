param(
    [ValidateSet(
        "METRICS",
        "TEST",
        "TRAINING",
        "CLASSIFICATION",
        "OPTIMIZATION",
        "MODELS",
        "EXPERIMENTS",
        "SCIENTIFIC",
        "SENSITIVITY",
        "VERIFY"
    )]
    [string]$Mode = "METRICS",

    [string]$Dataset = "",

    [string]$Sources = "",

    [string]$Supplemental = "",

    [string]$Predictions = "",

    [string]$SourceRoot = "",

    [string]$Python = "",

    [string]$Output = ""
)

$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
$Repro = Join-Path $Root "reproduce"

Set-Location $Root

if (-not $Python) {
    $Python = Join-Path $Root `
        "08_Sistema\RadiologyConsultAI\ai-service\.venv\Scripts\python.exe"
}

if (-not (Test-Path $Python -PathType Leaf)) {
    throw "Python environment not found. Run Setup.ps1 or provide -Python."
}

if (-not $Output) {
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"

    $Output = Join-Path $Root `
        "results\reproduction\$Mode-$Stamp"
}

$Output = [IO.Path]::GetFullPath($Output)

if (Test-Path $Output) {
    throw "Output directory already exists: $Output"
}

function Assert-RequiredPath {
    param(
        [string]$Path,
        [string]$Argument
    )

    if (-not $Path -or -not (Test-Path $Path)) {
        throw "Missing or invalid argument: $Argument"
    }
}

Write-Host "=========================================="
Write-Host "FULL FUSION V6 - REPRODUCTION"
Write-Host "=========================================="
Write-Host "Mode: $Mode"

switch ($Mode) {

    { $_ -in @(
        "MODELS",
        "EXPERIMENTS",
        "SCIENTIFIC",
        "SENSITIVITY",
        "VERIFY"
    ) } {

        $Arguments = @(
            "$Repro\reproduction_extended.py",
            "--mode", $Mode,
            "--output", $Output
        )

        break
    }


    "METRICS" {

        $Arguments = @(
            "$Repro\recalculate_final_metrics.py",
            "--output", $Output
        )

        if ($Predictions) {
            Assert-RequiredPath $Predictions "-Predictions"
            $Arguments += @("--predictions", $Predictions)
        }
    }

    "TEST" {

        Assert-RequiredPath $Sources "-Sources"

        if (-not $Dataset) {
            $Dataset = "TEST1016"
        }

        $Arguments = @(
            "$Repro\prepare_datasets.py",
            "--dataset", $Dataset,
            "--sources", $Sources,
            "--output", $Output
        )
    }

    "TRAINING" {

        Assert-RequiredPath $Sources "-Sources"
        Assert-RequiredPath $Supplemental "-Supplemental"

        if (-not $Dataset) {
            $Dataset = "ALL"
        }

        $Arguments = @(
            "$Repro\prepare_training_datasets.py",
            "--dataset", $Dataset,
            "--sources", $Sources,
            "--supplemental", $Supplemental,
            "--output", $Output
        )
    }

    "CLASSIFICATION" {

        Assert-RequiredPath $Sources "-Sources"
        Assert-RequiredPath $Supplemental "-Supplemental"

        if (-not $Dataset) {
            $Dataset = "ALL"
        }

        $Arguments = @(
            "$Repro\prepare_classification_datasets.py",
            "--dataset", $Dataset,
            "--sources", $Sources,
            "--supplemental", $Supplemental,
            "--output", $Output
        )
    }

    "OPTIMIZATION" {

        Assert-RequiredPath $SourceRoot "-SourceRoot"

        if (-not $Dataset) {
            $Dataset = "ALL"
        }

        $Arguments = @(
            "$Repro\prepare_optimization_artifacts.py",
            "--component", $Dataset,
            "--source-root", $SourceRoot,
            "--output", $Output
        )
    }
}

if (-not (Test-Path $Arguments[0] -PathType Leaf)) {
    throw "Reproduction program not found: $($Arguments[0])"
}

Write-Host "Dataset/component: $Dataset"
Write-Host "Output: $Output"
Write-Host ""

& $Python @Arguments

if ($LASTEXITCODE -ne 0) {
    throw "Reproduction failed."
}

Write-Host ""
Write-Host "=========================================="
Write-Host "Mode: $Mode"
Write-Host "Output: $Output"
Write-Host "Model retraining performed: NO"
Write-Host "New inference performed: NO"
Write-Host "STATUS: REPRODUCTION_MODE_COMPLETED"
Write-Host "=========================================="
