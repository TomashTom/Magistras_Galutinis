param(
    [ValidateSet("SYSTEM", "ALL")]
    [string]$Group = "SYSTEM",

    [ValidateSet("AUTO", "CPU", "CUDA")]
    [string]$Device = "AUTO",

    [string]$LocalPackages = "",

    [string]$Python = "",

    [ValidateSet(
        "RadiologyConsultAI_FusionV6",
        "RadiologyConsultAI_FusionV6_Clean",
        "RadiologyConsultAI_FusionV7",
        "RadiologyConsultAI_FusionV7_Clean"
    )]
    [string]$Database = "RadiologyConsultAI_FusionV6"
)

$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
$App = Join-Path $Root "08_Sistema\RadiologyConsultAI"
$Service = Join-Path $App "ai-service"
$Tools = Join-Path $App "deployment_tools"
$Venv = Join-Path $Service ".venv"
$VenvPython = Join-Path $Venv "Scripts\python.exe"

Set-Location $Root

$DatabaseConfig = Join-Path $App "system_runtime\database_config.json"

if (
    -not $PSBoundParameters.ContainsKey("Database") -and
    (Test-Path $DatabaseConfig -PathType Leaf)
) {
    $Database = [string](
        (Get-Content $DatabaseConfig -Raw | ConvertFrom-Json).database
    )
}

if ($Database -notin @(
    "RadiologyConsultAI_FusionV6",
    "RadiologyConsultAI_FusionV6_Clean",
    "RadiologyConsultAI_FusionV7",
    "RadiologyConsultAI_FusionV7_Clean"
)) {
    throw "Unsupported database configuration."
}


Write-Host "RADIOLOGY CONSULT AI - AUTOMATED SETUP"

$Ports = @(
    Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
        Where-Object { $_.LocalPort -in @(8000, 5027) }
)

if ($Ports.Count -gt 0) {
    throw "Stop the running system before setup."
}

$Active = @(
    Get-CimInstance Win32_Process |
        Where-Object {
            $_.Name -in @("python.exe", "dotnet.exe") -and
            $_.CommandLine -like "*RadiologyConsultAI*"
        }
)

if ($Active.Count -gt 0) {
    throw "RadiologyConsultAI processes are still active."
}

if (-not $LocalPackages) {
    $LocalPackages = Join-Path $Root "results\zenodo_packages"
}

$LocalPackages = [IO.Path]::GetFullPath($LocalPackages)

# Missing packages are obtained from the verified Zenodo release.

Write-Host "`n[1/9] PYTHON ENVIRONMENT"

if (-not (Test-Path $VenvPython)) {

    if (-not $Python) {
        $Launcher = Get-Command py -ErrorAction SilentlyContinue

        if ($Launcher) {
            $Python = & py -3.12 -c "import sys; print(sys.executable)"
        }
        else {
            $Command = Get-Command python -ErrorAction SilentlyContinue

            if (-not $Command) {
                throw "Provide Python 3.12 using -Python."
            }

            $Python = $Command.Source
        }
    }

    & $Python -c "import sys; assert sys.version_info[:2] == (3,12)"

    if ($LASTEXITCODE -ne 0) {
        throw "Python 3.12 is required."
    }

    & $Python -m venv $Venv

    if ($LASTEXITCODE -ne 0) {
        throw "Environment creation failed."
    }
}

& $VenvPython -c "import sys; assert sys.version_info[:2] == (3,12)"

if ($LASTEXITCODE -ne 0) {
    throw "Invalid virtual environment."
}

Write-Host "Python environment: PASS"

Write-Host "`n[2/9] INSTALL DEPENDENCIES"


$SelectedDevice = $Device

if ($SelectedDevice -eq "AUTO") {
    $Nvidia = Get-CimInstance Win32_VideoController |
        Where-Object { $_.Name -match "NVIDIA" }

    $SelectedDevice = if ($Nvidia) { "CUDA" } else { "CPU" }
}

if ($SelectedDevice -eq "CUDA") {

    & $VenvPython -m pip install `
        -r "$Tools\requirements_gpu_locked.txt" `
        --index-url https://download.pytorch.org/whl/cu128 `
        --disable-pip-version-check --quiet

    $CudaOK = ($LASTEXITCODE -eq 0)

    if ($CudaOK) {
        & $VenvPython -c "import torch; assert torch.cuda.is_available(); assert torch.ones(2,device='cuda').sum().item()==2"
        $CudaOK = ($LASTEXITCODE -eq 0)
    }

    if (-not $CudaOK) {
        if ($Device -eq "AUTO") {
            Write-Host "CUDA unavailable. Switching to CPU."
            $SelectedDevice = "CPU"
        }
        else {
            throw "CUDA installation or verification failed."
        }
    }
}

if ($SelectedDevice -eq "CPU") {

    & $VenvPython -m pip install `
        -r "$Tools\requirements_cpu_locked.txt" `
        --index-url https://download.pytorch.org/whl/cpu `
        --disable-pip-version-check --quiet

    if ($LASTEXITCODE -ne 0) {
        throw "CPU dependency installation failed."
    }
}

& $VenvPython -m pip install `
    -r "$Tools\requirements_runtime_locked.txt" `
    --disable-pip-version-check --quiet

if ($LASTEXITCODE -ne 0) {
    throw "Runtime dependency installation failed."
}

& $VenvPython -m pip check

if ($LASTEXITCODE -ne 0) {
    throw "Dependency compatibility check failed."
}

$RuntimeDevice = if ($SelectedDevice -eq "CPU") { "cpu" } else { "cuda:0" }

& $VenvPython -c "import torch,torchvision,ultralytics,fastapi,uvicorn; assert torch.ones(2,device='$RuntimeDevice').sum().item()==2"

if ($LASTEXITCODE -ne 0) {
    throw "Runtime execution verification failed."
}

Write-Host "Selected device: $RuntimeDevice"
Write-Host "Runtime dependencies: PASS"



Write-Host "`n[DOWNLOAD] PREPARE VERIFIED ZENODO PACKAGES"

& $VenvPython "$Root\reproduce\download_zenodo_packages.py" `
    --group $Group `
    --packages $LocalPackages

if ($LASTEXITCODE -ne 0) {
    throw "Zenodo package preparation failed."
}

Write-Host "`n[3/9] RESTORE SUPPORT PACKAGE"

& $VenvPython "$Root\reproduce\install_reproduction_support.py" `
    --packages $LocalPackages

if ($LASTEXITCODE -ne 0) {
    throw "Support package restoration failed."
}

Write-Host "`n[4/9] RESTORE MODEL WEIGHTS"

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$Work = Join-Path $Root "results\setup\runs\$Group-$Stamp"
$Extracted = Join-Path $Work "packages"
$Restored = Join-Path $Work "restored_weights"

& $VenvPython "$Root\reproduce\download_model_packages.py" `
    --group $Group `
    --local-packages $LocalPackages `
    --output $Extracted

if ($LASTEXITCODE -ne 0) {
    throw "Model package preparation failed."
}

& $VenvPython "$Root\reproduce\prepare_model_weights.py" `
    --group $Group `
    --package $Extracted `
    --output $Restored

if ($LASTEXITCODE -ne 0) {
    throw "Model weight restoration failed."
}

& $VenvPython "$Root\reproduce\install_system_weights.py" `
    --restored $Restored

if ($LASTEXITCODE -ne 0) {
    throw "System weight installation failed."
}

Write-Host "`n[5/9] INSTALL RUNTIME ARTIFACTS"

& $VenvPython "$Root\reproduce\install_runtime_artifacts.py" `
    --packages $LocalPackages

if ($LASTEXITCODE -ne 0) {
    throw "Runtime artifact installation failed."
}

Write-Host "`n[6/9] INITIALIZE SYSTEM REGISTRY"

$Runtime = Join-Path $App "system_runtime"
$StatePath = Join-Path $Runtime "system_processes.json"

New-Item -ItemType Directory -Path $Runtime -Force |
    Out-Null

if (Test-Path $StatePath) {
    $State = Get-Content $StatePath -Raw |
        ConvertFrom-Json

    if (
        $State.status -ne "STOPPED" -or
        $State.application_root -ne $App
    ) {
        throw "Existing registry requires migration review."
    }
}
else {
    [ordered]@{
        status = "STOPPED"
        application_root = $App
        initialization_reason = "FIRST_INSTALLATION"
        initialized_at = (Get-Date).ToString("o")
    } |
        ConvertTo-Json |
        Set-Content $StatePath -Encoding UTF8
}

Write-Host "System registry: PASS"


Write-Host "`n[7/9] INITIALIZE DATABASE"

$DatabaseInitializer = Join-Path $Root `
    "08_Sistema\RadiologyConsultAI\deployment_tools\Initialize_Database.ps1"

Write-Host "Selected database: $Database"

& $DatabaseInitializer `
    -Server "." `
    -Database $Database



Write-Host "`n[8/9] BUILD DOTNET APPLICATION"

$Solution = Get-ChildItem $App -Filter "*.sln" -File |
    Select-Object -First 1

if (-not $Solution) {
    throw "Solution file not found."
}

$env:EnableProjectDataOnBuild = "false"

dotnet build $Solution.FullName `
    -p:EnableProjectDataOnBuild=false `
    --verbosity quiet

if ($LASTEXITCODE -ne 0) {
    throw "DOTNET build failed."
}

Write-Host "DOTNET build: PASS"


[ordered]@{
    schema_version = 1
    device = $RuntimeDevice
} | ConvertTo-Json |
    Set-Content (Join-Path $Runtime "device_config.json") -Encoding UTF8

Write-Host "`n[9/9] INITIALIZE RUNTIME VERIFICATION"

Push-Location $App

try {
    & $VenvPython "$Tools\initialize_runtime.py"

    if ($LASTEXITCODE -ne 0) {
        throw "Runtime initialization failed."
    }
}
finally {
    Pop-Location
}

if ($LASTEXITCODE -ne 0) {
    throw "Runtime initialization failed."
}

Write-Host "Runtime verification: PASS"

[ordered]@{
    schema_version = 1
    database = $Database
} | ConvertTo-Json |
    Set-Content $DatabaseConfig -Encoding UTF8

Write-Host "Database configuration saved: PASS"


Write-Host "`n=========================================="
Write-Host "Group: $Group"
Write-Host "Restored weights: $Restored"
Write-Host "System started: NO"
Write-Host "Database provisioning: VERIFIED"
Write-Host "STATUS: SETUP_COMPONENTS_READY"
Write-Host "=========================================="
