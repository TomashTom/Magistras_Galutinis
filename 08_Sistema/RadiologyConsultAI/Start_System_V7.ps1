param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$App = $PSScriptRoot
$Service = Join-Path $App "ai-service"
$Web = Join-Path $App "RadiologyConsultAI.Web"
$Tools = Join-Path $App "deployment_tools"

$Python = Join-Path $Service ".venv\Scripts\python.exe"
$Dotnet = Join-Path $env:ProgramFiles "dotnet\dotnet.exe"
$Project = Join-Path $Web "RadiologyConsultAI.Web.csproj"

$ApiUrl = "http://127.0.0.1:8000"
$WebUrl = "http://localhost:5027"

$Runtime = Join-Path $App "system_runtime"
$Logs = Join-Path $Runtime "logs"
$StatePath = Join-Path $Runtime "system_processes.json"

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"

$ApiProcess = $null
$WebProcess = $null

$Mutex = New-Object System.Threading.Mutex(
    $false,
    "Local\RadiologyConsultAI_FusionV6_Startup"
)

$LockAcquired = $false

function Assert-PortFree {
    param([int]$Port)

    $Listeners = @(
        Get-NetTCPConnection `
            -LocalPort $Port `
            -State Listen `
            -ErrorAction SilentlyContinue
    )

    if ($Listeners.Count -gt 0) {
        throw "Port $Port is already occupied. Startup cancelled."
    }
}

function Get-ListenerPid {
    param([int]$Port)

    $Listener = Get-NetTCPConnection `
        -LocalPort $Port `
        -State Listen `
        -ErrorAction Stop |
        Select-Object -First 1

    return [int]$Listener.OwningProcess
}

function Stop-OwnedTree {
    param($Process)

    if ($null -eq $Process) {
        return
    }

    $Process.Refresh()

    if (-not $Process.HasExited) {
        & "$env:SystemRoot\System32\taskkill.exe" `
            /PID $Process.Id /T /F 2>&1 |
            Out-Null
    }
}

function Wait-Api {
    param($Process)

    $Deadline = (Get-Date).AddSeconds(180)

    while ((Get-Date) -lt $Deadline) {

        $Process.Refresh()

        if ($Process.HasExited) {
            throw "FastAPI exited. Check API logs."
        }

        $Health = $null

        try {
            $Health = Invoke-RestMethod `
                -Uri "$ApiUrl/health" `
                -TimeoutSec 5 `
                -ErrorAction Stop
        }
        catch {
            Start-Sleep -Seconds 2
            continue
        }

        $Expected = @{
            status = "ok"
            device = "cuda:0"
            version = "7.0"
            pipeline = "FUSION_V7_K5"
            classifier = "MIX_G"
            diagnosticMethod = "V7_K5_ABCD_HGB"
            diagnosticThreshold = 0.30
            featureCount = 84
            researchOnly = $true
            scoreIsCalibrated = $false
            detector = "MIX_FULL_HYBRID"
            anatomy = "MIX_E"
            gradcam = "CAM_A"
            zoneFusion = "Z08_FULL_EQUAL"
            integrityVerification = $true
            clinicalValidationCompleted = $false
        }

        foreach ($Key in $Expected.Keys) {

            if ($Health.$Key -ne $Expected[$Key]) {
                throw "Unexpected FastAPI health value: $Key"
            }
        }

        return $Health
    }

    throw "FastAPI startup timeout."
}

function Wait-Web {
    param($Process)

    $Deadline = (Get-Date).AddSeconds(120)

    while ((Get-Date) -lt $Deadline) {

        $Process.Refresh()

        if ($Process.HasExited) {
            throw "ASP.NET exited. Check web logs."
        }

        try {
            $Response = Invoke-WebRequest `
                -Uri $WebUrl `
                -TimeoutSec 5 `
                -UseBasicParsing `
                -ErrorAction Stop

            if ($Response.StatusCode -eq 200) {
                return
            }
        }
        catch {
            Start-Sleep -Seconds 2
        }
    }

    throw "ASP.NET startup timeout."
}

try {

    $LockAcquired = $Mutex.WaitOne(0)

    if (-not $LockAcquired) {
        throw "Another startup operation is running."
    }

    Write-Host "=================================================="
    Write-Host "RADIOLOGY CONSULT AI - FULL FUSION V7"
    Write-Host "=================================================="

    Write-Host "`n[1/8] SYSTEM PREREQUISITES"

    foreach ($Path in @($Python, $Dotnet, $Project)) {

        if (-not (Test-Path $Path -PathType Leaf)) {
            throw "Required file not found: $Path"
        }
    }

    $VerificationPath = Join-Path $Tools `
        "independent_python_final_verification.json"

    $Verification = Get-Content `
        $VerificationPath -Raw |
        ConvertFrom-Json

    if ($Verification.status -ne "PASS") {
        throw "Independent Python verification is missing."
    }

    $SqlService = Get-Service `
        -Name "MSSQLSERVER" `
        -ErrorAction Stop

    if ($SqlService.Status -ne "Running") {
        throw "Default SQL Server service is not running."
    }

    Write-Host "Python: PASS"
    Write-Host ".NET: PASS"
    Write-Host "SQL Server service: PASS"

    Write-Host "`n[2/8] DATABASE CONNECTION"

    $DatabaseConfig = Join-Path $App "system_runtime\database_config.json"

    if (-not (Test-Path $DatabaseConfig -PathType Leaf)) {
        throw "Run Setup.ps1 to configure the database."
    }

    $SelectedDatabase = [string](
        (Get-Content $DatabaseConfig -Raw | ConvertFrom-Json).database
    )

    if ($SelectedDatabase -notin @(
        "RadiologyConsultAI_FusionV6",
        "RadiologyConsultAI_FusionV6_Clean",
        "RadiologyConsultAI_FusionV7",
        "RadiologyConsultAI_FusionV7_Clean"
    )) {
        throw "Unsupported database configuration."
    }

    $ConnectionString = "Server=.;Database=$SelectedDatabase;Trusted_Connection=True;TrustServerCertificate=True;"

    $Builder = New-Object `
        System.Data.SqlClient.SqlConnectionStringBuilder `
        $ConnectionString

    if ($Builder.InitialCatalog -ne $SelectedDatabase) {
        throw "Unexpected database name."
    }

    $Builder["Connect Timeout"] = 10

    $Sql = New-Object `
        System.Data.SqlClient.SqlConnection `
        $Builder.ConnectionString

    try {
        $Sql.Open()

        $Command = $Sql.CreateCommand()
        $Command.CommandText = "SELECT DB_NAME()"

        $Database = [string]$Command.ExecuteScalar()

        if ($Database -ne $SelectedDatabase) {
            throw "Connected to an unexpected database."
        }

        Write-Host "Database:" $Database
        Write-Host "Database connection: PASS"
    }
    finally {
        $Sql.Dispose()
    }

    Write-Host "`n[3/8] PORT VERIFICATION"

    Assert-PortFree -Port 8000
    Assert-PortFree -Port 5027

    Write-Host "Port 8000: FREE"
    Write-Host "Port 5027: FREE"

    New-Item -ItemType Directory `
        -Path $Logs -Force | Out-Null

    if (-not (Test-Path $StatePath)) {
        throw "Active system registry is missing."
    }

    $PreviousState = Get-Content `
        $StatePath -Raw -ErrorAction Stop |
        ConvertFrom-Json -ErrorAction Stop

    if (
        $PreviousState.status -ne "STOPPED" -or
        $PreviousState.application_root -ne $App
    ) {
        throw "Previous system registry is not valid for startup."
    }

    $Archive = Join-Path $Runtime `
        "previous_processes_$Stamp.json"

    if (Test-Path $Archive) {
        throw "Previous registry archive already exists."
    }

    $PreviousRegistryHash = (
        Get-FileHash $StatePath -Algorithm SHA256
    ).Hash

    Copy-Item $StatePath $Archive -ErrorAction Stop

    if (
        (Get-FileHash $Archive -Algorithm SHA256).Hash -ne
            $PreviousRegistryHash -or
        (Get-FileHash $StatePath -Algorithm SHA256).Hash -ne
            $PreviousRegistryHash
    ) {
        throw "Previous registry archive integrity mismatch."
    }

    Write-Host "Previous registry: PRESERVED"

    Write-Host "`n[4/8] ASP.NET BUILD"

    $BuildLog = Join-Path $Logs "build_$Stamp.log"

    & $Dotnet build $Project `
        /p:CustomAfterMicrosoftCommonTargets= `
        /p:CustomBeforeMicrosoftCommonTargets= `
        --verbosity quiet `
        --nologo *> $BuildLog

    if ($LASTEXITCODE -ne 0) {
        throw "ASP.NET build failed. See $BuildLog"
    }

    $WebDll = Join-Path $Web `
        "bin\Debug\net8.0\RadiologyConsultAI.Web.dll"

    if (-not (Test-Path $WebDll)) {
        throw "Compiled ASP.NET assembly not found."
    }

    Write-Host "ASP.NET build: PASS"

    Write-Host "`n[5/8] FASTAPI STARTUP"

    Assert-PortFree -Port 8000

    $ApiOut = Join-Path $Logs "api_$Stamp.stdout.log"
    $ApiErr = Join-Path $Logs "api_$Stamp.stderr.log"

    $ProductionLauncher = Join-Path $Tools "start_fastapi_production_v7.py"
    $GuardSource = Join-Path $Tools "runtime_independence_guard.py"

    $ProductionPreparation = Get-Content `
        (Join-Path $Tools "production_guarded_launcher_preparation_v7.json") `
        -Raw | ConvertFrom-Json

    if ($ProductionPreparation.status -ne "PASS") {
        throw "Production launcher preparation is invalid."
    }

    $ProductionLauncherHash = (
        Get-FileHash $ProductionLauncher -Algorithm SHA256
    ).Hash

    $GuardHash = (
        Get-FileHash $GuardSource -Algorithm SHA256
    ).Hash

    if (
        $ProductionLauncherHash -ne
            $ProductionPreparation.production_launcher_sha256 -or
        $GuardHash -ne
            $ProductionPreparation.guard_sha256
    ) {
        throw "Production launcher or guard integrity mismatch."
    }

    $GuardedSessionId = [guid]::NewGuid().ToString("N")

    $GuardedSessionRoot = Join-Path $Tools "guarded_sessions"
    $GuardedSessionDir = Join-Path $GuardedSessionRoot $GuardedSessionId

    $GuardedSessionPath = Join-Path $GuardedSessionDir "session.json"
    $GuardedAuditPath = Join-Path $GuardedSessionDir "access_audit.json"

    if (Test-Path $GuardedSessionDir) {
        throw "Production session already exists."
    }

    $ApiProcess = Start-Process `
        -FilePath $Python `
        -ArgumentList @(
            "-u",
            ('"' + $ProductionLauncher + '"'),
            "--session-id",
            $GuardedSessionId
        ) `
        -WorkingDirectory $Service `
        -RedirectStandardOutput $ApiOut `
        -RedirectStandardError $ApiErr `
        -WindowStyle Hidden `
        -PassThru

    Write-Host "FastAPI launcher PID:" $ApiProcess.Id
    Write-Host "Waiting for Full Fusion V7..."

    $Health = Wait-Api -Process $ApiProcess
    $ApiPid = Get-ListenerPid -Port 8000

    $GuardedSession = Get-Content `
        $GuardedSessionPath -Raw | ConvertFrom-Json

    if (
        $GuardedSession.status -ne "STARTING" -or
        $GuardedSession.guard_installed -ne $true -or
        $GuardedSession.deployment_version -ne "7.0" -or
        $GuardedSession.deployment_manifest_sha256 -ne
            $ProductionPreparation.deployment_manifest_sha256 -or
        $GuardedSession.application_root -ne $App -or
        $GuardedSession.process_id -ne $ApiPid -or
        $GuardedSession.launcher_sha256 -ne $ProductionLauncherHash -or
        $GuardedSession.guard_sha256 -ne $GuardHash -or
        $GuardedSession.environment.python_executable -ne $Python
    ) {
        throw "Guarded FastAPI session verification failed."
    }

    if (
        @($GuardedSession.environment.forbidden_sys_path_entries).Count -ne 0 -or
        @($GuardedSession.environment.forbidden_loaded_modules).Count -ne 0
    ) {
        throw "Forbidden Python environment references detected."
    }

    $ApiCim = Get-CimInstance Win32_Process `
        -Filter "ProcessId = $ApiPid"

    if (-not $ApiCim) {
        throw "Guarded FastAPI process not found."
    }

    if (
        $ApiPid -ne $ApiProcess.Id -and
        (
            $ApiCim.ParentProcessId -ne $ApiProcess.Id -or
            $GuardedSession.parent_process_id -ne $ApiProcess.Id
        )
    ) {
        throw "Unexpected guarded FastAPI process hierarchy."
    }

    if (
        $ApiCim.CommandLine -notmatch
            [regex]::Escape($ProductionLauncher) -or
        $ApiCim.CommandLine -notmatch
            ('--session-id\s+' + [regex]::Escape($GuardedSessionId) + '(?:\s|$)')
    ) {
        throw "Unexpected guarded FastAPI command line."
    }

    $GuardedSessionHash = (
        Get-FileHash $GuardedSessionPath -Algorithm SHA256
    ).Hash

    Write-Host "Runtime independence guard: ACTIVE"
    Write-Host "Guarded session identity: PASS"

    Write-Host "FastAPI listener PID:" $ApiPid
    Write-Host "Full Fusion V7 health: 16/16 PASS"

    Write-Host "`n[6/8] ASP.NET STARTUP"

    Assert-PortFree -Port 5027

    $WebOut = Join-Path $Logs "web_$Stamp.stdout.log"
    $WebErr = Join-Path $Logs "web_$Stamp.stderr.log"

    $OldEnvironment = $env:ASPNETCORE_ENVIRONMENT

    try {
        $PreviousConnection = $env:ConnectionStrings__DefaultConnection
        $PreviousSelectedDatabase = $env:RADIOLOGYCONSULTAI_DATABASE

        $env:ConnectionStrings__DefaultConnection = $ConnectionString
        $env:RADIOLOGYCONSULTAI_DATABASE = $SelectedDatabase
        $env:ASPNETCORE_ENVIRONMENT = "Development"

        $WebProcess = Start-Process `
            -FilePath $Dotnet `
            -ArgumentList @(
                "`"$WebDll`"",
                "--urls",
                $WebUrl
            ) `
            -WorkingDirectory $Web `
            -RedirectStandardOutput $WebOut `
            -RedirectStandardError $WebErr `
            -WindowStyle Hidden `
            -PassThru
    }
    finally {
        $env:ConnectionStrings__DefaultConnection = $PreviousConnection
        $env:RADIOLOGYCONSULTAI_DATABASE = $PreviousSelectedDatabase
        $env:ASPNETCORE_ENVIRONMENT = $OldEnvironment
    }

    Wait-Web -Process $WebProcess

    $WebPid = Get-ListenerPid -Port 5027

    Write-Host "ASP.NET process PID:" $WebProcess.Id
    Write-Host "ASP.NET listener PID:" $WebPid
    Write-Host "Website response: PASS"

    Write-Host "`n[7/8] PROCESS REGISTRATION"

    $State = [ordered]@{
        status = "RUNNING"
        deployment_version = "7.0"
        started_at = (Get-Date).ToString("o")
        application_root = $App
        database = $Database
        api_url = $ApiUrl
        web_url = $WebUrl
        api_launcher_pid = $ApiProcess.Id
        api_launcher_started_at = $ApiProcess.StartTime.ToString("o")
        api_listener_pid = $ApiPid
        api_listener_started_at = (
            Get-Process -Id $ApiPid -ErrorAction Stop
        ).StartTime.ToString("o")
        runtime_guard_active = $true
        guarded_session_id = $GuardedSessionId
        guarded_session_path = $GuardedSessionPath
        guarded_audit_path = $GuardedAuditPath
        guarded_initial_session_sha256 = $GuardedSessionHash
        production_launcher = $ProductionLauncher
        production_launcher_sha256 = $ProductionLauncherHash
        runtime_guard_sha256 = $GuardHash
        web_launcher_pid = $WebProcess.Id
        web_launcher_started_at = $WebProcess.StartTime.ToString("o")
        web_listener_pid = $WebPid
        python_executable = $Python
        dotnet_executable = $Dotnet
        api_stdout = $ApiOut
        api_stderr = $ApiErr
        web_stdout = $WebOut
        web_stderr = $WebErr
        build_log = $BuildLog
        health = $Health
    }

    $State | ConvertTo-Json -Depth 8 |
        Set-Content $StatePath -Encoding UTF8

    Write-Host "Process registry: SAVED"

    Write-Host "`n[8/8] BROWSER"

    if (-not $NoBrowser) {
        try {
            Start-Process $WebUrl
            Write-Host "Browser launch: REQUESTED"
        }
        catch {
            Write-Host "Open website manually: $WebUrl"
        }
    } else {
        Write-Host "Browser launch: SKIPPED"
    }

    Write-Host "`n=================================================="
    Write-Host "FastAPI: RUNNING" -ForegroundColor Green
    Write-Host "ASP.NET: RUNNING" -ForegroundColor Green
    Write-Host "SQL database: CONNECTED" -ForegroundColor Green
    Write-Host "Website: $WebUrl"
    Write-Host "Logs: $Logs"
    Write-Host "STATUS: PASS" -ForegroundColor Green
    Write-Host "=================================================="

}
catch {

    Write-Host "`nSTARTUP ERROR:" `
        $_.Exception.Message -ForegroundColor Red

    Stop-OwnedTree -Process $WebProcess
    Stop-OwnedTree -Process $ApiProcess

    Write-Host "Started process cleanup: ATTEMPTED"
    Write-Host "STATUS: FAIL" -ForegroundColor Red

    throw
}
finally {

    if ($LockAcquired) {
        $Mutex.ReleaseMutex()
    }

    $Mutex.Dispose()
}

