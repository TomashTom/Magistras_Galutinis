param(
    [ValidateRange(10,600)]
    [int]$TimeoutSeconds = 120
)

$ErrorActionPreference = "Stop"

$App = $PSScriptRoot
$Tools = Join-Path $App "deployment_tools"
$Runtime = Join-Path $App "system_runtime"
$StatePath = Join-Path $Runtime "system_processes.json"

$Python = Join-Path $App "ai-service\.venv\Scripts\python.exe"
$Helper = Join-Path $Tools "console_shutdown.py"

$Mutex = New-Object System.Threading.Mutex(
    $false,
    "Local\RadiologyConsultAI_FusionV6_Startup"
)

$LockAcquired = $false
$ShutdownStarted = $false
$State = $null
$Results = [ordered]@{}

function Get-PortOwners {
    param([int]$Port)

    Get-NetTCPConnection `
        -LocalPort $Port `
        -State Listen `
        -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess |
        Sort-Object -Unique
}

function Get-ProcessIdentity {
    param([int]$ProcessId)

    $Process = Get-Process `
        -Id $ProcessId `
        -ErrorAction Stop

    $Cim = Get-CimInstance Win32_Process `
        -Filter "ProcessId = $ProcessId"

    if (-not $Cim -or -not $Cim.ExecutablePath) {
        throw "Cannot identify process $ProcessId."
    }

    return [pscustomobject]@{
        process_id = $ProcessId
        started_at = $Process.StartTime.ToString("o")
        executable_path = $Cim.ExecutablePath
        command_line = $Cim.CommandLine
        parent_process_id = [int]$Cim.ParentProcessId
    }
}

function Assert-Identity {
    param($Expected)

    $Actual = Get-ProcessIdentity `
        -ProcessId $Expected.process_id

    foreach ($Field in @(
        "started_at",
        "executable_path",
        "command_line",
        "parent_process_id"
    )) {
        if ($Actual.$Field -ne $Expected.$Field) {
            throw "Process identity changed: $($Expected.process_id)"
        }
    }
}

function Assert-PortOwner {
    param(
        [int]$Port,
        [int]$ExpectedPid
    )

    $Owners = @(Get-PortOwners -Port $Port)

    if (
        $Owners.Count -ne 1 -or
        $Owners[0] -ne $ExpectedPid
    ) {
        throw "Unexpected port ownership: $Port"
    }
}

function Invoke-ConsoleHelper {
    param(
        [int]$TargetPid,
        [int[]]$AllowedPids,
        [switch]$InspectOnly
    )

    $Arguments = @(
        $Helper,
        "--pid",
        "$TargetPid",
        "--allowed-pids"
    )

    foreach ($ProcessId in $AllowedPids) {
        $Arguments += "$ProcessId"
    }

    if ($InspectOnly) {
        $Arguments += "--inspect-only"
    }

    $Raw = & $Python @Arguments
    $ExitCode = $LASTEXITCODE

    $Result = $Raw | ConvertFrom-Json

    if (
        $ExitCode -ne 0 -or
        $Result.status -ne "PASS" -or
        @($Result.unexpected_processes).Count -ne 0
    ) {
        throw "Console operation failed for PID $TargetPid."
    }

    if ($InspectOnly -and $Result.signal_sent) {
        throw "Unexpected shutdown signal during inspection."
    }

    if (-not $InspectOnly -and -not $Result.signal_sent) {
        throw "Shutdown signal was not sent."
    }

    return $Result
}

function Wait-OwnedExit {
    param(
        [object[]]$Identities,
        [int]$Port
    )

    $Deadline = (Get-Date).AddSeconds($TimeoutSeconds)

    while ((Get-Date) -lt $Deadline) {

        $Remaining = @()

        foreach ($Identity in $Identities) {

            $Process = Get-Process `
                -Id $Identity.process_id `
                -ErrorAction SilentlyContinue

            if ($Process) {

                if (
                    $Process.StartTime.ToString("o") -eq
                    $Identity.started_at
                ) {
                    $Remaining += $Identity.process_id
                }
            }
        }

        $Owners = @(Get-PortOwners -Port $Port)

        if (
            $Remaining.Count -eq 0 -and
            $Owners.Count -eq 0
        ) {
            return
        }

        Start-Sleep -Seconds 1
    }

    throw "Graceful shutdown timeout on port $Port."
}

function Save-State {
    param($Value)

    $Temporary = "$StatePath.tmp"

    $Value | ConvertTo-Json -Depth 15 |
        Set-Content $Temporary -Encoding UTF8

    Move-Item $Temporary $StatePath -Force
}

try {

    $LockAcquired = $Mutex.WaitOne(0)

    if (-not $LockAcquired) {
        throw "Another startup or shutdown operation is running."
    }

    Write-Host "=================================================="
    Write-Host "RADIOLOGY CONSULT AI - SYSTEM SHUTDOWN"
    Write-Host "=================================================="

    Write-Host "`n[1/8] SYSTEM REGISTRY"

    if (-not (Test-Path $StatePath)) {

        if (
            @(Get-PortOwners -Port 8000).Count -eq 0 -and
            @(Get-PortOwners -Port 5027).Count -eq 0
        ) {
            Write-Host "System is not registered as running."
            Write-Host "STATUS: ALREADY STOPPED"
            return
        }

        throw "Registry missing while system ports are occupied."
    }

    $State = Get-Content $StatePath -Raw |
        ConvertFrom-Json

    if ($State.application_root -ne $App) {
        throw "Unexpected application root."
    }

    if ($State.status -eq "STOPPED") {

        if (
            @(Get-PortOwners -Port 8000).Count -eq 0 -and
            @(Get-PortOwners -Port 5027).Count -eq 0
        ) {
            Write-Host "System is already stopped."
            Write-Host "STATUS: ALREADY STOPPED"
            return
        }

        throw "Stopped registry conflicts with occupied ports."
    }

    if ($State.status -ne "RUNNING") {
        throw "Unexpected system state: $($State.status)"
    }

    foreach ($Path in @($Python, $Helper)) {
        if (-not (Test-Path $Path -PathType Leaf)) {
            throw "Required file missing: $Path"
        }
    }

    $RegistryHash = (
        Get-FileHash $StatePath -Algorithm SHA256
    ).Hash

    Write-Host "System registry: PASS"

    Write-Host "`n[2/8] PROCESS IDENTITY"

    $ApiLauncher = Get-ProcessIdentity `
        -ProcessId $State.api_launcher_pid

    $ApiListener = Get-ProcessIdentity `
        -ProcessId $State.api_listener_pid

    $WebProcess = Get-ProcessIdentity `
        -ProcessId $State.web_launcher_pid

    if (
        [datetime]$ApiLauncher.started_at -ne
        [datetime]$State.api_launcher_started_at
    ) {
        throw "FastAPI launcher start time mismatch."
    }

    if (
        [datetime]$WebProcess.started_at -ne
        [datetime]$State.web_launcher_started_at
    ) {
        throw "ASP.NET start time mismatch."
    }

    if ($ApiLauncher.executable_path -ne $Python) {
        throw "Unexpected Python launcher executable."
    }

    if ($WebProcess.executable_path -ne $State.dotnet_executable) {
        throw "Unexpected ASP.NET executable."
    }

    if (
        $ApiListener.process_id -ne $ApiLauncher.process_id -and
        $ApiListener.parent_process_id -ne $ApiLauncher.process_id
    ) {
        throw "Unexpected FastAPI process hierarchy."
    }

    if (
        [datetime]$ApiListener.started_at -lt
        [datetime]$ApiLauncher.started_at
    ) {
        throw "Unexpected FastAPI listener creation time."
    }

    if ($WebProcess.process_id -ne $State.web_listener_pid) {
        throw "Unexpected ASP.NET listener."
    }

    $ExpectedDll = Join-Path $App `
        "RadiologyConsultAI.Web\bin\Debug\net8.0\RadiologyConsultAI.Web.dll"

    if (
        $WebProcess.command_line.IndexOf(
            $ExpectedDll,
            [StringComparison]::OrdinalIgnoreCase
        ) -lt 0
    ) {
        throw "Unexpected ASP.NET application assembly."
    }

    if (
        $State.runtime_guard_active -ne $true -or
        $State.guarded_session_id -notmatch '^[a-f0-9]{32}$'
    ) {
        throw "Missing or invalid guarded production session."
    }

    $ExpectedLauncher = Join-Path $Tools "start_fastapi_production.py"

    $ExpectedSessionDir = Join-Path `
        (Join-Path $Tools "guarded_sessions") `
        $State.guarded_session_id

    $ExpectedSessionPath = Join-Path $ExpectedSessionDir "session.json"
    $ExpectedAuditPath = Join-Path $ExpectedSessionDir "access_audit.json"

    if (
        $State.production_launcher -ne $ExpectedLauncher -or
        $State.guarded_session_path -ne $ExpectedSessionPath -or
        $State.guarded_audit_path -ne $ExpectedAuditPath
    ) {
        throw "Unexpected guarded production paths."
    }

    if (
        (Get-FileHash $ExpectedLauncher -Algorithm SHA256).Hash -ne
            $State.production_launcher_sha256 -or
        (Get-FileHash `
            (Join-Path $Tools "runtime_independence_guard.py") `
            -Algorithm SHA256).Hash -ne
            $State.runtime_guard_sha256
    ) {
        throw "Production launcher or guard integrity mismatch."
    }

    if (
        (Get-FileHash $ExpectedSessionPath -Algorithm SHA256).Hash -ne
            $State.guarded_initial_session_sha256
    ) {
        throw "Guarded session integrity mismatch."
    }

    $InitialGuardedSession = Get-Content `
        $ExpectedSessionPath -Raw | ConvertFrom-Json

    if (
        $InitialGuardedSession.status -ne "STARTING" -or
        $InitialGuardedSession.guard_installed -ne $true -or
        $InitialGuardedSession.process_id -ne $State.api_listener_pid -or
        $InitialGuardedSession.application_root -ne $App -or
        $InitialGuardedSession.guard_sha256 -ne $State.runtime_guard_sha256 -or
        $InitialGuardedSession.launcher_sha256 -ne $State.production_launcher_sha256
    ) {
        throw "Invalid guarded session identity."
    }

    if (
        (Get-Process -Id $State.api_listener_pid -ErrorAction Stop).StartTime.ToUniversalTime().Ticks -ne
    ([datetimeoffset]$State.api_listener_started_at).UtcDateTime.Ticks
    ) {
        throw "FastAPI listener creation time mismatch."
    }

    foreach ($Identity in @($ApiLauncher, $ApiListener)) {

        if (
            $Identity.command_line -notmatch
                [regex]::Escape($ExpectedLauncher) -or
            $Identity.command_line -notmatch
                ('--session-id\s+' + [regex]::Escape($State.guarded_session_id) + '(?:\s|$)')
        ) {
            throw "Unexpected guarded FastAPI command line."
        }
    }

    Write-Host "Guarded production session: VERIFIED"

    $EnvironmentReport = Get-Content `
        (Join-Path $Tools "python_environment_inventory.json") `
        -Raw | ConvertFrom-Json

    $AllowedExecutables = @(
        $Python,
        $EnvironmentReport.base_python_executable
    )

    if ($ApiListener.executable_path -notin $AllowedExecutables) {
        throw "Unexpected FastAPI listener executable."
    }

    Write-Host "FastAPI launcher identity: PASS"
    Write-Host "FastAPI listener identity: PASS"
    Write-Host "ASP.NET identity: PASS"

    Write-Host "`n[3/8] PORT AND CONSOLE SAFETY"

    Assert-PortOwner -Port 8000 `
        -ExpectedPid $ApiListener.process_id

    Assert-PortOwner -Port 5027 `
        -ExpectedPid $WebProcess.process_id

    $ApiIds = @(
        $ApiLauncher.process_id,
        $ApiListener.process_id |
            Sort-Object -Unique
    )

    $WebIds = @($WebProcess.process_id)

    $ApiInspection = Invoke-ConsoleHelper `
        -TargetPid $ApiListener.process_id `
        -AllowedPids $ApiIds `
        -InspectOnly

    $WebInspection = Invoke-ConsoleHelper `
        -TargetPid $WebProcess.process_id `
        -AllowedPids $WebIds `
        -InspectOnly

    $Shared = @(
        $ApiInspection.console_processes |
            Where-Object {
                $_ -in $WebInspection.console_processes
            }
    )

    if ($Shared.Count -ne 0) {
        throw "Server consoles are not isolated."
    }

    $Results.api_console_inspection = $ApiInspection
    $Results.web_console_inspection = $WebInspection

    $SqlBefore = Get-Service -Name "MSSQLSERVER"

    if ($SqlBefore.Status -ne "Running") {
        throw "SQL Server is not running."
    }

    Write-Host "Port ownership: PASS"
    Write-Host "Console isolation: PASS"
    Write-Host "Unexpected console processes: 0"

    Write-Host "`n[4/8] ASP.NET SHUTDOWN"

    Assert-Identity -Expected $WebProcess

    Assert-PortOwner -Port 5027 `
        -ExpectedPid $WebProcess.process_id

    $ShutdownStarted = $true

    $Results.web_shutdown = Invoke-ConsoleHelper `
        -TargetPid $WebProcess.process_id `
        -AllowedPids $WebIds

    Wait-OwnedExit `
        -Identities @($WebProcess) `
        -Port 5027

    Write-Host "ASP.NET shutdown signal: SENT"
    Write-Host "ASP.NET process: EXITED"
    Write-Host "Port 5027: FREE"

    Write-Host "`n[5/8] FASTAPI SHUTDOWN"

    Assert-Identity -Expected $ApiLauncher
    Assert-Identity -Expected $ApiListener

    Assert-PortOwner -Port 8000 `
        -ExpectedPid $ApiListener.process_id

    $Results.api_shutdown = Invoke-ConsoleHelper `
        -TargetPid $ApiListener.process_id `
        -AllowedPids $ApiIds

    Wait-OwnedExit `
        -Identities @($ApiLauncher, $ApiListener) `
        -Port 8000

    Write-Host "FastAPI shutdown signal: SENT"
    Write-Host "FastAPI processes: EXITED"
    Write-Host "Port 8000: FREE"

    Write-Host "`n[6/8] SHUTDOWN VERIFICATION"

    foreach ($Port in @(8000, 5027)) {

        if (@(Get-PortOwners -Port $Port).Count -ne 0) {
            throw "Port $Port is still occupied."
        }
    }

    $SqlAfter = Get-Service -Name "MSSQLSERVER"

    if ($SqlAfter.Status -ne "Running") {
        throw "SQL Server is no longer running."
    }

    Write-Host "System ports: FREE"
    Write-Host "SQL Server: RUNNING"

    Write-Host "`n[7/8] SHUTDOWN LOGS"

    $ApiLog = Get-Content $State.api_stderr -Raw

    $ApiShutdownLogged = (
        $ApiLog -match "Application shutdown complete"
    )

    $ApiFinishedLogged = (
        $ApiLog -match "Finished server process"
    )

    $WebLog = Get-Content $State.web_stdout -Raw

    $WebShutdownLogged = (
        $WebLog -match "Application is shutting down"
    )

    Write-Host "FastAPI shutdown complete logged:" $ApiShutdownLogged
    Write-Host "FastAPI server exit logged:" $ApiFinishedLogged
    Write-Host "ASP.NET shutdown logged:" $WebShutdownLogged

    $GracefulVerified = (
        $ApiShutdownLogged -and
        $ApiFinishedLogged -and
        $WebShutdownLogged
    )

    $GuardedAuditVerified = $false
    $GuardedAuditError = $null
    $GuardedBlockedAccessCount = $null
    $GuardedFinalSessionHash = $null
    $GuardedAccessAuditHash = $null

    try {

        $FinalGuardedSession = Get-Content `
            $ExpectedSessionPath -Raw -ErrorAction Stop |
            ConvertFrom-Json -ErrorAction Stop

        $GuardedAudit = Get-Content `
            $ExpectedAuditPath -Raw -ErrorAction Stop |
            ConvertFrom-Json -ErrorAction Stop

        $GuardedBlockedAccessCount = $GuardedAudit.blocked_access_count

        $GuardedAuditVerified = (
            $FinalGuardedSession.status -eq "EXITED" -and
            $FinalGuardedSession.shutdown_reason -eq "KEYBOARD_INTERRUPT" -and
            $FinalGuardedSession.lifespan_shutdown_completed -eq $true -and
            $FinalGuardedSession.process_id -eq $State.api_listener_pid -and
            $FinalGuardedSession.guard_sha256 -eq $State.runtime_guard_sha256 -and
            $FinalGuardedSession.launcher_sha256 -eq $State.production_launcher_sha256 -and
            $GuardedAudit.status -eq "AUDIT_COMPLETE" -and
            $GuardedAudit.process_id -eq $State.api_listener_pid -and
            $GuardedAudit.application_root -eq $App -and
            $GuardedAudit.guard_installed -eq $true -and
            $GuardedAudit.environment_valid -eq $true -and
            $null -ne $GuardedAudit.blocked_access_count -and
            $GuardedAudit.blocked_access_count -eq 0 -and
            $GuardedAudit.blocked_unique_paths -eq 0 -and
            $GuardedAudit.local_fusion_unique_paths -gt 0 -and
            $GuardedAudit.environment.python_executable -eq $Python -and
            @($GuardedAudit.environment.forbidden_sys_path_entries).Count -eq 0 -and
            @($GuardedAudit.environment.forbidden_loaded_modules).Count -eq 0
        )

        $GuardedAuditVerified = (
            $GuardedAuditVerified -and
            $FinalGuardedSession.application_root -eq $App -and
            $FinalGuardedSession.parent_process_id -eq
                $InitialGuardedSession.parent_process_id -and
            $GuardedAudit.parent_process_id -eq
                $InitialGuardedSession.parent_process_id -and
            $GuardedAudit.environment.python_prefix -eq
                (Join-Path $App "ai-service\.venv") -and
            $GuardedAudit.local_application_unique_paths -gt 0 -and
            $null -ne $GuardedAudit.completed_at -and
            $null -ne $FinalGuardedSession.completed_at -and
            [datetimeoffset]$GuardedAudit.completed_at -ge
                [datetimeoffset]$FinalGuardedSession.completed_at
        )

        $GuardedFinalSessionHash = (
            Get-FileHash $ExpectedSessionPath -Algorithm SHA256 `
                -ErrorAction Stop
        ).Hash

        $GuardedAccessAuditHash = (
            Get-FileHash $ExpectedAuditPath -Algorithm SHA256 `
                -ErrorAction Stop
        ).Hash

        if (-not $GuardedAuditVerified) {
            $GuardedAuditError = "Audit verification conditions failed."
        }

    }
    catch {

        $GuardedAuditVerified = $false
        $GuardedAuditError = $_.Exception.Message

    }

    $GracefulVerified = (
        $GracefulVerified -and $GuardedAuditVerified
    )

    $State | Add-Member -NotePropertyName guarded_access_audit_verified `
        -NotePropertyValue $GuardedAuditVerified -Force

    $State | Add-Member -NotePropertyName guarded_blocked_access_count `
        -NotePropertyValue $GuardedBlockedAccessCount -Force

    $State | Add-Member -NotePropertyName guarded_final_session_sha256 `
        -NotePropertyValue $GuardedFinalSessionHash -Force

    $State | Add-Member -NotePropertyName guarded_access_audit_sha256 `
        -NotePropertyValue $GuardedAccessAuditHash -Force

    $State | Add-Member -NotePropertyName guarded_audit_error `
        -NotePropertyValue $GuardedAuditError -Force

    Write-Host "Guarded access audit verified:" $GuardedAuditVerified
    Write-Host "Blocked external accesses:" $GuardedBlockedAccessCount

    if (-not $GuardedAuditVerified) {
        Write-Warning "Guarded access audit verification failed."
    }

    Write-Host "`n[8/8] FINAL SYSTEM STATE"

    $CurrentHash = (
        Get-FileHash $StatePath -Algorithm SHA256
    ).Hash

    if ($CurrentHash -ne $RegistryHash) {
        throw "System registry changed during shutdown."
    }

    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"

    $Archive = Join-Path $Runtime `
        "running_processes_$Stamp.json"

    Copy-Item $StatePath $Archive

    $State.status = "STOPPED"

    $State | Add-Member `
        -NotePropertyName stopped_at `
        -NotePropertyValue (Get-Date).ToString("o") `
        -Force

    $State | Add-Member `
        -NotePropertyName graceful_shutdown_verified `
        -NotePropertyValue $GracefulVerified `
        -Force

    Save-State -Value $State

    $ShutdownStatus = if ($GracefulVerified) {
        "PASS"
    }
    else {
        "FAIL"
    }

    $Report = [ordered]@{
        status = $ShutdownStatus
        system_state = "STOPPED"
        guarded_session_id = $State.guarded_session_id
        guarded_access_audit_verified = $GuardedAuditVerified
        guarded_blocked_access_count = $GuardedBlockedAccessCount
        guarded_audit_error = $GuardedAuditError
        guarded_final_session_sha256 = $GuardedFinalSessionHash
        guarded_access_audit_sha256 = $GuardedAccessAuditHash
        completed_at = (Get-Date).ToString("o")
        application_root = $App
        original_registry_sha256 = $RegistryHash
        original_registry_archive = $Archive
        process_identities = @(
            $ApiLauncher,
            $ApiListener,
            $WebProcess
        )
        operations = $Results
        api_shutdown_logged = $ApiShutdownLogged
        api_exit_logged = $ApiFinishedLogged
        web_shutdown_logged = $WebShutdownLogged
        graceful_shutdown_verified = $GracefulVerified
        all_server_processes_exited = $true
        ports_free = $true
        sql_server_running = $true
        forced_termination_used = $false
    }

    $ReportPath = Join-Path $Tools `
        "system_shutdown_verification.json"

    $Report | ConvertTo-Json -Depth 15 |
        Set-Content $ReportPath -Encoding UTF8

    Write-Host "System registry: STOPPED"
    Write-Host "Shutdown report: SAVED"

    Write-Host "`n=================================================="
    Write-Host "FastAPI: STOPPED" -ForegroundColor Green
    Write-Host "ASP.NET: STOPPED" -ForegroundColor Green
    Write-Host "SQL Server: RUNNING"
    Write-Host "Graceful shutdown verified:" $GracefulVerified
    Write-Host "Forced termination: NOT USED"
    if ($ShutdownStatus -eq "PASS") {
        Write-Host "STATUS: PASS" -ForegroundColor Green
    }
    else {
        Write-Host "STATUS: FAIL" -ForegroundColor Red
    }

    Write-Host "=================================================="

    if ($ShutdownStatus -ne "PASS") {

        $ShutdownStarted = $false

        throw "System stopped, but shutdown verification failed."
    }
}
catch {

    Write-Host "`nSHUTDOWN ERROR:" `
        $_.Exception.Message -ForegroundColor Red

    if ($ShutdownStarted) {
        Write-Host "Shutdown may be partially completed."
        Write-Host "Manual state inspection is required."
    }

    Write-Host "Forced termination: NOT USED"
    Write-Host "STATUS: FAIL" -ForegroundColor Red

    throw
}
finally {

    if ($LockAcquired) {
        $Mutex.ReleaseMutex()
    }

    $Mutex.Dispose()
}
