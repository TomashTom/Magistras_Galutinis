import json
import shutil
import hashlib
import subprocess

from pathlib import Path
from datetime import datetime

APP = Path.cwd().resolve()
TOOLS = APP / "deployment_tools"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def replace_once(source, old, new, name):

    require(
        source.count(old) == 1,
        f"Expected exactly one integration point: {name}"
    )

    return source.replace(old, new, 1)


print("=" * 65)
print("11.93.9.6.2.3.2 - PRODUCTION GUARD INTEGRATION")
print("=" * 65)

print("\n[1] PREREQUISITES")

inventory = read_json(
    TOOLS / "production_integration_inventory.json"
)

preparation = read_json(
    TOOLS / "production_guarded_launcher_preparation.json"
)

ai = read_json(
    TOOLS / "ai_runtime_independence_final_verification.json"
)

state = read_json(
    APP / "system_runtime/system_processes.json"
)

require(
    preparation["status"] == "PASS",
    "Production launcher preparation failed."
)

require(
    ai["status"] == "PASS",
    "AI runtime verification failed."
)

require(
    state["status"] == "STOPPED",
    "System must be stopped."
)

start_path = APP / "Start_System.ps1"
stop_path = APP / "Stop_System.ps1"

production = APP / preparation["production_launcher"]
guard = TOOLS / "runtime_independence_guard.py"

for key in (
    "startup",
    "shutdown",
    "guard",
    "guarded_launcher",
    "console_shutdown"
):

    item = inventory["file_inventory"][key]

    require(
        sha256(APP / item["relative_path"]).lower()
        == item["sha256"].lower(),
        f"Source integrity mismatch: {key}"
    )

require(
    sha256(production).lower()
    == preparation["production_launcher_sha256"].lower(),
    "Production launcher integrity mismatch."
)

require(
    preparation["production_session_root"]
    == "deployment_tools/guarded_sessions",
    "Unexpected production session root."
)

print("Previous verification: PASS")
print("Existing source integrity: PASS")
print("Production launcher integrity: PASS")
print("System state: STOPPED")

print("\n[2] BACKUP")

stamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

backup = (
    TOOLS / "backups" /
    f"production_guard_integration_{stamp}"
)

backup.mkdir(parents=True, exist_ok=False)

original_hashes = {}

for path in (start_path, stop_path):

    target = backup / path.name

    shutil.copy2(path, target)

    require(
        sha256(path) == sha256(target),
        f"Backup verification failed: {path.name}"
    )

    original_hashes[path.name] = sha256(path)

print("Startup and shutdown backups: 2/2 PASS")

print("\n[3] STARTUP INTEGRATION")

start = start_path.read_text(
    encoding="utf-8-sig"
)

old = '''    $ApiProcess = Start-Process `
        -FilePath $Python `
        -ArgumentList @(
            "-m",
            "uvicorn",
            "main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000"
        ) `'''

new = '''    $ProductionLauncher = Join-Path $Tools "start_fastapi_production.py"
    $GuardSource = Join-Path $Tools "runtime_independence_guard.py"

    $ProductionPreparation = Get-Content `
        (Join-Path $Tools "production_guarded_launcher_preparation.json") `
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
        ) `'''

start = replace_once(
    start, old, new,
    "FastAPI launch command"
)

old = '''    $ApiPid = Get-ListenerPid -Port 8000'''

new = '''    $ApiPid = Get-ListenerPid -Port 8000

    $GuardedSession = Get-Content `
        $GuardedSessionPath -Raw | ConvertFrom-Json

    if (
        $GuardedSession.status -ne "STARTING" -or
        $GuardedSession.guard_installed -ne $true -or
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
            ('--session-id\\s+' + [regex]::Escape($GuardedSessionId) + '(?:\\s|$)')
    ) {
        throw "Unexpected guarded FastAPI command line."
    }

    $GuardedSessionHash = (
        Get-FileHash $GuardedSessionPath -Algorithm SHA256
    ).Hash

    Write-Host "Runtime independence guard: ACTIVE"
    Write-Host "Guarded session identity: PASS"'''

start = replace_once(
    start, old, new,
    "Guarded process verification"
)

old = '''        api_listener_pid = $ApiPid'''

new = '''        api_listener_pid = $ApiPid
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
        runtime_guard_sha256 = $GuardHash'''

start = replace_once(
    start, old, new,
    "Process registry"
)

print("Protected FastAPI launch: IMPLEMENTED")
print("Unique session ID: IMPLEMENTED")
print("Guarded process identity: IMPLEMENTED")
print("Extended process registry: IMPLEMENTED")

print("\n[4] SHUTDOWN INTEGRATION")

stop = stop_path.read_text(
    encoding="utf-8-sig"
)

old = '''    foreach ($Identity in @($ApiLauncher, $ApiListener)) {

        if (
            $Identity.command_line -notmatch
            '-m\\s+uvicorn\\s+main:app' -or
            $Identity.command_line -notmatch
            '--port\\s+8000'
        ) {
            throw "Unexpected FastAPI command line."
        }
    }'''

new = '''    if (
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
        (Get-Process -Id $State.api_listener_pid -ErrorAction Stop).StartTime.ToString("o") -ne
            $State.api_listener_started_at
    ) {
        throw "FastAPI listener creation time mismatch."
    }

    foreach ($Identity in @($ApiLauncher, $ApiListener)) {

        if (
            $Identity.command_line -notmatch
                [regex]::Escape($ExpectedLauncher) -or
            $Identity.command_line -notmatch
                ('--session-id\\s+' + [regex]::Escape($State.guarded_session_id) + '(?:\\s|$)')
        ) {
            throw "Unexpected guarded FastAPI command line."
        }
    }

    Write-Host "Guarded production session: VERIFIED"'''

stop = replace_once(
    stop, old, new,
    "Shutdown process identification"
)

old = '''    Write-Host "`n[8/8] FINAL SYSTEM STATE"'''

new = '''    $FinalGuardedSession = Get-Content `
        $ExpectedSessionPath -Raw | ConvertFrom-Json

    $GuardedAudit = Get-Content `
        $ExpectedAuditPath -Raw | ConvertFrom-Json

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

    $GracefulVerified = (
        $GracefulVerified -and $GuardedAuditVerified
    )

    $State | Add-Member -NotePropertyName guarded_access_audit_verified `
        -NotePropertyValue $GuardedAuditVerified -Force

    $State | Add-Member -NotePropertyName guarded_blocked_access_count `
        -NotePropertyValue $GuardedAudit.blocked_access_count -Force

    $State | Add-Member -NotePropertyName guarded_final_session_sha256 `
        -NotePropertyValue (
            Get-FileHash $ExpectedSessionPath -Algorithm SHA256
        ).Hash -Force

    $State | Add-Member -NotePropertyName guarded_access_audit_sha256 `
        -NotePropertyValue (
            Get-FileHash $ExpectedAuditPath -Algorithm SHA256
        ).Hash -Force

    Write-Host "Guarded access audit verified:" $GuardedAuditVerified
    Write-Host "Blocked external accesses:" $GuardedAudit.blocked_access_count

    if (-not $GuardedAuditVerified) {
        Write-Warning "Guarded access audit verification failed."
    }

    Write-Host "`n[8/8] FINAL SYSTEM STATE"'''

stop = replace_once(
    stop, old, new,
    "Final guarded access audit"
)

print("Guarded shutdown identity: IMPLEMENTED")
print("Listener creation time verification: IMPLEMENTED")
print("Final access audit: IMPLEMENTED")
print("Audit evidence registration: IMPLEMENTED")

print("\n[5] POWERSHELL SYNTAX VALIDATION")

powershell = (
    Path(r"C:\Windows\System32")
    / "WindowsPowerShell/v1.0/powershell.exe"
)

def validate_powershell(path):

    escaped = str(path).replace("'", "''")

    command = (
        "$tokens = $null; "
        "$errors = $null; "
        "[void][System.Management.Automation.Language.Parser]"
        f"::ParseFile('{escaped}', [ref]$tokens, [ref]$errors); "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { Write-Output $_.Message }; "
        "exit 1 }; exit 0"
    )

    result = subprocess.run(
        [
            str(powershell),
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            command
        ],
        capture_output=True,
        text=True
    )

    require(
        result.returncode == 0,
        f"PowerShell syntax error: {path.name}\n"
        + result.stdout + result.stderr
    )

candidates = {
    start_path: start,
    stop_path: stop
}

for path, content in candidates.items():

    candidate = backup / (
        path.stem + ".candidate.ps1"
    )

    candidate.write_text(
        content,
        encoding="utf-8-sig"
    )

    validate_powershell(candidate)

    print(f"{path.name} candidate syntax: PASS")

print("\n[6] APPLY VERIFIED CANDIDATES")

try:

    for path, content in candidates.items():

        require(
            sha256(path) == original_hashes[path.name],
            f"Original changed before integration: {path.name}"
        )

    for path, content in candidates.items():

        path.write_text(
            content,
            encoding="utf-8-sig"
        )

        validate_powershell(path)

        require(
            path.read_text(encoding="utf-8-sig") == content,
            f"Write verification failed: {path.name}"
        )

        print(f"{path.name}: UPDATED")

except BaseException:

    for path in candidates:
        shutil.copy2(backup / path.name, path)

    print("Original scripts restored.")

    raise

for key in (
    "guard",
    "guarded_launcher",
    "console_shutdown"
):

    item = inventory["file_inventory"][key]

    require(
        sha256(APP / item["relative_path"]).lower()
        == item["sha256"].lower(),
        f"Unexpected protected source change: {key}"
    )

print("Runtime guard: UNCHANGED")
print("Test launcher: UNCHANGED")
print("Console shutdown helper: UNCHANGED")

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),
    "backup_directory": str(backup),
    "original_script_sha256": original_hashes,
    "updated_script_sha256": {
        path.name: sha256(path)
        for path in candidates
    },
    "production_launcher_sha256": sha256(production),
    "runtime_guard_sha256": sha256(guard),
    "production_session_root":
        preparation["production_session_root"],
    "production_startup_guard_integrated": True,
    "production_shutdown_guard_integrated": True,
    "unique_session_registration_implemented": True,
    "startup_process_identity_verification_implemented": True,
    "shutdown_process_identity_verification_implemented": True,
    "final_access_audit_verification_implemented": True,
    "powershell_syntax_verified": True,
    "production_runtime_verified": False,
    "full_system_independence_verified": False
}

output = (
    TOOLS / "production_guard_integration_verification.json"
)

output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Production startup integration: COMPLETE")
print("Production shutdown integration: COMPLETE")
print("Original scripts: BACKED UP")
print("PowerShell syntax: PASS")
print("Runtime verification: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
