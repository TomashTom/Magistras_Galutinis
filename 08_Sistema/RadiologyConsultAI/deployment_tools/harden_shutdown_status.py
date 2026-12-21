import json
import hashlib
import shutil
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
        f"Unexpected integration point: {name}"
    )

    return source.replace(old, new, 1)


print("=" * 65)
print("11.93.9.6.3.2.1 - SHUTDOWN STATUS HARDENING")
print("=" * 65)

print("\n[1] PREREQUISITES")

integration_path = (
    TOOLS /
    "production_guard_integration_verification.json"
)

integration = read_json(integration_path)

require(
    integration["status"] == "PASS",
    "Production integration verification failed."
)

state = read_json(
    APP / "system_runtime/system_processes.json"
)

require(
    state["status"] == "STOPPED",
    "System must be stopped."
)

start_path = APP / "Start_System.ps1"
stop_path = APP / "Stop_System.ps1"

for name, expected in integration[
    "updated_script_sha256"
].items():

    require(
        sha256(APP / name).lower() == expected.lower(),
        f"Source integrity mismatch: {name}"
    )

start_hash = sha256(start_path)
stop_hash = sha256(stop_path)

print("Integrated source integrity: PASS")
print("System state: STOPPED")

print("\n[2] BACKUP")

stamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

backup = (
    TOOLS / "backups" /
    f"shutdown_status_hardening_{stamp}"
)

backup.mkdir(parents=True, exist_ok=False)

shutil.copy2(
    stop_path,
    backup / stop_path.name
)

require(
    sha256(backup / stop_path.name) == stop_hash,
    "Backup integrity mismatch."
)

print("Shutdown script backup: PASS")

print("\n[3] AUDIT FAILURE HANDLING")

source = stop_path.read_text(
    encoding="utf-8-sig"
)

begin = "    $FinalGuardedSession = Get-Content `"

end = '    Write-Host "`n[8/8] FINAL SYSTEM STATE"'

require(
    source.count(begin) == 1
    and source.count(end) == 1,
    "Unexpected audit block."
)

first = source.index(begin)
last = source.index(end, first)

old_block = source[first:last]

# Preserve the existing audit verification conditions.

check_begin = "    $GuardedAuditVerified = ("

check_end = "    $GracefulVerified = ("

require(
    old_block.count(check_begin) == 1
    and old_block.count(check_end) == 1,
    "Existing audit conditions not found."
)

check_start = old_block.index(check_begin)
check_stop = old_block.index(
    check_end,
    check_start
)

existing_checks = old_block[
    check_start:check_stop
].rstrip()

indented_checks = "\n".join(
    "    " + line if line else ""
    for line in existing_checks.splitlines()
)

new_block = '''    $GuardedAuditVerified = $false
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

''' + indented_checks + '''

        $GuardedAuditVerified = (
            $GuardedAuditVerified -and
            $FinalGuardedSession.application_root -eq $App -and
            $FinalGuardedSession.parent_process_id -eq
                $InitialGuardedSession.parent_process_id -and
            $GuardedAudit.parent_process_id -eq
                $InitialGuardedSession.parent_process_id -and
            $GuardedAudit.environment.python_prefix -eq
                (Join-Path $App "ai-service\\\\.venv") -and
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

'''

updated = replace_once(
    source,
    old_block,
    new_block,
    "Audit failure handling"
)

print("Existing audit criteria: PRESERVED")
print("Additional audit identity checks: IMPLEMENTED")
print("Missing or invalid audit handling: IMPLEMENTED")

print("\n[4] FINAL STATUS LOGIC")

old = '''    $Report = [ordered]@{
        status = "PASS"'''

new = '''    $ShutdownStatus = if ($GracefulVerified) {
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
        guarded_access_audit_sha256 = $GuardedAccessAuditHash'''

updated = replace_once(
    updated,
    old,
    new,
    "Shutdown report status"
)

old = '''    Write-Host "STATUS: PASS" -ForegroundColor Green
    Write-Host "=================================================="'''

new = '''    if ($ShutdownStatus -eq "PASS") {
        Write-Host "STATUS: PASS" -ForegroundColor Green
    }
    else {
        Write-Host "STATUS: FAIL" -ForegroundColor Red
    }

    Write-Host "=================================================="

    if ($ShutdownStatus -ne "PASS") {

        $ShutdownStarted = $false

        throw "System stopped, but shutdown verification failed."
    }'''

updated = replace_once(
    updated,
    old,
    new,
    "Terminal shutdown status"
)

print("Physical state and verification status: SEPARATED")
print("Unconditional PASS status: REMOVED")
print("Failed audit evidence: REGISTERED")

print("\n[5] POWERSHELL SYNTAX")

powershell = Path(
    r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
)

def run_ps(command):

    return subprocess.run(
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

def validate_ps(path):

    escaped = str(path).replace("'", "''")

    command = (
        "$tokens = $null; $errors = $null; "
        "[void][System.Management.Automation.Language.Parser]"
        f"::ParseFile('{escaped}', [ref]$tokens, [ref]$errors); "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { Write-Output $_.Message }; "
        "exit 1 }; exit 0"
    )

    result = run_ps(command)

    require(
        result.returncode == 0,
        result.stdout + result.stderr
    )

candidate = backup / "Stop_System.candidate.ps1"

candidate.write_text(
    updated,
    encoding="utf-8-sig"
)

validate_ps(candidate)

print("Candidate syntax: PASS")

print("\n[6] STATUS LOGIC CONTROL TESTS")

logic_start = updated.index(
    "    $ShutdownStatus = if ($GracefulVerified)"
)

logic_end = updated.index(
    "    $Report = [ordered]@{",
    logic_start
)

status_logic = updated[logic_start:logic_end]

cases = [
    (True, True, "PASS"),
    (True, False, "FAIL"),
    (False, True, "FAIL"),
    (False, False, "FAIL")
]

for logs_ok, audit_ok, expected in cases:

    logs_value = "$true" if logs_ok else "$false"
    audit_value = "$true" if audit_ok else "$false"

    command = (
        f"$GracefulVerified = {logs_value}; "
        f"$GuardedAuditVerified = {audit_value}; "
        "$GracefulVerified = "
        "($GracefulVerified -and $GuardedAuditVerified); "
        + status_logic +
        "\nWrite-Output $ShutdownStatus"
    )

    result = run_ps(command)

    require(
        result.returncode == 0
        and result.stdout.strip() == expected,
        "Shutdown status control test failed."
    )

print("Shutdown status control tests: 4/4 PASS")

print("\n[7] APPLY CORRECTION")

require(
    sha256(stop_path) == stop_hash,
    "Shutdown source changed before correction."
)

try:

    stop_path.write_text(
        updated,
        encoding="utf-8-sig"
    )

    validate_ps(stop_path)

    require(
        stop_path.read_text(
            encoding="utf-8-sig"
        ) == updated,
        "Shutdown source write mismatch."
    )

    require(
        sha256(start_path) == start_hash,
        "Unexpected startup source modification."
    )

except BaseException:

    shutil.copy2(
        backup / stop_path.name,
        stop_path
    )

    raise

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),
    "backup_directory": str(backup),
    "previous_integration_report_sha256":
        sha256(integration_path),
    "previous_shutdown_sha256": stop_hash,
    "updated_shutdown_sha256": sha256(stop_path),
    "startup_sha256": start_hash,
    "startup_modified": False,
    "powershell_syntax_verified": True,
    "status_logic_control_tests_passed": 4,
    "existing_audit_conditions_preserved": True,
    "additional_audit_identity_checks_implemented": True,
    "missing_or_invalid_audit_handling_implemented": True,
    "physical_state_and_verification_status_separated": True,
    "unconditional_pass_removed": True,
    "production_runtime_verified": False,
    "audit_failure_runtime_tested": False,
    "full_system_independence_verified": False
}

output = (
    TOOLS /
    "shutdown_status_hardening_verification.json"
)

output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Stop_System.ps1: UPDATED")
print("Start_System.ps1: UNCHANGED")
print("Previous integration evidence: PRESERVED")

print("\n" + "=" * 65)
print("Shutdown status hardening: COMPLETE")
print("Status logic tests: 4/4 PASS")
print("Runtime verification: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
