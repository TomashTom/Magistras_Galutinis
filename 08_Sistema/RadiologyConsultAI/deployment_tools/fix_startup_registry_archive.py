import json
import hashlib
import shutil
import subprocess

from pathlib import Path
from datetime import datetime

APP = Path.cwd().resolve()
TOOLS = APP / "deployment_tools"
RUNTIME = APP / "system_runtime"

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

print("=" * 65)
print("11.93.9.6.4.3.2 - STARTUP REGISTRY ARCHIVE FIX")
print("=" * 65)

print("\n[1] PREREQUISITES")

recovery = read_json(
    TOOLS / "startup_registry_recovery_verification.json"
)

hardening = read_json(
    TOOLS / "shutdown_status_hardening_verification.json"
)

preparation = read_json(
    TOOLS / "production_guarded_launcher_preparation.json"
)

require(
    recovery["status"] == "PASS",
    "Registry recovery verification failed."
)

state_path = RUNTIME / "system_processes.json"
state = read_json(state_path)

require(
    state["status"] == "STOPPED",
    "System must be stopped."
)

require(
    sha256(state_path).lower()
    == recovery["restored_registry_sha256"].lower(),
    "Restored registry integrity mismatch."
)

start_path = APP / "Start_System.ps1"
stop_path = APP / "Stop_System.ps1"
launcher = TOOLS / "start_fastapi_production.py"
guard = TOOLS / "runtime_independence_guard.py"

checks = [
    (start_path, hardening["startup_sha256"]),
    (stop_path, hardening["updated_shutdown_sha256"]),
    (launcher, preparation["production_launcher_sha256"]),
    (guard, preparation["guard_sha256"])
]

for path, expected in checks:

    require(
        sha256(path).lower() == expected.lower(),
        f"Integrity mismatch: {path.name}"
    )

original_hash = sha256(start_path)
registry_hash = sha256(state_path)

print("Source integrity: 4/4 PASS")
print("Restored registry integrity: PASS")
print("System state: STOPPED")

print("\n[2] BACKUP")

stamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

backup = (
    TOOLS / "backups" /
    f"startup_registry_archive_fix_{stamp}"
)

backup.mkdir(parents=True, exist_ok=False)

shutil.copy2(
    start_path,
    backup / start_path.name
)

require(
    sha256(backup / start_path.name) == original_hash,
    "Backup integrity mismatch."
)

print("Startup script backup: PASS")

print("\n[3] ARCHIVE CORRECTION")

source = start_path.read_text(
    encoding="utf-8-sig"
)

old = '''    if (Test-Path $StatePath) {
        $Archive = Join-Path $Runtime `
            "previous_processes_$Stamp.json"

        Move-Item $StatePath $Archive
    }'''

new = '''    if (-not (Test-Path $StatePath)) {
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

    Write-Host "Previous registry: PRESERVED"'''

require(
    source.count(old) == 1,
    "Expected archive integration point not found."
)

updated = source.replace(old, new, 1)

require(
    updated.replace(new, old, 1) == source,
    "Unexpected source modifications."
)

print("Registry move: REMOVED")
print("Registry copy: IMPLEMENTED")
print("Registry state validation: IMPLEMENTED")
print("Archive integrity validation: IMPLEMENTED")

print("\n[4] SYNTAX AND CONTROL TESTS")

powershell = Path('C:\\Program Files\\PowerShell\\7\\pwsh.exe')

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
        text=True,
        errors="replace"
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

candidate = backup / "Start_System.candidate.ps1"

candidate.write_text(
    updated,
    encoding="utf-8-sig"
)

validate_ps(candidate)

print("PowerShell candidate syntax: PASS")

def ps_quote(value):
    return "'" + str(value).replace("'", "''") + "'"

cases = [
    ("VALID_STOPPED", "STOPPED", str(APP), False, True),
    ("INVALID_RUNNING", "RUNNING", str(APP), False, False),
    ("WRONG_APPLICATION", "STOPPED", str(APP / "other"), False, False),
    ("ARCHIVE_COLLISION", "STOPPED", str(APP), True, False),
    ("MISSING_REGISTRY", None, str(APP), False, False)
]

passed = 0

for name, status, app_root, collision, expected in cases:

    test_dir = backup / "control_tests" / name
    test_dir.mkdir(parents=True, exist_ok=False)

    test_state = test_dir / "system_processes.json"
    test_archive = test_dir / "previous_processes_CONTROL.json"

    if status is not None:

        test_state.write_text(
            json.dumps({
                "status": status,
                "application_root": app_root
            }),
            encoding="utf-8"
        )

    if collision:
        test_archive.write_text(
            "existing archive",
            encoding="utf-8"
        )

    before_state = (
        sha256(test_state)
        if test_state.exists()
        else None
    )

    before_archive = (
        sha256(test_archive)
        if test_archive.exists()
        else None
    )

    command = (
        '$ErrorActionPreference = "Stop";\n'
        f"$App = {ps_quote(APP)};\n"
        f"$Runtime = {ps_quote(test_dir)};\n"
        f"$StatePath = {ps_quote(test_state)};\n"
        '$Stamp = "CONTROL";\n'
        "try {\n"
        + new +
        '\nWrite-Output "CONTROL_PASS"; exit 0\n'
        '} catch { Write-Output ("CONTROL_REJECTED: " + $_.Exception.Message); exit 1 }'
    )

    result = run_ps(command)

    actual = (
        result.returncode == 0
        and "CONTROL_PASS" in result.stdout
    )

    require(
        actual == expected,
        f"Control test failed: {name}\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"
    )

    if before_state is not None:

        require(
            test_state.exists()
            and sha256(test_state) == before_state,
            f"Registry modified: {name}"
        )

    else:

        require(
            not test_state.exists(),
            f"Unexpected registry creation: {name}"
        )

    if expected:

        require(
            test_archive.exists()
            and sha256(test_archive) == before_state,
            "Archive copy integrity failed."
        )

    elif before_archive is not None:

        require(
            sha256(test_archive) == before_archive,
            "Existing archive overwritten."
        )

    else:

        require(
            not test_archive.exists(),
            f"Unexpected archive creation: {name}"
        )

    passed += 1

print(f"Archive control tests: {passed}/5 PASS")

print("\n[5] APPLY CORRECTION")

require(
    sha256(start_path) == original_hash,
    "Startup script changed before correction."
)

try:

    start_path.write_text(
        updated,
        encoding="utf-8-sig"
    )

    validate_ps(start_path)

    require(
        start_path.read_text(encoding="utf-8-sig") == updated,
        "Startup script write verification failed."
    )

    require(
        sha256(state_path) == registry_hash,
        "Active registry unexpectedly changed."
    )

    for path, expected in checks[1:]:

        require(
            sha256(path).lower() == expected.lower(),
            f"Unexpected modification: {path.name}"
        )

except BaseException:

    shutil.copy2(
        backup / start_path.name,
        start_path
    )

    raise

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),
    "backup_directory": str(backup),
    "previous_startup_sha256": original_hash,
    "updated_startup_sha256": sha256(start_path),
    "shutdown_sha256": sha256(stop_path),
    "production_launcher_sha256": sha256(launcher),
    "runtime_guard_sha256": sha256(guard),
    "preserved_registry_sha256": registry_hash,
    "recovery_report_sha256": sha256(
        TOOLS / "startup_registry_recovery_verification.json"
    ),
    "archive_control_tests_passed": passed,
    "powershell_syntax_verified": True,
    "active_registry_preserved": True,
    "archive_overwrite_prevented": True,
    "startup_archive_fix_implemented": True,
    "integrated_startup_verified": False
}

output = (
    TOOLS / "startup_registry_archive_fix_verification.json"
)

output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Start_System.ps1: UPDATED")
print("Stop_System.ps1: UNCHANGED")
print("Production launcher and guard: UNCHANGED")
print("Active registry: PRESERVED")
print("STATUS: PASS")
print("=" * 65)
