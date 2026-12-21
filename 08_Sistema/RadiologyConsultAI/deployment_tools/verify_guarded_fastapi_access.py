import json
import hashlib
import subprocess
import sys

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


print("=" * 65)
print("11.93.9.5.5 - GUARDED FASTAPI FINAL ACCESS AUDIT")
print("=" * 65)

print("\n[1] VERIFICATION REPORTS")

session_path = TOOLS / "fastapi_guarded_session.json"
audit_path = TOOLS / "fastapi_guarded_access_report.json"
health_path = TOOLS / "fastapi_guarded_health_verification.json"
regression_path = TOOLS / "fastapi_guarded_regression_verification.json"

session = read_json(session_path)
audit = read_json(audit_path)
health = read_json(health_path)
regression = read_json(regression_path)

require(
    session["status"] == "EXITED",
    "Guarded server did not exit normally."
)

require(
    audit["status"] == "AUDIT_COMPLETE",
    "Access audit is incomplete."
)

require(
    health["status"] == "PASS",
    "Health verification failed."
)

require(
    regression["status"] == "PASS",
    "Regression verification failed."
)

print("Guarded session: EXITED")
print("Access audit: COMPLETE")
print("Health verification: PASS")
print("Regression verification: PASS")

print("\n[2] PROCESS IDENTITY VERIFICATION")

pid = session["process_id"]

require(
    pid == audit["process_id"]
    == health["process_id"]
    == regression["server_process_id"],
    "Server process identity mismatch."
)

require(
    session["parent_process_id"]
    == audit["parent_process_id"]
    == health["parent_process_id"]
    == regression["server_parent_process_id"],
    "Parent process identity mismatch."
)

require(
    audit["application_root"] == str(APP),
    "Unexpected audit application root."
)

require(
    audit["guard_installed"] is True,
    "Runtime guard was not active."
)

require(
    session["guard_installed"] is True,
    "Session guard was not active."
)

require(
    datetime.fromisoformat(audit["completed_at"])
    >= datetime.fromisoformat(session["completed_at"]),
    "Audit predates session completion."
)

require(
    audit_path.stat().st_mtime
    >= regression_path.stat().st_mtime,
    "Audit predates regression verification."
)

print("Server PID:", pid)
print("Parent process identity: PASS")
print("Session and audit identity: PASS")
print("Audit freshness: PASS")

print("\n[3] EXTERNAL ACCESS AUDIT")

blocked = audit["blocked_access_count"]
blocked_paths = audit["blocked_unique_paths"]

print("Blocked access attempts:", blocked)
print("Unique blocked paths:", blocked_paths)

if blocked:

    for path, count in list(
        audit["blocked_accesses"].items()
    )[:5]:

        print(f"{count} | {path}")

require(
    blocked == 0,
    "External project access attempts detected."
)

require(
    blocked_paths == 0,
    "Protected project paths were accessed."
)

require(
    not audit["blocked_accesses"],
    "Unexpected blocked access records."
)

local_fusion = audit["local_fusion_unique_paths"]
local_app = audit["local_application_unique_paths"]

require(
    local_fusion > 0,
    "No local Fusion file access evidence."
)

require(
    local_app > 0,
    "No local application access evidence."
)

print("Local Fusion unique paths:", local_fusion)
print("Local application unique paths:", local_app)
print("Protected project access attempts: NONE")

print("\n[4] FINAL PYTHON ENVIRONMENT")

require(
    audit["environment_valid"] is True,
    "Final Python environment verification failed."
)

environment = audit["environment"]

expected_python = (
    APP / "ai-service/.venv/Scripts/python.exe"
).resolve()

expected_prefix = (
    APP / "ai-service/.venv"
).resolve()

require(
    Path(environment["python_executable"]).resolve()
    == expected_python,
    "Incorrect final Python executable."
)

require(
    Path(environment["python_prefix"]).resolve()
    == expected_prefix,
    "Incorrect final Python prefix."
)

require(
    not environment["forbidden_sys_path_entries"],
    "Forbidden sys.path entries detected."
)

require(
    not environment["forbidden_loaded_modules"],
    "Forbidden loaded modules detected."
)

print("Final Python executable: PASS")
print("Final Python prefix: PASS")
print("Forbidden sys.path entries: 0")
print("Forbidden loaded modules: 0")

print("\n[5] SERVER SHUTDOWN VERIFICATION")

powershell = (
    Path(r"C:\Windows\System32")
    / "WindowsPowerShell/v1.0/powershell.exe"
)

command = (
    "$ErrorActionPreference = 'Stop'; "
    "$p = @(Get-Process | "
    f"Where-Object {{ $_.Id -in @({pid}, "
    f"{session['parent_process_id']}) }}); "
    "$l = @(Get-NetTCPConnection -State Listen | "
    "Where-Object { $_.LocalPort -in @(8000,5027) }); "
    "if ($p.Count -gt 0 -or $l.Count -gt 0) { exit 1 }; "
    "exit 0"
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
    "Server processes or listeners remain, or query failed."
)

state = read_json(
    APP / "system_runtime/system_processes.json"
)

require(
    state["status"] == "STOPPED",
    "Production system state changed."
)

print("Guarded server process: EXITED")
print("Python launcher process: EXITED")
print("Ports 8000 and 5027: FREE")
print("Production system: STOPPED")

print("\n[6] SOURCE AND RESULT INTEGRITY")

guard_hash = sha256(
    TOOLS / "runtime_independence_guard.py"
)

launcher_hash = sha256(
    TOOLS / "start_fastapi_guarded_test.py"
)

regression_hash = sha256(
    TOOLS / "test_fastapi_standalone_regression.py"
)

summary_hash = sha256(
    TOOLS /
    "fastapi_regression_results/regression_summary.json"
)

require(
    guard_hash.lower()
    == session["guard_sha256"].lower()
    == health["guard_sha256"].lower()
    == regression["guard_sha256"].lower(),
    "Guard source integrity mismatch."
)

require(
    launcher_hash.lower()
    == session["launcher_sha256"].lower()
    == health["launcher_sha256"].lower()
    == regression["launcher_sha256"].lower(),
    "Launcher source integrity mismatch."
)

require(
    regression_hash.lower()
    == regression["regression_script_sha256"].lower(),
    "Regression script integrity mismatch."
)

require(
    summary_hash.lower()
    == regression["regression_summary_sha256"].lower(),
    "Regression summary integrity mismatch."
)

require(
    sha256(health_path).lower()
    == regression["guarded_health_sha256"].lower(),
    "Health report integrity mismatch."
)

print("Guard source integrity: PASS")
print("Launcher source integrity: PASS")
print("Regression script integrity: PASS")
print("Regression result integrity: PASS")
print("Health report integrity: PASS")

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),
    "server_process_id": pid,
    "server_parent_process_id": session["parent_process_id"],
    "guard_sha256": guard_hash,
    "launcher_sha256": launcher_hash,
    "regression_script_sha256": regression_hash,
    "regression_summary_sha256": summary_hash,
    "session_sha256": sha256(session_path),
    "access_audit_sha256": sha256(audit_path),
    "health_report_sha256": sha256(health_path),
    "regression_report_sha256": sha256(regression_path),
    "blocked_access_count": blocked,
    "blocked_unique_paths": blocked_paths,
    "local_fusion_unique_paths": local_fusion,
    "local_application_unique_paths": local_app,
    "forbidden_sys_path_entries": 0,
    "forbidden_loaded_modules": 0,
    "final_python_environment_verified": True,
    "guarded_server_identity_verified": True,
    "guarded_server_exited": True,
    "ports_free": True,
    "production_system_stopped": True,
    "health_checks_passed": regression["health_checks_passed"],
    "regression_cases_passed": regression["regression_cases_passed"],
    "regression_checks_passed": regression["regression_checks_passed"],
    "visualizations_verified": regression["visualizations_verified"],
    "mean_api_seconds": regression["mean_api_seconds"],
    "final_access_audit_completed": True,
    "native_os_access_monitoring": False,
    "full_system_independence_verified": False,
    "clinical_validation_completed": False
}

output = (
    TOOLS / "fastapi_guarded_final_access_verification.json"
)

output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Guarded FastAPI access audit: PASS")
print("External project access attempts: 0")
print("Forbidden Python modules: 0")
print("Forbidden sys.path entries: 0")
print("Server shutdown: PASS")
print("Final system state: STOPPED")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
