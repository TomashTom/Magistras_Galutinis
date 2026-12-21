import csv
import json
import shutil
import hashlib
import subprocess
import sys
import time

from pathlib import Path
from datetime import datetime

APP = Path.cwd().resolve()
TOOLS = APP / "deployment_tools"
RESULTS = TOOLS / "fastapi_regression_results"

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def verify_server(expected_pid):

    command = (
        "$owners = @(Get-NetTCPConnection "
        "-LocalPort 8000 -State Listen "
        "-ErrorAction Stop | "
        "Select-Object -ExpandProperty OwningProcess | "
        "Sort-Object -Unique); "
        "if ($owners.Count -ne 1) { exit 1 }; "
        "$owners[0]"
    )

    powershell = (
        Path(r"C:\Windows\System32")
        / "WindowsPowerShell/v1.0/powershell.exe"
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
        text=True,
        check=True
    )

    actual_pid = int(result.stdout.strip())

    require(
        actual_pid == expected_pid,
        "Unexpected FastAPI process."
    )

    return actual_pid


print("=" * 65)
print("11.93.9.5.4 - GUARDED FASTAPI REGRESSION")
print("=" * 65)

print("\n[1] VERIFICATION PREREQUISITES")

health_path = (
    TOOLS / "fastapi_guarded_health_verification.json"
)

session_path = (
    TOOLS / "fastapi_guarded_session.json"
)

health = read_json(health_path)
session = read_json(session_path)

previous = read_json(
    TOOLS / "local_venv_fastapi_regression.json"
)

require(
    health["status"] == "PASS",
    "Guarded health verification failed."
)

require(
    health["health_checks_passed"] == 11,
    "Incomplete health verification."
)

require(
    session["status"] == "STARTING",
    "Guarded server is not active."
)

require(
    session["guard_installed"] is True,
    "Independence guard is not active."
)

require(
    health["process_id"] == session["process_id"],
    "Session process mismatch."
)

require(
    sha256(session_path).lower() ==
    health["session_sha256"].lower(),
    "Session integrity mismatch."
)

require(
    previous["status"] == "PASS",
    "Previous regression verification failed."
)

regression_script = (
    TOOLS / "test_fastapi_standalone_regression.py"
)

script_hash = sha256(regression_script)

require(
    script_hash.lower() ==
    previous["regression_script_sha256"].lower(),
    "Original regression script was modified."
)

expected_python = (
    APP / "ai-service/.venv/Scripts/python.exe"
).resolve()

require(
    Path(sys.executable).resolve() == expected_python,
    "Incorrect Python environment."
)

server_pid = verify_server(
    session["process_id"]
)

print("Guarded FastAPI PID:", server_pid)
print("FastAPI health: 11/11 PASS")
print("Regression script integrity: PASS")
print("Local Python environment: PASS")

print("\n[2] PREVIOUS RESULTS BACKUP")

stamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

backup = (
    TOOLS / "backups" /
    f"before_guarded_regression_{stamp}"
)

backup.mkdir(
    parents=True,
    exist_ok=False
)

if RESULTS.exists():

    shutil.copytree(
        RESULTS,
        backup / RESULTS.name
    )

    shutil.rmtree(RESULTS)

print("Previous regression results: BACKED UP")

print("\n[3] REGRESSION EXECUTION")

log_path = (
    TOOLS /
    f"guarded_fastapi_regression_{stamp}.log"
)

started = time.time()

with log_path.open(
    "w",
    encoding="utf-8"
) as log:

    process = subprocess.run(
        [
            sys.executable,
            str(regression_script)
        ],
        cwd=APP,
        stdout=log,
        stderr=subprocess.STDOUT,
        text=True
    )

elapsed = time.time() - started

if process.returncode != 0:

    print("Regression execution: FAILED")
    print("Last log lines:")

    lines = log_path.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()

    for line in lines[-15:]:
        print(line)

    raise RuntimeError(
        "Guarded regression failed."
    )

print("Regression execution: PASS")
print(f"Execution seconds: {elapsed:.3f}")

print("\n[4] RESULT VERIFICATION")

summary_path = (
    RESULTS / "regression_summary.json"
)

csv_path = (
    RESULTS / "regression_results.csv"
)

require(
    summary_path.is_file(),
    "Regression summary is missing."
)

require(
    summary_path.stat().st_mtime >= started - 1,
    "Regression summary is not fresh."
)

summary = read_json(summary_path)

require(
    summary["status"] == "PASS",
    "Regression summary failed."
)

require(
    summary["cases_passed"] == 5,
    "Not all regression cases passed."
)

require(
    summary["checks_passed"] == 35,
    "Not all regression checks passed."
)

require(
    summary["visualization_cases_passed"] == 5,
    "Visualization case verification failed."
)

require(
    summary["visualizations_verified"] == 20,
    "Incomplete visualization verification."
)

with csv_path.open(
    encoding="utf-8-sig",
    newline=""
) as stream:

    rows = list(csv.DictReader(stream))

require(
    len(rows) == 5,
    "Unexpected number of regression CSV rows."
)

require(
    sha256(regression_script) == script_hash,
    "Regression script changed during testing."
)

verify_server(server_pid)

require(
    sha256(session_path).lower() ==
    health["session_sha256"].lower(),
    "Guarded session changed during regression."
)

print("Regression cases: 5/5 PASS")
print("Regression checks: 35/35 PASS")
print("Visualization cases: 5/5 PASS")
print("Visualizations: 20/20 PASS")

print(
    "Mean API seconds:",
    round(summary["mean_api_seconds"], 3)
)

print("Guarded server identity preserved: PASS")
print("Regression script unchanged: PASS")

print("\n[5] VERIFICATION REPORT")

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),
    "server_process_id": server_pid,
    "server_parent_process_id":
        session["parent_process_id"],
    "guard_sha256": session["guard_sha256"],
    "launcher_sha256": session["launcher_sha256"],
    "guarded_session_sha256": sha256(session_path),
    "guarded_health_sha256": sha256(health_path),
    "regression_script_sha256": script_hash,
    "regression_summary_sha256": sha256(summary_path),
    "regression_csv_sha256": sha256(csv_path),
    "health_checks_passed": 11,
    "regression_cases_passed": 5,
    "regression_checks_passed": 35,
    "visualizations_verified": 20,
    "mean_api_seconds": summary["mean_api_seconds"],
    "execution_seconds": elapsed,
    "previous_results_backup": str(backup),
    "execution_log": str(log_path),
    "regression_summary": summary,
    "guarded_server_identity_preserved": True,
    "guarded_regression_completed": True,
    "final_access_audit_completed": False,
    "full_system_independence_verified": False,
    "clinical_validation_completed": False
}

output = (
    TOOLS / "fastapi_guarded_regression_verification.json"
)

output.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("Verification report: SAVED")

print("\n" + "=" * 65)
print("Guarded FastAPI regression: PASS")
print("Regression cases: 5/5")
print("Regression checks: 35/35")
print("Visualizations: 20/20")
print("Server remains running: YES")
print("Final access audit: PENDING")
print("STATUS: PASS")
print("=" * 65)
