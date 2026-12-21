import ast
import csv
import json
import hashlib
import subprocess
import sys
import time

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
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def directory_inventory(path):

    return {
        str(p.relative_to(path)): sha256(p)
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }

print("=" * 65)
print("11.93.9.6.5.1 - INTEGRATED FUSION V6 REGRESSION")
print("=" * 65)

print("\n[1] VERIFIED RUNTIME")

runtime_report_path = (
    TOOLS / "integrated_system_runtime_verification.json"
)

runtime_report = read_json(runtime_report_path)

require(
    runtime_report["status"] == "PASS",
    "Integrated runtime verification failed."
)

require(
    runtime_report["integrated_startup_verified"] is True,
    "Integrated startup is not verified."
)

state_path = RUNTIME / "system_processes.json"
state = read_json(state_path)

require(
    state["status"] == "RUNNING",
    "System must be running."
)

require(
    state["runtime_guard_active"] is True,
    "Runtime guard is not active."
)

require(
    state["guarded_session_id"]
    == runtime_report["guarded_session_id"],
    "Guarded session mismatch."
)

for key in (
    "api_launcher_pid",
    "api_listener_pid",
    "web_listener_pid"
):
    require(
        state[key] == runtime_report[key],
        f"Process identity mismatch: {key}"
    )

state_hash = sha256(state_path)

require(
    state_hash.lower()
    == runtime_report["active_registry_sha256"].lower(),
    "Active registry integrity mismatch."
)

session_id = state["guarded_session_id"]

session_path = (
    TOOLS / "guarded_sessions" /
    session_id / "session.json"
)

session = read_json(session_path)
session_hash = sha256(session_path)

require(
    session["status"] == "STARTING"
    and session["guard_installed"] is True
    and session["process_id"] == state["api_listener_pid"],
    "Active guarded session is invalid."
)

require(
    session_hash.lower()
    == runtime_report["guarded_session_sha256"].lower(),
    "Guarded session integrity mismatch."
)

print("Integrated runtime report: PASS")
print("System state: RUNNING")
print("Runtime guard: ACTIVE")
print("FastAPI PID:", state["api_listener_pid"])
print("ASP.NET PID:", state["web_listener_pid"])

print("\n[2] PREVIOUS REGRESSION EVIDENCE")

previous_report_path = (
    TOOLS / "fastapi_guarded_regression_verification.json"
)

previous_report = read_json(previous_report_path)

require(
    previous_report["status"] == "PASS",
    "Previous guarded regression failed."
)

require(
    previous_report["regression_cases_passed"] == 5
    and previous_report["regression_checks_passed"] == 35
    and previous_report["visualizations_verified"] == 20,
    "Previous regression evidence is incomplete."
)

original_script = (
    TOOLS / "test_fastapi_standalone_regression.py"
)

original_results = TOOLS / "fastapi_regression_results"

original_summary = (
    original_results / "regression_summary.json"
)

original_hash = sha256(original_script)

require(
    original_hash.lower()
    == previous_report["regression_script_sha256"].lower(),
    "Original regression script integrity mismatch."
)

require(
    sha256(original_summary).lower()
    == previous_report["regression_summary_sha256"].lower(),
    "Previous regression summary integrity mismatch."
)

original_inventory = directory_inventory(
    original_results
)

print("Previous regression: 5/5 PASS")
print("Original regression script: VERIFIED")
print("Previous result files:", len(original_inventory))

print("\n[3] ISOLATED REGRESSION PREPARATION")

stamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

output_name = (
    f"integrated_regression_results_{session_id}_{stamp}"
)

output_dir = TOOLS / output_name

require(
    not output_dir.exists(),
    "Integrated result directory already exists."
)

source = original_script.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

matches = [
    node for node in ast.walk(tree)
    if isinstance(node, ast.Constant)
    and node.value == "fastapi_regression_results"
]

require(
    len(matches) == 1,
    "Expected exactly one regression output directory constant."
)

old_tree = ast.dump(
    tree, include_attributes=False
)

source = source.replace(
    "fastapi_regression_results",
    output_name
)

updated_tree = ast.parse(source)

for node in ast.walk(updated_tree):

    if (
        isinstance(node, ast.Constant)
        and node.value == output_name
    ):
        node.value = "fastapi_regression_results"

require(
    ast.dump(
        updated_tree,
        include_attributes=False
    ) == old_tree,
    "Regression logic unexpectedly changed."
)

test_script = (
    TOOLS /
    f"test_integrated_regression_{stamp}.py"
)

require(
    not test_script.exists(),
    "Integrated regression script already exists."
)

test_script.write_text(
    source,
    encoding="utf-8-sig"
)

test_script_hash = sha256(test_script)

print("Regression logic: UNCHANGED")
print("Output directory: ISOLATED")
print("Python syntax: PASS")

print("\n[4] EXECUTE INTEGRATED REGRESSION")

log_path = (
    TOOLS /
    f"integrated_regression_{stamp}.log"
)

started = time.perf_counter()

with log_path.open(
    "w", encoding="utf-8"
) as log:

    result = subprocess.run(
        [
            sys.executable,
            "-u",
            str(test_script)
        ],
        cwd=str(APP),
        stdout=log,
        stderr=subprocess.STDOUT,
        timeout=1200
    )

elapsed = time.perf_counter() - started

if result.returncode != 0:

    print("\nLAST REGRESSION LOG LINES:")

    for line in log_path.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()[-15:]:
        print(line)

    raise RuntimeError(
        "Integrated regression execution failed."
    )

summary_path = (
    output_dir / "regression_summary.json"
)

csv_path = (
    output_dir / "regression_results.csv"
)

summary = read_json(summary_path)

require(
    summary["status"] == "PASS",
    "Integrated regression summary failed."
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
    "Visualization verification is incomplete."
)

with csv_path.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    rows = list(csv.DictReader(f))

require(
    len(rows) == 5,
    "Unexpected regression CSV row count."
)

print("Regression cases: 5/5 PASS")
print("Prediction checks: 35/35 PASS")
print("Visualization cases: 5/5 PASS")
print("Visualizations: 20/20 PASS")

print(
    "Mean API seconds:",
    round(float(summary["mean_api_seconds"]), 3)
)

print(
    "Execution seconds:",
    round(elapsed, 3)
)

print("\n[5] EVIDENCE AND SESSION INTEGRITY")

require(
    sha256(state_path) == state_hash,
    "Active system registry changed."
)

require(
    sha256(session_path) == session_hash,
    "Guarded session changed."
)

require(
    sha256(original_script) == original_hash,
    "Original regression script changed."
)

require(
    sha256(test_script) == test_script_hash,
    "Integrated regression script changed."
)

require(
    directory_inventory(original_results)
    == original_inventory,
    "Previous regression results changed."
)

print("Active registry: UNCHANGED")
print("Guarded session: UNCHANGED")
print("Original regression script: UNCHANGED")
print("Previous regression results: UNCHANGED")

print("\n[6] INTEGRATED REGRESSION REPORT")

report = {
    "status": "PASS",
    "completed_at": datetime.now().astimezone().isoformat(),
    "application_root": str(APP),

    "guarded_session_id": session_id,
    "api_launcher_pid": state["api_launcher_pid"],
    "api_listener_pid": state["api_listener_pid"],
    "web_listener_pid": state["web_listener_pid"],

    "runtime_report_sha256": sha256(
        runtime_report_path
    ),
    "previous_regression_report_sha256": sha256(
        previous_report_path
    ),

    "active_registry_sha256": state_hash,
    "guarded_session_sha256": session_hash,

    "original_regression_script_sha256": original_hash,
    "integrated_regression_script_sha256": test_script_hash,

    "regression_summary_sha256": sha256(summary_path),
    "regression_csv_sha256": sha256(csv_path),

    "regression_script": str(test_script),
    "regression_summary": str(summary_path),
    "regression_csv": str(csv_path),
    "execution_log": str(log_path),
    "results_directory": str(output_dir),

    "regression_cases_passed": 5,
    "regression_checks_passed": 35,
    "visualization_cases_passed": 5,
    "visualizations_verified": 20,

    "mean_api_seconds": summary["mean_api_seconds"],
    "execution_seconds": round(elapsed, 3),

    "regression_logic_preserved": True,
    "previous_regression_results_preserved": True,
    "guarded_session_record_preserved": True,

    "integrated_fastapi_regression_completed": True,
    "aspnet_end_to_end_analysis_verified": False,
    "live_process_reverification_completed": False,
    "final_access_audit_completed": False,
    "graceful_shutdown_verified": False,
    "full_system_independence_verified": False,
    "clinical_validation_completed": False
}

report_path = (
    TOOLS /
    "integrated_fastapi_regression_verification.json"
)

require(
    not report_path.exists(),
    "Integrated regression report already exists."
)

report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Integrated regression report: SAVED")

print("\n" + "=" * 65)
print("Integrated FastAPI regression: COMPLETE")
print("Previous research evidence: PRESERVED")
print("System shutdown: NOT ATTEMPTED")
print("STATUS: PASS")
print("=" * 65)
