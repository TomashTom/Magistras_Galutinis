import sys
import json
import time
import hashlib
import subprocess
import requests
from pathlib import Path
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
TARGET = APP / "ai-service/.venv"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert Path(sys.prefix).resolve() == TARGET.resolve()
assert sys.flags.optimize == 0

print("=" * 65)
print("11.93.6.8.3 - LOCAL FASTAPI REGRESSION")
print("=" * 65)

print("\n[1] PREREQUISITES")

preparation = read_json(
    TOOLS / "local_venv_fastapi_preparation.json"
)

health_report = read_json(
    TOOLS / "local_venv_fastapi_health.json"
)

fusion_report = read_json(
    TOOLS / "local_venv_fusion_regression.json"
)

assert preparation["status"] == "PREPARED"
assert health_report["status"] == "PASS"
assert health_report["health_checks_passed"] == 11
assert fusion_report["status"] == "PASS"
assert fusion_report["local_regression_checks"] == 35

assert Path(
    preparation["previous_reports_backup"]
).is_dir()

response = requests.get(
    "http://127.0.0.1:8000/health",
    timeout=30
)

response.raise_for_status()

assert response.json() == health_report["health"]

print("Local Python environment: PASS")
print("Direct Fusion regression: 35/35 PASS")
print("FastAPI health checks: 11/11 PASS")
print("Previous reports backup: PASS")

print("\n[2] TEST SCRIPT INTEGRITY")

script = TOOLS / "test_fastapi_standalone_regression.py"

expected_hash = preparation[
    "test_script_hashes"
][script.name]

assert sha256(script) == expected_hash

launcher = TOOLS / "start_fastapi_standalone_test.py"

assert sha256(launcher) == preparation[
    "test_script_hashes"
][launcher.name]

print("Regression script: SHA256 PASS")
print("Server launcher: SHA256 PASS")

print("\n[3] FASTAPI REGRESSION EXECUTION", flush=True)

started = time.time()

result = subprocess.run(
    [sys.executable, str(script)],
    cwd=str(APP),
    capture_output=True,
    text=True,
    encoding="utf-8",
    errors="replace"
)

log = TOOLS / "local_venv_fastapi_regression.log"

log.write_text(
    result.stdout + "\n" + result.stderr,
    encoding="utf-8"
)

if result.returncode != 0:
    print("Regression execution: FAIL")
    print("\n".join(
        (result.stdout + "\n" + result.stderr)
        .splitlines()[-20:]
    ))
    print("Full log:", log)
    sys.exit(1)

assert sha256(script) == expected_hash

print("Regression execution: PASS")

print("\n[4] RESULT VERIFICATION")

summary_path = (
    TOOLS / "fastapi_regression_results"
    / "regression_summary.json"
)

assert summary_path.is_file()
assert summary_path.stat().st_mtime >= started

summary = read_json(summary_path)

assert summary["status"] == "PASS"
assert summary["cases_passed"] == 5
assert summary["checks_passed"] == 35
assert summary["visualization_cases_passed"] == 5
assert summary["visualizations_verified"] == 20

print("Image analysis: 5/5 PASS")
print("Regression checks: 35/35 PASS")
print("Visualization cases: 5/5 PASS")
print("Visualizations: 20/20 PASS")
print("Fresh regression report: PASS")
print("Regression script unchanged: PASS")

print(
    "Mean API inference seconds:",
    round(summary["mean_api_seconds"], 3)
)

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "python_executable": sys.executable,
    "python_environment": sys.prefix,
    "server_process": health_report["process"],
    "health_checks_passed": 11,
    "direct_regression_checks": 35,
    "api_regression_checks": 35,
    "cases_passed": 5,
    "visualizations_verified": 20,
    "mean_api_seconds": summary["mean_api_seconds"],
    "regression_script_sha256": expected_hash,
    "regression_summary_sha256": sha256(summary_path),
    "regression_summary": summary,
    "independent_python_environment": True,
    "fastapi_regression_completed": True,
    "server_access_audit_completed": False,
    "full_system_independence_verified": False,
    "clinical_validation_completed": False
}

output = TOOLS / "local_venv_fastapi_regression.json"

output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Previous API regression: 35/35 PASS")
print("Local API regression: 35/35 PASS")
print("Visualizations: 20/20 PASS")
print("Final server access audit: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
