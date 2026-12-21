import sys
import json
import shutil
import hashlib
import subprocess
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

functional = read_json(
    TOOLS / "python_functional_verification.json"
)

assert functional["status"] == "PASS"
assert functional["cuda_runtime_verified"]
assert not functional["source_environment_paths"]
assert not functional["source_environment_modules"]

scripts = [
    "test_full_fusion_standalone_load.py",
    "test_full_fusion_standalone_prediction.py",
    "compare_full_fusion_regression.py"
]

reports = [
    "full_fusion_standalone_load_test.json",
    "full_fusion_standalone_prediction_test.json",
    "full_fusion_standalone_predictions.json",
    "full_fusion_regression_results.csv",
    "full_fusion_regression_summary.json"
]

for name in scripts:
    assert (TOOLS / name).is_file(), name

previous = read_json(
    TOOLS / "full_fusion_regression_summary.json"
)

assert previous["status"] == "PASS"
assert previous["passed_checks"] == 35

print("=" * 65)
print("11.93.6.7 - LOCAL ENVIRONMENT FUSION REGRESSION")
print("=" * 65)

print("Local Python environment: PASS")
print("CUDA functional verification: PASS")
print("Previous regression: 35/35 PASS")

backup = (
    TOOLS / "backups"
    / ("before_local_venv_regression_" +
       datetime.now().strftime("%Y%m%d_%H%M%S"))
)

backup.mkdir(parents=True, exist_ok=False)

archived = []

for name in reports:
    path = TOOLS / name

    if path.is_file():
        shutil.copy2(path, backup / name)
        archived.append(name)

print("Previous reports archived:", len(archived))

script_hashes = {
    name: sha256(TOOLS / name)
    for name in scripts
}

stages = [
    "FULL FUSION MODEL LOADING",
    "FIVE IMAGE PREDICTIONS",
    "REFERENCE REGRESSION COMPARISON"
]

execution = []

for index, (name, stage) in enumerate(
    zip(scripts, stages), start=1
):

    print(f"\n[{index}] {stage}", flush=True)

    result = subprocess.run(
        [sys.executable, str(TOOLS / name)],
        cwd=str(APP),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    log = backup / f"local_venv_stage_{index}.log"

    log.write_text(
        result.stdout + "\n" + result.stderr,
        encoding="utf-8"
    )

    execution.append({
        "script": name,
        "returncode": result.returncode,
        "log": str(log.relative_to(APP))
    })

    if result.returncode != 0:

        print("STATUS: FAIL")
        print("\n".join(
            (result.stdout + "\n" + result.stderr)
            .splitlines()[-15:]
        ))

        print("Full log:", log)

        sys.exit(1)

    print("Execution: PASS")

    assert sha256(TOOLS / name) == script_hashes[name]

summary = read_json(
    TOOLS / "full_fusion_regression_summary.json"
)

assert summary["status"] == "PASS"
assert summary["passed_checks"] == 35
assert summary["total_checks"] == 35
assert summary["blocked_research_accesses"] == 0

assert sha256(
    TOOLS / "full_fusion_regression_summary.json"
) != "" 

print("\n[4] FINAL REGRESSION RESULTS")

print("Previous environment: 35/35 PASS")
print("New local environment: 35/35 PASS")
print("Blocked research accesses: 0")
print("Test scripts unchanged: PASS")

print("\nMaximum differences:")

for name, value in summary.get(
    "max_differences", {}
).items():
    print(name, "|", value)

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "python_executable": sys.executable,
    "python_environment": sys.prefix,
    "previous_regression_checks": 35,
    "local_regression_checks": 35,
    "blocked_research_accesses": 0,
    "test_script_hashes": script_hashes,
    "previous_reports_backup": str(backup),
    "execution": execution,
    "regression_summary": summary,
    "independent_python_environment": True,
    "fusion_regression_completed": True,
    "fastapi_regression_completed": False,
    "full_system_independence_verified": False,
    "clinical_validation_completed": False
}

output = TOOLS / "local_venv_fusion_regression.json"

output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

installation_path = (
    TOOLS / "python_runtime_installation.json"
)

installation = read_json(installation_path)

installation["fusion_regression_completed"] = True

installation_path.write_text(
    json.dumps(installation, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Model loading: PASS")
print("Image predictions: PASS")
print("Regression checks: 35/35 PASS")
print("Local Python environment: PASS")
print("FastAPI local regression: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
