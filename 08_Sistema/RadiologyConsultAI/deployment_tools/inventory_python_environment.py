import json
import sys
import platform
import shutil
import subprocess
import importlib.metadata as metadata
from pathlib import Path
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
SERVICE = APP / "ai-service"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

print("=" * 65)
print("11.93.5.5 - FINAL FASTAPI VERIFICATION")
print("=" * 65)

audit_path = (
    TOOLS / "fastapi_standalone_access_report.json"
)

regression_path = (
    TOOLS / "fastapi_regression_results"
    / "regression_summary.json"
)

integration_path = (
    TOOLS / "fastapi_standalone_integration.json"
)

direct_path = (
    TOOLS / "full_fusion_regression_summary.json"
)

audit = read_json(audit_path)
regression = read_json(regression_path)
integration = read_json(integration_path)
direct = read_json(direct_path)

assert audit_path.stat().st_mtime >= (
    regression_path.stat().st_mtime
)

assert direct["status"] == "PASS"
assert direct["passed_checks"] == 35

assert regression["status"] == "PASS"
assert regression["cases_passed"] == 5
assert regression["checks_passed"] == 35
assert regression["visualizations_verified"] == 20
assert regression["visualization_cases_passed"] == 5

assert audit["blocked_access_count"] == 0
assert not audit["blocked_accesses"]
assert audit["local_access_count"] > 0

regression.update({
    "server_access_audit_pending": False,
    "server_access_audit_completed": True,
    "blocked_external_accesses": 0,
    "local_fusion_file_accesses":
        audit["local_access_count"]
})

integration.update({
    "runtime_test_completed": True,
    "api_regression_completed": True,
    "server_access_audit_completed": True,
    "blocked_external_accesses": 0
})

summary = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "fusion_version": "6.0",
    "direct_regression_checks": 35,
    "api_regression_checks": 35,
    "visualizations_verified": 20,
    "local_fusion_file_accesses":
        audit["local_access_count"],
    "blocked_external_accesses": 0,
    "mean_api_seconds":
        regression["mean_api_seconds"],
    "standalone_fastapi_verified": True,
    "independent_python_environment": False,
    "full_system_independence_verified": False,
    "clinical_validation_completed": False
}

write_json(regression_path, regression)
write_json(integration_path, integration)

write_json(
    TOOLS / "fastapi_standalone_final_verification.json",
    summary
)

print("Direct regression: 35/35 PASS")
print("API regression: 35/35 PASS")
print("Visualizations: 20/20 PASS")
print("Local Fusion files:", audit["local_access_count"])
print("Blocked external accesses: 0")
print("Final reports: SAVED")
print("STATUS: PASS")

print("\n" + "=" * 65)
print("11.93.6.1 - PYTHON ENVIRONMENT INVENTORY")
print("=" * 65)

import torch

packages = [
    "torch",
    "torchvision",
    "ultralytics",
    "fastapi",
    "uvicorn",
    "python-multipart",
    "numpy",
    "opencv-python",
    "Pillow",
    "matplotlib",
    "scipy",
    "pandas",
    "scikit-learn",
    "joblib",
    "requests",
    "PyYAML",
    "timm",
    "pydantic"
]

versions = {}

print("Python:", platform.python_version())
print("Architecture:", platform.machine())
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\n[1] LIBRARY VERSIONS")

for package in packages:

    try:
        version = metadata.version(package)
    except metadata.PackageNotFoundError:
        version = None

    versions[package] = version

    print(
        package,
        "|",
        version if version else "NOT INSTALLED"
    )

freeze = subprocess.run(
    [sys.executable, "-m", "pip", "freeze", "--all"],
    capture_output=True,
    text=True,
    check=True
).stdout

freeze_path = TOOLS / "source_environment_freeze.txt"

freeze_path.write_text(
    freeze,
    encoding="utf-8"
)

pip_check = subprocess.run(
    [sys.executable, "-m", "pip", "check"],
    capture_output=True,
    text=True
)

(TOOLS / "source_environment_pip_check.txt").write_text(
    pip_check.stdout + pip_check.stderr,
    encoding="utf-8"
)

target = SERVICE / ".venv"

disk = shutil.disk_usage(APP)

inventory = {
    "python_version": platform.python_version(),
    "python_executable": sys.executable,
    "base_python_executable": getattr(
        sys, "_base_executable", None
    ),
    "source_environment": sys.prefix,
    "base_prefix": sys.base_prefix,
    "cuda_version": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "packages": versions,
    "installed_package_count": len(
        list(metadata.distributions())
    ),
    "pip_check_passed": pip_check.returncode == 0,
    "target_environment": str(target),
    "target_exists": target.exists(),
    "free_disk_gib": disk.free / 1024**3,
    "environment_created": False
}

write_json(
    TOOLS / "python_environment_inventory.json",
    inventory
)

print("\n[2] ENVIRONMENT PREPARATION")

print(
    "Installed packages:",
    inventory["installed_package_count"]
)

print(
    "Source pip check:",
    "PASS" if inventory["pip_check_passed"] else "FAIL"
)

print(
    "Free disk GiB:",
    round(inventory["free_disk_gib"], 2)
)

print("Target .venv exists:", target.exists())
print("Full package inventory: SAVED")
print("Original environment: UNCHANGED")
print("New environment: NOT YET CREATED")
print("STATUS: INVENTORY COMPLETE")
print("=" * 65)
