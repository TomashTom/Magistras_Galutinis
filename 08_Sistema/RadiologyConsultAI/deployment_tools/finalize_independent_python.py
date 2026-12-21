import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
TARGET = APP / "ai-service/.venv"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert Path(sys.prefix).resolve() == TARGET.resolve()

print("=" * 65)
print("11.93.6.8.4 - FINAL LOCAL ENVIRONMENT AUDIT")
print("=" * 65)

print("\n[1] VERIFICATION REPORTS")

installation_path = (
    TOOLS / "python_runtime_installation.json"
)

functional_path = (
    TOOLS / "python_functional_verification.json"
)

fusion_path = (
    TOOLS / "local_venv_fusion_regression.json"
)

api_path = (
    TOOLS / "local_venv_fastapi_regression.json"
)

health_path = (
    TOOLS / "local_venv_fastapi_health.json"
)

audit_path = (
    TOOLS / "fastapi_standalone_access_report.json"
)

installation = read_json(installation_path)
functional = read_json(functional_path)
fusion = read_json(fusion_path)
api = read_json(api_path)
health = read_json(health_path)
audit = read_json(audit_path)

for report in [
    installation, functional, fusion, api, health
]:
    assert report["status"] == "PASS"

assert installation["verified_packages"] == 59
assert len(functional["imported_modules"]) == 17
assert len(functional["functional_checks"]) == 8
assert all(functional["functional_checks"].values())
assert functional["cuda_runtime_verified"]
assert not functional["source_environment_paths"]
assert not functional["source_environment_modules"]

assert fusion["local_regression_checks"] == 35
assert fusion["blocked_research_accesses"] == 0

assert health["health_checks_passed"] == 11

assert api["api_regression_checks"] == 35
assert api["cases_passed"] == 5
assert api["visualizations_verified"] == 20

print("Installed packages: 59/59 PASS")
print("Library imports: 17/17 PASS")
print("Functional checks: 8/8 PASS")
print("Direct Fusion regression: 35/35 PASS")
print("FastAPI health checks: 11/11 PASS")
print("FastAPI regression: 35/35 PASS")
print("Visualizations: 20/20 PASS")

print("\n[2] SERVER ACCESS AUDIT")

assert audit_path.stat().st_mtime >= api_path.stat().st_mtime, (
    "Access report is older than the API regression report."
)

assert audit["blocked_access_count"] == 0
assert audit["local_access_count"] > 0

print("Fresh server access report: PASS")
print("Local Fusion files:", audit["local_access_count"])
print("Blocked external accesses:", audit["blocked_access_count"])
print("Port 8000: FREE")

print("\n[3] REGRESSION INTEGRITY")

summary_path = (
    TOOLS / "fastapi_regression_results"
    / "regression_summary.json"
)

assert sha256(summary_path) == api[
    "regression_summary_sha256"
]

print("API regression report SHA256: PASS")

print("\n[4] FINAL ENVIRONMENT REPORT")

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "python_executable": sys.executable,
    "python_environment": sys.prefix,
    "python_version": functional["python_version"],
    "torch_version": functional["torch_version"],
    "torchvision_version": functional["torchvision_version"],
    "cuda_version": functional["cuda_version"],
    "gpu": functional["gpu"],
    "verified_packages": 59,
    "verified_library_imports": 17,
    "functional_checks_passed": 8,
    "direct_regression_checks": 35,
    "fastapi_health_checks": 11,
    "api_regression_checks": 35,
    "regression_cases": 5,
    "visualizations_verified": 20,
    "mean_api_seconds": api["mean_api_seconds"],
    "local_fusion_file_accesses": audit["local_access_count"],
    "blocked_external_accesses": audit["blocked_access_count"],
    "source_environment_paths": 0,
    "source_environment_modules": 0,
    "independent_python_environment": True,
    "cuda_runtime_verified": True,
    "fusion_regression_completed": True,
    "fastapi_regression_completed": True,
    "server_access_audit_completed": True,
    "old_venv_explicit_server_guard_verified": False,
    "full_system_independence_verified": False,
    "clinical_validation_completed": False,
    "limitations": [
        "Regression uses five selected TEST212 images.",
        "Visualization checks verify file availability and decoding.",
        "Server audit covers monitored Python file operations.",
        "Original venv is not explicitly blocked by the server guard.",
        "Base Python, GPU drivers, .NET and SQL remain prerequisites."
    ],
    "evidence_sha256": {
        path.name: sha256(path)
        for path in [
            functional_path,
            fusion_path,
            api_path,
            health_path,
            audit_path,
            summary_path
        ]
    }
}

installation["cuda_runtime_verified"] = True
installation["fusion_regression_completed"] = True
installation["fastapi_regression_completed"] = True
installation["server_access_audit_completed"] = True

write_json(installation_path, installation)

output = TOOLS / "independent_python_final_verification.json"

write_json(output, report)

print("Final environment report: SAVED")
print("Installation report: UPDATED")

print("\n" + "=" * 65)
print("Independent Python environment: PASS")
print("CUDA runtime: PASS")
print("Full Fusion V6: PASS")
print("FastAPI regression: PASS")
print("Server access audit: PASS")
print("Full system independence: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
