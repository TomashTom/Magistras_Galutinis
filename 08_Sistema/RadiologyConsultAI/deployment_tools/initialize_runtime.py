
import sys
import json
import subprocess
import hashlib
from pathlib import Path
from datetime import datetime, timezone

TOOLS = Path(__file__).resolve().parent
APP = TOOLS.parent
SERVICE = APP / "ai-service"
VENV = SERVICE / ".venv"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write_json(name, data):
    target = TOOLS / name
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )
    temporary.replace(target)

state = read_json(
    APP / "system_runtime/system_processes.json"
)

if state["status"] != "STOPPED":
    raise RuntimeError("System must be stopped")

if Path(state["application_root"]).resolve() != APP:
    raise RuntimeError("Incorrect application registry")

if sys.flags.optimize != 0:
    raise RuntimeError("Python optimization is not allowed")

if sys.version_info[:2] != (3, 12):
    raise RuntimeError("Python 3.12 required")

if Path(sys.prefix).resolve() != VENV.resolve():
    raise RuntimeError("Incorrect Python environment")

from runtime_independence_guard import RuntimeIndependenceGuard

guard = RuntimeIndependenceGuard(
    TOOLS / "setup_environment_audit.json"
)

guard.verify_environment()

# Invalidate stale launcher preparation before testing.
preparation = TOOLS / "production_guarded_launcher_preparation.json"

if preparation.exists():
    preparation.unlink()

preparation_v7 = TOOLS / "production_guarded_launcher_preparation_v7.json"

if preparation_v7.exists():
    preparation_v7.unlink()


import os
from start_fastapi_production_v7 import selected_device, verify_cpu_runtime

device = selected_device()

if device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    verify_cpu_runtime()

import torch
import torchvision
import ultralytics
import fastapi
import uvicorn

if device == "cuda:0" and not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

if device == "cpu" and torch.cuda.is_available():
    raise RuntimeError("CPU isolation failed")

if torch.ones(2, device=device).sum().item() != 2:
    raise RuntimeError("Tensor execution verification failed")

print("Selected execution device:", device)

subprocess.run(
    [sys.executable, "-m", "pip", "check"],
    check=True
)

environment = guard.verify_environment()

# Verify the original frozen Fusion deployment contract.
sys.path.insert(0, str(SERVICE))

from fusion_v6_adapter import verify_deployment_runtime

verify_deployment_runtime()

print("Fusion deployment integrity: PASS")

report = {
    "status": "PASS",
    "application_root": str(APP),
    "python_executable": sys.executable,
    "base_python_executable": sys._base_executable,
    "python_version": sys.version,
    "environment": environment,
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda,
    "device": device,
    "cuda_available": torch.cuda.is_available(),
    "cuda_tensor_verified": device == "cuda:0",
    "cpu_tensor_verified": device == "cpu",
    "source": "CURRENT_LOCAL_ENVIRONMENT",
    "verified_at": datetime.now(timezone.utc).isoformat()
}

control_path = (
    TOOLS / "independence_guard_control_verification.json"
)

if control_path.exists():
    control_path.unlink()

subprocess.run(
    [
        sys.executable,
        str(TOOLS / "test_runtime_independence_guard.py")
    ],
    cwd=APP,
    check=True
)

control = read_json(control_path)

guard_hash = sha(
    TOOLS / "runtime_independence_guard.py"
)

launcher_hash = sha(
    TOOLS / "start_fastapi_production.py"
)

if (
    control["status"] != "PASS"
    or control["tests_passed"] != 12
    or control["actual_blocked_accesses"] != 6
    or control["guard_sha256"] != guard_hash
    or not control["synthetic_control_fixtures"]
):
    raise RuntimeError("Guard control contract failed")

write_json(
    "python_environment_inventory.json",
    report
)

write_json(
    "independent_python_final_verification.json",
    report
)

write_json(
    "production_guarded_launcher_preparation.json",
    {
        "status": "PASS",
        "application_root": str(APP),
        "production_launcher_sha256": launcher_hash,
        "guard_sha256": guard_hash,
        "control_tests_passed": 12,
        "source": "CURRENT_AUTOMATED_SETUP",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "production_launcher_runtime_verified": False,
        "full_system_independence_verified": False
    }
)


# V7 AUTOMATED RUNTIME INITIALIZATION

import re

v7_manifest_path = SERVICE / "fusion_v7/deployment_manifest.json"
v7_launcher_path = TOOLS / "start_fastapi_production_v7.py"

if not v7_manifest_path.is_file():
    raise RuntimeError("V7 deployment manifest missing")

if not v7_launcher_path.is_file():
    raise RuntimeError("V7 production launcher missing")

v7_manifest_hash = sha(v7_manifest_path)
v7_manifest = read_json(v7_manifest_path)

if (
    v7_manifest["status"] != "FROZEN"
    or v7_manifest["method"] != "V7_K5_ABCD_HGB"
    or v7_manifest["feature_count"] != 84
    or v7_manifest["threshold"] != 0.30
    or v7_manifest["research_only"] is not True
):
    raise RuntimeError("Unexpected V7 deployment configuration")

launcher_source = v7_launcher_path.read_text(encoding="utf-8-sig")

expected_manifest = re.search(
    r'sha256\(manifest_path\)\s*==\s*"([a-f0-9]{64})"',
    launcher_source
)

if not expected_manifest:
    raise RuntimeError("V7 launcher manifest contract missing")

if expected_manifest.group(1) != v7_manifest_hash:
    raise RuntimeError("V7 deployment manifest hash mismatch")

verified = 0

for name, expected in v7_manifest["files"].items():

    artifact = (SERVICE / name).resolve()

    if not artifact.is_relative_to(SERVICE.resolve()):
        raise RuntimeError(f"External V7 artifact: {name}")

    if not artifact.is_file():
        raise FileNotFoundError(artifact)

    if sha(artifact) != expected:
        raise RuntimeError(f"V7 artifact hash mismatch: {name}")

    verified += 1
    print("V7 INTEGRITY PASS:", name)

if verified != 9:
    raise RuntimeError("Unexpected V7 deployment file count")

# The original guard tests must have actually succeeded in
# this environment before V7 launch preparation is created.

if (
    control["status"] != "PASS"
    or control["tests_passed"] != 12
    or control["actual_blocked_accesses"] != 6
    or control["guard_sha256"] != guard_hash
):
    raise RuntimeError("Current runtime guard verification failed")

write_json(
    "production_guarded_launcher_preparation_v7.json",
    {
        "status": "PASS",
        "production_launcher": "deployment_tools/start_fastapi_production_v7.py",
        "production_launcher_sha256": sha(v7_launcher_path),
        "guard_sha256": guard_hash,
        "deployment_manifest_sha256": v7_manifest_hash,
        "deployment_version": v7_manifest["version"],
        "control_tests_passed": 12,
        "deployment_files_verified": verified,
        "source": "CURRENT_AUTOMATED_SETUP",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "production_launcher_runtime_verified": False,
        "full_system_independence_verified": False
    }
)

print("V7 deployment integrity: 9/9 PASS")
print("Current guard control tests: 12/12 PASS")
print("V7 launcher preparation: PASS")


print("Runtime initialization: PASS")
