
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

import torch
import torchvision
import ultralytics
import fastapi
import uvicorn

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

if torch.ones(2, device="cuda").sum().item() != 2:
    raise RuntimeError("CUDA verification failed")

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
    "cuda_available": True,
    "cuda_tensor_verified": True,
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

print("Runtime initialization: PASS")
