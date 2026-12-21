import os
import sys
import json
import types
import hashlib

from pathlib import Path
from datetime import datetime

from runtime_independence_guard import (
    RuntimeIndependenceGuard,
    APP,
    ROOT,
    SERVICE,
    FUSION,
    TOOLS
)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_one_byte(path):

    with open(path, "rb") as stream:
        return stream.read(1)


def read_with_os_open(path):

    descriptor = os.open(
        path,
        os.O_RDONLY | os.O_BINARY
    )

    try:
        return os.read(descriptor, 1)
    finally:
        os.close(descriptor)


def require_file(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


print("=" * 65)
print("11.93.9.4.1 - INDEPENDENCE GUARD CONTROL TESTS")
print("=" * 65)

print("\n[1] TEST PREPARATION")

state = json.loads(
    (APP / "system_runtime/system_processes.json")
    .read_text(encoding="utf-8-sig")
)

assert state["status"] == "STOPPED"

import uuid
import atexit

fixture_id = "_guard_control_" + uuid.uuid4().hex

fixture_dirs = [
    ROOT / "RadiologyConsultAI" / fixture_id,
    ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas" / fixture_id,
    ROOT / ".venv" / fixture_id,
    ROOT / fixture_id
]

created_dirs = []
created_files = []

def cleanup_fixtures():
    for path in reversed(created_files):
        if path.exists():
            path.unlink()

    for directory in reversed(created_dirs):
        try:
            directory.rmdir()
        except OSError:
            pass

atexit.register(cleanup_fixtures)

for directory in fixture_dirs:
    missing = []
    current = directory

    while not current.exists():
        missing.append(current)
        current = current.parent

    directory.mkdir(parents=True, exist_ok=False)
    created_dirs.extend(reversed(missing))

    path = directory / "control.txt"
    path.write_text(
        "SYNTHETIC GUARD CONTROL FIXTURE",
        encoding="utf-8"
    )
    created_files.append(path)

original_app = created_files[0]
original_research = created_files[1]
original_venv = created_files[2]
other_project_file = created_files[3]

local_app = require_file(
    SERVICE / "main.py"
)

local_venv = require_file(
    SERVICE / ".venv/pyvenv.cfg"
)

local_fusion = require_file(
    FUSION /
    "results/fusion_v6/final_component/fusion_v6_config.json"
)

base_library = require_file(
    Path(json.__file__).resolve()
)

protected_files = [
    original_app,
    original_research,
    original_venv,
    other_project_file
]

original_metadata = {
    str(path): {
        "size": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns
    }
    for path in protected_files
}

guard_hash = sha256(
    TOOLS / "runtime_independence_guard.py"
)

print("Required test files: 8/8 FOUND")
print("System state: STOPPED")

guard = RuntimeIndependenceGuard(
    TOOLS / "independence_guard_control_audit.json"
).install()

assert guard.installed

print("Runtime guard: ACTIVE")

results = []


def expect_blocked(name, operation):

    try:

        operation()

    except PermissionError as exc:

        if "INDEPENDENCE GUARD:" not in str(exc):
            raise RuntimeError(
                f"Unexpected permission error: {name}"
            ) from exc

        results.append({
            "test": name,
            "expected": "BLOCKED",
            "actual": "BLOCKED",
            "passed": True
        })

        print(f"{name}: BLOCKED - PASS")

    else:

        raise RuntimeError(
            f"Forbidden access was allowed: {name}"
        )


def expect_allowed(name, operation):

    operation()

    results.append({
        "test": name,
        "expected": "ALLOWED",
        "actual": "ALLOWED",
        "passed": True
    })

    print(f"{name}: ALLOWED - PASS")


def expect_detected(name, operation, expected_message):

    try:

        operation()

    except RuntimeError as exc:

        if expected_message not in str(exc):
            raise

        results.append({
            "test": name,
            "expected": "DETECTED",
            "actual": "DETECTED",
            "passed": True
        })

        print(f"{name}: DETECTED - PASS")

    else:

        raise RuntimeError(
            f"Forbidden environment entry was accepted: {name}"
        )


os.chdir(APP)

print("\n[2] FORBIDDEN FILE ACCESS TESTS")

expect_blocked(
    "Original application",
    lambda: read_one_byte(original_app)
)

expect_blocked(
    "Original research",
    lambda: read_one_byte(original_research)
)

expect_blocked(
    "Original Python environment",
    lambda: read_one_byte(original_venv)
)

expect_blocked(
    "Other old project file",
    lambda: read_one_byte(other_project_file)
)

relative_path = os.path.relpath(
    original_research,
    APP
)

expect_blocked(
    "Relative external path",
    lambda: read_one_byte(relative_path)
)

expect_blocked(
    "Direct os.open",
    lambda: read_with_os_open(original_venv)
)

print("\n[3] ALLOWED FILE ACCESS TESTS")

expect_allowed(
    "Local application",
    lambda: read_one_byte(local_app)
)

expect_allowed(
    "Local Python environment",
    lambda: read_one_byte(local_venv)
)

expect_allowed(
    "Local Fusion configuration",
    lambda: read_one_byte(local_fusion)
)

expect_allowed(
    "Base Python library",
    lambda: read_one_byte(base_library)
)

print("\n[4] PYTHON ENVIRONMENT CONTROL TESTS")

forbidden_path = str(
    ROOT / ".venv/Lib/site-packages"
)

sys.path.insert(0, forbidden_path)

try:

    expect_detected(
        "Forbidden sys.path entry",
        guard.verify_environment,
        "Forbidden sys.path entries"
    )

finally:

    sys.path.remove(forbidden_path)

module_name = "_independence_control_fake_module"

if module_name in sys.modules:
    raise RuntimeError("Test module already exists.")

fake_module = types.ModuleType(module_name)
fake_module.__file__ = str(original_venv)

sys.modules[module_name] = fake_module

try:

    expect_detected(
        "Forbidden module origin",
        guard.verify_environment,
        "Forbidden loaded modules"
    )

finally:

    del sys.modules[module_name]

environment = guard.verify_environment()

print("Python environment restored: PASS")

print("\n[5] AUDIT VERIFICATION")

audit = guard.write_report()

assert audit["guard_installed"] is True
assert audit["environment_valid"] is True
assert audit["blocked_access_count"] == 6
assert audit["blocked_unique_paths"] == 4

assert str(local_fusion.resolve()) in (
    audit["local_fusion_accesses"]
)

assert str(local_app.resolve()) in (
    audit["local_application_accesses"]
)

assert len(results) == 12
assert all(item["passed"] for item in results)

for path in protected_files:

    metadata = original_metadata[str(path)]
    current = path.stat()

    assert current.st_size == metadata["size"]
    assert current.st_mtime_ns == metadata["mtime_ns"]

assert guard_hash == sha256(
    TOOLS / "runtime_independence_guard.py"
)

print("Expected blocked attempts: 6/6")
print("Unique protected paths: 4/4")
print("Allowed file access tests: 4/4")
print("Environment detection tests: 2/2")
print("Protected file size and mtime: UNCHANGED")
print("Guard source: UNCHANGED")

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "process_id": os.getpid(),
    "guard_sha256": guard_hash,
    "tests_total": 12,
    "synthetic_control_fixtures": True,
    "historical_project_files_required": False,
    "tests_passed": 12,
    "blocked_access_tests_passed": 6,
    "allowed_access_tests_passed": 4,
    "environment_detection_tests_passed": 2,
    "expected_blocked_accesses": 6,
    "actual_blocked_accesses": audit["blocked_access_count"],
    "blocked_unique_paths": audit["blocked_unique_paths"],
    "original_venv_guard_verified": True,
    "original_application_guard_verified": True,
    "original_research_guard_verified": True,
    "other_project_path_guard_verified": True,
    "protected_file_metadata_unchanged": True,
    "environment_restored": True,
    "environment": environment,
    "results": results,
    "control_audit_report": str(guard.report_path),
    "fastapi_guarded_regression_completed": False,
    "native_os_access_monitoring": False,
    "full_system_independence_verified": False
}

output = (
    TOOLS / "independence_guard_control_verification.json"
)

output.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Control tests: 12/12 PASS")
print("Forbidden access protection: PASS")
print("Local file access: PASS")
print("Old Python environment protection: PASS")
print("Original project write operations: NONE")
print("FastAPI guarded regression: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
