import sys
import json
import platform
import subprocess
from pathlib import Path
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
SERVICE = APP / "ai-service"

TARGET = SERVICE / ".venv"
NEW_PYTHON = TARGET / "Scripts/python.exe"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

inventory = read_json(
    TOOLS / "python_environment_inventory.json"
)

selection = read_json(
    TOOLS / "python_dependency_selection.json"
)

assert inventory["pip_check_passed"]
assert not selection["missing_dependencies"]
assert not selection["missing_runtime_files"]
assert not selection["unresolved_imports"]
assert selection["selected_packages"] == 59

print("=" * 65)
print("11.93.6.3 - INDEPENDENT PYTHON ENVIRONMENT")
print("=" * 65)

print("\n[1] PREREQUISITES")

base_python = Path(sys._base_executable).resolve()

assert base_python.is_file()
assert platform.python_version() == inventory["python_version"]

assert not TARGET.exists(), (
    "Target environment already exists. "
    "Automatic overwrite is not permitted."
)

print("Base Python:", base_python)
print("Python version:", platform.python_version())
print("Dependency selection: PASS")
print("Target directory: AVAILABLE")

print("\n[2] ENVIRONMENT CREATION")

subprocess.run(
    [
        str(base_python),
        "-m",
        "venv",
        str(TARGET)
    ],
    check=True
)

assert NEW_PYTHON.is_file()

print("Local .venv: CREATED")
print("Local Python executable: FOUND")

print("\n[3] ENVIRONMENT VERIFICATION")

probe_code = """
import sys
import json
import site
import platform

print(json.dumps({
    "version": platform.python_version(),
    "executable": sys.executable,
    "prefix": sys.prefix,
    "base_prefix": sys.base_prefix,
    "user_site_enabled": site.ENABLE_USER_SITE,
    "sys_path": sys.path
}))
"""

probe = subprocess.run(
    [str(NEW_PYTHON), "-c", probe_code],
    capture_output=True,
    text=True,
    check=True
)

environment = json.loads(probe.stdout)

assert environment["version"] == inventory["python_version"]

assert Path(
    environment["prefix"]
).resolve() == TARGET.resolve()

assert Path(
    environment["executable"]
).resolve() == NEW_PYTHON.resolve()

assert environment["prefix"] != environment["base_prefix"]
assert environment["user_site_enabled"] is False

source_environment = Path(
    inventory["source_environment"]
).resolve()

assert source_environment != TARGET.resolve()

external_source_paths = [
    value for value in environment["sys_path"]
    if value and Path(value).resolve().is_relative_to(
        source_environment
    )
]

assert not external_source_paths, external_source_paths

config = (
    TARGET / "pyvenv.cfg"
).read_text(encoding="utf-8")

assert (
    "include-system-site-packages = false"
    in config.lower()
)

print("Python version:", environment["version"])
print("Virtual environment isolation: PASS")
print("System site-packages: DISABLED")
print("User site-packages: DISABLED")
print("Original .venv paths:", len(external_source_paths))

print("\n[4] PIP VERIFICATION")

pip_version = subprocess.run(
    [str(NEW_PYTHON), "-m", "pip", "--version"],
    capture_output=True,
    text=True,
    check=True
).stdout.strip()

print(pip_version)

report = {
    "status": "PASS",
    "created_at": datetime.now().isoformat(),
    "environment_path": str(TARGET),
    "python_executable": str(NEW_PYTHON),
    "base_python": str(base_python),
    "python_version": environment["version"],
    "source_environment_paths": external_source_paths,
    "system_site_packages_enabled": False,
    "user_site_packages_enabled": False,
    "environment_created": True,
    "packages_installed": False,
    "cuda_verified": False,
    "runtime_verified": False,
    "full_system_independence_verified": False
}

output = TOOLS / "python_environment_creation.json"

output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Local Python environment: CREATED")
print("Original environment: UNCHANGED")
print("Environment isolation: PASS")
print("GPU packages: NOT YET INSTALLED")
print("Runtime packages: NOT YET INSTALLED")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
