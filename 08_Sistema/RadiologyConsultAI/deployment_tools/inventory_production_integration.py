import json
import hashlib
import re

from pathlib import Path
from datetime import datetime

APP = Path.cwd().resolve()
TOOLS = APP / "deployment_tools"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


print("=" * 65)
print("11.93.9.6.1 - PRODUCTION INTEGRATION INVENTORY")
print("=" * 65)

print("\n[1] PREVIOUS VERIFICATION")

ai_path = (
    TOOLS /
    "ai_runtime_independence_final_verification.json"
)

lifecycle_path = (
    TOOLS /
    "system_lifecycle_verification.json"
)

ai = read_json(ai_path)
lifecycle = read_json(lifecycle_path)

require(
    ai["status"] == "PASS",
    "AI verification failed."
)

require(
    ai["ai_runtime_independence_verified_within_test_scope"]
    is True,
    "AI runtime verification incomplete."
)

require(
    lifecycle["status"] == "PASS",
    "Previous system lifecycle verification failed."
)

state = read_json(
    APP / "system_runtime/system_processes.json"
)

require(
    state["status"] == "STOPPED",
    "System must be stopped."
)

print("AI runtime verification: PASS")
print("Previous system lifecycle: PASS")
print("System state: STOPPED")

print("\n[2] PRODUCTION FILE INVENTORY")

files = {
    "startup": APP / "Start_System.ps1",
    "shutdown": APP / "Stop_System.ps1",
    "guard": TOOLS / "runtime_independence_guard.py",
    "guarded_launcher":
        TOOLS / "start_fastapi_guarded_test.py",
    "console_shutdown":
        TOOLS / "console_shutdown.py",
    "web_program":
        APP / "RadiologyConsultAI.Web/Program.cs",
    "web_settings":
        APP / "RadiologyConsultAI.Web/appsettings.json"
}

inventory = {}

for key, path in files.items():

    require(
        path.is_file(),
        f"Missing required file: {path.name}"
    )

    inventory[key] = {
        "relative_path": path.relative_to(APP).as_posix(),
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size
    }

    print(f"{path.name}: FOUND")

print("\n[3] STARTUP INTEGRATION POINTS")

patterns = {
    "startup": [
        r"Start-Process.*Python",
        r"uvicorn",
        r"main:app",
        r"Wait-Api",
        r"api_launcher_pid",
        r"api_listener_pid",
        r"api_stderr",
        r"system_processes\.json"
    ],
    "shutdown": [
        r"uvicorn",
        r"main:app",
        r"CommandLine.*match",
        r"console_shutdown",
        r"Application shutdown complete",
        r"Finished server process",
        r"api_listener_pid"
    ],
    "guarded_launcher": [
        r"session.*exists",
        r"report.*exists",
        r"STOPPED",
        r"KeyboardInterrupt",
        r"server\.run",
        r"write_report"
    ]
}

findings = {}

for key, expressions in patterns.items():

    lines = files[key].read_text(
        encoding="utf-8-sig"
    ).splitlines()

    matches = []

    for number, line in enumerate(lines, 1):

        if any(
            re.search(pattern, line, re.IGNORECASE)
            for pattern in expressions
        ):

            matches.append({
                "line": number,
                "text": line.strip()
            })

    findings[key] = matches

    print(f"\n{files[key].name}: {len(matches)} matches")

    for item in matches[:8]:

        print(
            f"L{item['line']}: "
            f"{item['text'][:160]}"
        )

print("\n[4] WEB CONFIGURATION INVENTORY")

web = APP / "RadiologyConsultAI.Web"

settings_files = sorted(
    web.glob("appsettings*.json")
)

configuration = []

for path in settings_files:

    data = read_json(path)

    configuration.append({
        "relative_path": path.relative_to(APP).as_posix(),
        "sha256": sha256(path),
        "top_level_keys": list(data.keys()),
        "connection_string_names": list(
            data.get("ConnectionStrings", {}).keys()
        )
    })

    print(f"{path.name}: FOUND")

print("\n[5] VERIFICATION REPORT")

report = {
    "status": "INVENTORY_COMPLETE",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),
    "ai_verification_sha256": sha256(ai_path),
    "lifecycle_verification_sha256": sha256(lifecycle_path),
    "system_state": state["status"],
    "file_inventory": inventory,
    "integration_points": findings,
    "web_configuration_inventory": configuration,
    "production_guard_integrated": False,
    "effective_web_configuration_verified": False,
    "source_files_modified": False,
    "full_system_independence_verified": False
}

output = (
    TOOLS /
    "production_integration_inventory.json"
)

report["source_files_unchanged"] = all(
    sha256(files[key]) == item["sha256"]
    for key, item in inventory.items()
)

require(
    report["source_files_unchanged"],
    "Unexpected source changes."
)

output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Inventory report: SAVED")
print("Source files modified: NONE")
print("System started: NO")

print("\n" + "=" * 65)
print("Production integration inventory: COMPLETE")
print("STATUS: PASS")
print("=" * 65)
