import ast
import json
import hashlib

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
print("11.93.9.6.2.2 - PRODUCTION GUARDED LAUNCHER")
print("=" * 65)

print("\n[1] VERIFIED SOURCE")

inventory = read_json(
    TOOLS / "production_integration_inventory.json"
)

ai = read_json(
    TOOLS / "ai_runtime_independence_final_verification.json"
)

final = read_json(
    TOOLS / "fastapi_guarded_final_access_verification.json"
)

require(
    ai["status"] == "PASS",
    "AI runtime verification failed."
)

require(
    final["status"] == "PASS",
    "Guarded runtime verification failed."
)

require(
    ai["shutdown_fix_runtime_verified"] is True,
    "Shutdown correction not verified."
)

state = read_json(
    APP / "system_runtime/system_processes.json"
)

require(
    state["status"] == "STOPPED",
    "System must be stopped."
)

source_path = (
    TOOLS / "start_fastapi_guarded_test.py"
)

target_path = (
    TOOLS / "start_fastapi_production.py"
)

guard_path = (
    TOOLS / "runtime_independence_guard.py"
)

source_hash = sha256(source_path)
guard_hash = sha256(guard_path)

require(
    source_hash.lower() == final["launcher_sha256"].lower(),
    "Test launcher integrity mismatch."
)

require(
    guard_hash.lower() == final["guard_sha256"].lower(),
    "Runtime guard integrity mismatch."
)

require(
    not target_path.exists(),
    "Production launcher already exists."
)

print("Verified test launcher: PASS")
print("Runtime guard integrity: PASS")
print("Corrected shutdown mechanism: VERIFIED")
print("System state: STOPPED")

print("\n[2] PRODUCTION SESSION DESIGN")

source = source_path.read_text(
    encoding="utf-8-sig"
)

old = """    audit_path = (
        TOOLS / "fastapi_guarded_access_report.json"
    )

    session_path = (
        TOOLS / "fastapi_guarded_session.json"
    )"""

new = """    import argparse
    import re

    parser = argparse.ArgumentParser(
        description="Full Fusion V6 production launcher"
    )

    parser.add_argument(
        "--session-id",
        required=True
    )

    args = parser.parse_args()

    require(
        re.fullmatch(
            r"[A-Za-z0-9_-]{1,100}",
            args.session_id
        ) is not None,
        "Invalid production session identifier."
    )

    sessions_root = (
        APP / "system_runtime" / "guarded_sessions"
    )

    sessions_root.mkdir(
        parents=True,
        exist_ok=True
    )

    session_dir = (
        sessions_root / args.session_id
    ).resolve()

    require(
        session_dir.parent == sessions_root.resolve(),
        "Invalid production session directory."
    )

    session_dir.mkdir(
        parents=False,
        exist_ok=False
    )

    audit_path = session_dir / "access_audit.json"
    session_path = session_dir / "session.json"
"""

require(
    source.count(old) == 1,
    "Expected report path block not found."
)

updated = source.replace(
    old,
    new,
    1
)

require(
    updated.replace(new, old, 1) == source,
    "Unexpected session path modifications."
)

print("Unique session identifier: IMPLEMENTED")
print("Separate session directory: IMPLEMENTED")
print("Previous session overwrite: BLOCKED")

print("\n[3] LAUNCHER COMPATIBILITY")

tree = ast.parse(updated)

require(
    "error_occurred" in updated,
    "Corrected shutdown handling missing."
)

require(
    "server.lifespan.shutdown_event.is_set()" in updated,
    "Lifespan shutdown verification missing."
)

require(
    "server.run(sockets=[listener])" in updated,
    "Exclusive socket execution missing."
)

# Inspect the guard constructor to ensure that the new
# session audit path is permitted before writing the launcher.

guard_tree = ast.parse(
    guard_path.read_text(encoding="utf-8-sig")
)

guard_class = next(
    node
    for node in guard_tree.body
    if isinstance(node, ast.ClassDef)
    and node.name == "RuntimeIndependenceGuard"
)

constructor = next(
    node
    for node in guard_class.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "__init__"
)

guard_source = ast.unparse(constructor)

# The tested guard may restrict audit output to deployment_tools.
# In that case, keep production session reports under that
# permitted directory without changing the guard itself.

if "TOOLS" in guard_source:

    old_root = (
        'APP / "system_runtime" / "guarded_sessions"'
    )

    new_root = (
        'TOOLS / "guarded_sessions"'
    )

    require(
        updated.count(old_root) == 1,
        "Unexpected production session root."
    )

    updated = updated.replace(
        old_root,
        new_root,
        1
    )

    session_root = "deployment_tools/guarded_sessions"

    print("Guard audit location restriction: DETECTED")
    print("Production audit location: ADAPTED")

else:

    session_root = "system_runtime/guarded_sessions"

    print("Guard audit location restriction: NOT DETECTED")

ast.parse(updated)

# Check whether the original launcher derives its own
# SHA256 from __file__, rather than a fixed test filename.

require(
    "__file__" in updated,
    "Launcher self-location verification missing."
)

print("Python syntax: PASS")
print("Shutdown verification: PRESERVED")
print("Exclusive socket execution: PRESERVED")

print("\n[4] WRITE PRODUCTION LAUNCHER")

target_path.write_text(
    updated,
    encoding="utf-8"
)

require(
    target_path.read_text(encoding="utf-8") == updated,
    "Production launcher write failed."
)

require(
    sha256(source_path) == source_hash,
    "Test launcher was modified."
)

require(
    sha256(guard_path) == guard_hash,
    "Runtime guard was modified."
)

for key in ("startup", "shutdown"):

    item = inventory["file_inventory"][key]

    require(
        sha256(APP / item["relative_path"]).lower()
        == item["sha256"].lower(),
        f"Unexpected {key} modification."
    )

print("Production launcher: CREATED")
print("Test launcher: UNCHANGED")
print("Runtime guard: UNCHANGED")
print("Start_System.ps1: UNCHANGED")
print("Stop_System.ps1: UNCHANGED")

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),
    "production_launcher": target_path.relative_to(APP).as_posix(),
    "production_launcher_sha256": sha256(target_path),
    "test_launcher_sha256": source_hash,
    "guard_sha256": guard_hash,
    "production_session_root": session_root,
    "session_id_argument": "--session-id",
    "session_filename": "session.json",
    "audit_filename": "access_audit.json",
    "unique_session_directory_implemented": True,
    "previous_session_overwrite_blocked": True,
    "verified_shutdown_logic_preserved": True,
    "exclusive_socket_binding_preserved": True,
    "test_launcher_modified": False,
    "runtime_guard_modified": False,
    "production_startup_modified": False,
    "production_shutdown_modified": False,
    "production_launcher_runtime_verified": False,
    "full_system_independence_verified": False
}

output = (
    TOOLS / "production_guarded_launcher_preparation.json"
)

output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Production guarded launcher: CREATED")
print("Session root:", session_root)
print("Original test evidence: PRESERVED")
print("Production startup integration: PENDING")
print("Runtime verification: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
