import ast
import json
import shutil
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
print("11.93.9.5.5.2 - GUARDED SHUTDOWN FIX")
print("=" * 65)

print("\n[1] FAILURE DIAGNOSIS")

launcher = TOOLS / "start_fastapi_guarded_test.py"

session = read_json(
    TOOLS / "fastapi_guarded_session.json"
)

audit = read_json(
    TOOLS / "fastapi_guarded_access_report.json"
)

regression = read_json(
    TOOLS / "fastapi_guarded_regression_verification.json"
)

require(
    session["status"] == "FAILED",
    "Unexpected session status."
)

require(
    session["error"] == "KeyboardInterrupt()",
    "Unexpected failure cause."
)

require(
    session["process_id"] == audit["process_id"]
    == regression["server_process_id"],
    "Process identity mismatch."
)

require(
    audit["status"] == "AUDIT_COMPLETE",
    "Incomplete access audit."
)

require(
    audit["blocked_access_count"] == 0,
    "Unexpected external access attempts."
)

require(
    audit["environment_valid"] is True,
    "Invalid Python environment."
)

require(
    regression["status"] == "PASS",
    "Previous regression failed."
)

require(
    sha256(launcher).lower()
    == session["launcher_sha256"].lower(),
    "Launcher integrity mismatch."
)

print("Failure cause: KeyboardInterrupt")
print("Previous regression: PASS")
print("Blocked project access attempts: 0")
print("Final Python environment: PASS")

print("\n[2] BACKUP ORIGINAL EVIDENCE")

stamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

backup = (
    TOOLS / "backups" /
    f"guarded_shutdown_fix_{stamp}"
)

backup.mkdir(
    parents=True,
    exist_ok=False
)

files = [
    "start_fastapi_guarded_test.py",
    "fastapi_guarded_session.json",
    "fastapi_guarded_access_report.json",
    "fastapi_guarded_health_verification.json",
    "fastapi_guarded_regression_verification.json"
]

hashes = {}

for name in files:

    source = TOOLS / name
    target = backup / name

    shutil.copy2(source, target)

    require(
        sha256(source) == sha256(target),
        f"Backup integrity failed: {name}"
    )

    hashes[name] = sha256(source)

print("Original evidence backed up: 5/5")
print("Backup SHA256 verification: PASS")

print("\n[3] LAUNCHER CORRECTION")

source = launcher.read_text(
    encoding="utf-8-sig"
)

old = """        except BaseException as exc:

            session["status"] = "FAILED"
            session["error"] = repr(exc)

            raise"""

new = """        except KeyboardInterrupt as exc:

            if (
                server.started
                and server.should_exit
                and not server.force_exit
                and server.lifespan.shutdown_event.is_set()
                and not server.lifespan.shutdown_failed
                and not server.lifespan.error_occurred
            ):

                session["status"] = "EXITED"
                session["shutdown_reason"] = "KEYBOARD_INTERRUPT"
                session["lifespan_shutdown_completed"] = True

            else:

                session["status"] = "FAILED"
                session["error"] = repr(exc)

                raise

        except BaseException as exc:

            session["status"] = "FAILED"
            session["error"] = repr(exc)

            raise"""

require(
    source.count(old) == 1,
    "Expected exception handler not found exactly once."
)

updated = source.replace(
    old,
    new,
    1
)

ast.parse(updated)

require(
    updated.replace(new, old, 1) == source,
    "Unexpected launcher modifications."
)

# Verify the installed Uvicorn implementation exposes
# the attributes used by the corrected handler.

from uvicorn.lifespan.on import LifespanOn
import inspect

lifespan_source = inspect.getsource(LifespanOn)

for attribute in (
    "shutdown_event",
    "shutdown_failed",
    "error_occurred"
):

    require(
        f"self.{attribute}" in lifespan_source,
        f"Unsupported Uvicorn attribute: {attribute}"
    )

launcher.write_text(
    updated,
    encoding="utf-8"
)

require(
    launcher.read_text(encoding="utf-8") == updated,
    "Launcher write verification failed."
)

print("KeyboardInterrupt handling: CORRECTED")
print("Lifespan shutdown checks: IMPLEMENTED")
print("Unexpected exceptions: STILL FAIL")
print("Python syntax: PASS")
print("Unrelated source changes: NONE")

print("\n[4] PREPARE FRESH TEST SESSION")

for name in files[1:]:

    source_path = TOOLS / name

    require(
        sha256(source_path) == hashes[name],
        f"Original report changed: {name}"
    )

    source_path.unlink()

print("Previous reports: PRESERVED IN BACKUP")
print("Active session reports: CLEARED")
print("Fresh guarded regression: REQUIRED")

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "failure_cause": "KeyboardInterrupt()",
    "previous_session_status": "FAILED",
    "previous_regression_passed": True,
    "previous_blocked_access_count": 0,
    "previous_local_fusion_paths":
        audit["local_fusion_unique_paths"],
    "previous_local_application_paths":
        audit["local_application_unique_paths"],
    "backup_directory": str(backup),
    "original_evidence_sha256": hashes,
    "old_launcher_sha256":
        hashes["start_fastapi_guarded_test.py"],
    "new_launcher_sha256": sha256(launcher),
    "keyboard_interrupt_handler_corrected": True,
    "lifespan_shutdown_checks_added": True,
    "previous_reports_rewritten": False,
    "fresh_regression_required": True,
    "shutdown_fix_runtime_verified": False,
    "full_system_independence_verified": False
}

output = (
    TOOLS / "guarded_shutdown_fix_verification.json"
)

output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Shutdown registration fix: IMPLEMENTED")
print("Original evidence: PRESERVED")
print("Original project modifications: NONE")
print("Fresh runtime verification: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
