import os
import sys
import json
import atexit
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[2]
SERVICE = (APP / "ai-service").resolve()
FUSION = (SERVICE / "fusion_v6").resolve()
TOOLS = APP / "deployment_tools"

RESEARCH = (
    ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
).resolve()

ORIGINAL_SYSTEM = (
    ROOT / "RadiologyConsultAI"
).resolve()

blocked_access = []
local_access = set()

def audit_hook(event, args):

    if event != "open" or not args:
        return

    value = args[0]

    if not isinstance(value, (str, bytes, os.PathLike)):
        return

    try:
        path = Path(os.fsdecode(value)).resolve()
    except (TypeError, ValueError, OSError):
        return

    if (
        path.is_relative_to(RESEARCH)
        or path.is_relative_to(ORIGINAL_SYSTEM)
    ):

        blocked_access.append(str(path))

        print(
            "BLOCKED EXTERNAL ACCESS:",
            path,
            flush=True
        )

        raise PermissionError(
            f"External project access blocked: {path}"
        )

    if path.is_relative_to(FUSION):
        local_access.add(str(path))

def save_report():

    report = {
        "blocked_access_count": len(blocked_access),
        "blocked_accesses": blocked_access,
        "local_access_count": len(local_access),
        "local_accesses": sorted(local_access)
    }

    output = (
        TOOLS / "fastapi_standalone_access_report.json"
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("FASTAPI ACCESS AUDIT")
    print("Local Fusion files:", len(local_access))
    print("Blocked external accesses:", len(blocked_access))
    print("Report:", output.name)
    print("=" * 65)

sys.addaudithook(audit_hook)
atexit.register(save_report)

sys.path.insert(0, str(SERVICE))
os.chdir(SERVICE)

print("=" * 65)
print("11.93.5.4.3 - STANDALONE FASTAPI SERVER")
print("=" * 65)
print("Local Fusion runtime: ENABLED")
print("Original research guard: ENABLED")
print("Original system guard: ENABLED")
print("Runtime integrity verification: REQUIRED")
print("Host: 127.0.0.1")
print("Port: 8000")
print("=" * 65)

import uvicorn

uvicorn.run(
    "main:app",
    host="127.0.0.1",
    port=8000,
    reload=False,
    workers=1,
    log_level="info"
)
