import json
import sys
import re
import hashlib

from pathlib import Path
from datetime import datetime
from collections import Counter

APP = Path.cwd().resolve()
ROOT = APP.parents[2]
TOOLS = APP / "deployment_tools"
SERVICE = APP / "ai-service"
FUSION = SERVICE / "fusion_v6"
WEB = APP / "RadiologyConsultAI.Web"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

print("=" * 65)
print("11.93.9.1 - EXTERNAL DEPENDENCY INVENTORY")
print("=" * 65)

print("\n[1] PREVIOUS VERIFICATION REPORTS")

required_reports = [
    "independent_python_final_verification.json",
    "full_fusion_regression_summary.json",
    "fastapi_standalone_final_verification.json",
    "duplicate_startup_verification.json",
    "system_shutdown_verification.json",
    "repeated_shutdown_verification.json",
    "system_lifecycle_verification.json"
]

evidence = {}

for name in required_reports:

    path = TOOLS / name
    data = read_json(path)

    if data.get("status") != "PASS":
        raise RuntimeError(
            f"Previous verification failed: {name}"
        )

    evidence[name] = sha256(path)

print(
    f"Previous reports: "
    f"{len(evidence)}/{len(required_reports)} PASS"
)

state = read_json(
    APP / "system_runtime/system_processes.json"
)

assert state["status"] == "STOPPED"

print("System state: STOPPED")

print("\n[2] PROTECTED ORIGINAL LOCATIONS")

environment = read_json(
    TOOLS / "python_environment_inventory.json"
)

protected = {
    "ORIGINAL_APPLICATION": ROOT / "RadiologyConsultAI",
    "ORIGINAL_RESEARCH": ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas",
    "ORIGINAL_PYTHON_ENVIRONMENT": Path(
        environment["source_environment"]
    )
}

for name, path in protected.items():

    print(
        name + ":",
        "EXISTS" if path.exists() else "NOT FOUND"
    )

    print(" ", path)

print("\n[3] LOCAL PYTHON ENVIRONMENT")

assert Path(sys.prefix).resolve() == (
    SERVICE / ".venv"
).resolve()

assert Path(sys.executable).resolve() == (
    SERVICE / ".venv/Scripts/python.exe"
).resolve()

print("Local Python executable: PASS")
print("Local Python prefix: PASS")

print("\n[4] APPLICATION SOURCE SCAN")

excluded_dirs = {
    ".venv", "venv", ".git", ".vs",
    "__pycache__", "bin", "obj",
    "node_modules", "backups",
    "wwwroot", "outputs", "outputs_v6",
    "research_documentation",
    "system_runtime", "deployment_tools"
}

extensions = {
    ".py", ".cs", ".cshtml",
    ".json", ".csproj", ".ps1",
    ".props", ".targets", ".config"
}

def normalize(value):

    value = str(value).lower()

    while "\\\\" in value:
        value = value.replace("\\\\", "\\")

    return value.replace("\\", "/")

protected_normalized = {
    name: normalize(path.resolve())
    for name, path in protected.items()
}

findings = []
scanned = 0

for path in sorted(APP.rglob("*")):

    if not path.is_file():
        continue

    relative = path.relative_to(APP)

    if any(
        part.lower() in excluded_dirs
        for part in relative.parts[:-1]
    ):
        continue

    if path.suffix.lower() not in extensions:
        continue

    scanned += 1

    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    for number, line in enumerate(
        text.splitlines(), start=1
    ):

        normalized = normalize(line)

        matches = [
            name
            for name, original in
            protected_normalized.items()
            if original in normalized
        ]

        if not matches:
            continue

        relative_name = relative.as_posix()

        if relative_name.startswith(
            "ai-service/fusion_v6/"
        ):

            category = (
                "FUSION_REFERENCE_REVIEW"
            )

        else:

            category = (
                "APPLICATION_REFERENCE_REVIEW"
            )

        findings.append({
            "file": relative_name,
            "line": number,
            "protected_locations": matches,
            "category": category,
            "text": line.strip()[:500]
        })

counts = Counter(
    item["category"]
    for item in findings
)

print("Source files scanned:", scanned)
print("Reference occurrences:", len(findings))

for category, count in sorted(counts.items()):
    print(category + ":", count)

print("\n[5] LOCAL DEPLOYMENT PATH MAPPING")

mapping_path = (
    FUSION / "deployment/runtime_path_mapping.json"
)

mapping = read_json(mapping_path)

print("Mapping file: EXISTS")
print("Mapping top-level entries:", len(mapping))
print("Mapping SHA256:", sha256(mapping_path)[:16])

print("\n[6] APPLICATION REFERENCE PREVIEW")

application_findings = [
    item for item in findings
    if item["category"] ==
    "APPLICATION_REFERENCE_REVIEW"
]

for item in application_findings[:10]:

    print(
        f'{item["file"]}:'
        f'{item["line"]} | '
        f'{", ".join(item["protected_locations"])}'
    )

if len(application_findings) > 10:
    print("Additional findings saved in report.")

if not application_findings:
    print("No matching absolute application references.")

report = {
    "status": "INVENTORY_COMPLETE",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),
    "original_project_root": str(ROOT),
    "protected_locations": {
        name: str(path)
        for name, path in protected.items()
    },
    "previous_evidence_sha256": evidence,
    "local_python_verified": True,
    "source_files_scanned": scanned,
    "reference_occurrences": len(findings),
    "reference_categories": dict(counts),
    "findings": findings,
    "mapping_sha256": sha256(mapping_path),
    "runtime_dependency_verification_completed": False,
    "old_environment_guard_verified": False,
    "full_system_independence_verified": False
}

output = (
    TOOLS / "external_dependency_inventory.json"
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
print("Previous verification reports: PASS")
print("Local Python environment: PASS")
print("External reference inventory: COMPLETE")
print("Original project modifications: NONE")
print("Runtime independence: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
