import json
import re
import hashlib
from pathlib import Path
from collections import Counter

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
FUSION = APP / "ai-service/fusion_v6"
DEPLOYMENT = FUSION / "deployment"

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def walk(value, prefix=""):

    if isinstance(value, dict):
        for key, item in value.items():
            yield from walk(item, f"{prefix}.{key}")

    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from walk(item, f"{prefix}[{i}]")

    elif isinstance(value, str):
        yield prefix, value

def inside_app(path):
    try:
        path.resolve().relative_to(APP.resolve())
        return True
    except ValueError:
        return False

locks = sorted(FUSION.rglob("_FROZEN.json"))

print("=" * 65)
print("11.93.4 - FROZEN INTEGRITY AND DEPENDENCY AUDIT")
print("=" * 65)

print("\n[1] FROZEN LOCKS")

lock_report = []
external = []
hash_fields = []

for path in locks:

    data = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    refs = []
    hashes = []

    for key, value in walk(data):

        if re.fullmatch(r"[a-fA-F0-9]{64}", value):

            hashes.append({
                "key": key,
                "sha256": value
            })

        if re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith("\\\\"):

            target = Path(value)

            row = {
                "lock": str(path.relative_to(APP)),
                "key": key,
                "value": value,
                "inside_application": inside_app(target),
                "exists": target.exists()
            }

            refs.append(row)

            if not row["inside_application"]:
                external.append(row)

    lock_report.append({
        "path": str(path.relative_to(APP)),
        "sha256": sha256(path),
        "references": refs,
        "hash_fields": hashes,
        "content": data
    })

    hash_fields.extend(hashes)

    print(
        path.parent.name,
        "| paths:", len(refs),
        "| hashes:", len(hashes),
        "| external:", sum(
            not r["inside_application"] for r in refs
        )
    )

print("\n[2] LOCK SUMMARY")

print("Frozen files:", len(locks))
print("SHA256 fields:", len(hash_fields))
print("External lock references:", len(external))

print("\n[3] FULL FUSION CONFIGURATION")

config_path = (
    DEPLOYMENT
    / "standalone_configs"
    / "fusion_v6_deployment.json"
)

config = json.loads(
    config_path.read_text(encoding="utf-8-sig")
)

components = config.get("components", {})
frozen_locks = components.get("frozen_locks", {})

for name, entry in frozen_locks.items():

    if not isinstance(entry, dict):
        print(name, "| unexpected structure")
        continue

    path = Path(entry.get("path", ""))

    expected = entry.get("sha256")

    if path.is_file() and expected:

        actual = sha256(path)

        status = (
            "PASS"
            if actual.lower() == str(expected).lower()
            else "MISMATCH"
        )

    else:
        status = "REVIEW REQUIRED"

    print(name, "| lock integrity:", status)

print("\n[4] RUNTIME INTEGRITY IMPLEMENTATION")

patterns = (
    "verify_hashes",
    "frozen_locks",
    "sha256_file",
    "verify_sha256",
    "hash_mismatch",
    "config_sha256",
    "expected_sha256",
    "def resolve_path",
    "def load_config"
)

code_report = []

for path in sorted(FUSION.rglob("*.py")):

    if "__pycache__" in path.parts:
        continue

    lines = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    ).splitlines()

    matches = []

    for i, line in enumerate(lines, 1):

        if any(
            term in line.lower()
            for term in patterns
        ):

            matches.append({
                "line": i,
                "code": line.strip(),
                "context": "\n".join(
                    lines[max(0, i-6):i+5]
                )
            })

    if matches:

        code_report.append({
            "file": str(path.relative_to(APP)),
            "matches": matches
        })

print("Python files with integrity references:", len(code_report))

priority = sorted(
    code_report,
    key=lambda row: (
        "inference" not in row["file"].lower(),
        "fusion_v6" not in Path(row["file"]).name.lower(),
        row["file"]
    )
)

for row in priority[:12]:

    print(
        Path(row["file"]).name,
        "| matches:", len(row["matches"])
    )

report = {
    "frozen_locks": lock_report,
    "external_lock_references": external,
    "runtime_integrity_code": code_report,
    "fusion_components": components
}

output = TOOLS / "frozen_integrity_audit.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Report:", output.name)
print("Frozen locks: UNCHANGED")
print("Configurations: UNCHANGED")
print("Model weights: UNCHANGED")
print("Original research: UNCHANGED")
print("STATUS: AUDIT COMPLETED")
print("=" * 65)
