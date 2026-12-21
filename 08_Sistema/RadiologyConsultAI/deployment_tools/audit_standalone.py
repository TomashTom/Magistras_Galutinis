import json
import re
from pathlib import Path
from collections import Counter

APP = Path(__file__).resolve().parents[1]
SERVICE = APP / "ai-service"
FUSION = SERVICE / "fusion_v6"
DEPLOYMENT = FUSION / "deployment"

print("=" * 65)
print("11.93.1 - STANDALONE DEPLOYMENT AUDIT")
print("=" * 65)

print("\n[1] DEPLOYMENT STRUCTURE")

for path in (
    SERVICE,
    FUSION,
    DEPLOYMENT,
    DEPLOYMENT / "configs"
):
    print(
        str(path.relative_to(APP)),
        "OK" if path.is_dir() else "MISSING"
    )

print("\n[2] LOCAL MODEL WEIGHTS")

extensions = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}

weights = [
    p for p in FUSION.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

total_bytes = sum(p.stat().st_size for p in weights)

print("Weight files:", len(weights))
print("Total size GiB:", round(total_bytes / 1024**3, 3))

for ext, count in sorted(
    Counter(p.suffix.lower() for p in weights).items()
):
    print(ext, ":", count)

print("\n[3] DEPLOYMENT REGISTRIES")

for name in (
    "source_transfer_registry.csv",
    "deployed_model_weights.csv",
    "model_path_mapping.json",
    "additional_dependency_registry.csv",
    "deployment_integrity_registry.csv",
    "deployment_integrity_manifest.json"
):
    path = DEPLOYMENT / name

    print(
        name,
        "OK" if path.is_file() else "MISSING"
    )

print("\n[4] ACTIVE PYTHON ADAPTER")

adapter = SERVICE / "fusion_v6_adapter.py"

if adapter.is_file():

    lines = adapter.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for i, line in enumerate(lines, 1):

        if any(x in line for x in (
            "RESEARCH_ROOT",
            "CONFIG_PATH",
            "sys.path",
            "verify_hashes",
            "FusionV6(",
            "load_models"
        )):
            print(f"{i}: {line.strip()}")

else:
    print("Adapter: MISSING")

print("\n[5] DEPLOYMENT CONFIGURATIONS")

def walk(value, prefix=""):

    if isinstance(value, dict):
        for key, item in value.items():
            yield from walk(item, f"{prefix}.{key}")

    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from walk(item, f"{prefix}[{i}]")

    elif isinstance(value, str):
        yield prefix, value

external_refs = []
all_refs = []

for path in sorted(
    (DEPLOYMENT / "configs").glob("*.json")
):

    data = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    refs = [
        (key, value)
        for key, value in walk(data)
        if re.match(r"^[A-Za-z]:[\\/]", value)
        or value.startswith("\\\\")
    ]

    external = []

    for key, value in refs:

        target = Path(value)

        try:
            target.resolve().relative_to(APP.resolve())
            local = True
        except ValueError:
            local = False

        row = {
            "config": path.name,
            "key": key,
            "value": value,
            "inside_application": local,
            "exists": target.exists()
        }

        all_refs.append(row)

        if not local:
            external.append(row)
            external_refs.append(row)

    print(
        path.name,
        "| absolute:", len(refs),
        "| external:", len(external)
    )

print("\n[6] EXTERNAL REFERENCES")

print("Total absolute references:", len(all_refs))
print("External references:", len(external_refs))

for row in external_refs[:6]:
    print(row["config"], row["key"])

report = {
    "application": str(APP),
    "weight_files": len(weights),
    "weight_bytes": total_bytes,
    "absolute_references": all_refs,
    "external_references": external_refs
}

output = APP / "deployment_tools" / "standalone_audit.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Report:", output.name)
print("Original research: UNCHANGED")
print("Model weights: UNCHANGED")
print("Application logic: UNCHANGED")
print("STATUS: AUDIT COMPLETED")
print("=" * 65)
