import json
import re
import hashlib
import shutil
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
FUSION = APP / "ai-service/fusion_v6"
DEPLOYMENT = FUSION / "deployment"

MAPPING_FILE = DEPLOYMENT / "runtime_path_mapping.json"

@lru_cache(maxsize=None)
def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def normalize(path):
    return str(path).replace("\\", "/").casefold()

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def walk(value, key=""):

    if isinstance(value, dict):
        for k, v in value.items():
            yield from walk(v, f"{key}.{k}")

    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from walk(v, f"{key}[{i}]")

    elif isinstance(value, str):
        yield key, value

def absolute(value):
    return bool(
        re.match(r"^[A-Za-z]:[\\/]", value)
        or value.startswith("\\\\")
    )

def inside_fusion(path):
    try:
        path.resolve().relative_to(FUSION.resolve())
        return True
    except ValueError:
        return False

mapping = read_json(MAPPING_FILE)
initial_count = len(mapping)

for key, entry in mapping.items():

    target = (
        FUSION / entry["relative_path"]
    ).resolve()

    assert inside_fusion(target), target
    assert target.is_file(), target
    assert sha256(str(target)) == entry["sha256"]

index = defaultdict(list)

for path in FUSION.rglob("*"):

    if not path.is_file():
        continue

    if "__pycache__" in path.parts:
        continue

    index[path.name.casefold()].append(path)

sources = sorted(set(
    list(FUSION.rglob("_FROZEN.json"))
    + list((DEPLOYMENT / "configs").glob("*.json"))
    + list(FUSION.rglob("*_config.json"))
    + list(DEPLOYMENT.glob("model_path_mapping.json"))
))

references = defaultdict(list)

for source in sources:

    data = read_json(source)

    for key, value in walk(data):

        if not absolute(value):
            continue

        path = Path(value)

        if inside_fusion(path):
            continue

        references[normalize(value)].append({
            "source": str(source.relative_to(FUSION)),
            "key": key,
            "value": value
        })

results = []
counts = Counter()

for key, refs in sorted(references.items()):

    original = Path(refs[0]["value"])

    row = {
        "original": str(original),
        "references": refs,
        "status": None,
        "local": None
    }

    if key in mapping:

        row["status"] = "ALREADY_REGISTERED"
        row["local"] = mapping[key]["relative_path"]

    elif original.is_dir():

        row["status"] = "DIRECTORY_REFERENCE"

    elif not original.is_file():

        row["status"] = "SOURCE_MISSING"

    else:

        original_hash = sha256(str(original))
        original_size = original.stat().st_size

        candidates = [
            p for p in index.get(
                original.name.casefold(), []
            )
            if p.stat().st_size == original_size
        ]

        matches = [
            p for p in candidates
            if sha256(str(p)) == original_hash
        ]

        if not matches:

            row["status"] = "LOCAL_COPY_REQUIRED"

        else:

            # Prefer deployment copies over other copies.
            matches.sort(
                key=lambda p: (
                    "deployment" not in p.parts,
                    len(p.parts),
                    str(p).casefold()
                )
            )

            target = matches[0].resolve()

            assert inside_fusion(target)

            relative = target.relative_to(
                FUSION.resolve()
            ).as_posix()

            mapping[key] = {
                "relative_path": relative,
                "sha256": original_hash
            }

            row["local"] = relative
            row["identical_copies"] = len(matches)
            row["status"] = "NEW_VERIFIED_MAPPING"

    counts[row["status"]] += 1
    results.append(row)

# Verify every registered local file again.
for key, entry in mapping.items():

    target = (
        FUSION / entry["relative_path"]
    ).resolve()

    assert inside_fusion(target), target
    assert target.is_file(), target
    assert sha256(str(target)) == entry["sha256"]

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = TOOLS / (
    f"runtime_path_mapping_{timestamp}.backup.json"
)

shutil.copy2(MAPPING_FILE, backup)

temporary = MAPPING_FILE.with_suffix(".tmp")

temporary.write_text(
    json.dumps(mapping, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

assert read_json(temporary) == mapping

temporary.replace(MAPPING_FILE)

unresolved = [
    row for row in results
    if row["status"] not in (
        "ALREADY_REGISTERED",
        "NEW_VERIFIED_MAPPING"
    )
]

report = {
    "initial_mapping_count": initial_count,
    "final_mapping_count": len(mapping),
    "new_mapping_count": len(mapping) - initial_count,
    "inspected_json_files": len(sources),
    "status_counts": dict(counts),
    "unresolved": unresolved,
    "results": results
}

output = TOOLS / "extended_dependency_registry.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

weights = [
    entry for entry in mapping.values()
    if Path(entry["relative_path"]).suffix.lower()
    in (".pt", ".pth", ".ckpt", ".safetensors", ".onnx")
]

print("=" * 65)
print("11.93.4.5 - EXTENDED DEPENDENCY REGISTRY")
print("=" * 65)

print("Inspected JSON files:", len(sources))
print("Unique external paths:", len(references))
print("Initial registered paths:", initial_count)

print("\n[1] RESOLUTION RESULTS")

for status, count in sorted(counts.items()):
    print(status, ":", count)

print("\n[2] EXTENDED REGISTRY")

print("New mappings:", len(mapping) - initial_count)
print("Total registered paths:", len(mapping))
print("Registered weight paths:", len(weights))
print("All registered SHA256 checks: PASS")

print("\n[3] UNRESOLVED DEPENDENCIES")

print("Total:", len(unresolved))

for row in unresolved[:15]:

    print(
        row["status"],
        "|", Path(row["original"]).name
    )

print("\n" + "=" * 65)
print("Mapping backup:", backup.name)
print("Report:", output.name)
print("Frozen files: UNCHANGED")
print("Model weights: UNCHANGED")
print("Inference algorithms: UNCHANGED")
print("Original research: UNCHANGED")
print("Runtime activation: NOT YET")
print("STATUS: REGISTRY EXTENDED")
print("=" * 65)
