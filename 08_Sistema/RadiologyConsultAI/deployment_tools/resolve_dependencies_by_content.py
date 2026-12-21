import json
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

WEIGHT_EXTENSIONS = {
    ".pt", ".pth", ".ckpt", ".safetensors", ".onnx"
}

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def normalize(path):
    return str(path).replace("\\", "/").casefold()

@lru_cache(maxsize=None)
def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

mapping = read_json(MAPPING_FILE)
initial_count = len(mapping)

previous = read_json(
    TOOLS / "extended_dependency_registry.json"
)

unresolved = previous["unresolved"]

size_index = defaultdict(list)

for path in FUSION.rglob("*"):

    if not path.is_file():
        continue

    if "__pycache__" in path.parts:
        continue

    if path.resolve().is_relative_to(FUSION.resolve()):
        size_index[path.stat().st_size].append(path)

results = []
counts = Counter()

for row in unresolved:

    original = Path(row["original"])

    result = {
        **row,
        "size_bytes": None,
        "sha256": None,
        "local_matches": []
    }

    if not original.is_file():

        result["status"] = "NOT_A_FILE"

    else:

        size = original.stat().st_size
        digest = sha256(str(original))

        result["size_bytes"] = size
        result["sha256"] = digest

        matches = [
            p for p in size_index.get(size, [])
            if sha256(str(p)) == digest
        ]

        if matches:

            matches.sort(
                key=lambda p: (
                    "deployment" not in p.parts,
                    len(p.parts),
                    str(p).casefold()
                )
            )

            target = matches[0].resolve()

            relative = target.relative_to(
                FUSION.resolve()
            ).as_posix()

            mapping[normalize(original)] = {
                "relative_path": relative,
                "sha256": digest
            }

            result["status"] = "VERIFIED_BY_CONTENT"

            result["local_matches"] = [
                p.relative_to(FUSION).as_posix()
                for p in matches
            ]

            result["local"] = relative

        else:

            result["status"] = "COPY_STILL_REQUIRED"

    counts[result["status"]] += 1
    results.append(result)

# Verify the entire expanded registry.
for key, entry in mapping.items():

    target = (
        FUSION / entry["relative_path"]
    ).resolve()

    assert target.is_relative_to(FUSION.resolve())
    assert target.is_file()
    assert sha256(str(target)) == entry["sha256"]

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = TOOLS / (
    f"runtime_mapping_content_{timestamp}.backup.json"
)

shutil.copy2(MAPPING_FILE, backup)

temporary = MAPPING_FILE.with_suffix(".tmp")

temporary.write_text(
    json.dumps(mapping, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

assert read_json(temporary) == mapping

temporary.replace(MAPPING_FILE)

remaining = [
    row for row in results
    if row["status"] != "VERIFIED_BY_CONTENT"
]

remaining_size = sum(
    row["size_bytes"] or 0
    for row in remaining
)

local_weights = [
    p.resolve()
    for p in FUSION.rglob("*")
    if p.is_file()
    and p.suffix.lower() in WEIGHT_EXTENSIONS
]

mapped_weights = {
    (FUSION / entry["relative_path"]).resolve()
    for entry in mapping.values()
    if Path(entry["relative_path"]).suffix.lower()
    in WEIGHT_EXTENSIONS
}

unmapped_weights = [
    p for p in local_weights
    if p not in mapped_weights
]

report = {
    "initial_mapping_count": initial_count,
    "final_mapping_count": len(mapping),
    "status_counts": dict(counts),
    "remaining": remaining,
    "remaining_size_bytes": remaining_size,
    "local_weights": [
        str(p.relative_to(FUSION))
        for p in local_weights
    ],
    "mapped_weights": [
        str(p.relative_to(FUSION))
        for p in sorted(mapped_weights)
    ],
    "unmapped_weights": [
        str(p.relative_to(FUSION))
        for p in unmapped_weights
    ],
    "results": results
}

output = TOOLS / "content_dependency_resolution.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 65)
print("11.93.4.6 - CONTENT-BASED DEPENDENCY RESOLUTION")
print("=" * 65)

print("Previously unresolved:", len(unresolved))

for status, count in sorted(counts.items()):
    print(status, ":", count)

print("\n[1] UPDATED REGISTRY")

print("Previous mappings:", initial_count)
print("New mappings:", len(mapping) - initial_count)
print("Total mappings:", len(mapping))
print("SHA256 verification: PASS")

print("\n[2] MODEL WEIGHTS")

print("Local weight files:", len(local_weights))
print("Unique mapped weight files:", len(mapped_weights))
print("Unmapped local weight files:", len(unmapped_weights))

for path in unmapped_weights[:10]:
    print("UNMAPPED |", path.name)

print("\n[3] REMAINING DEPENDENCIES")

print("Remaining paths:", len(remaining))

print(
    "Total referenced size MiB:",
    round(remaining_size / 1024**2, 2)
)

for row in remaining[:15]:

    print(
        Path(row["original"]).name,
        "| MiB:",
        round((row["size_bytes"] or 0) / 1024**2, 2)
    )

print("\n" + "=" * 65)
print("Report:", output.name)
print("Mapping backup: CREATED")
print("Additional files copied: 0")
print("Original research: UNCHANGED")
print("Frozen files: UNCHANGED")
print("Model weights: UNCHANGED")
print("Runtime activation: NOT YET")
print("STATUS: CONTENT RESOLUTION COMPLETED")
print("=" * 65)
