import json
import csv
import hashlib
import re
import shutil
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
FUSION = APP / "ai-service/fusion_v6"
DEPLOYMENT = FUSION / "deployment"
TOOLS = APP / "deployment_tools"

MAPPING_FILE = DEPLOYMENT / "runtime_path_mapping.json"

EXTENSIONS = {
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

def walk(value):

    if isinstance(value, dict):

        for key, item in value.items():
            yield key
            yield from walk(item)

    elif isinstance(value, list):

        for item in value:
            yield from walk(item)

    elif isinstance(value, str):

        yield value

mapping = read_json(MAPPING_FILE)
initial_count = len(mapping)

weights = sorted(
    p.resolve()
    for p in FUSION.rglob("*")
    if p.is_file()
    and p.suffix.lower() in EXTENSIONS
)

assert len(weights) == 27, len(weights)

weight_index = defaultdict(list)

for path in weights:

    assert path.is_relative_to(FUSION.resolve())

    weight_index[sha256(str(path))].append(path)

sources = [
    DEPLOYMENT / "deployed_model_weights.csv",
    DEPLOYMENT / "model_path_mapping.json",
    DEPLOYMENT / "source_transfer_registry.csv"
]

original_paths = {}

for source in sources:

    assert source.is_file(), source

    if source.suffix == ".csv":

        with source.open(
            encoding="utf-8-sig",
            newline=""
        ) as stream:

            data = list(csv.DictReader(stream))

    else:

        data = read_json(source)

    for value in walk(data):

        if not re.match(r"^[A-Za-z]:[\\/]", value):
            continue

        path = Path(value)

        if path.suffix.lower() not in EXTENSIONS:
            continue

        if path.resolve().is_relative_to(
            FUSION.resolve()
        ):
            continue

        original_paths[normalize(path)] = path

results = []
unresolved = []

for key, original in sorted(original_paths.items()):

    if not original.is_file():

        unresolved.append({
            "original": str(original),
            "reason": "SOURCE_MISSING"
        })

        continue

    digest = sha256(str(original))

    candidates = weight_index.get(digest, [])

    if not candidates:

        unresolved.append({
            "original": str(original),
            "reason": "NO_IDENTICAL_LOCAL_WEIGHT"
        })

        continue

    if key in mapping:

        target = (
            FUSION / mapping[key]["relative_path"]
        ).resolve()

        assert target in candidates
        assert mapping[key]["sha256"] == digest

    else:

        target = candidates[0]

        mapping[key] = {
            "relative_path": target.relative_to(
                FUSION.resolve()
            ).as_posix(),
            "sha256": digest
        }

    results.append({
        "original": str(original),
        "local": str(target.relative_to(FUSION)),
        "sha256": digest,
        "identical_local_candidates": len(candidates)
    })

mapped_weights = set()

for key, entry in mapping.items():

    target = (
        FUSION / entry["relative_path"]
    ).resolve()

    assert target.is_relative_to(FUSION.resolve())
    assert target.is_file()
    assert sha256(str(target)) == entry["sha256"]

    if target.suffix.lower() in EXTENSIONS:
        mapped_weights.add(target)

unmapped = [
    path for path in weights
    if path not in mapped_weights
]

report = {
    "initial_mappings": initial_count,
    "proposed_mappings": len(mapping),
    "original_weight_paths_found": len(original_paths),
    "local_weight_files": len(weights),
    "mapped_weight_files": len(mapped_weights),
    "unmapped_weights": [
        str(p.relative_to(FUSION))
        for p in unmapped
    ],
    "unresolved": unresolved,
    "results": results
}

output = TOOLS / "complete_weight_mapping.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

ready = not unresolved and not unmapped

if ready:

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = TOOLS / (
        f"runtime_mapping_before_weights_{timestamp}.json"
    )

    shutil.copy2(MAPPING_FILE, backup)

    temporary = MAPPING_FILE.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    assert read_json(temporary) == mapping

    temporary.replace(MAPPING_FILE)

print("=" * 65)
print("11.93.4.8 - COMPLETE MODEL WEIGHT MAPPING")
print("=" * 65)

print("Transfer registries inspected:", len(sources))
print("Original weight paths found:", len(original_paths))
print("Local weight files:", len(weights))
print("Verified original weight paths:", len(results))
print("Unique mapped weight files:", len(mapped_weights))
print("Unmapped local weight files:", len(unmapped))
print("Unresolved original paths:", len(unresolved))

print("\n[1] MAPPING REGISTRY")

print("Previous mappings:", initial_count)
print("New proposed mappings:", len(mapping) - initial_count)
print("Total proposed mappings:", len(mapping))
print("SHA256 verification: PASS")
print("Registry updated:", "YES" if ready else "NO")

if unmapped:

    print("\n[2] UNMAPPED LOCAL WEIGHTS")

    for path in unmapped[:13]:
        print(path.relative_to(FUSION))

if unresolved:

    print("\n[3] UNRESOLVED ORIGINAL PATHS")

    for row in unresolved[:10]:
        print(row["reason"], "|", row["original"])

print("\n" + "=" * 65)
print("Report:", output.name)
print("Additional model copies: 0")
print("Model weights: UNCHANGED")
print("Frozen files: UNCHANGED")
print("Inference algorithms: UNCHANGED")
print("Original research: UNCHANGED")
print("Runtime activation: NOT YET")
print("STATUS:", "PASS" if ready else "REVIEW REQUIRED")
print("=" * 65)
