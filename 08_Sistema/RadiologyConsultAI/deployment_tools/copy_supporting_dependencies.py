import json
import hashlib
import shutil
from pathlib import Path
from datetime import datetime
from functools import lru_cache

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
FUSION = APP / "ai-service/fusion_v6"
DEPLOYMENT = FUSION / "deployment"

TARGET = DEPLOYMENT / "supporting_dependencies"
MAPPING_FILE = DEPLOYMENT / "runtime_path_mapping.json"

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
    TOOLS / "content_dependency_resolution.json"
)

remaining = previous["remaining"]

assert initial_count == 78
assert len(remaining) == 41

# Preflight verification before copying.
plan = []

for row in remaining:

    source = Path(row["original"]).resolve()

    assert source.is_file(), source
    assert row["sha256"], source

    digest = sha256(str(source))

    assert digest == row["sha256"], source

    assert source.stat().st_size == row["size_bytes"]

    target = (
        TARGET / digest / source.name
    ).resolve()

    assert target.is_relative_to(FUSION.resolve())

    if target.exists():
        assert target.is_file()
        assert sha256(str(target)) == digest

    plan.append({
        "source": source,
        "target": target,
        "sha256": digest,
        "size_bytes": source.stat().st_size
    })

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = TOOLS / (
    f"runtime_mapping_before_support_{timestamp}.json"
)

shutil.copy2(MAPPING_FILE, backup)

registry = []
copied = 0
copied_bytes = 0

for item in plan:

    source = item["source"]
    target = item["target"]
    digest = item["sha256"]

    target.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not target.exists():

        temporary = target.with_name(
            target.name + ".copying"
        )

        shutil.copy2(source, temporary)

        assert sha256(str(temporary)) == digest

        temporary.replace(target)

        copied += 1
        copied_bytes += item["size_bytes"]

    assert sha256(str(target)) == digest

    relative = target.relative_to(
        FUSION.resolve()
    ).as_posix()

    key = normalize(source)

    entry = {
        "relative_path": relative,
        "sha256": digest
    }

    if key in mapping:
        assert mapping[key] == entry

    mapping[key] = entry

    registry.append({
        "original": str(source),
        "relative_path": relative,
        "sha256": digest,
        "size_bytes": item["size_bytes"],
        "verification": "PASS"
    })

# Verify all mappings before activation.
for key, entry in mapping.items():

    target = (
        FUSION / entry["relative_path"]
    ).resolve()

    assert target.is_relative_to(FUSION.resolve())
    assert target.is_file()
    assert sha256(str(target)) == entry["sha256"]

assert len(mapping) == 119

# Confirm original source files were not modified.
sha256.cache_clear()

for item in plan:
    assert sha256(
        str(item["source"])
    ) == item["sha256"]

temporary = MAPPING_FILE.with_suffix(".tmp")

temporary.write_text(
    json.dumps(mapping, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

assert read_json(temporary) == mapping

temporary.replace(MAPPING_FILE)

report = {
    "initial_mappings": initial_count,
    "final_mappings": len(mapping),
    "new_mappings": len(mapping) - initial_count,
    "copied_files": copied,
    "copied_bytes": copied_bytes,
    "remaining_known_unresolved": 0,
    "integrity": "PASS",
    "runtime_activation": False,
    "registry": registry
}

output = TOOLS / "supporting_dependency_registry.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 65)
print("11.93.4.7 - SUPPORTING DEPENDENCIES")
print("=" * 65)

print("Source preflight verification: PASS")
print("Previous mappings:", initial_count)
print("New mappings:", len(mapping) - initial_count)
print("Total registered paths:", len(mapping))
print("New files copied:", copied)
print("Copied size MiB:", round(copied_bytes / 1024**2, 2))
print("Known unresolved paths: 0")
print("All registered SHA256 checks: PASS")
print("Original source integrity: PASS")
print("Mapping backup: CREATED")
print("Existing frozen files: UNCHANGED")
print("Model weights: UNCHANGED")
print("Inference algorithms: UNCHANGED")
print("Runtime activation: NOT YET")
print("Report:", output.name)
print("=" * 65)
print("STATUS: SUPPORTING DEPENDENCIES PREPARED")
print("=" * 65)
