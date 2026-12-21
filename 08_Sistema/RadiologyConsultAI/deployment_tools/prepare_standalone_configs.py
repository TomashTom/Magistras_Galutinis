import json
import re
import hashlib
from pathlib import Path
from collections import Counter

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
DEPLOYMENT = APP / "ai-service/fusion_v6/deployment"

SOURCE = DEPLOYMENT / "configs"
TARGET = DEPLOYMENT / "standalone_configs"

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def normalize(value):
    return str(value).replace("\\", "/").casefold()

def inside_app(path):
    try:
        path.resolve().relative_to(APP.resolve())
        return True
    except ValueError:
        return False

resolution = json.loads(
    (TOOLS / "dependency_resolution.json").read_text(
        encoding="utf-8-sig"
    )
)

assert len(resolution) == 56
assert all(
    row["status"] == "VERIFIED_LOCAL"
    for row in resolution
)

mapping = {}
verified = set()

for row in resolution:

    original = normalize(row["value"])
    local = (APP / row["selected_local"]).resolve()

    assert local.is_file(), local
    assert inside_app(local), local

    if local not in verified:
        assert sha256(local) == row["original_sha256"], local
        verified.add(local)

    if original in mapping:
        assert mapping[original] == local

    mapping[original] = local

def is_absolute(value):
    return bool(
        re.match(r"^[A-Za-z]:[\\/]", value)
        or value.startswith("\\\\")
    )

changes = []
remaining = []

def convert(value, config, key=""):

    if isinstance(value, dict):
        return {
            k: convert(v, config, f"{key}.{k}")
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [
            convert(v, config, f"{key}[{i}]")
            for i, v in enumerate(value)
        ]

    if not isinstance(value, str):
        return value

    if not is_absolute(value):
        return value

    original = normalize(value)

    if original in mapping:

        local = mapping[original]

        changes.append({
            "config": config,
            "key": key,
            "original": value,
            "local": str(local),
            "sha256": sha256(local)
        })

        return str(local)

    path = Path(value)

    if not inside_app(path):
        remaining.append({
            "config": config,
            "key": key,
            "value": value
        })

    return value

configs = sorted(SOURCE.glob("*.json"))
assert len(configs) == 5

prepared = []

for path in configs:

    original_hash = sha256(path)

    original = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    updated = convert(original, path.name)

    prepared.append({
        "name": path.name,
        "original_hash": original_hash,
        "data": updated
    })

assert not remaining, remaining
assert len(changes) == 56, len(changes)

TARGET.mkdir(parents=True, exist_ok=True)

registry = []

for item in prepared:

    target = TARGET / item["name"]

    target.write_text(
        json.dumps(
            item["data"],
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    assert sha256(
        SOURCE / item["name"]
    ) == item["original_hash"]

    registry.append({
        "config": item["name"],
        "source_sha256": item["original_hash"],
        "standalone_sha256": sha256(target),
        "path": str(target.relative_to(APP))
    })

report = {
    "verified_local_files": len(verified),
    "resolved_references": len(changes),
    "remaining_external_references": remaining,
    "configurations": registry,
    "path_changes": changes,
    "frozen_locks_modified": False,
    "runtime_activation": False,
    "transitive_dependencies_verified": False
}

output = TOOLS / "standalone_config_registry.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

counts = Counter(
    row["config"] for row in changes
)

print("=" * 65)
print("11.93.3 - STANDALONE CONFIGURATION PREPARATION")
print("=" * 65)

for item in registry:
    name = item["config"]
    print(name, "| resolved:", counts[name])

print("-" * 65)
print("Configurations prepared:", len(registry))
print("Verified unique local files:", len(verified))
print("Resolved external references:", len(changes))
print("Remaining direct external references:", len(remaining))
print("Original configuration integrity: PASS")
print("Local dependency integrity: PASS")
print("Frozen locks: UNCHANGED")
print("Model weights: UNCHANGED")
print("Original research: UNCHANGED")
print("Runtime activation: NOT YET")
print("Report:", output.name)
print("STATUS: CONFIGURATIONS PREPARED")
print("=" * 65)
