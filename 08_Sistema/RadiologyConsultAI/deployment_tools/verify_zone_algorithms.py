import json
import hashlib
import shutil
from datetime import datetime
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[2]

RESEARCH = (
    ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
).resolve()

FUSION = (APP / "ai-service/fusion_v6").resolve()
DEPLOYMENT = FUSION / "deployment"
TOOLS = APP / "deployment_tools"

mapping_path = DEPLOYMENT / "runtime_path_mapping.json"

def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

def walk(value, location=""):

    if isinstance(value, dict):

        for key, item in value.items():
            yield from walk(item, f"{location}/{key}")

    elif isinstance(value, list):

        for index, item in enumerate(value):
            yield from walk(item, f"{location}/{index}")

    else:
        yield location, value

assert RESEARCH.is_dir()
assert FUSION.is_dir()
assert not FUSION.is_relative_to(RESEARCH)

original_mapping_bytes = mapping_path.read_bytes()

mapping = json.loads(
    original_mapping_bytes.decode("utf-8-sig")
)

before_count = len(mapping)

zone_files = (
    "build_final_zone_fusion_features.py",
    "evaluate_final_fusion_v6_zones.py"
)

print("=" * 65)
print("11.93.5.3.2.1 - ZONE ALGORITHM VERIFICATION")
print("=" * 65)

results = []

for filename in zone_files:

    original = (RESEARCH / filename).resolve()
    local = (FUSION / filename).resolve()

    assert original.is_relative_to(RESEARCH)
    assert local.is_relative_to(FUSION)

    assert original.is_file(), original
    assert local.is_file(), local

    original_hash = sha256(original)
    local_hash = sha256(local)

    print("\nFile:", filename)
    print("Original SHA256:", original_hash)
    print("Local SHA256:   ", local_hash)

    assert original_hash == local_hash, (
        "Zone algorithm hash mismatch",
        filename
    )

    frozen_references = []

    for lock_path in FUSION.rglob("_FROZEN.json"):

        lock = json.loads(
            lock_path.read_text(encoding="utf-8-sig")
        )

        for location, value in walk(lock):

            if value == original_hash:

                frozen_references.append({
                    "file": str(
                        lock_path.relative_to(FUSION)
                    ),
                    "location": location
                })

    print("Original/local comparison: PASS")
    print("Frozen hash references:", len(frozen_references))

    key = str(original).replace("\\", "/").lower()

    entry = {
        "relative_path": local.relative_to(FUSION).as_posix(),
        "sha256": original_hash
    }

    if key in mapping:
        assert mapping[key] == entry

    mapping[key] = entry

    results.append({
        "filename": filename,
        "original_path": str(original),
        "local_path": str(local),
        "sha256": original_hash,
        "frozen_references": frozen_references,
        "verification_basis": (
            "FROZEN_HASH_AND_ORIGINAL"
            if frozen_references
            else "CURRENT_ORIGINAL_SOURCE"
        ),
        "status": "PASS"
    })

backup = (
    TOOLS / "backups"
    / (
        "zone_algorithm_mapping_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
)

backup.mkdir(parents=True, exist_ok=False)

shutil.copy2(
    mapping_path,
    backup / mapping_path.name
)

try:

    mapping_path.write_text(
        json.dumps(
            mapping,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    import sys

    sys.path.insert(0, str(FUSION))

    from deployment_paths import resolve_local

    for row in results:

        resolved = resolve_local(
            row["original_path"],
            row["sha256"]
        )

        assert resolved.resolve() == Path(
            row["local_path"]
        ).resolve()

    report = {
        "verified_algorithms": results,
        "mapping_entries_before": before_count,
        "mapping_entries_after": len(mapping),
        "backup": str(backup),
        "status": "PASS"
    }

    output = TOOLS / "zone_algorithm_verification.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

except Exception:

    mapping_path.write_bytes(original_mapping_bytes)
    raise

print("\n" + "=" * 65)
print("Zone algorithms verified: 2/2")
print("Mapping entries before:", before_count)
print("Mapping entries after:", len(mapping))
print("New mapping entries:", len(mapping) - before_count)
print("Resolver verification: PASS")
print("Backup:", backup.name)
print("Original research: READ ONLY")
print("Zone algorithm source code: UNCHANGED")
print("STATUS: ZONE ALGORITHMS VERIFIED")
print("=" * 65)
