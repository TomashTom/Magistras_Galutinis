import json
import hashlib
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
FUSION = APP / "ai-service/fusion_v6"
DEPLOYMENT = FUSION / "deployment"

sys.path.insert(0, str(FUSION))

from deployment_paths import resolve_local

def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

mapping = read_json(
    DEPLOYMENT / "runtime_path_mapping.json"
)

assert len(mapping) == 132

index = {}

for original, entry in mapping.items():

    digest = entry["sha256"]

    target = (
        FUSION / entry["relative_path"]
    ).resolve()

    index.setdefault(digest, []).append(target)

def find_original_copy(name, digest=None):

    candidates = [
        p.resolve()
        for p in FUSION.rglob(name)
        if p.is_file()
        and p.resolve().is_relative_to(
            FUSION.resolve()
        )
    ]

    if digest is not None:

        candidates.extend(
            index.get(digest, [])
        )

        candidates = [
            p for p in candidates
            if sha256(p) == digest
        ]

    candidates = sorted(set(candidates))

    if not candidates:
        raise RuntimeError(
            f"Original local copy not found: {name}"
        )

    hashes = {
        sha256(p) for p in candidates
    }

    if len(hashes) != 1:
        raise RuntimeError(
            f"Ambiguous original copies: {name}"
        )

    candidates.sort(
        key=lambda p: (
            "deployment" not in p.parts,
            len(p.parts),
            str(p)
        )
    )

    return candidates[0]

fusion_config = find_original_copy(
    "fusion_v6_config.json"
)

config = read_json(fusion_config)

assert config["version"] == "6.0"
assert config["status"] in (
    "PREPARED_NOT_FROZEN",
    "FROZEN"
)

assert sha256(fusion_config) == (
    "7dc52f5eac67b828adc1a1645bf71869c058cf982e41c3a48c4161b0d8adbdd4"
)

print("=" * 65)
print("11.93.5.1 - ORIGINAL RUNTIME CONFIGURATIONS")
print("=" * 65)

print("Runtime mappings:", len(mapping))
print("Fusion version:", config["version"])
print("Fusion status:", config["status"])

print("\n[1] ORIGINAL FUSION CONFIGURATION")

print(fusion_config.relative_to(FUSION))
print("SHA256:", sha256(fusion_config))

registry = {
    "fusion": {
        "relative_path": fusion_config.relative_to(
            FUSION
        ).as_posix(),
        "sha256": sha256(fusion_config)
    },
    "components": {},
    "frozen_locks": {}
}

print("\n[2] COMPONENT CONFIGURATIONS")

components = config["components"]

for name, entry in components[
    "configurations"
].items():

    original = entry["path"]
    expected = entry["sha256"]

    local = resolve_local(
        original,
        expected
    )

    assert sha256(local) == expected

    registry["components"][name] = {
        "relative_path": local.relative_to(
            FUSION
        ).as_posix(),
        "sha256": expected
    }

    print(name, "| SHA256: PASS")
    print(" ", local.relative_to(FUSION))

print("\n[3] ORIGINAL FROZEN LOCKS")

for name, entry in components[
    "frozen_locks"
].items():

    local = resolve_local(
        entry["path"],
        entry["sha256"]
    )

    lock = read_json(local)

    assert lock["status"] == "FROZEN"

    registry["frozen_locks"][name] = {
        "relative_path": local.relative_to(
            FUSION
        ).as_posix(),
        "sha256": entry["sha256"]
    }

    print(name, "| SHA256: PASS | FROZEN")

assert len(registry["components"]) == 4
assert len(registry["frozen_locks"]) == 4

output = DEPLOYMENT / "runtime_config_registry.json"

if output.exists():
    assert read_json(output) == registry
else:
    output.write_text(
        json.dumps(
            registry,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

print("\n" + "=" * 65)
print("Original Fusion configuration: FOUND")
print("Component configurations: 4/4")
print("Frozen locks: 4/4")
print("Component and lock SHA256 checks: PASS")
print("Registry:", output.name)
print("Configuration content: UNCHANGED")
print("Inference algorithms: UNCHANGED")
print("Original research: UNCHANGED")
print("Runtime activation: NOT YET")
print("STATUS: ORIGINAL CONFIGURATIONS PREPARED")
print("=" * 65)
