import json
import hashlib
from pathlib import Path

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

def normalize(path):
    return str(path).replace("\\", "/").casefold()

rows = json.loads(
    (TOOLS / "dependency_resolution.json").read_text(
        encoding="utf-8-sig"
    )
)

assert len(rows) == 56

mapping = {}

for row in rows:

    assert row["status"] == "VERIFIED_LOCAL"

    target = (APP / row["selected_local"]).resolve()

    relative = target.relative_to(FUSION.resolve())

    assert target.is_file()
    assert sha256(target) == row["original_sha256"]

    key = normalize(row["value"])

    entry = {
        "relative_path": relative.as_posix(),
        "sha256": row["original_sha256"]
    }

    if key in mapping:
        assert mapping[key] == entry

    mapping[key] = entry

assert len(mapping) == 51

mapping_file = DEPLOYMENT / "runtime_path_mapping.json"

module_file = FUSION / "deployment_paths.py"

assert not mapping_file.exists(), mapping_file
assert not module_file.exists(), module_file

module_source = """
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MAPPING_FILE = (
    ROOT / "deployment/runtime_path_mapping.json"
)

MAPPING = json.loads(
    MAPPING_FILE.read_text(encoding="utf-8-sig")
)

def normalize(path):
    return str(path).replace(chr(92), "/").casefold()

def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def resolve_local(path, expected_sha256=None):

    original = Path(path)
    entry = MAPPING.get(normalize(original))

    if entry is not None:

        target = (
            ROOT / entry["relative_path"]
        ).resolve()

        registered_hash = entry["sha256"]

        if expected_sha256 is not None:
            if expected_sha256.lower() != registered_hash.lower():
                raise RuntimeError(
                    "Registered SHA256 differs from expected SHA256"
                )

        expected_sha256 = registered_hash

    else:

        target = (
            original if original.is_absolute()
            else ROOT / original
        ).resolve()

    try:
        target.relative_to(ROOT)
    except ValueError:
        raise RuntimeError(
            f"External dependency is not registered: {original}"
        )

    if not target.is_file():
        raise FileNotFoundError(target)

    if expected_sha256 is not None:

        if sha256(target).lower() != expected_sha256.lower():
            raise RuntimeError(
                f"Integrity verification failed: {target}"
            )

    return target
"""

compile(module_source, str(module_file), "exec")

mapping_file.write_text(
    json.dumps(mapping, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

module_file.write_text(
    module_source.strip() + "\n",
    encoding="utf-8"
)

import sys

sys.path.insert(0, str(FUSION))

from deployment_paths import resolve_local

passed = 0

for row in rows:

    resolved = resolve_local(
        row["value"],
        row["original_sha256"]
    )

    expected = (
        APP / row["selected_local"]
    ).resolve()

    assert resolved == expected

    passed += 1

blocked = False

try:
    resolve_local(
        APP.parent / "unregistered_external_file.json"
    )
except RuntimeError:
    blocked = True

assert blocked

first = rows[0]

wrong_hash_blocked = False

try:
    resolve_local(first["value"], "0" * 64)
except RuntimeError:
    wrong_hash_blocked = True

assert wrong_hash_blocked

print("=" * 65)
print("11.93.4.4 - LOCAL PATH RESOLVER")
print("=" * 65)
print("Registered original paths:", len(mapping))
print("Verified references:", passed, "/", len(rows))
print("Relative deployment paths: YES")
print("SHA256 verification: PASS")
print("Incorrect SHA256 rejection: PASS")
print("Unregistered external path rejection: PASS")
print("Module:", module_file.name)
print("Mapping:", mapping_file.name)
print("Original frozen files: UNCHANGED")
print("Model weights: UNCHANGED")
print("Inference algorithms: UNCHANGED")
print("Runtime activation: NOT YET")
print("STATUS: RESOLVER PREPARED")
print("=" * 65)
