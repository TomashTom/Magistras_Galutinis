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
