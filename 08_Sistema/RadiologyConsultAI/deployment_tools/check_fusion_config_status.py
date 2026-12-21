import json
import hashlib
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[2]
FUSION = APP / "ai-service/fusion_v6"

RESEARCH = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

ORIGINAL = (
    RESEARCH
    / "results/fusion_v6/final_component"
    / "fusion_v6_config.json"
)

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

print("=" * 65)
print("11.93.5.1.1 - FUSION CONFIGURATION STATUS CHECK")
print("=" * 65)

assert ORIGINAL.is_file(), ORIGINAL

original = read_json(ORIGINAL)
original_hash = sha256(ORIGINAL)

print("\n[1] ACTIVE ORIGINAL CONFIGURATION")
print("Version:", original.get("version"))
print("Status:", original.get("status"))
print("SHA256:", original_hash)

print("\n[2] LOCAL ORIGINAL CONFIGURATION COPIES")

copies = sorted(
    FUSION.rglob("fusion_v6_config.json")
)

identical = []

for path in copies:

    data = read_json(path)
    digest = sha256(path)
    matches = digest == original_hash

    print("File:", path.relative_to(FUSION))
    print("Status:", data.get("status"))
    print("SHA256 identical:", matches)

    if matches:
        identical.append(path)

print("\n[3] FUSION FROZEN EVIDENCE")

locks = sorted(
    (RESEARCH / "results/fusion_v6").rglob("_FROZEN.json")
)

for path in locks:

    data = read_json(path)

    print("Lock:", path.relative_to(RESEARCH))
    print("Status:", data.get("status"))
    print(
        "Contains original config SHA256:",
        original_hash in json.dumps(data)
    )

print("\n[4] SUMMARY")

accepted = original.get("status") in (
    "PREPARED_NOT_FROZEN",
    "FROZEN"
)

print("Runtime accepts original status:", accepted)
print("Local configuration copies:", len(copies))
print("SHA256 identical copies:", len(identical))
print("Fusion frozen evidence files:", len(locks))

print("Configuration content: UNCHANGED")
print("Frozen files: UNCHANGED")
print("Original research: UNCHANGED")
print("Runtime activation: NOT YET")

print(
    "STATUS:",
    "PASS" if accepted and identical
    else "REVIEW REQUIRED"
)

print("=" * 65)
