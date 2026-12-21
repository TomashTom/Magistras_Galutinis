import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
FUSION = APP / "ai-service" / "fusion_v6"
DEPLOYMENT = FUSION / "deployment"

audit = json.loads(
    (TOOLS / "standalone_audit.json").read_text(
        encoding="utf-8-sig"
    )
)

refs = audit["external_references"]

@lru_cache(maxsize=None)
def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

local_index = defaultdict(list)

for path in FUSION.rglob("*"):
    if not path.is_file():
        continue

    if "__pycache__" in path.parts:
        continue

    local_index[path.name.casefold()].append(path)

results = []
counts = Counter()

for ref in refs:

    original = Path(ref["value"])

    row = {
        **ref,
        "original_exists": original.is_file(),
        "original_sha256": None,
        "local_matches": [],
        "selected_local": None,
        "status": None
    }

    if original.is_dir():
        row["status"] = "DIRECTORY_REFERENCE"

    elif not original.is_file():
        row["status"] = "SOURCE_MISSING"

    else:
        original_hash = sha256(str(original))
        original_size = original.stat().st_size

        row["original_sha256"] = original_hash

        candidates = local_index.get(
            original.name.casefold(), []
        )

        matches = []

        for candidate in candidates:

            if candidate.stat().st_size != original_size:
                continue

            if sha256(str(candidate)) == original_hash:
                matches.append(candidate)

        row["local_matches"] = [
            str(p.relative_to(APP))
            for p in matches
        ]

        if len(matches) == 1:

            row["selected_local"] = str(
                matches[0].relative_to(APP)
            )

            row["status"] = "VERIFIED_LOCAL"

        elif len(matches) > 1:

            row["status"] = "MULTIPLE_IDENTICAL"

        else:

            row["status"] = "LOCAL_COPY_REQUIRED"

    counts[row["status"]] += 1
    results.append(row)

output = TOOLS / "dependency_resolution.json"

output.write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 65)
print("11.93.2 - DEPENDENCY RESOLUTION")
print("=" * 65)

print("External references:", len(refs))

print("Unique external paths:", len({
    row["value"] for row in refs
}))

print("Indexed local filenames:", len(local_index))

print("\n[1] RESOLUTION STATUS")

for status, count in sorted(counts.items()):
    print(status, ":", count)

print("\n[2] COMPONENT SUMMARY")

for config in sorted({
    row["config"] for row in results
}):

    subset = [
        row for row in results
        if row["config"] == config
    ]

    verified = sum(
        row["status"] == "VERIFIED_LOCAL"
        for row in subset
    )

    print(
        config,
        "| verified:", verified,
        "/", len(subset)
    )

print("\n[3] UNRESOLVED DEPENDENCIES")

unresolved = [
    row for row in results
    if row["status"] != "VERIFIED_LOCAL"
]

for row in unresolved[:15]:
    print(
        row["status"],
        "|", row["config"],
        "|", row["key"],
        "|", Path(row["value"]).name
    )

print("\n[4] VERIFIED LOCAL EXAMPLES")

verified = [
    row for row in results
    if row["status"] == "VERIFIED_LOCAL"
]

for row in verified[:5]:
    print(
        row["key"],
        "->",
        Path(row["selected_local"]).name
    )

print("\n" + "=" * 65)
print("Report:", output.name)
print("Configuration files: UNCHANGED")
print("Original research: UNCHANGED")
print("Model weights: UNCHANGED")
print("STATUS: RESOLUTION COMPLETED")
print("=" * 65)
