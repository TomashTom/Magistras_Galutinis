import json
import hashlib

from pathlib import Path
from collections import Counter
from datetime import datetime

APP = Path.cwd().resolve()
TOOLS = APP / "deployment_tools"

source = TOOLS / "external_reference_analysis.json"

data = json.loads(
    source.read_text(encoding="utf-8-sig")
)

assert data["status"] == "ANALYSIS_COMPLETE"
assert data["verified_mapping_entries"] == 134
assert not data["mapping_integrity_failures"]

print("=" * 65)
print("11.93.9.2.1 - REMAINING REFERENCE REVIEW")
print("=" * 65)

print("\n[1] PYTHON REFERENCE")

for item in data["python_reference_review"]:

    path = APP / item["file"]

    lines = path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    number = item["line"]

    print("File:", item["file"])
    print("Scope:", item["scope"])
    print("Line:", number)

    for index in range(
        max(0, number - 4),
        min(len(lines), number + 3)
    ):

        marker = ">>" if index + 1 == number else "  "

        print(
            f"{marker} {index + 1}: "
            f"{lines[index][:250]}"
        )

print("\n[2] UNMATCHED REFERENCE DISTRIBUTION")

remaining = [
    item
    for item in data["classified_references"]
    if not item["mapped_path_text_match"]
]

categories = Counter(
    item["analysis_category"]
    for item in remaining
)

files = Counter(
    item["file"]
    for item in remaining
)

print("Remaining references:", len(remaining))

for category, count in categories.items():
    print(f"{category}: {count}")

print("\n[3] FILES CONTAINING REMAINING REFERENCES")

for name, count in files.most_common(15):

    print(f"{count:3d} | {name}")

print("\n[4] REFERENCE EXAMPLES")

seen = set()
examples = []

for item in remaining:

    name = item["file"]

    if name in seen:
        continue

    seen.add(name)

    path = APP / name

    lines = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    ).splitlines()

    number = item["line"]

    text = (
        lines[number - 1].strip()
        if 0 < number <= len(lines)
        else item["text"]
    )

    examples.append({
        "file": name,
        "line": number,
        "text": text
    })

for item in examples[:8]:

    print(
        f'{Path(item["file"]).name}:'
        f'{item["line"]}'
    )

    print(" ", item["text"][:300])

report = {
    "status": "REVIEW_COMPLETE",
    "completed_at": datetime.now().isoformat(),
    "source_analysis_sha256": hashlib.sha256(
        source.read_bytes()
    ).hexdigest(),
    "remaining_references": len(remaining),
    "remaining_reference_categories": dict(categories),
    "remaining_reference_files": dict(files),
    "python_references": data["python_reference_review"],
    "reference_examples": examples,
    "remaining_reference_details": remaining,
    "runtime_independence_verified": False
}

output = TOOLS / "remaining_reference_review.json"

output.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("Remaining reference review: COMPLETE")
print("Runtime source modifications: NONE")
print("Original project modifications: NONE")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
