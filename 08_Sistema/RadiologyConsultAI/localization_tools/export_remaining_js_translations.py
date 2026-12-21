import csv
import json
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import Counter

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "localization_tools"
WEB = APP / "RadiologyConsultAI.Web"

def normalize(text):
    return " ".join(text.split())

def resources(path):
    return {
        item.attrib["name"]: item.findtext("value", "")
        for item in ET.parse(path).getroot().findall("data")
    }

lt = resources(
    WEB / "Resources" / "SharedResource.lt-LT.resx"
)

en = resources(
    WEB / "Resources" / "SharedResource.en-US.resx"
)

translated = {
    normalize(value)
    for key, value in lt.items()
    if key in en and en[key] != value
}

plan = TOOLS / "global_audit" / "final_translation_plan.csv"

excluded = {
    "project-v6.js",
    "localization.js",
    "localization-extended.js",
    "research-localization.js"
}

records = []
seen = set()
counts = Counter()
reused = 0

with plan.open(encoding="utf-8-sig", newline="") as file:

    for row in csv.DictReader(file):

        if row["category"] != "JAVASCRIPT":
            continue

        name = Path(
            row["file"].replace("\\", "/")
        ).name

        if name.lower() in excluded:
            continue

        source = normalize(row["text"])

        if not source:
            continue

        if source in translated:
            reused += 1
            continue

        identity = (name, source)

        if identity in seen:
            continue

        seen.add(identity)

        records.append({
            "file": name,
            "text": source,
            "context": row["context"]
        })

        counts[name] += 1

output = TOOLS / "remaining_js_translations.json"

output.write_text(
    json.dumps(records, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n=== REMAINING JAVASCRIPT TRANSLATIONS ===")

for name, count in sorted(counts.items()):
    print(f"{name}: {count}")

print("\n=== SUMMARY ===")
print("Already translated occurrences:", reused)
print("Remaining module candidates:", len(records))
print("Unique texts:", len({r["text"] for r in records}))
print("Export:", output.name)
print("Source code: UNCHANGED")
print("STATUS: READY")
