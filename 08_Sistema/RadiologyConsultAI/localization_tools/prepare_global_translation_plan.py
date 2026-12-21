import csv
import json
import re
from pathlib import Path
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
AUDIT = APP / "localization_tools" / "global_audit"

def resources(culture):
    path = (
        WEB / "Resources" /
        f"SharedResource.{culture}.resx"
    )

    return {
        item.attrib["name"]: item.findtext("value", "")
        for item in ET.parse(path).getroot().findall("data")
    }

def normalize(value):
    return re.sub(r"\s+", " ", value).strip()

lt = resources("lt-LT")
en = resources("en-US")

if set(lt) != set(en):
    raise RuntimeError("Resource mismatch")

lookup = defaultdict(list)

for key, value in lt.items():
    lookup[normalize(value)].append({
        "key": key,
        "en": en[key]
    })

with (AUDIT / "all_candidates.csv").open(
    encoding="utf-8-sig",
    newline=""
) as handle:
    rows = list(csv.DictReader(handle))

excluded_names = {
    "index_backup.cshtml",
    "index_v1.cshtml"
}

counts = Counter()
groups = Counter()
remaining = []

for row in rows:

    path = Path(row["file"])
    context = row["context"]
    source = normalize(row["text"])

    if path.name.lower() in excluded_names:
        counts["old_versions"] += 1
        continue

    if "ClinicalDisplayText.Get(" in context:
        counts["localized_fallback_review"] += 1
        continue

    if context.strip().startswith(
        ("//", "///", "/*", "*")
    ):
        counts["comments"] += 1
        continue

    if row["risk"] == "LOGIC_REVIEW":
        category = "LOGIC_REVIEW"

    elif row["type"] == ".js":
        category = "JAVASCRIPT"

    elif row["type"] == ".json":
        category = "JSON"

    elif row["type"] == ".cs":
        category = "CSHARP"

    elif row["kind"] in {
        "html_text",
        "html_attribute"
    }:
        category = "RAZOR_DISPLAY"

    else:
        category = "RAZOR_DYNAMIC"

    matches = lookup.get(source, [])

    distinct = {
        item["en"] for item in matches
    }

    if len(distinct) == 1:
        row["translation_status"] = "REUSABLE"
        row["resource_key"] = matches[0]["key"]
        row["en"] = matches[0]["en"]

    elif len(distinct) > 1:
        row["translation_status"] = "AMBIGUOUS"
        row["resource_key"] = ""
        row["en"] = ""

    else:
        row["translation_status"] = "NEW_TRANSLATION"
        row["resource_key"] = ""
        row["en"] = ""

    row["category"] = category

    groups[category] += 1
    counts[row["translation_status"]] += 1

    remaining.append(row)

fields = list(rows[0].keys()) + [
    "translation_status",
    "resource_key",
    "en",
    "category"
]

with (AUDIT / "global_translation_plan.csv").open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as handle:

    writer = csv.DictWriter(
        handle,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(remaining)

summary = {
    "original_candidates": len(rows),
    "remaining_candidates": len(remaining),
    "counts": dict(counts),
    "categories": dict(groups),
    "lt_keys": len(lt),
    "en_keys": len(en)
}

(AUDIT / "translation_plan_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n=== OPTIMIZED LOCALIZATION PLAN ===")
print("Original candidates:", len(rows))
print("Remaining candidates:", len(remaining))

print("\n=== FILTERED FRAGMENTS ===")
print("Old versions:", counts["old_versions"])
print("Localized fallback review:",
      counts["localized_fallback_review"])
print("Comments:", counts["comments"])

print("\n=== TRANSLATION STATUS ===")
print("Reusable:", counts["REUSABLE"])
print("New translations:", counts["NEW_TRANSLATION"])
print("Ambiguous:", counts["AMBIGUOUS"])

print("\n=== IMPLEMENTATION GROUPS ===")

for category, count in sorted(groups.items()):
    print(f"{category}: {count}")

print("\n=== SUMMARY ===")
print("LT keys:", len(lt))
print("EN keys:", len(en))
print("Translation plan: CREATED")
print("Source code: UNCHANGED")
print("Database: UNCHANGED")
print("STATUS: READY")
