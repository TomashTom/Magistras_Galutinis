from pathlib import Path
import json
import re
import pandas as pd

V7 = Path(__file__).resolve().parents[1]
TERM = V7 / "results/scientific_terminology/universal/final"
SOURCE = V7 / "results/scientific_design/scientific_design_sources.json"
OUT = V7 / "results/scientific_terminology/method_definitions"

OUT.mkdir(parents=True, exist_ok=True)

assert SOURCE.is_file(), SOURCE

data = json.loads(
    SOURCE.read_text(encoding="utf-8-sig")
)

pending = pd.read_csv(
    TERM / "algorithm_definitions_pending.csv",
    dtype=str
).fillna("")

ids = sorted(set(pending["technical_id"]))

patterns = {
    key: re.compile(
        r"(?<![A-Za-z0-9_])"
        + re.escape(key)
        + r"(?![A-Za-z0-9_])"
    )
    for key in ids
}

matches = {key: [] for key in ids}

def walk(obj, path=()):

    if isinstance(obj, dict):

        for key, value in obj.items():
            walk(value, path + (str(key),))

    elif isinstance(obj, list):

        for i, value in enumerate(obj):
            walk(value, path + (str(i),))

    elif isinstance(obj, str):

        for key, pattern in patterns.items():

            if not pattern.search(obj):
                continue

            snippets = []

            for match in pattern.finditer(obj):

                start = max(0, match.start() - 450)
                end = min(len(obj), match.end() + 900)

                snippet = obj[start:end]

                if snippet not in snippets:
                    snippets.append(snippet)

                if len(snippets) >= 30:
                    break

            matches[key].append({
                "json_path": "/".join(path),
                "snippets": snippets
            })

walk(data)

records = []

for _, row in pending.iterrows():

    record = row.to_dict()

    record["evidence_candidates"] = matches[
        row["technical_id"]
    ]

    records.append(record)

package = {
    "source": str(SOURCE),
    "pending_records": len(pending),
    "unique_identifiers": len(ids),
    "source_top_level_keys": (
        list(data.keys())
        if isinstance(data, dict)
        else []
    ),
    "definitions": records,
    "status": "EVIDENCE_EXTRACTED_NOT_VERIFIED"
}

target = OUT / "method_definition_evidence.json"

target.write_text(
    json.dumps(
        package,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

summary = []

for key in ids:

    evidence = matches[key]

    summary.append({
        "technical_id": key,
        "pending_records": int(
            (pending["technical_id"] == key).sum()
        ),
        "evidence_locations": len(evidence),
        "status": (
            "EVIDENCE_FOUND"
            if evidence
            else "SOURCE_REQUIRED"
        )
    })

pd.DataFrame(summary).to_csv(
    OUT / "method_definition_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 65)
print("V7.51.10.1 - METHOD DEFINITION EVIDENCE")
print("=" * 65)

print("Pending records:", len(pending))
print("Unique technical identifiers:", len(ids))

for row in summary:

    print(
        row["technical_id"],
        "| Records:", row["pending_records"],
        "| Evidence:", row["evidence_locations"],
        "|", row["status"]
    )

print("-" * 65)

print(
    "Identifiers with evidence:",
    sum(bool(matches[key]) for key in ids)
)

print(
    "Identifiers without evidence:",
    sum(not matches[key] for key in ids)
)

print(
    "Package size MiB:",
    round(target.stat().st_size / 1048576, 3)
)

print("Semantic verification: PENDING")
print("Original results modified: 0")
print("Package:", target)
print("=" * 65)
