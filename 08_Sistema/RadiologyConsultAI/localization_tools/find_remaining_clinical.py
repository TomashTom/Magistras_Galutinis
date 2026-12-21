import json
import unicodedata
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
TOOLS = APP / "localization_tools"

backup = TOOLS / "backups" / "clinical_visible_20261218_233840"

targets = json.loads(
    (backup / "unmatched.json").read_text(encoding="utf-8")
)

def fold(s):
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    ).casefold()

files = [
    WEB / "Views/Cases/Details.cshtml",
    WEB / "Views/Cases/_FusionV6Summary.cshtml",
    WEB / "Views/FinalReports/Edit.cshtml"
]

print("=" * 60)
print("REMAINING CLINICAL TEXTS")
print("=" * 60)

total = 0

for path in files:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    matches = []

    for i, line in enumerate(lines):
        normalized = fold(line)

        found = [
            text for text in targets
            if fold(text) in normalized
        ]

        if found:
            matches.append((i + 1, line.strip()))

    print()
    print(path.relative_to(WEB))
    print("-" * 60)

    for number, line in matches:
        print(f"{number}: {line[:350]}")

    print("Matching lines:", len(matches))
    total += len(matches)

print("=" * 60)
print("Total matching lines:", total)
print("Files: UNCHANGED")
print("=" * 60)
