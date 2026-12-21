import re
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
TOOLS = APP / "localization_tools"
FILE = WEB / "wwwroot/js/project-v6.js"

def norm(s):
    return " ".join(s.split())

def resources(lang):
    path = WEB / "Resources" / f"SharedResource.{lang}.resx"
    return {
        x.attrib["name"]: x.findtext("value", "")
        for x in ET.parse(path).getroot().findall("data")
    }

lt = resources("lt-LT")
en = resources("en-US")

assert set(lt) == set(en)

groups = defaultdict(set)

for key, value in lt.items():
    if norm(value) != norm(en[key]):
        groups[norm(value)].add(en[key])

dictionary = {
    key: next(iter(values))
    for key, values in groups.items()
    if len(values) == 1
}

source = FILE.read_text(encoding="utf-8-sig")

assert "RC_PROJECT_DIRECT_LOCALIZATION_V1" in source

node = shutil.which("node")

if not node:
    candidates = list((TOOLS / "node").rglob("node.exe"))
    if candidates:
        node = str(candidates[0])

assert node, "Node.js not found"

backup = TOOLS / "backups" / (
    "project_templates_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(parents=True, exist_ok=False)

shutil.copy2(FILE, backup / FILE.name)

candidate = backup / "candidate.js"

pattern = re.compile(r"(?<=>)([^<>{}$`]+)(?=<)")

changes = []
rejected = []

updated = source
offset = 0

def check(text):
    candidate.write_text(text, encoding="utf-8")

    result = subprocess.run(
        [node, "--check", str(candidate)],
        capture_output=True,
        text=True
    )

    return result.returncode == 0

assert check(source), "Initial JavaScript syntax failed"

for match in pattern.finditer(source):

    raw = match.group(1)
    clean = norm(raw)

    if clean not in dictionary:
        continue

    if any(c in raw for c in ("\\", "@")):
        continue

    leading = raw[:len(raw) - len(raw.lstrip())]
    trailing = raw[len(raw.rstrip()):]

    replacement = (
        leading
        + "${rcProjectText("
        + json.dumps(clean, ensure_ascii=True)
        + ")}"
        + trailing
    )

    start = match.start(1) + offset
    end = match.end(1) + offset

    proposed = (
        updated[:start]
        + replacement
        + updated[end:]
    )

    if not check(proposed):
        rejected.append(clean)
        continue

    updated = proposed
    offset += len(replacement) - len(raw)

    changes.append({
        "lt": clean,
        "en": dictionary[clean]
    })

assert check(updated)

(backup / "changes.json").write_text(
    json.dumps(changes, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

(backup / "rejected.json").write_text(
    json.dumps(rejected, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

# Save candidate for review before replacing source.
candidate.write_text(updated, encoding="utf-8")

print("=" * 60)
print("PROJECT DYNAMIC TEMPLATE LOCALIZATION")
print("=" * 60)
print("Available translations:", len(dictionary))
print("Syntax-valid replacements:", len(changes))
print("Rejected replacements:", len(rejected))
print("JavaScript syntax: PASS")
print("-" * 60)

for row in changes[:15]:
    print(row["lt"][:65], "->", row["en"][:65])

print("-" * 60)
print("Candidate:", candidate)
print("Original source: UNCHANGED")
print("Models: UNCHANGED")
print("Database: UNCHANGED")
print("STATUS: CANDIDATE READY")
print("=" * 60)
