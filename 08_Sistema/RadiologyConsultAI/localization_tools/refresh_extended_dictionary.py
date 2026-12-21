import re
import json
import shutil
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from collections import defaultdict

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"

LT = WEB / "Resources" / "SharedResource.lt-LT.resx"
EN = WEB / "Resources" / "SharedResource.en-US.resx"

JS = WEB / "wwwroot" / "js" / "localization-extended.js"

def resources(path):
    return {
        item.attrib["name"]: item.findtext("value", "")
        for item in ET.parse(path).getroot().findall("data")
    }

lt = resources(LT)
en = resources(EN)

if set(lt) != set(en):
    raise RuntimeError("Resource mismatch")

groups = defaultdict(set)

for key, value in lt.items():

    source = " ".join(value.split())
    target = en[key]

    if source and target and source != target:
        groups[source].add(target)

dictionary = {
    source: next(iter(targets))
    for source, targets in groups.items()
    if len(targets) == 1
}

source = JS.read_text(encoding="utf-8-sig")

decoder = json.JSONDecoder()

candidates = []

for match in re.finditer(
    r'(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:Object\.freeze\(\s*)?(\{)',
    source
):

    start = match.start(2)

    try:
        value, length = decoder.raw_decode(source[start:])
    except json.JSONDecodeError:
        continue

    if (
        isinstance(value, dict)
        and len(value) >= 100
        and all(isinstance(v, str) for v in value.values())
    ):
        candidates.append(
            (match.group(1), start, start + length, value)
        )

if len(candidates) != 1:

    print("Dictionary candidates:", len(candidates))
    print("STATUS: STOPPED - JAVASCRIPT UNCHANGED")
    raise SystemExit(1)

name, start, end, previous = candidates[0]

merged = dict(previous)
merged.update(dictionary)

updated = (
    source[:start]
    + json.dumps(
        merged,
        ensure_ascii=False,
        indent=2
    )
    + source[end:]
)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = (
    APP / "localization_tools" /
    "backups" / f"js_dictionary_{stamp}"
)

backup.mkdir(parents=True, exist_ok=True)

shutil.copy2(JS, backup / JS.name)

JS.write_text(updated, encoding="utf-8")

print("\n=== EXTENDED JAVASCRIPT DICTIONARY ===")
print("Dictionary variable:", name)
print("Previous translations:", len(previous))
print("Updated translations:", len(merged))
print("Additional translations:", len(merged) - len(previous))
print("Existing dictionary entries: PRESERVED")
print("JavaScript functions: UNCHANGED")
print("Backup: CREATED")
print("STATUS: APPLIED")
