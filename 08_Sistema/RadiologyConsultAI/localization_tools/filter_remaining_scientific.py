import json
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter, defaultdict

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "localization_tools"
WEB = APP / "RadiologyConsultAI.Web"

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

assert set(lt) == set(en), "Resource parity failed"

dictionary = defaultdict(set)

for key, value in lt.items():
    if en[key].strip() and norm(value) != norm(en[key]):
        dictionary[norm(value)].add(en[key])

paths = list(TOOLS.rglob("remaining_js_translations.json"))

if len(paths) != 1:
    raise RuntimeError(f"Expected one candidate file, found {len(paths)}")

rows = json.loads(paths[0].read_text(encoding="utf-8-sig"))

modules = {
    "research-dashboard.js",
    "research-datasets.js",
    "research-info.js",
    "research-methods.js"
}

remaining = []
counts = Counter()
reused = Counter()

for row in rows:
    name = Path(row["file"]).name

    if name not in modules:
        continue

    matches = dictionary.get(norm(row["text"]), set())

    if len(matches) == 1:
        reused[name] += 1
    else:
        remaining.append(row)
        counts[name] += 1

output = TOOLS / "remaining_scientific_untranslated.json"

output.write_text(
    json.dumps(remaining, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 60)
print("SCIENTIFIC LOCALIZATION")
print("=" * 60)

for module in sorted(modules):
    print(module)
    print("  Already translated:", reused[module])
    print("  Remaining:", counts[module])

print("-" * 60)
print("Already translated:", sum(reused.values()))
print("Remaining:", len(remaining))
print("Resource parity: PASS")
print("Application files: UNCHANGED")
print("Output:", output)
print("=" * 60)
