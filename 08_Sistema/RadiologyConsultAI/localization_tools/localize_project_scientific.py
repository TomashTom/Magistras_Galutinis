import json
import hashlib
import shutil
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from collections import defaultdict

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "localization_tools"
WEB = APP / "RadiologyConsultAI.Web"

LT = WEB / "Resources" / "SharedResource.lt-LT.resx"
EN = WEB / "Resources" / "SharedResource.en-US.resx"

records = json.loads(
    (TOOLS / "project_js_translations.json")
    .read_text(encoding="utf-8-sig")
)

english = [
    line.strip()
    for line in
    (TOOLS / "project_js_english.txt")
    .read_text(encoding="utf-8-sig")
    .splitlines()
    if line.strip()
]

def normalize(text):
    return " ".join(text.split())

# Verify the exported text order before pairing.
anchors = {
    0: "Vir\u0161utini\u0173 gal\u016bni\u0173 rentgenogramos.",
    5: "Pradinis tyrimas",
    28: "Reik\u0161m\u0117",
    42: "Rentgenograma",
    76: "Jautrumas",
    78: "Specifi\u0161kumas",
    89: "Modeli\u0173 vykdymas atskirtas nuo pagrindin\u0117s interneto programos."
}

if len(records) != len(english):
    raise RuntimeError(
        f"Translation count mismatch: "
        f"{len(records)} LT / {len(english)} EN"
    )

for index, expected in anchors.items():

    if normalize(records[index]["text"]) != expected:
        raise RuntimeError(
            f"Unexpected source order at index {index}"
        )

lt_tree = ET.parse(LT)
en_tree = ET.parse(EN)

def resources(tree):
    return {
        item.attrib["name"]: item.findtext("value", "")
        for item in tree.getroot().findall("data")
    }

lt = resources(lt_tree)
en = resources(en_tree)

if set(lt) != set(en):
    raise RuntimeError("Resource parity failed")

existing = defaultdict(list)

for key, value in lt.items():
    existing[normalize(value)].append(key)

added = 0
reused = 0
conflicts = []
resolved = []

def add_resource(tree, key, value):

    item = ET.SubElement(
        tree.getroot(),
        "data",
        {
            "name": key,
            "{http://www.w3.org/XML/1998/namespace}space":
                "preserve"
        }
    )

    ET.SubElement(item, "value").text = value

for record, target in zip(records, english):

    source = normalize(record["text"])

    keys = existing.get(source, [])

    if keys:

        values = {en[key] for key in keys}

        if len(values) != 1:

            conflicts.append(source)
            continue

        key = sorted(keys)[0]
        target = en[key]

        reused += 1

    else:

        digest = hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()[:16]

        key = "Research.Project." + digest

        if key in lt:
            raise RuntimeError("Resource key collision")

        add_resource(lt_tree, key, source)
        add_resource(en_tree, key, target)

        lt[key] = source
        en[key] = target

        existing[source].append(key)

        added += 1

    resolved.append({
        "key": key,
        "lt": source,
        "en": target,
        "context": record["context"]
    })

if conflicts:

    print("=== AMBIGUOUS EXISTING TRANSLATIONS ===")

    for source in conflicts[:10]:
        print(source)

    print("STATUS: STOPPED - RESOURCES UNCHANGED")
    raise SystemExit(1)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = (
    TOOLS / "backups" /
    f"project_scientific_{stamp}"
)

backup.mkdir(parents=True, exist_ok=True)

for path in (LT, EN):
    shutil.copy2(path, backup / path.name)

try:

    for tree, path in (
        (lt_tree, LT),
        (en_tree, EN)
    ):

        ET.indent(tree, space="  ")

        tree.write(
            path,
            encoding="utf-8",
            xml_declaration=True
        )

    if set(resources(ET.parse(LT))) != set(resources(ET.parse(EN))):
        raise RuntimeError("Resource parity failed")

except Exception:

    for path in (LT, EN):
        shutil.copy2(backup / path.name, path)

    raise

(TOOLS / "project_js_resolved.json").write_text(
    json.dumps(
        resolved,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n=== PROJECT SCIENTIFIC TRANSLATIONS ===")
print("Source candidates:", len(records))
print("English translations:", len(english))
print("Resolved candidates:", len(resolved))
print("New resource keys:", added)
print("Reused resource keys:", reused)
print("Ambiguous translations:", len(conflicts))
print("LT keys:", len(lt))
print("EN keys:", len(en))
print("Resource parity: PASS")
print("Research values: UNCHANGED")
print("Model identifiers: UNCHANGED")
print("Database: UNCHANGED")
print("Backups: CREATED")
print("STATUS: APPLIED")
