import json
import shutil
from pathlib import Path
from datetime import datetime
import xml.etree.ElementTree as ET

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
RESOURCES = WEB / "Resources"
JS_RESOURCES = WEB / "wwwroot" / "localization"

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

def read_resx(culture):

    path = RESOURCES / f"SharedResource.{culture}.resx"

    root = ET.parse(path).getroot()

    items = root.findall("data")

    values = {
        item.attrib["name"]: item.findtext("value", "")
        for item in items
    }

    if len(values) != len(items):
        raise RuntimeError(f"Duplicate keys: {culture}")

    return values

lt = read_resx("lt-LT")
en = read_resx("en-US")

if set(lt) != set(en):
    raise RuntimeError("RESX key mismatch")

prepared = {}
original = {}

for culture, resources in [
    ("lt-LT", lt),
    ("en-US", en)
]:

    path = JS_RESOURCES / f"{culture}.json"

    original[path] = path.read_bytes()

    existing = json.loads(
        original[path].decode("utf-8-sig")
    )

    merged = dict(existing)

    for key, value in resources.items():

        if key in merged and merged[key] != value:
            raise RuntimeError(
                f"Conflicting translation: {culture}: {key}"
            )

        merged[key] = value

    prepared[path] = merged

    print(
        f"{culture}: "
        f"{len(existing)} -> {len(merged)} keys"
    )

if set(prepared[JS_RESOURCES / "lt-LT.json"]) != set(
    prepared[JS_RESOURCES / "en-US.json"]
):
    raise RuntimeError("JavaScript key mismatch")

for path in prepared:

    shutil.copy2(
        path,
        path.with_name(path.name + "." + STAMP + ".bak")
    )

try:

    for path, values in prepared.items():

        path.write_text(
            json.dumps(
                values,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        verified = json.loads(
            path.read_text(encoding="utf-8")
        )

        if verified != values:
            raise RuntimeError("Verification failed")

except Exception:

    for path, data in original.items():
        path.write_bytes(data)

    raise

print("\n=== JAVASCRIPT RESOURCE SYNCHRONIZATION ===")
print("RESX LT keys:", len(lt))
print("RESX EN keys:", len(en))
print("JavaScript LT keys:", len(
    prepared[JS_RESOURCES / "lt-LT.json"]
))
print("JavaScript EN keys:", len(
    prepared[JS_RESOURCES / "en-US.json"]
))
print("Existing JavaScript keys: PRESERVED")
print("Resource parity: PASS")
print("Backups: CREATED")
print("Application logic: UNCHANGED")
print("STATUS: APPLIED")
