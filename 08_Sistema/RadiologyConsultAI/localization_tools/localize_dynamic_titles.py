import re
import shutil
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
VIEWS = WEB / "Views"

LT_FILE = WEB / "Resources" / "SharedResource.lt-LT.resx"
EN_FILE = WEB / "Resources" / "SharedResource.en-US.resx"

def read_resources(path):
    return {
        item.attrib["name"]: item.findtext("value", "")
        for item in ET.parse(path).getroot().findall("data")
    }

lt = read_resources(LT_FILE)
en = read_resources(EN_FILE)

if set(lt) != set(en):
    raise RuntimeError("Resource mismatch")

groups = defaultdict(list)

for key, value in lt.items():
    if value.strip() and en[key] != value:
        groups[value].append(key)

dictionary = {}

for text, keys in groups.items():

    if len({en[key] for key in keys}) == 1:
        dictionary[text] = sorted(keys)[0]

pattern = re.compile(
    r'(ViewData\s*\[\s*"Title"\s*\]\s*=\s*)'
    r'"([^"\\\r\n]+)"(\s*;)'
)

protected = re.compile(
    r'@\*[\s\S]*?\*@|<!--[\s\S]*?-->'
)

excluded = {
    "index_backup.cshtml",
    "index_v1.cshtml",
    "_researchvisuals.cshtml"
}

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = (
    APP / "localization_tools" /
    "backups" / f"dynamic_titles_{stamp}"
)

changes = {}
counts = Counter()
unmatched = set()

def transform(content, module):

    def replace(match):

        prefix, source, suffix = match.groups()

        key = dictionary.get(source)

        if not key:

            if re.search(
                r"[ąčęėįšųūžĄČĘĖĮŠŲŪŽ]",
                source
            ):
                unmatched.add(source)

            return match.group()

        counts[module] += 1

        return (
            prefix +
            'L["' + key + '"].Value' +
            suffix
        )

    result = []
    position = 0

    for match in protected.finditer(content):

        result.append(
            pattern.sub(
                replace,
                content[position:match.start()]
            )
        )

        result.append(match.group())
        position = match.end()

    result.append(
        pattern.sub(replace, content[position:])
    )

    return "".join(result)

for path in VIEWS.rglob("*.cshtml"):

    if path.name.lower() in excluded:
        continue

    original = path.read_bytes().decode("utf-8-sig")

    module = path.relative_to(VIEWS).parts[0]

    updated = transform(original, module)

    if updated != original:
        changes[path] = updated

for path in changes:

    destination = backup / path.relative_to(APP)
    destination.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(path, destination)

try:

    for path, content in changes.items():
        path.write_bytes(content.encode("utf-8"))

except Exception:

    for path in changes:
        shutil.copy2(
            backup / path.relative_to(APP),
            path
        )

    raise

print("\n=== DYNAMIC PAGE TITLES ===")

for module, count in sorted(counts.items()):
    print(f"{module}: {count} replacements")

print("\n=== SUMMARY ===")
print("Modified files:", len(changes))
print("Total replacements:", sum(counts.values()))
print("Unmatched titles:", len(unmatched))

for text in sorted(unmatched)[:15]:
    print("UNMATCHED:", text)

print("Existing resources: PRESERVED")
print("Database: UNCHANGED")
print("STATUS:", "APPLIED" if changes else "NO CHANGES")
