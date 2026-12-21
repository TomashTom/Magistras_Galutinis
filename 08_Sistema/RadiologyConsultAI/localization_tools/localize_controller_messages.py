import re
import shutil
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"

LT = WEB / "Resources" / "SharedResource.lt-LT.resx"
EN = WEB / "Resources" / "SharedResource.en-US.resx"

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
    raise RuntimeError("Resource mismatch")

def add_resource(key, lithuanian, english):

    if key in lt:

        if lt[key] != lithuanian or en[key] != english:
            raise RuntimeError(f"Resource conflict: {key}")

        return

    for tree, value in [
        (lt_tree, lithuanian),
        (en_tree, english)
    ]:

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

    lt[key] = lithuanian
    en[key] = english

# Unicode escapes preserve Lithuanian characters
# when the terminal processes pasted code.

title = "Apie projekt\u0105 ir tyrimo metodik\u0105"

add_resource(
    "Project.PageTitle",
    title,
    "About the project and research methodology"
)

groups = defaultdict(list)

for key, text in lt.items():

    if text.strip() and en[key] != text:
        groups[text].append(key)

dictionary = {
    text: sorted(keys)[0]
    for text, keys in groups.items()
    if len({en[key] for key in keys}) == 1
}

pattern = re.compile(
    r'(TempData\s*\[\s*"[^"\\\r\n]+"\s*\]\s*=\s*)'
    r'"([^"\\\r\n]+)"(\s*;)'
)

changes = {}
counts = Counter()
unmatched = set()

helper = (
    "global::RadiologyConsultAI.Web.Services."
    "ClinicalDisplayText.Get"
)

for path in sorted(
    (WEB / "Controllers").glob("*.cs")
):

    original = path.read_bytes().decode("utf-8-sig")

    def replace(match):

        prefix, source, suffix = match.groups()

        key = dictionary.get(source)

        if not key:
            unmatched.add(source)
            return match.group()

        counts[path.name] += 1

        return (
            prefix
            + helper
            + '("' + key + '", "' + source + '")'
            + suffix
        )

    # Only complete, standalone TempData assignments.

    lines = original.splitlines(keepends=True)
    updated_lines = []

    for line in lines:

        stripped = line.strip()

        if (
            stripped.startswith("TempData[")
            and pattern.fullmatch(stripped)
        ):
            updated_lines.append(
                pattern.sub(replace, line)
            )
        else:
            updated_lines.append(line)

    updated = "".join(updated_lines)

    if updated != original:
        changes[path] = updated

project = WEB / "Views" / "Project" / "Index.cshtml"

original = project.read_bytes().decode("utf-8-sig")

old = 'ViewData["Title"] = "' + title + '";'
new = 'ViewData["Title"] = L["Project.PageTitle"].Value;'

title_count = original.count(old)

if title_count > 1:
    raise RuntimeError("Ambiguous project title")

if title_count == 1:
    changes[project] = original.replace(old, new)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = (
    APP / "localization_tools" /
    "backups" / f"dynamic_messages_{stamp}"
)

targets = set(changes) | {LT, EN}

for path in targets:

    destination = backup / path.relative_to(APP)
    destination.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(path, destination)

try:

    for path, content in changes.items():
        path.write_bytes(content.encode("utf-8"))

    for tree, path in [
        (lt_tree, LT),
        (en_tree, EN)
    ]:

        ET.indent(tree, space="  ")

        tree.write(
            path,
            encoding="utf-8",
            xml_declaration=True
        )

    if set(resources(lt_tree)) != set(resources(en_tree)):
        raise RuntimeError("Resource mismatch")

except Exception:

    for path in targets:
        shutil.copy2(
            backup / path.relative_to(APP),
            path
        )

    raise

print("\n=== DYNAMIC CONTROLLER MESSAGES ===")

for name, count in sorted(counts.items()):
    print(f"{name}: {count} replacements")

print("\n=== SUMMARY ===")
print("Project title replacements:", title_count)
print("Modified source files:", len(changes))
print("Localized TempData messages:", sum(counts.values()))
print("Unmatched TempData messages:", len(unmatched))
print("LT keys:", len(lt))
print("EN keys:", len(en))
print("Resource parity: PASS")
print("Database: UNCHANGED")
print("Backups:", backup)

print("\n=== REMAINING MESSAGES ===")

for text in sorted(unmatched)[:20]:
    print(text)

print("\nSTATUS: APPLIED")
