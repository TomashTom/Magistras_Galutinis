import re
import sys
import shutil
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from collections import Counter

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"

LT_FILE = WEB / "Resources" / "SharedResource.lt-LT.resx"
EN_FILE = WEB / "Resources" / "SharedResource.en-US.resx"

XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


def normalize(value):
    return re.sub(r"\s+", " ", value.strip())


def read_dictionary(path):

    rows = []

    for line in path.read_text(encoding="utf-8-sig").splitlines():

        if not line.strip():
            continue

        parts = line.split("|")

        if len(parts) != 4:
            raise ValueError(f"Invalid translation row: {line}")

        key, source, lt, en = parts

        rows.append((key, source, lt, en))

    keys = [row[0] for row in rows]
    sources = [normalize(row[1]) for row in rows]

    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate translation keys")

    if len(sources) != len(set(sources)):
        raise ValueError("Duplicate source texts")

    return rows


def add_resource(tree, key, value):

    root = tree.getroot()

    node = next(
        (
            item for item in root.findall("data")
            if item.get("name") == key
        ),
        None
    )

    if node is None:

        node = ET.SubElement(
            root,
            "data",
            {"name": key, XML_SPACE: "preserve"}
        )

        ET.SubElement(node, "value")

    node.find("value").text = value


def resource_keys(tree):

    keys = [
        item.get("name")
        for item in tree.getroot().findall("data")
    ]

    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate RESX keys")

    return set(keys)


def backup(path):

    destination = path.with_name(
        path.name + "." + STAMP + ".bak"
    )

    shutil.copy2(path, destination)


PROTECTED = (
    r"@\*.*?\*@"
    r"|<!--.*?-->"
    r"|<style\b[^>]*>.*?</style>"
    r"|<script\b[^>]*>.*?</script>"
)

TEXT_PATTERN = re.compile(
    PROTECTED + r"|(?<=>)[^<>]+(?=<)",
    re.S | re.I
)

ATTRIBUTE_PATTERN = re.compile(
    PROTECTED
    + r'|(?:aria-label|title|alt|placeholder)="[^"\r\n]*"',
    re.S | re.I
)


def convert_view(content, mapping):

    counts = Counter()

    def replace_text(match):

        original = match.group(0)

        if original.startswith(("@*", "<!--", "<style", "<script")):
            return original

        normalized = normalize(original)

        if normalized not in mapping:
            return original

        key = mapping[normalized]

        leading = re.match(r"^\s*", original).group(0)
        trailing = re.search(r"\s*$", original).group(0)

        counts[key] += 1

        return leading + f'@L["{key}"]' + trailing

    result = TEXT_PATTERN.sub(replace_text, content)

    def replace_attribute(match):

        original = match.group(0)

        attr = re.fullmatch(
            r'([^=]+)="([^"]*)"',
            original
        )

        if attr is None:
            return original

        name, value = attr.groups()

        if value not in mapping:
            return original

        key = mapping[value]

        counts[key] += 1

        return f'{name}="@L["{key}"]"'

    result = ATTRIBUTE_PATTERN.sub(
        replace_attribute,
        result
    )

    return result, counts


def main():

    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: apply_localization.py MODULE DICTIONARY"
        )

    module = sys.argv[1]
    dictionary = Path(sys.argv[2]).resolve()

    if not re.fullmatch(r"[A-Za-z]+", module):
        raise ValueError("Invalid module name")

    rows = read_dictionary(dictionary)

    mapping = {
        normalize(source): key
        for key, source, lt, en in rows
    }

    lt_tree = ET.parse(LT_FILE)
    en_tree = ET.parse(EN_FILE)

    for key, source, lt, en in rows:

        add_resource(lt_tree, key, lt)
        add_resource(en_tree, key, en)

    if resource_keys(lt_tree) != resource_keys(en_tree):
        raise ValueError("LT/EN resource mismatch")

    prepared = {}
    total = Counter()

    views = sorted(
        (WEB / "Views" / module).glob("*.cshtml")
    )

    if not views:
        raise ValueError("No views found")

    print("\n=== LOCALIZATION: " + module.upper() + " ===")

    for path in views:

        original = path.read_text(encoding="utf-8-sig")

        converted, counts = convert_view(
            original,
            mapping
        )

        total.update(counts)

        if converted != original:
            prepared[path] = converted

        print(
            f"{path.name}: "
            f"{sum(counts.values())} replacements"
        )

    if not prepared:
        raise ValueError("No new replacements found")

    for path in [LT_FILE, EN_FILE, *prepared.keys()]:
        backup(path)

    ET.indent(lt_tree, space="  ")
    ET.indent(en_tree, space="  ")

    lt_tree.write(
        LT_FILE,
        encoding="utf-8",
        xml_declaration=True
    )

    en_tree.write(
        EN_FILE,
        encoding="utf-8",
        xml_declaration=True
    )

    for path, content in prepared.items():
        path.write_text(content, encoding="utf-8")

    missing = [
        key for key, source, lt, en in rows
        if key not in total
    ]

    print("\n=== SUMMARY ===")
    print("Modified views:", len(prepared))
    print("Total replacements:", sum(total.values()))
    print("Dictionary entries:", len(rows))
    print("LT resource keys:", len(resource_keys(lt_tree)))
    print("EN resource keys:", len(resource_keys(en_tree)))
    print("Unmatched entries:", len(missing))

    for key in missing[:15]:
        print("  REVIEW:", key)

    print("Backups: CREATED")
    print("Database: UNCHANGED")
    print("STATUS: APPLIED")


if __name__ == "__main__":
    main()
