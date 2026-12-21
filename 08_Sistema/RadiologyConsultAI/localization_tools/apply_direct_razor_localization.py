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

def norm(s):
    return " ".join(s.split())

def read_resources(lang):
    path = WEB / "Resources" / f"SharedResource.{lang}.resx"
    return {
        x.attrib["name"]: x.findtext("value", "")
        for x in ET.parse(path).getroot().findall("data")
    }

lt = read_resources("lt-LT")
en = read_resources("en-US")

assert set(lt) == set(en)

groups = defaultdict(list)

for key, value in lt.items():
    if not value.strip() or not en[key].strip():
        continue

    if norm(value) == norm(en[key]):
        continue

    groups[norm(value)].append(key)

dictionary = {}
ambiguous = 0

for source, keys in groups.items():
    targets = {norm(en[key]) for key in keys}

    if len(targets) != 1:
        ambiguous += 1
        continue

    dictionary[source] = sorted(keys)[0]

protected = re.compile(
    r"@\*[\s\S]*?\*@"
    r"|<!--[\s\S]*?-->"
    r"|<script\b[^>]*>[\s\S]*?</script\s*>"
    r"|<style\b[^>]*>[\s\S]*?</style\s*>"
    r"|<select\b[^>]*>[\s\S]*?</select\s*>"
    r"|<textarea\b[^>]*>[\s\S]*?</textarea\s*>"
    r"|<code\b[^>]*>[\s\S]*?</code\s*>"
    r"|<pre\b[^>]*>[\s\S]*?</pre\s*>",
    re.IGNORECASE
)

text_pattern = re.compile(r"(?<=>)[^<>]+(?=<)")

attribute_pattern = re.compile(
    r'(?P<name>\b(?:title|placeholder|alt|aria-label))'
    r'\s*=\s*"(?P<value>[^"<>]+)"'
)

def convert(source):
    counters = Counter()

    def replace_text(match):
        raw = match.group(0)
        clean = norm(raw)

        if not clean or "@" in raw:
            return raw

        key = dictionary.get(clean)

        if not key:
            return raw

        leading = raw[:len(raw) - len(raw.lstrip())]
        trailing = raw[len(raw.rstrip()):]

        counters["text"] += 1

        return leading + '@L["' + key + '"]' + trailing

    def replace_attribute(match):
        value = match.group("value")

        if "@" in value:
            return match.group(0)

        key = dictionary.get(norm(value))

        if not key:
            return match.group(0)

        counters["attribute"] += 1

        return (
            match.group("name")
            + '="@(L["'
            + key
            + '"])"'
        )

    def process(part):
        part = text_pattern.sub(replace_text, part)
        return attribute_pattern.sub(replace_attribute, part)

    output = []
    position = 0

    for match in protected.finditer(source):
        output.append(process(source[position:match.start()]))
        output.append(match.group(0))
        position = match.end()

    output.append(process(source[position:]))

    return "".join(output), counters

changes = []
totals = Counter()

for path in sorted((WEB / "Views").rglob("*.cshtml")):

    name = path.name.lower()

    if any(x in name for x in (
        "backup", "_old", ".bak", "index_v1"
    )):
        continue

    original = path.read_text(encoding="utf-8-sig")
    updated, counts = convert(original)

    if original == updated:
        continue

    changes.append((path, updated, counts))
    totals.update(counts)

backup = TOOLS / "backups" / (
    "direct_razor_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(parents=True, exist_ok=False)

for path, _, _ in changes:
    target = backup / path.relative_to(WEB)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)

try:
    for path, updated, _ in changes:
        path.write_text(updated, encoding="utf-8")

    if changes:
        command = [
            r"C:\Program Files\dotnet\dotnet.exe",
            "build",
            str(WEB / "RadiologyConsultAI.Web.csproj"),
            "/p:CustomAfterMicrosoftCommonTargets=",
            "/p:CustomBeforeMicrosoftCommonTargets=",
            "--verbosity", "quiet",
            "--nologo"
        ]

        result = subprocess.run(
            command,
            cwd=APP,
            capture_output=True,
            text=True,
            errors="replace"
        )

        log = result.stdout + "\n" + result.stderr

        (backup / "build.log").write_text(
            log, encoding="utf-8"
        )

        if result.returncode != 0:
            print(log[-3500:])
            raise RuntimeError("BUILD FAILED")

except Exception:
    for path, _, _ in changes:
        shutil.copy2(
            backup / path.relative_to(WEB),
            path
        )

    print("ROLLBACK: COMPLETED")
    raise

modules = Counter()

for path, _, counts in changes:
    relative = path.relative_to(WEB / "Views")
    modules[relative.parts[0]] += sum(counts.values())

report = [
    {
        "file": str(path.relative_to(WEB)),
        "replacements": dict(counts)
    }
    for path, _, counts in changes
]

(backup / "changes.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("=" * 60)
print("DIRECT RAZOR LOCALIZATION")
print("=" * 60)
print("Available translations:", len(dictionary))
print("Ambiguous texts skipped:", ambiguous)
print("Modified Razor files:", len(changes))
print("-" * 60)

for module, count in sorted(modules.items()):
    print(f"{module}: {count} replacements")

print("-" * 60)
print("Text replacements:", totals["text"])
print("Attribute replacements:", totals["attribute"])
print("Total replacements:", sum(totals.values()))
print("Resource parity: PASS")
print("Build:", "PASS" if changes else "NOT REQUIRED")
print("Models: UNCHANGED")
print("Database: UNCHANGED")
print("Backup:", backup)
print("STATUS: APPLIED")
print("=" * 60)
