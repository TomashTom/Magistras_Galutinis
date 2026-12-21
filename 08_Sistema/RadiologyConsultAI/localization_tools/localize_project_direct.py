import re
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
from collections import defaultdict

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

MARKER = "RC_PROJECT_DIRECT_LOCALIZATION_V1"

if MARKER in source:
    print("Already applied. No changes.")
    raise SystemExit(0)

# Only visible text inside HTML elements.
# Do not replace JavaScript identifiers or logic keys.

pattern = re.compile(r"(?<=>)([^<>{}$`]+)(?=<)")

changes = []

def replace_html(match):
    raw = match.group(1)
    clean = norm(raw)

    if not clean:
        return raw

    target = dictionary.get(clean)

    if not target:
        return raw

    if any(c in raw for c in ("\\", "@")):
        return raw

    leading = raw[:len(raw) - len(raw.lstrip())]
    trailing = raw[len(raw.rstrip()):]

    changes.append({
        "lt": clean,
        "en": target
    })

    return (
        leading
        + "${rcProjectText("
        + json.dumps(clean, ensure_ascii=True)
        + ")}"
        + trailing
    )

# Process simple template literals only.
# Complex templates containing nested backticks
# are deliberately excluded.

template_pattern = re.compile(
    r"`(?:\\.|[^`\\])*`",
    re.DOTALL
)

def replace_template(match):
    value = match.group(0)

    if "<" not in value or ">" not in value:
        return value

    if "${" in value:
        return value

    return pattern.sub(replace_html, value)

updated = template_pattern.sub(replace_template, source)

# Localize weight labels inside template literals.
weight_pattern = re.compile(
    r"(\$\{[^{}\n]+\}\s+)(svoris)(?=\s*<)"
)

weight_count = 0

def replace_weight(match):
    global weight_count
    weight_count += 1
    return (
        match.group(1)
        + '${rcProjectText("svoris")}'
    )

updated = weight_pattern.sub(replace_weight, updated)

helper = (
    "\n/* " + MARKER + " */\n"
    "const rcProjectText = (() => {\n"
    "  const dictionary = "
    + json.dumps(dictionary, ensure_ascii=True)
    + ";\n"
    "  return value => {\n"
    "    const english = "
    "document.documentElement.lang"
    ".toLowerCase().startsWith('en');\n"
    "    return english ? "
    "(dictionary[value] ?? value) : value;\n"
    "  };\n"
    "})();\n\n"
)

if not changes and not weight_count:
    print("No safe replacements found.")
    print("Source file: UNCHANGED")
    raise SystemExit(0)

node = shutil.which("node")

if not node:
    print("Node.js is unavailable.")
    print("JavaScript syntax cannot be verified.")
    print("Source file: UNCHANGED")
    raise SystemExit(0)

backup = TOOLS / "backups" / (
    "project_direct_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(parents=True, exist_ok=False)
shutil.copy2(FILE, backup / FILE.name)

candidate = backup / "project-v6.candidate.js"
candidate.write_text(helper + updated, encoding="utf-8")

import subprocess

result = subprocess.run(
    [node, "--check", str(candidate)],
    capture_output=True,
    text=True
)

if result.returncode != 0:
    print(result.stderr[-2000:])
    print("Syntax check: FAILED")
    print("Source file: UNCHANGED")
    raise SystemExit(1)

try:
    FILE.write_text(helper + updated, encoding="utf-8")

    (backup / "changes.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

except Exception:
    shutil.copy2(backup / FILE.name, FILE)
    raise

print("=" * 60)
print("PROJECT DIRECT LOCALIZATION")
print("=" * 60)
print("Available translations:", len(dictionary))
print("HTML text replacements:", len(changes))
print("Dynamic weight replacements:", weight_count)
print("JavaScript syntax: PASS")
print("Research data: UNCHANGED")
print("Models: UNCHANGED")
print("Database: UNCHANGED")
print("Backup:", backup)
print("STATUS: APPLIED")
print("=" * 60)
