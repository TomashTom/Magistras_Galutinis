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

FILES = [
    WEB / "Views/Cases/Details.cshtml",
    WEB / "Views/Cases/_FusionV6Summary.cshtml"
]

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

groups = defaultdict(list)

for key, value in lt.items():
    if norm(value) != norm(en[key]):
        groups[norm(value)].append(key)

dictionary = {
    source: sorted(keys)[0]
    for source, keys in groups.items()
    if len({norm(en[k]) for k in keys}) == 1
}

# Explicitly allowed display strings.
# Internal statuses, identifiers and machine values
# must remain unchanged.

allowed = {
    "DI analize atlikta",
    "DI analize",
    "Luzio pozymiai aptikti",
    "Luzio pozymiai neaptikti",
    "DI rezultatu nepakanka",
    "Analize atlikta",
    "Perziureta gydytojo",
    "Patvirtinta gydytojo",
    "Aprasas parengtas",
    "Pateikta i e. sveikata",
    "Gydytojo galutine strukturizuota isvada dar nepateikta.",
    "Integruotas DI vertinimas",
    "Neatlikta",
    "Nenustatyta",
    "Netaikoma",
    "Nera duomenu"
}

import unicodedata

def fold(s):
    return "".join(
        c for c in unicodedata.normalize("NFD", norm(s))
        if unicodedata.category(c) != "Mn"
    ).casefold()

allowed = {fold(x) for x in allowed}

protected = re.compile(
    r"@\*[\s\S]*?\*@"
    r"|<!--[\s\S]*?-->"
    r"|<script\b[^>]*>[\s\S]*?</script\s*>"
    r"|<style\b[^>]*>[\s\S]*?</style\s*>",
    re.IGNORECASE
)

# Match simple string assignments to explicitly
# display-oriented C# variables.

assignment = re.compile(
    r'(?P<prefix>\b(?:var|string)\s+'
    r'(?P<name>\w*(?:Text|Label|Title|Message|Description))'
    r'\s*=\s*)'
    r'(?P<literal>"(?P<value>[^"\\\r\n]+)")'
    r'(?P<suffix>\s*;)',
    re.IGNORECASE
)

changes = []
report = []

def convert(source, filename):

    def replace_assignment(match):
        value = match.group("value")
        key = dictionary.get(norm(value))

        if not key or fold(value) not in allowed:
            return match.group(0)

        report.append({
            "file": filename,
            "variable": match.group("name"),
            "lt": value,
            "en": en[key],
            "key": key
        })

        return (
            match.group("prefix")
            + 'L["' + key + '"].Value'
            + match.group("suffix")
        )

    def process(part):
        return assignment.sub(replace_assignment, part)

    output = []
    pos = 0

    for match in protected.finditer(source):
        output.append(process(source[pos:match.start()]))
        output.append(match.group(0))
        pos = match.end()

    output.append(process(source[pos:]))

    return "".join(output)

for path in FILES:
    original = path.read_text(encoding="utf-8-sig")
    updated = convert(original, path.name)

    if updated != original:
        changes.append((path, updated))

backup = TOOLS / "backups" / (
    "clinical_dynamic_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(parents=True, exist_ok=False)

for path, _ in changes:
    shutil.copy2(path, backup / path.name)

try:
    for path, updated in changes:
        path.write_text(updated, encoding="utf-8")

    if changes:
        result = subprocess.run(
            [
                r"C:\Program Files\dotnet\dotnet.exe",
                "build",
                str(WEB / "RadiologyConsultAI.Web.csproj"),
                "/p:CustomAfterMicrosoftCommonTargets=",
                "/p:CustomBeforeMicrosoftCommonTargets=",
                "--verbosity", "quiet",
                "--nologo"
            ],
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
            print(log[-3000:])
            raise RuntimeError("BUILD FAILED")

except Exception:
    for path, _ in changes:
        shutil.copy2(backup / path.name, path)

    print("ROLLBACK: COMPLETED")
    raise

(backup / "changes.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 60)
print("CLINICAL DYNAMIC LOCALIZATION")
print("=" * 60)
print("Available translations:", len(dictionary))
print("Modified files:", len(changes))
print("Applied replacements:", len(report))

for row in report[:20]:
    print(row["variable"], "->", row["en"])

print("Build:", "PASS" if changes else "NOT REQUIRED")
print("Models: UNCHANGED")
print("Database: UNCHANGED")
print("Backup:", backup)
print("STATUS:", "APPLIED" if changes else "NO SAFE MATCHES")
print("=" * 60)
