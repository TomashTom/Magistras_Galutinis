import re
import shutil
import subprocess
import unicodedata
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from collections import Counter

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
TOOLS = APP / "localization_tools"

LT = WEB / "Resources" / "SharedResource.lt-LT.resx"
EN = WEB / "Resources" / "SharedResource.en-US.resx"

HELPER = (
    "global::RadiologyConsultAI.Web.Services."
    "ClinicalDisplayText.Get"
)

def normalize(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())

def folded(text):
    text = unicodedata.normalize("NFD", normalize(text))
    text = "".join(
        c for c in text
        if unicodedata.category(c) != "Mn"
    )
    return text.replace("\u2013", "-").replace("\u2014", "-")

translations = {}

for line in (
    TOOLS / "controller_translations.txt"
).read_text(encoding="utf-8-sig").splitlines():

    if not line.strip():
        continue

    key, lt, en = line.split("|", 2)

    translations[folded(lt)] = (
        "Controller." + key,
        lt,
        en
    )

lt_tree = ET.parse(LT)
en_tree = ET.parse(EN)

def resources(tree):
    return {
        item.attrib["name"]: item.findtext("value", "")
        for item in tree.getroot().findall("data")
    }

lt_values = resources(lt_tree)
en_values = resources(en_tree)

if set(lt_values) != set(en_values):
    raise RuntimeError("Resource mismatch")

initial_keys = len(lt_values)

def add_resource(key, lt, en):

    if key in lt_values:

        if lt_values[key] != lt or en_values[key] != en:
            raise RuntimeError("Resource conflict: " + key)

        return

    for tree, value in (
        (lt_tree, lt),
        (en_tree, en)
    ):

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

    lt_values[key] = lt
    en_values[key] = en

def quote(value):
    return (
        '"' +
        value.replace("\\", "\\\\").replace('"', '\\"') +
        '"'
    )

counts = Counter()
unmatched = set()
changes = {}

# Match plain C# string literals and concatenated strings.
literal = r'"[^"\\\r\n]*"'
expression = literal + r'(?:\s*\+\s*' + literal + r')*'

string_pattern = re.compile(
    r'\$"[^"\\\r\n]*"|'
    + expression
)

# Limit processing to the four reviewed controllers.
allowed = {
    "AIAnalysisController.cs",
    "CasesController.cs",
    "CasesController.Management.cs",
    "FinalReportsController.cs"
}

statement_pattern = re.compile(
    r'TempData\s*\[\s*"[^"]+"\s*\]\s*=\s*'
    r'(?P<temp>[^;]+);'
    r'|'
    r'ModelState\.AddModelError\s*\('
    r'\s*nameof\([^)]*\)\s*,'
    r'\s*(?P<validation>[^;]+?)\s*\)\s*;',
    re.DOTALL
)

comment_pattern = re.compile(
    r'^[ \t]*//[^\r\n]*|/\*[\s\S]*?\*/',
    re.MULTILINE
)

for path in sorted((WEB / "Controllers").glob("*.cs")):

    if path.name not in allowed:
        continue

    original = path.read_bytes().decode("utf-8-sig")

    def replace_string(match):

        raw = match.group()

        if raw.startswith('$"'):

            source = raw[2:-1]

            parameters = re.findall(
                r'\{([^{}]+)\}',
                source
            )

            if parameters not in (
                ["id"],
                ["ex.Message"]
            ):
                unmatched.add(source)
                return raw

            template = re.sub(
                r'\{[^{}]+\}',
                "{0}",
                source
            )

        else:

            parameters = []

            source = "".join(
                re.findall(r'"([^"]*)"', raw)
            )

            template = source

        entry = translations.get(folded(template))

        if entry is None:
            unmatched.add(template)
            return raw

        key, _, english = entry

        # Preserve the exact Lithuanian source wording.
        add_resource(key, template, english)

        call = (
            HELPER + "(" +
            quote(key) + ", " +
            quote(template) + ")"
        )

        if parameters:

            call = (
                "string.Format(" +
                "System.Globalization.CultureInfo.CurrentCulture, "
                + call + ", " +
                parameters[0] + ")"
            )

        counts[path.name] += 1

        return call

    def replace_statement(match):

        group = (
            "temp"
            if match.group("temp") is not None
            else "validation"
        )

        value = match.group(group)

        if (
            "ClinicalDisplayText.Get" in value
            or "Localizer[" in value
        ):
            return match.group()

        start = match.start(group) - match.start()
        end = match.end(group) - match.start()

        updated = string_pattern.sub(
            replace_string,
            value
        )

        return (
            match.group()[:start] +
            updated +
            match.group()[end:]
        )

    # Keep commented historical code unchanged.
    parts = []
    position = 0

    for comment in comment_pattern.finditer(original):

        parts.append(
            statement_pattern.sub(
                replace_statement,
                original[position:comment.start()]
            )
        )

        parts.append(comment.group())
        position = comment.end()

    parts.append(
        statement_pattern.sub(
            replace_statement,
            original[position:]
        )
    )

    updated = "".join(parts)

    if updated != original:
        changes[path] = updated

# Localize the exact language validation response.
language = WEB / "Controllers" / "LanguageController.cs"

original = language.read_bytes().decode("utf-8-sig")

old = 'return BadRequest("Unsupported culture.");'

key = "Controller.Language.Unsupported"
lt = "Nepalaikoma kalba."
en = "Unsupported culture."

new = (
    "return BadRequest(" +
    HELPER + "(" +
    quote(key) + ", " +
    quote(lt) + "));"
)

if original.count(old) == 1:

    add_resource(key, lt, en)

    changes[language] = original.replace(old, new)

    counts[language.name] += 1

if unmatched:

    print("=== UNMATCHED EXPRESSIONS ===")

    for value in sorted(unmatched)[:15]:
        print(value)

    print("STATUS: STOPPED - SOURCE CODE UNCHANGED")
    raise SystemExit(1)

if not changes:

    print("STATUS: NO CHANGES")
    raise SystemExit(0)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup = (
    TOOLS / "backups" /
    f"controller_full_{stamp}"
)

targets = set(changes) | {LT, EN}

for path in targets:

    destination = backup / path.relative_to(APP)
    destination.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(path, destination)

try:

    for path, content in changes.items():
        path.write_bytes(content.encode("utf-8"))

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

    dotnet = Path(r"C:\Program Files\dotnet\dotnet.exe")

    result = subprocess.run(
        [
            str(dotnet),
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

    if result.returncode != 0:

        print(result.stdout[-5000:])
        print(result.stderr[-2000:])

        raise RuntimeError("BUILD FAILED")

except Exception:

    for path in targets:

        shutil.copy2(
            backup / path.relative_to(APP),
            path
        )

    print("ROLLBACK: COMPLETED")
    raise

print("\n=== CONTROLLER LOCALIZATION ===")

for name, count in sorted(counts.items()):
    print(f"{name}: {count} replacements")

print("\n=== SUMMARY ===")
print("Modified controllers:", len(changes))
print("Localized expressions:", sum(counts.values()))
print("New resource keys:", len(lt_values) - initial_keys)
print("LT keys:", len(lt_values))
print("EN keys:", len(en_values))
print("Resource parity: PASS")
print("BUILD: PASS")
print("Database: UNCHANGED")
print("Backups:", backup)
print("STATUS: APPLIED")
