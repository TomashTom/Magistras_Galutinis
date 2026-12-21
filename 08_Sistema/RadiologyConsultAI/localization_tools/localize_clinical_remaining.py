import re
import json
import shutil
import hashlib
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
from collections import Counter

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
TOOLS = APP / "localization_tools"

FILES = [
    WEB / "Views/Cases/Details.cshtml",
    WEB / "Views/FinalReports/Edit.cshtml"
]

TEXT = """
Atvejis|Case
DI analizė|AI analysis
Konsultacija|Consultation
Aprašas parengtas|Report prepared
Peržiūrėta gydytojo|Reviewed by physician
Patvirtinta gydytojo|Approved by physician
Pateikta į e. sveikatą|Submitted to e-health
Galutinis tyrimo aprašas dar neparengtas.|The final study report has not yet been prepared.
Gydytojo išvada →|Physician's conclusion →
⇄ Palyginti originalą ir DI greta|⇄ Compare original and AI side by side
✓ DI ir gydytojo išvada sutampa|✓ AI and physician conclusions agree
⚠ DI ir gydytojo išvada nesutampa|⚠ AI and physician conclusions disagree
Įrašykite galutinį tyrimo aprašą...|Enter the final study report...
✓ Abu DI modeliai pateikė sutampančius sprendimus|✓ Both AI models produced matching decisions
"""

translations = dict(
    line.split("|", 1)
    for line in TEXT.strip().splitlines()
)

paths = {
    lang: WEB / "Resources" / f"SharedResource.{lang}.resx"
    for lang in ("lt-LT", "en-US")
}

trees = {
    lang: ET.parse(path)
    for lang, path in paths.items()
}

def read(tree):
    return {
        x.attrib["name"]: x.findtext("value", "")
        for x in tree.getroot().findall("data")
    }

lt = read(trees["lt-LT"])
en = read(trees["en-US"])

assert set(lt) == set(en)

backup = TOOLS / "backups" / (
    "clinical_remaining_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(parents=True, exist_ok=False)

for path in FILES + list(paths.values()):
    target = backup / path.relative_to(WEB)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)

new_resources = 0
counts = Counter()
report = []

def key_for(source):
    global new_resources

    target = translations[source]

    matches = [
        k for k, value in lt.items()
        if value == source and en[k] == target
    ]

    if matches:
        return sorted(matches)[0]

    key = "Clinical.Remaining." + hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()[:16]

    assert key not in lt

    for lang, value in (
        ("lt-LT", source),
        ("en-US", target)
    ):
        node = ET.SubElement(
            trees[lang].getroot(),
            "data",
            {
                "name": key,
                "{http://www.w3.org/XML/1998/namespace}space":
                    "preserve"
            }
        )

        ET.SubElement(node, "value").text = value

    lt[key] = source
    en[key] = target
    new_resources += 1

    return key

def razor(source):
    return '@L["' + key_for(source) + '"]'

def csharp(source):
    return 'L["' + key_for(source) + '"].Value'

def javascript(source):
    return (
        '@(Html.Raw(System.Text.Json.JsonSerializer.Serialize('
        + csharp(source)
        + ')))'
    )

def record(path, source, count):
    if count:
        counts[str(path.relative_to(WEB))] += count
        report.append({
            "file": str(path.relative_to(WEB)),
            "source": source,
            "count": count
        })

def convert(path, text):

    # Protect comments, CSS and JavaScript during
    # Razor markup replacements.
    protected = re.compile(
        r"@\*[\s\S]*?\*@"
        r"|<!--[\s\S]*?-->"
        r"|<style\b[^>]*>[\s\S]*?</style\s*>"
        r"|<script\b[^>]*>[\s\S]*?</script\s*>",
        re.IGNORECASE
    )

    def process(part):

        labels = [
            "DI analizė",
            "Konsultacija",
            "Aprašas parengtas",
            "Peržiūrėta gydytojo",
            "Patvirtinta gydytojo",
            "Pateikta į e. sveikatą",
            "Galutinis tyrimo aprašas dar neparengtas."
        ]

        # Standalone labels, including status symbols.
        for source in labels:

            pattern = re.compile(
                r"(?m)^([ \t]*(?:[✓○●]\s*)?)"
                + re.escape(source)
                + r"([ \t]*\r?)$"
            )

            part, n = pattern.subn(
                lambda m: (
                    m.group(1)
                    + razor(source)
                    + m.group(2)
                ),
                part
            )

            record(path, source, n)

        # Dynamic case and consultation numbers.
        for source, suffix in (
            ("Atvejis", " #@Model.Id"),
            ("Konsultacija", " #@consultation.Id")
        ):
            old = source + suffix

            if old in part:
                n = part.count(old)

                part = part.replace(
                    old,
                    razor(source) + suffix
                )

                record(path, source, n)

        # Report placeholder.
        source = "Įrašykite galutinį tyrimo aprašą..."
        old = 'placeholder="' + source + '"'

        if old in part:
            n = part.count(old)

            part = part.replace(
                old,
                'placeholder="@(' + csharp(source) + ')"'
            )

            record(path, source, n)

        # Physician and AI comparison messages.
        for source in (
            "✓ DI ir gydytojo išvada sutampa",
            "⚠ DI ir gydytojo išvada nesutampa"
        ):
            pattern = re.compile(
                r'([?:]\s*)"' + re.escape(source) + '"'
            )

            part, n = pattern.subn(
                lambda m: m.group(1) + csharp(source),
                part
            )

            record(path, source, n)

        # Existing legacy agreement heading.
        source = "✓ Abu DI modeliai pateikė sutampančius sprendimus"
        old = "<strong>" + source + "</strong>"

        if old in part:
            n = part.count(old)

            part = part.replace(
                old,
                "<strong>" + razor(source) + "</strong>"
            )

            record(path, source, n)

        return part

    output = []
    pos = 0

    for match in protected.finditer(text):
        output.append(process(text[pos:match.start()]))
        output.append(match.group(0))
        pos = match.end()

    output.append(process(text[pos:]))

    updated = "".join(output)

    # Exact JavaScript display assignments.
    if path.name == "Details.cshtml":

        source = "Gydytojo išvada →"
        old = "action.textContent='" + source + "';"

        if old in updated:
            n = updated.count(old)

            updated = updated.replace(
                old,
                "action.textContent="
                + javascript(source)
                + ";"
            )

            record(path, source, n)

        source = "⇄ Palyginti originalą ir DI greta"
        old = ': "' + source + '";'

        if old in updated:
            n = updated.count(old)

            updated = updated.replace(
                old,
                ": " + javascript(source) + ";"
            )

            record(path, source, n)

    return updated

try:

    for path in FILES:
        original = path.read_text(encoding="utf-8-sig")
        updated = convert(path, original)

        if original != updated:
            path.write_text(updated, encoding="utf-8")

    for lang, tree in trees.items():
        ET.indent(tree, space="  ")

        tree.write(
            paths[lang],
            encoding="utf-8",
            xml_declaration=True
        )

    assert set(read(ET.parse(paths["lt-LT"]))) == set(
        read(ET.parse(paths["en-US"]))
    )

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

    for path in FILES + list(paths.values()):
        shutil.copy2(
            backup / path.relative_to(WEB),
            path
        )

    print("ROLLBACK: COMPLETED")
    raise

(backup / "changes.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 60)
print("REMAINING CLINICAL LOCALIZATION")
print("=" * 60)

for name, count in counts.items():
    print(name, ":", count)

print("-" * 60)
print("Total replacements:", sum(counts.values()))
print("New resources:", new_resources)
print("LT resources:", len(lt))
print("EN resources:", len(en))
print("Resource parity: PASS")
print("Build: PASS")
print("Database: UNCHANGED")
print("Models: UNCHANGED")
print("Backup:", backup)
print("STATUS: APPLIED")
print("=" * 60)
