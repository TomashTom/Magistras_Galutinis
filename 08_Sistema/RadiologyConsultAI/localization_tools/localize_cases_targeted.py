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
CASES = WEB / "Views/Cases"

FILES = [
    "Details.cshtml",
    "_FusionV6Summary.cshtml",
    "_CaseAuditTimeline.cshtml",
    "Index.cshtml",
    "Edit.cshtml",
    "Create.cshtml"
]

TEXT = """
Galutinis DI rezultatas|Final AI result
Originali rentgenograma|Original radiograph
Sujungta lūžio lokalizacija ir preliminari anatominė zona.|Combined fracture localization and preliminary anatomical region.
Originalus gydytojo įkeltas tyrimo vaizdas.|Original study image uploaded by the physician.
Pakartoti DI analizę|Repeat AI analysis
Vykdyti DI analizę|Perform AI analysis
Detektorių ansamblio lokalizacija|Detector ensemble localization
Faster R-CNN lokalizacija|Faster R-CNN localization
Integruota DI vizualizacija|Integrated AI visualization
Detektorių ansamblio pažymėta sritis|Region marked by the detector ensemble
Faster R-CNN pažymėta sritis|Region marked by Faster R-CNN
Lūžio požymiai aptikti|Fracture signs detected
Lūžio požymių neaptikta|Fracture signs not detected
Rezultatas nežinomas|Unknown result
Tikėtina lūžio vieta aptikta|Potential fracture location detected
Lūžio vietos neaptikta|Fracture location not detected
⚠ Modelių sprendimai nesutampa|⚠ Model decisions disagree
✓ Modelių sprendimai sutampa|✓ Model decisions agree
Lūžis nustatytas|Fracture identified
Lūžio nenustatyta|No fracture identified
✓ DI ir gydytojo išvada sutampa|✓ AI and physician conclusions agree
⚠ DI ir gydytojo išvada nesutampa|⚠ AI and physician conclusions disagree
Konsultantas nenurodytas|Consultant not specified
✓ Užbaigta|✓ Completed
Laukiama atsakymo|Awaiting response
Peržiūrėti / redaguoti|View / edit
Atsakyti kaip konsultantas|Respond as consultant
Atidaryti galutinį aprašą|Open final report
Rengti galutinį aprašą|Prepare final report
Nenurodyta|Not specified
Proksimalinė|Proximal humerus
Diafizė|Humeral shaft
Distalinė|Distal humerus
Nenustatyta|Undetermined
Rezultatas nenustatytas|Result undetermined
Netaikoma|Not applicable
Taip|Yes
Ne|No
taip|yes
ne|no
įvykis|event
įvykiai|events
Nepriskirti tyrimai|Unassigned studies
Visi tyrimų atvejai|All study cases
Atvejis #{0}|Case #{0}
Redaguoti atvejį #{0}|Edit case #{0}
✕ Uždaryti slankiklį|✕ Close slider
◧ Palyginti slankikliu|◧ Compare using slider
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
    "cases_targeted_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(parents=True, exist_ok=False)

for path in paths.values():
    shutil.copy2(path, backup / path.name)

for name in FILES:
    path = CASES / name
    assert path.is_file(), f"Missing file: {name}"
    shutil.copy2(path, backup / name)

keys = {}
new_resources = 0

def key_for(source):
    global new_resources

    if source in keys:
        return keys[source]

    target = translations[source]

    matches = [
        k for k, value in lt.items()
        if value == source and en[k] == target
    ]

    if matches:
        key = sorted(matches)[0]
    else:
        key = "Cases.Targeted." + hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()[:16]

        assert key not in lt

        for lang, value in (
            ("lt-LT", source),
            ("en-US", target)
        ):
            element = ET.SubElement(
                trees[lang].getroot(),
                "data",
                {
                    "name": key,
                    "{http://www.w3.org/XML/1998/namespace}space":
                        "preserve"
                }
            )

            ET.SubElement(element, "value").text = value

        lt[key] = source
        en[key] = target
        new_resources += 1

    keys[source] = key
    return key

protected = re.compile(
    r"@\*[\s\S]*?\*@"
    r"|<!--[\s\S]*?-->"
    r"|<script\b[^>]*>[\s\S]*?</script\s*>"
    r"|<style\b[^>]*>[\s\S]*?</style\s*>",
    re.IGNORECASE
)

report = []
counts = Counter()

def record(name, source):
    counts[name] += 1
    report.append({
        "file": name,
        "lt": source,
        "en": translations[source]
    })

def expression(source, static=False):
    key = key_for(source)

    if static:
        return (
            "global::RadiologyConsultAI.Web.Services."
            "ClinicalDisplayText.Get("
            + json.dumps(key, ensure_ascii=False)
            + ", "
            + json.dumps(source, ensure_ascii=False)
            + ")"
        )

    return 'L["' + key + '"].Value'

def convert(name, text):

    def process(part):

        # Exact page title expressions.
        title_map = {
            '$"Atvejis #{Model.Id}"': "Atvejis #{0}",
            '$"Redaguoti atvejį #{Model.Id}"':
                "Redaguoti atvejį #{0}"
        }

        for old, source in title_map.items():
            anchor = 'ViewData["Title"] = ' + old + ';'

            if anchor in part:
                key = key_for(source)

                new = (
                    'ViewData["Title"] = L["'
                    + key
                    + '", Model.Id].Value;'
                )

                part = part.replace(anchor, new)
                record(name, source)

        # Static ZoneName helper: preserve zone identifiers.
        if name == "_FusionV6Summary.cshtml":

            zone_pattern = re.compile(
                r'(private static string ZoneName'
                r'\(string\? zone\)[\s\S]*?};)'
            )

            def zone_helper(match):
                block = match.group(0)

                for source in (
                    "Proksimalinė",
                    "Diafizė",
                    "Distalinė",
                    "Nenustatyta"
                ):
                    old = '=> "' + source + '"'

                    if old in block:
                        block = block.replace(
                            old,
                            "=> " + expression(
                                source, static=True
                            )
                        )
                        record(name, source)

                return block

            part = zone_pattern.sub(zone_helper, part)

        # Only known display strings on the result side
        # of conditional and switch expressions.
        pattern = re.compile(
            r'(?P<prefix>(?:=>|\?|:)\s*)'
            r'"(?P<value>[^"\\\r\n]+)"'
        )

        def replace_display(match):
            source = match.group("value")

            if source not in translations:
                return match.group(0)

            record(name, source)

            return (
                match.group("prefix")
                + expression(source)
            )

        part = pattern.sub(replace_display, part)

        # Exact static HTML text nodes.
        def replace_html(match):
            raw = match.group(0)
            source = raw.strip()

            if source not in translations:
                return raw

            leading = raw[:len(raw)-len(raw.lstrip())]
            trailing = raw[len(raw.rstrip()):]

            record(name, source)

            return (
                leading
                + '@L["' + key_for(source) + '"]'
                + trailing
            )

        part = re.sub(
            r"(?<=>)[^<>]+(?=<)",
            replace_html,
            part
        )

        return part

    output = []
    pos = 0

    for match in protected.finditer(text):
        output.append(process(text[pos:match.start()]))
        output.append(match.group(0))
        pos = match.end()

    output.append(process(text[pos:]))

    updated = "".join(output)

    # Exact JavaScript slider text assignment.
    if name == "Details.cshtml":

        old = (
            'v3SplitToggle.textContent = open ? '
            '"✕ Uždaryti slankiklį" : '
            '"◧ Palyginti slankikliu";'
        )

        if old in updated:

            def js_text(source):
                key = key_for(source)

                return (
                    '@(Html.Raw(System.Text.Json.'
                    'JsonSerializer.Serialize(L["'
                    + key + '"].Value)))'
                )

            new = (
                "v3SplitToggle.textContent = open ? "
                + js_text("✕ Uždaryti slankiklį")
                + " : "
                + js_text("◧ Palyginti slankikliu")
                + ";"
            )

            updated = updated.replace(old, new)

            record(name, "✕ Uždaryti slankiklį")
            record(name, "◧ Palyginti slankikliu")

    return updated

changed = []

try:

    for name in FILES:
        path = CASES / name

        original = path.read_text(
            encoding="utf-8-sig"
        )

        updated = convert(name, original)

        if updated != original:
            path.write_text(
                updated, encoding="utf-8"
            )
            changed.append(name)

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
        print(log[-3500:])
        raise RuntimeError("BUILD FAILED")

except Exception:

    for name in FILES:
        shutil.copy2(
            backup / name,
            CASES / name
        )

    for path in paths.values():
        shutil.copy2(
            backup / path.name,
            path
        )

    print("ROLLBACK: COMPLETED")
    raise

(backup / "changes.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 60)
print("TARGETED CASES LOCALIZATION")
print("=" * 60)

for name in FILES:
    print(f"{name}: {counts[name]} replacements")

print("-" * 60)
print("Modified files:", len(changed))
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
