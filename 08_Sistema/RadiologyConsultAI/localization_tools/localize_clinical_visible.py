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

TEXT = """
Gydytojo galutinė struktūrizuota išvada dar nepateikta.|The physician's final structured conclusion has not yet been provided.
Gydytojo išvada|Physician's conclusion
Gydytojo išvada →|Physician's conclusion →
⇄ Palyginti originalą ir DI greta|⇄ Compare original and AI side by side
Palyginti originalą ir DI greta|Compare original and AI side by side
DI analizė|AI analysis
Konsultacija|Consultation
Aprašas parengtas|Report prepared
Peržiūrėta gydytojo|Reviewed by physician
Patvirtinta gydytojo|Approved by physician
Pateikta į e. sveikatą|Submitted to e-health
Galutinis gydytojo klinikinis vertinimas ir dokumento pateikimo būsena.|Final clinical assessment by the physician and document submission status.
Galutinis tyrimo aprašas|Final study report
Paciento / tyrimo kodas|Patient / study ID
Modelių įverčiai ir mokslinio tyrimo metodika. Įverčiai nėra klinikinio tikslumo garantija.|Model scores and research methodology. Scores do not guarantee clinical accuracy.
Normalizuotas derinimo įvertis|Normalized fusion score
Klasifikatorių nesutarimas|Classifier disagreement
Detektorių palaikymas|Detector support
Grad-CAM Top-1 stačiakampyje|Grad-CAM Top-1 inside bounding box
Modelių suderinamumas nėra diagnostinio tikslumo garantija. Lokalizacijos rezultatas nekeičia klasifikavimo sprendimo.|Model agreement does not guarantee diagnostic accuracy. The localization result does not change the classification decision.
Anatominių zonų analizė|Anatomical zone analysis
Individualūs klasifikatoriai|Individual classifiers
Individualūs klasifikatoriai · 8 modeliai|Individual classifiers · 8 models
Detektorių ansamblio analizė|Detector ensemble analysis
Grad-CAM paaiškinamumo analizė|Grad-CAM explainability analysis
Vizualizacijų spalvų legenda|Visualization color legend
Techninė analizės informacija|Technical analysis information
Kaip teisingai skaityti DI rodiklius?|How to interpret AI metrics correctly?
Zonų įverčiai apskaičiuojami derinant detektorių, anatomijos segmentavimo ir Grad-CAM informaciją. Jie nėra klinikinės tikimybės.|Zone scores are calculated by combining detector, anatomical segmentation and Grad-CAM information. They are not clinical probabilities.
Lokalizacijos kandidatai|Localization candidates
Detektorių palaikymo dalis|Detector support proportion
Vidutinis geriausias tarpusavio IoU|Mean best pairwise IoU
YOLOv8s, YOLO11s, YOLO26s ir Faster R-CNN. Tarpusavio IoU nėra sutapimas su gydytojo anotacija.|YOLOv8s, YOLO11s, YOLO26s and Faster R-CNN. Pairwise IoU does not measure overlap with a physician's annotation.
Grįžti į atvejį|Back to case
← Grįžti į atvejį|← Back to case
Gydytojo struktūrizuota išvada|Structured physician conclusion
Lūžis|Fracture
Pasirinkite...|Select...
Taip – lūžis nustatytas|Yes – fracture identified
Ne – lūžio nenustatyta|No – no fracture identified
Taip - lūžis nustatytas|Yes - fracture identified
Ne - lūžio nenustatyta|No - no fracture identified
Proksimalinė|Proximal humerus
Diafizė|Humeral shaft
Distalinė|Distal humerus
Nenustatyta|Undetermined
Aprašą parengė|Report prepared by
Įrašykite galutinį tyrimo aprašą...|Enter the final study report...
DI pateikiama kaip pagalbinė informacija. Galutinį klinikinį sprendimą priima gydytojas.|AI is provided as supporting information. The final clinical decision is made by the physician.
Tyrimas sukurtas|Study created
Preliminarus DI sprendimas|Preliminary AI decision
Lūžio požymiai aptikti|Fracture signs detected
Lūžio požymių neaptikta|Fracture signs not detected
Lūžio požymiai neaptikti|Fracture signs not detected
Lūžio požymių klasifikavimas|Fracture classification
Detekcijos įvertis|Detection score
Kandidatės srities aptikimas|Candidate region detection
Integruotas zonos vertinimas|Integrated zone assessment
Klasifikavimo sprendimo riba|Classification decision threshold
Klasifikatorių sprendimų nesutarimas|Classifier decision disagreement
Papildoma DI analizės informacija|Additional AI analysis information
DI rezultatai yra pagalbinė informacija. Galutinė išvada formuojama gydytojui savarankiškai įvertinus rentgenogramą.|AI results are supporting information. The final conclusion is made after the physician independently evaluates the radiograph.
Pasirinkus struktūrizuotą gydytojo išvadą, sistema automatiškai palygins ją su DI rezultatu.|After selecting the structured physician conclusion, the system automatically compares it with the AI result.
Atvejis|Case
modeliai|models
"""

translations = dict(
    line.split("|", 1)
    for line in TEXT.strip().splitlines()
)

def norm(s):
    return " ".join(s.split())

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

files = sorted(
    list((WEB / "Views/Cases").glob("*.cshtml"))
    + list((WEB / "Views/FinalReports").glob("*.cshtml"))
)

backup = TOOLS / "backups" / (
    "clinical_visible_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(parents=True, exist_ok=False)

for path in files + list(paths.values()):
    target = backup / path.relative_to(WEB)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)

new_resources = 0
keys = {}
counts = Counter()
report = []
used = set()

def key_for(source):
    global new_resources

    if source in keys:
        return keys[source]

    target = translations[source]

    matches = [
        k for k, v in lt.items()
        if norm(v) == norm(source)
        and norm(en[k]) == norm(target)
    ]

    if matches:
        key = sorted(matches)[0]
    else:
        key = "Clinical.Visible." + hashlib.sha256(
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

    keys[source] = key
    return key

protected = re.compile(
    r"@\*[\s\S]*?\*@"
    r"|<!--[\s\S]*?-->"
    r"|<script\b[^>]*>[\s\S]*?</script\s*>"
    r"|<style\b[^>]*>[\s\S]*?</style\s*>"
    r"|<textarea\b[^>]*>[\s\S]*?</textarea\s*>",
    re.IGNORECASE
)

def record(path, source, kind):
    counts[kind] += 1
    used.add(source)

    report.append({
        "file": str(path.relative_to(WEB)),
        "type": kind,
        "lt": source,
        "en": translations[source]
    })

def convert(path, text):

    def process(part):

        # Static HTML text, including option labels.
        # Existing option values remain untouched.
        def html_text(match):
            raw = match.group(0)
            clean = norm(raw)

            if "@" in raw:
                return raw

            if clean not in translations:
                return raw

            leading = raw[:len(raw)-len(raw.lstrip())]
            trailing = raw[len(raw.rstrip()):]

            record(path, clean, "html")

            return (
                leading
                + '@L["' + key_for(clean) + '"]'
                + trailing
            )

        part = re.sub(
            r"(?<=>)[^<>]+(?=<)",
            html_text,
            part
        )

        # Visible attributes only.
        def attribute(match):
            name = match.group(1)
            source = norm(match.group(2))

            if source not in translations:
                return match.group(0)

            record(path, source, "attribute")

            return (
                name
                + '="@(L["'
                + key_for(source)
                + '"])"'
            )

        part = re.sub(
            r'\b(title|placeholder|alt|aria-label)'
            r'\s*=\s*"([^"<>]+)"',
            attribute,
            part
        )

        # Known clinical display values in C# expressions.
        allowed = {
            "Lūžio požymiai aptikti",
            "Lūžio požymių neaptikta",
            "Lūžio požymiai neaptikti",
            "Proksimalinė",
            "Diafizė",
            "Distalinė",
            "Nenustatyta",
            "Gydytojo galutinė struktūrizuota išvada dar nepateikta."
        }

        def conditional(match):
            source = match.group(2)

            if source not in allowed:
                return match.group(0)

            key = key_for(source)
            record(path, source, "conditional")

            return (
                match.group(1)
                + "global::RadiologyConsultAI.Web.Services."
                + "ClinicalDisplayText.Get("
                + json.dumps(key, ensure_ascii=False)
                + ", "
                + json.dumps(source, ensure_ascii=False)
                + ")"
            )

        part = re.sub(
            r'((?:=>|\?|:)\s*)"([^"\\\r\n]+)"',
            conditional,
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

    return "".join(output)

modified = []

try:

    for path in files:
        original = path.read_text(encoding="utf-8-sig")
        updated = convert(path, original)

        if updated != original:
            path.write_text(updated, encoding="utf-8")
            modified.append(path)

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

    for path in files + list(paths.values()):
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

unmatched = sorted(set(translations) - used)

(backup / "unmatched.json").write_text(
    json.dumps(unmatched, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 60)
print("CLINICAL VISIBLE LOCALIZATION")
print("=" * 60)

for path in modified:
    count = sum(
        x["file"] == str(path.relative_to(WEB))
        for x in report
    )

    print(
        str(path.relative_to(WEB)),
        ":", count
    )

print("-" * 60)
print("Modified files:", len(modified))
print("HTML replacements:", counts["html"])
print("Attribute replacements:", counts["attribute"])
print("Conditional replacements:", counts["conditional"])
print("Total replacements:", sum(counts.values()))
print("New resources:", new_resources)
print("LT resources:", len(lt))
print("EN resources:", len(en))
print("Unmatched screenshot texts:", len(unmatched))
print("Resource parity: PASS")
print("Build: PASS")
print("Database: UNCHANGED")
print("Models: UNCHANGED")
print("Backup:", backup)
print("STATUS: APPLIED")
print("-" * 60)

for text in unmatched[:15]:
    print("UNMATCHED:", text[:100])

print("=" * 60)
