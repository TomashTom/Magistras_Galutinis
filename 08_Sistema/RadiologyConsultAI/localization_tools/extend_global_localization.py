from pathlib import Path
from collections import defaultdict
from datetime import datetime
import shutil
import xml.etree.ElementTree as ET

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
TOOLS = APP / "localization_tools"

SCRIPT = TOOLS / "apply_global_localization.py"

def resources(culture):
    path = (
        WEB / "Resources" /
        f"SharedResource.{culture}.resx"
    )

    return {
        item.attrib["name"]: item.findtext("value", "")
        for item in ET.parse(path).getroot().findall("data")
    }

lt = resources("lt-LT")
en = resources("en-US")

if set(lt) != set(en):
    raise RuntimeError("Resource mismatch")

content = SCRIPT.read_text(encoding="utf-8-sig")

anchor = 'lt_tree = ET.parse(LT_FILE)'

if content.count(anchor) != 1:
    raise RuntimeError("Expected script anchor not found")

if "# EXTENDED_RESOURCE_REUSE" in content:
    raise RuntimeError("Script already extended")

extension = '''
# EXTENDED_RESOURCE_REUSE

existing_lt = ET.parse(LT_FILE)
existing_en = ET.parse(EN_FILE)

existing_en_values = {
    item.attrib["name"]: item.findtext("value", "")
    for item in existing_en.getroot().findall("data")
}

from collections import defaultdict

reusable = defaultdict(set)

for item in existing_lt.getroot().findall("data"):

    key = item.attrib["name"]
    source = normalize(item.findtext("value", ""))
    target = existing_en_values.get(key, "")

    if not source or not target:
        continue

    if source == target:
        continue

    if re.search(r"\\\\{\\\\d+\\\\}", source):
        continue

    reusable[source].add(target)

reused_count = 0

for source, targets in reusable.items():

    if len(targets) != 1:
        continue

    if source not in translations:
        translations[source] = next(iter(targets))
        reused_count += 1

print("Additional reusable translations:", reused_count)

'''

content = content.replace(
    anchor,
    extension + "\n" + anchor,
    1
)

# Include patient views in the second pass.

anchor_modules = 'MODULES = {'

if content.count(anchor_modules) != 1:
    raise RuntimeError("Module anchor not found")

content = content.replace(
    anchor_modules,
    'MODULES = {\n    "Patients",',
    1
)

# Additional terminology.

additional = {
    "Tyrimai": "Studies",
    "Tyrimas": "Study",
    "Atvejis": "Case",
    "Atvejai": "Cases",
    "Pavadinimas": "Title",
    "Aprašymas": "Description",
    "Informacija": "Information",
    "Papildoma informacija": "Additional information",
    "Bendra informacija": "General information",
    "Naujas atvejis": "New case",
    "Naujas tyrimas": "New study",
    "Sukurti atvejį": "Create case",
    "Sukurti tyrimą": "Create study",
    "Redaguoti atvejį": "Edit case",
    "Redaguoti tyrimą": "Edit study",
    "Išsaugoti pakeitimus": "Save changes",
    "Atgal į sąrašą": "Back to list",
    "Grįžti į sąrašą": "Back to list",
    "Grįžti į atvejį": "Back to case",
    "Pradėti DI analizę": "Start AI analysis",
    "Atlikti DI analizę": "Perform AI analysis",
    "Pakartoti DI analizę": "Repeat AI analysis",
    "Analizės rezultatai": "Analysis results",
    "DI analizės rezultatai": "AI analysis results",
    "DI analizės būsena": "AI analysis status",
    "DI analizė": "AI analysis",
    "Originalus vaizdas": "Original image",
    "Originali rentgenograma": "Original radiograph",
    "Padidinti": "Zoom in",
    "Sumažinti": "Zoom out",
    "Pasukti": "Rotate",
    "Atkurti": "Reset",
    "Kontrastas": "Contrast",
    "Palyginimas": "Comparison",
    "Techninė informacija": "Technical information",
    "Diagnostika": "Diagnostics",
    "Gydytojo sprendimas": "Physician decision",
    "Galutinis sprendimas": "Final decision",
    "Patvirtinta": "Approved",
    "Nepatvirtinta": "Not approved",
    "Peržiūrėta": "Reviewed",
    "Neperžiūrėta": "Not reviewed",
    "Laukiama": "Pending",
    "Atlikta": "Completed",
    "Neatlikta": "Not performed",
    "Nežinoma": "Unknown",
    "Netaikoma": "Not applicable",
    "Nenurodyta": "Not specified",
    "Nepakanka duomenų": "Insufficient data",
    "Nėra rezultatų": "No results",
    "Nėra informacijos": "No information available",
    "Pasirinkti": "Select",
    "Pasirinkite": "Select",
    "Visi": "All",
    "Visos": "All",
    "Taikyti": "Apply",
    "Išvalyti": "Clear",
    "Uždaryti": "Close",
    "Ankstesnis": "Previous",
    "Kitas": "Next",
    "Pradžia": "Home",
    "Pabaiga": "End",
    "Eksportuoti": "Export",
    "Eksportuoti CSV": "Export CSV",
    "Atsisiųsti": "Download",
    "Spausdinti": "Print",
    "Patvirtinti": "Confirm",
    "Atmesti": "Reject",
    "Pastabos": "Notes",
    "Komentaras": "Comment",
    "Komentarai": "Comments",
    "Klausimas": "Question",
    "Atsakymas": "Response",
    "Specialistas": "Specialist",
    "Autorius": "Author",
    "Sukūrimo data": "Creation date",
    "Atnaujinta": "Updated",
    "Laikas": "Time",
    "Kiekis": "Count",
    "Vidurkis": "Mean",
    "Mediana": "Median",
    "Mažiausia reikšmė": "Minimum value",
    "Didžiausia reikšmė": "Maximum value",
    "Slenkstis": "Threshold",
    "Tikimybė": "Probability",
    "Pasitikėjimas": "Confidence",
    "Įvertis": "Score",
    "Svoris": "Weight",
    "Svoriai": "Weights",
    "Klasė": "Class",
    "Klasės": "Classes",
    "Teigiami": "Positive",
    "Neigiami": "Negative",
    "Mokymas": "Training",
    "Validavimas": "Validation",
    "Mokymo duomenys": "Training data",
    "Validavimo duomenys": "Validation data",
    "Testavimo duomenys": "Test data",
    "Mokymo istorija": "Training history",
    "Hiperparametrai": "Hyperparameters",
    "Parametrai": "Parameters",
    "Konfigūracija": "Configuration",
    "Versija": "Version",
    "Modelio versija": "Model version",
    "Mokymo rezultatai": "Training results",
    "Vertinimo rezultatai": "Evaluation results",
    "Klasifikavimo rezultatai": "Classification results",
    "Aptikimo rezultatai": "Detection results",
    "Segmentavimo rezultatai": "Segmentation results",
    "Duomenų šaltinis": "Data source",
    "DUOMENŲ ŠALTINIS": "DATA SOURCE",
    "Duomenų rinkinio dydis": "Dataset size",
    "Vaizdų skaičius": "Number of images",
    "Pacientų skaičius": "Number of patients",
    "Anotacijos": "Annotations",
    "Anotacijų skaičius": "Number of annotations",
    "Kokybės kontrolė": "Quality control",
    "Nepriklausomas testavimas": "Independent testing",
    "Apribojimai": "Limitations",
    "Tyrimo metodika": "Research methodology",
    "Tyrimo tikslas": "Research aim",
    "Tyrimo uždaviniai": "Research objectives",
    "Rezultatų analizė": "Results analysis",
    "Modelių palyginimas": "Model comparison",
    "Ansamblių palyginimas": "Ensemble comparison",
    "Klasifikatorių palyginimas": "Classifier comparison",
    "Detektorių palyginimas": "Detector comparison",
    "Anatomijos segmentavimas": "Anatomical segmentation",
    "Lūžio aptikimas": "Fracture detection",
    "Lūžio lokalizacija": "Fracture localization",
    "Lūžio klasifikavimas": "Fracture classification",
    "Klaidingai teigiami": "False positives",
    "Klaidingai neigiami": "False negatives",
    "Teisingai teigiami": "True positives",
    "Teisingai neigiami": "True negatives",
    "Subalansuotas tikslumas": "Balanced accuracy",
    "Preciziškumas": "Precision",
    "Klaidų matrica": "Confusion matrix",
    "Klaidų pasiskirstymas": "Error distribution",
    "Bendras rezultatas": "Overall result",
    "Galutiniai rezultatai": "Final results",
    "Pasiūlytas metodas": "Proposed method",
    "Integruotas metodas": "Integrated method",
    "Sistemos veikimas": "System operation",
    "Sistemos testavimas": "System testing",
    "Naudojamos technologijos": "Technologies used"
}

dictionary_anchor = 'translations = {}'

if content.count(dictionary_anchor) != 1:
    raise RuntimeError("Dictionary anchor not found")

dictionary_end = (
    '    translations[normalize(lt)] = en'
)

if content.count(dictionary_end) != 1:
    raise RuntimeError("Dictionary end anchor not found")

content = content.replace(
    dictionary_end,
    dictionary_end +
    "\n\ntranslations.update(" +
    repr(additional) +
    ")\n",
    1
)

compile(content, str(SCRIPT), "exec")

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

shutil.copy2(
    SCRIPT,
    SCRIPT.with_name(
        SCRIPT.name + "." + stamp + ".bak"
    )
)

SCRIPT.write_text(content, encoding="utf-8")

print("\n=== GLOBAL LOCALIZATION EXTENSION ===")
print("Existing LT keys:", len(lt))
print("Existing EN keys:", len(en))
print("Additional dictionary entries:", len(additional))
print("Patients module: INCLUDED")
print("Script syntax: PASS")
print("Backup: CREATED")
print("STATUS: READY")
