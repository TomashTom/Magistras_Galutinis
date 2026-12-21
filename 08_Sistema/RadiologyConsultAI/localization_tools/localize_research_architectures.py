import json
import re
import hashlib
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
TOOLS = APP / "localization_tools"

translations = """
Tankiosios jungtys tarp sluoksnių leidžia pakartotinai naudoti anksčiau išskirtus požymius.|Dense connections between layers enable the reuse of previously extracted features.
Lūžių klasifikavimas ir Grad-CAM lokalizavimas.|Fracture classification and Grad-CAM localization.
Liekamosios jungtys palengvina gilių neuroninių tinklų optimizavimą.|Residual connections facilitate the optimization of deep neural networks.
Dvejetainė lūžių klasifikacija.|Binary fracture classification.
Efektyvi konvoliucinių blokų architektūra, optimizuota mokymo spartai ir tikslumui.|An efficient convolutional block architecture optimized for training speed and accuracy.
Modernizuota CNN architektūra, naudojanti kanalines konvoliucijas ir atnaujintą blokų struktūrą.|A modernized CNN architecture using depthwise convolutions and an updated block structure.
Hierarchinis transformerių tinklas, naudojantis paslinktų langų dėmesio mechanizmą.|A hierarchical transformer network using a shifted-window attention mechanism.
Vieno etapo objektų aptikimas, prognozuojantis objektų regionus ir pasitikėjimo įverčius.|Single-stage object detection predicting object regions and confidence scores.
Lūžio regionų aptikimas.|Fracture region detection.
Vieno etapo detektorius su atnaujinta požymių apdorojimo architektūra.|A single-stage detector with an updated feature-processing architecture.
Vieno etapo objektų aptikimo architektūra.|Single-stage object detection architecture.
Dviejų etapų detektorius: regionų kandidatų generavimas, klasifikavimas ir koordinačių tikslinimas.|A two-stage detector: region proposal generation, classification and bounding box refinement.
Objektų aptikimas papildomas individualių segmentavimo kaukių prognozavimu.|Object detection is extended with individual instance segmentation mask predictions.
Anatominių žastikaulio zonų segmentavimas.|Segmentation of anatomical humeral zones.
Išankstinis mokymas|Pretraining
Gradientų kaupimo žingsniai|Gradient accumulation steps
Maksimalus epochų skaičius|Maximum number of epochs
Ankstyvo stabdymo kantrybė|Early stopping patience
Klasifikavimo galvutės LR|Classification head learning rate
Svorių reguliavimas|Weight decay
Apšilimo epochos|Warm-up epochs
Atsitiktinumo sėkla|Random seed
VALID minimalus pasitikėjimas|Minimum validation confidence
Teigiamos klasės svoris|Positive class weight
Mišrus skaitinis tikslumas|Mixed precision
TEST vertinimo būsena|Test evaluation status
Nepavyko įkelti architektūrų katalogo.|Failed to load the architecture catalog.
Hiperparametrų duomenų nėra.|No hyperparameter data available.
Skaitinių duomenų nėra.|No numerical data available.
Architektūros|Architectures
Tyrime nagrinėjami tinklų tipai|Network types investigated in the study
Konfigūracijų įrašai|Configuration records
Unikalios konfigūracijos|Unique configurations
Įrašai su istorija|Records with training history
"""

pairs = dict(
    line.split("|", 1)
    for line in translations.strip().splitlines()
)

assert len(pairs) == 34, "Translation count mismatch"

def normalize(value):
    return " ".join(value.split())

lt_file = WEB / "Resources/SharedResource.lt-LT.resx"
en_file = WEB / "Resources/SharedResource.en-US.resx"

lt_tree = ET.parse(lt_file)
en_tree = ET.parse(en_file)

def resources(tree):
    return {
        item.attrib["name"]: item.findtext("value", "")
        for item in tree.getroot().findall("data")
    }

lt = resources(lt_tree)
en = resources(en_tree)

assert set(lt) == set(en), "Initial resource parity failed"

source = WEB / "wwwroot/js/research-architectures.js"
source_text = source.read_text(encoding="utf-8-sig")

missing = [s for s in pairs if s not in source_text]

if missing:
    raise RuntimeError(
        "Source validation failed:\n" + "\n".join(missing)
    )

backup = TOOLS / "backups" / (
    "research_architectures_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(parents=True, exist_ok=False)

for path in (lt_file, en_file):
    shutil.copy2(path, backup / path.name)

added = 0
reused = 0
resolved = {}

def add(tree, key, value):
    element = ET.SubElement(
        tree.getroot(),
        "data",
        {
            "name": key,
            "{http://www.w3.org/XML/1998/namespace}space":
                "preserve"
        }
    )
    ET.SubElement(element, "value").text = value

for source_value, english in pairs.items():
    matches = [
        key for key, value in lt.items()
        if normalize(value) == normalize(source_value)
        and normalize(en[key]) == normalize(english)
    ]

    if matches:
        resolved[source_value] = matches[0]
        reused += 1
        continue

    key = "Research.Architecture." + hashlib.sha256(
        source_value.encode("utf-8")
    ).hexdigest()[:16]

    if key in lt:
        raise RuntimeError("Resource key collision: " + key)

    add(lt_tree, key, source_value)
    add(en_tree, key, english)

    lt[key] = source_value
    en[key] = english
    resolved[source_value] = key
    added += 1

assert set(lt) == set(en)

try:
    ET.indent(lt_tree, space="  ")
    ET.indent(en_tree, space="  ")

    lt_tree.write(
        lt_file, encoding="utf-8", xml_declaration=True
    )
    en_tree.write(
        en_file, encoding="utf-8", xml_declaration=True
    )

    assert set(resources(ET.parse(lt_file))) == \
           set(resources(ET.parse(en_file)))

except Exception:
    for path in (lt_file, en_file):
        shutil.copy2(backup / path.name, path)
    raise

(TOOLS / "architecture_translations_resolved.json").write_text(
    json.dumps(resolved, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 60)
print("ARCHITECTURE LOCALIZATION")
print("=" * 60)
print("Candidates:", len(pairs))
print("Source validation: PASS")
print("New resources:", added)
print("Reused resources:", reused)
print("LT resources:", len(lt))
print("EN resources:", len(en))
print("Resource parity: PASS")
print("JavaScript source: UNCHANGED")
print("Backup:", backup)
print("=" * 60)
