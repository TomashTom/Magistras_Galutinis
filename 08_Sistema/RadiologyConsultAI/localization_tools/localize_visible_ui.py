import hashlib
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
TOOLS = APP / "localization_tools"

TEXT = """
Duomenų inžinerija|Data engineering
02 / Duomenų inžinerija|02 / Data engineering
Nuo originalių duomenų iki mokymo rinkinių|From original data to training datasets
Prieš mokant modelius būtina atrinkti tinkamus vaizdus, patikrinti jų kilmę, paruošti anotacijas ir kontroliuoti duomenų persidengimą.|Before training models, suitable images must be selected, their provenance verified, annotations prepared, and data overlap controlled.
Duomenų šaltinis|Data source
Bendra originalių šaltinių apimtis|Total volume of original data sources
Įskaitant kitų anatominių sričių vaizdus, netinkamus kandidatus ir galimus dublius.|Including images of other anatomical regions, unsuitable candidates and potential duplicates.
Duomenų paruošimo procesas|Data preparation process
Skirstymas|Dataset splitting
04 / DI metodika|04 / AI methodology
Keturi vienas kitą papildantys DI komponentai|Four complementary AI components
Kiekvienas komponentas sprendžia skirtingą uždavinį. Jų rezultatai nėra tapatūs ir negali būti interpretuojami kaip vienas bendras tikimybės įvertis.|Each component addresses a different task. Their outputs are not equivalent and cannot be interpreted as a single probability score.
Klasifikavimas|Classification
Aštuoni klasifikatoriai nepriklausomai įvertina tą pačią rentgenogramą. Jų išvestys sujungiamos į vieną svertinį klasifikavimo įvertį.|Eight classifiers separately evaluate the same radiograph. Their outputs are combined into a weighted classification score.
svoris|weight
MIX_B · Svertinis prognozių vidurkis|MIX_B · Weighted average of predictions
Detekcija|Detection
Kurioje vaizdo srityje gali būti lūžis?|In which image region might the fracture be located?
Keturi detektoriai pateikia kandidatinės lūžio srities ribojančius stačiakampius. Derinimo algoritmas vertina jų persidengimą, įverčius, modelių palaikymą ir anatomiją.|Four detectors produce candidate fracture bounding boxes. The fusion algorithm evaluates their overlap, scores, model support and anatomical information.
Kandidatiniai regionai|Candidate regions
Techniniai derinimo parametrai|Technical fusion parameters
Detektoriaus kandidatas nėra savarankiškas galutinio lūžio diagnozavimo sprendimas.|A detection candidate is not an independent final fracture diagnosis.
Segmentavimas|Segmentation
Kur yra žastikaulio anatominės dalys?|Where are the anatomical regions of the humerus?
Trys anatomijos segmentavimo modeliai pateikia žastikaulio zonų kaukes. Jų rezultatai derinami naudojant MIX_E metodą.|Three anatomical segmentation models produce humeral zone masks. Their outputs are combined using the MIX_E method.
MIX_E · Anatominių kaukių derinimas|MIX_E · Anatomical mask fusion
Paaiškinamasis DI|Explainable AI
Kurios vaizdo sritys aktyvuoja modelį?|Which image regions activate the model?
Grad-CAM naudoja neuroninio tinklo aktyvacijas ir gradientus, kad išskirtų su nagrinėjama klase susijusias vaizdo sritis.|Grad-CAM uses neural network activations and gradients to highlight image regions associated with the target class.
Pradinis vaizdas|Original image
Aktyvacijos papildymas|Activation enhancement
Aktyvacijos intensyvumas|Activation intensity
Mažas|Low
Didelis|High
Scheminis aktyvacijos žemėlapis. Spalva nerodo klinikinės lūžio tikimybės.|Schematic activation map. The colour does not represent clinical fracture probability.
Grad-CAM parodo modelio aktyvacijos sritis, tačiau savaime neįrodo lūžio buvimo ar tikslios jo vietos.|Grad-CAM highlights model activation regions but does not independently establish fracture presence or its precise location.
Detektoriai ir Grad-CAM nekeičia galutinio klasifikatorių ansamblio sprendimo dėl lūžio. Naudojamas fiksuotas 0,56 klasifikavimo slenkstis.|Detectors and Grad-CAM do not change the final fracture decision of the classifier ensemble. A fixed classification threshold of 0.56 is used.
Kaip nustatoma anatominė zona?|How is the anatomical zone determined?
Regiono persidengimas|Region overlap
Proksimalinė|Proximal
Diafizė|Humeral shaft
Distalinė|Distal
Zonos įvertis nėra kliniškai kalibruota lūžio vietos tikimybė.|The zone score is not a clinically calibrated probability of fracture location.
06 / Eksperimentinis vertinimas|06 / Experimental evaluation
Kaip vertinamas metodo veikimas?|How is method performance evaluated?
Pagrindiniai vertinimo rodikliai|Main evaluation metrics
TEST1016 yra jungtinė vertinimo imtis, o ne papildomas nepriklausomas eksperimentas. Visų rinkinių nepriklausomumas nėra visiškai patvirtintas.|TEST1016 is a combined evaluation cohort, not an additional independent experiment. Complete independence of all datasets has not been established.
Peržiūrėti visas metrikas ir modelių palyginimus|View all metrics and model comparisons
Peržiūrėti visas metrikas ir modelių palyginimus →|View all metrics and model comparisons →
07 / Programinė sistema|07 / Software system
Programinė sistema leidžia pritaikyti sukurtą metodą rentgenogramų analizei, peržiūrėti DI rezultatus ir dokumentuoti gydytojo sprendimą.|The software system applies the developed method to radiograph analysis, displays AI results and documents the physician's decision.
Visi tyrimų atvejai|All study cases
Grįžti į tyrimų atvejus|Back to study cases
← Grįžti į tyrimų atvejus|← Back to study cases
DI analizė atlikta|AI analysis completed
Atvejis|Case
Pakartoti DI analizę|Repeat AI analysis
DI analizė|AI analysis
Konsultacija|Consultation
Aprašas parengtas|Report prepared
Peržiūrėta gydytojo|Reviewed by physician
Patvirtinta gydytojo|Approved by physician
Pateikta į e. sveikatą|Submitted to e-health
Originalas|Original
Galutinis DI|Final AI result
Diagnostinis vaizdas|Diagnostic image
Originali rentgenograma|Original radiograph
Klinikinė peržiūra|Clinical review
DI žymėjimus tikrinkite originalioje rentgenogramoje.|Verify AI annotations against the original radiograph.
Padidinti|Enlarge
DI sprendimo santrauka|AI decision summary
Integruotas DI vertinimas · reikalinga gydytojo peržiūra|Integrated AI assessment · physician review required
Lūžio požymiai aptikti|Fracture signs detected
Lūžio požymiai neaptikti|Fracture signs not detected
DI rezultatų nepakanka|Insufficient AI results
Mokslinio tyrimo prototipas. Klinikinė validacija neatlikta. DI rezultatai nėra savarankiška diagnozė. Galutinį sprendimą priima gydytojas.|Research prototype. Clinical validation has not been completed. AI results do not constitute an independent diagnosis. The final decision is made by the physician.
Analizė atlikta|Analysis completed
DI ir gydytojo sprendimas|AI and physician decision
Gydytojo galutinė struktūrizuota išvada dar nepateikta.|The physician's final structured conclusion has not yet been provided.
Palyginti originalą ir DI greta|Compare original and AI side by side
Palyginti slankikliu|Compare using slider
Originalus gydytojo įkeltas tyrimo vaizdas.|Original study image uploaded by the physician.
"""

def norm(s):
    return " ".join(s.split())

paths = {
    lang: WEB / "Resources" / f"SharedResource.{lang}.resx"
    for lang in ("lt-LT", "en-US")
}

trees = {lang: ET.parse(path) for lang, path in paths.items()}

def read(tree):
    return {
        x.attrib["name"]: x.findtext("value", "")
        for x in tree.getroot().findall("data")
    }

lt = read(trees["lt-LT"])
en = read(trees["en-US"])

assert set(lt) == set(en)

backup = TOOLS / "backups" / (
    "visible_ui_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(parents=True)

for path in paths.values():
    shutil.copy2(path, backup / path.name)

added = 0
reused = 0
conflicts = []

for line in TEXT.strip().splitlines():
    source, target = line.split("|", 1)

    existing = [
        k for k, v in lt.items()
        if norm(v) == norm(source)
    ]

    if existing:
        if len({norm(en[k]) for k in existing}) > 1:
            conflicts.append(source)
        else:
            reused += 1
        continue

    key = "VisibleUI." + hashlib.sha256(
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
    added += 1

try:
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

except Exception:
    for path in paths.values():
        shutil.copy2(backup / path.name, path)
    raise

print("=" * 55)
print("VISIBLE UI LOCALIZATION")
print("=" * 55)
print("New resources:", added)
print("Existing resources:", reused)
print("Ambiguous translations:", len(conflicts))
print("LT resources:", len(lt))
print("EN resources:", len(en))
print("Resource parity: PASS")
print("Backup:", backup)
print("STATUS: APPLIED")
