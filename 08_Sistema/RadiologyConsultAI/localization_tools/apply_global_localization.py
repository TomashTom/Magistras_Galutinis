from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib
import re
import shutil
import xml.etree.ElementTree as ET

APP = Path(__file__).resolve().parents[1]
WEB = APP / "RadiologyConsultAI.Web"
VIEWS = WEB / "Views"

LT_FILE = WEB / "Resources" / "SharedResource.lt-LT.resx"
EN_FILE = WEB / "Resources" / "SharedResource.en-US.resx"

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

BACKUP = (
    APP / "localization_tools" /
    "backups" / f"global_{STAMP}"
)

DICTIONARY = """
Tipas|Type
Tyrimo atvejis|Study case
Sukurta šiandien|Created today
Sukurta|Created
Naujas tyrimo atvejis|New study case
Tyrimų atvejų dar nėra|No study cases yet
Įkelkite pirmą rentgenogramą ir sukurkite tyrimo atvejį.|Upload the first radiograph and create a study case.
Sukurti pirmą atvejį|Create the first case
Radiologinių tyrimų peržiūra, DI analizė, konsultacijos ir galutiniai gydytojų sprendimai.|Review radiological studies, AI analyses, consultations and final physician decisions.
Atvejo informacija|Case information
Tyrimo informacija|Study information
Tyrimo pavadinimas|Study title
Tyrimo tipas|Study type
Atvejo pavadinimas|Case title
Atvejo aprašymas|Case description
Klinikinė informacija|Clinical information
Pirminė gydytojo nuomonė|Initial physician assessment
Rentgenogramos peržiūra|Radiograph preview
Tyrimo vaizdas|Study image
Pasirinkite rentgenogramą|Select a radiograph
Rentgenograma|Radiograph
Konsultacijos|Consultations
Nauja konsultacija|New consultation
+ Nauja konsultacija|+ New consultation
Konsultacijų dar nėra.|No consultations yet.
Sukurti konsultaciją|Create consultation
Konsultacijos klausimas|Consultation question
Konsultacijos informacija|Consultation information
Specialisto vertinimas|Specialist assessment
Atsakyti į konsultaciją|Respond to consultation
Siųsti konsultaciją →|Send consultation →
Išsaugoti atsakymą →|Save response →
Galutinis tyrimo aprašas|Final study report
Galutinis gydytojo aprašas|Final physician report
Gydytojo išvada|Physician conclusion
Gydytojo išvada dėl lūžio|Physician fracture assessment
Dokumento patvirtinimas|Document approval
Patvirtinti galutinį aprašą|Approve final report
Pažymėti kaip peržiūrėtą|Mark as reviewed
Atsisiųsti PDF|Download PDF
↓ Atsisiųsti PDF|↓ Download PDF
Pateikti į e. sveikatą|Submit to e-health
Demonstracinė integracijos imitacija.|Demonstration of integration only.
Demonstracinė integracijos imitacija|Demonstration of integration only
Tyrimo dokumentas|Study document
Laukiama gydytojo patvirtinimo|Awaiting physician approval
DI analizė neatlikta.|AI analysis has not been performed.
DI analizė dar neatlikta.|AI analysis has not yet been performed.
Integruota DI analizė|Integrated AI analysis
Integruota DI išvada|Integrated AI conclusion
Anatominė zona|Anatomical zone
Anatomija|Anatomy
Ryškumas|Brightness
DI žymėjimas|AI annotation
Anatomijos segmentavimas|Anatomical segmentation
DI techninė analizė|Technical AI analysis
Klasifikavimo įvertis|Classification score
Lokalizacijos įvertis|Localization score
Anatominės zonos įvertis|Anatomical zone score
Preliminari anatominė zona|Preliminary anatomical zone
Preliminari lūžio vieta|Preliminary fracture location
Klinikinė validacija|Clinical validation
Analizės trukmė|Analysis duration
Atvejo istorija|Case history
Įvykių registras|Event log
Įvykių nerasta|No events found
Šaltinis|Source
Įvykis|Event
Detalės|Details
Atvejo ID|Case ID
DI vs gydytojas|AI vs physician
DI modelių statistika|AI model statistics
Eksperimentiniai tyrimo rezultatai|Experimental study results
Visos analizės|All analyses
Atliktos analizės|Completed analyses
Vidutinė analizės trukmė|Mean analysis duration
DI sprendimų pasiskirstymas|Distribution of AI decisions
Klasifikatorių ansamblis|Classifier ensemble
Lokalizacija ir paaiškinamumas|Localization and explainability
Sistemos architektūra|System architecture
Analizių istorija|Analysis history
Trukmė|Duration
Apžvalga|Overview
Duomenų rinkiniai|Datasets
Duomenų šaltiniai|Data sources
Metodai ir ansambliai|Methods and ensembles
Metodų palyginimas|Method comparison
Klaidų analizė|Error analysis
Tyrimo apribojimai|Study limitations
Tyrimo apžvalga|Study overview
Įkeliami tyrimo rezultatai...|Loading study results...
Apie darbą|About the thesis
Duomenų inžinerija|Data engineering
Tyrimo evoliucija|Study evolution
Vertinimas|Evaluation
Programinė sistema|Software system
Mokslinis indėlis|Scientific contribution
Klinikinė validacija neatlikta.|Clinical validation has not been performed.
Mokslinio tyrimo prototipas.|Research prototype.
Modelių papildomumas|Model complementarity
Pagrindiniai tyrimo uždaviniai|Main research objectives
Vaizdo etiketė|Image label
Ribojantis stačiakampis|Bounding box
Anatominė kaukė|Anatomical mask
Metodų pasirinkimas|Method selection
Galutinis vertinimas|Final evaluation
Vaizdo įkėlimas|Image upload
Išvada|Conclusion
Patvirtinimas ir PDF|Approval and PDF
Atlikti tyrimai|Completed experiments
Rezultatų kompromisai|Performance trade-offs
Visi tyrimų atvejai|All study cases
Pacientas|Patient
DI rezultatas|AI result
Būsena|Status
Veiksmai|Actions
Atidaryti|Open
Zona|Zone
DI analizė atlikta|AI analysis completed
Paieška|Search
Filtruoti|Filter
Visos būsenos|All statuses
Visi pacientai|All patients
Visi atvejai|All cases
Redaguoti|Edit
Šalinti|Delete
Išsaugoti|Save
Atšaukti|Cancel
Grįžti|Back
Nėra duomenų|No data available
Reikšmė|Value
Neskaičiuojama|Not calculated
Nenustatyta|Undetermined
Diafizė|Humeral shaft
Proksimalinė|Proximal
Distalinė|Distal
Tikslumas|Accuracy
Jautrumas|Sensitivity
Specifiškumas|Specificity
Modelių nesutarimas|Model disagreement
Lūžio požymiai aptikti|Fracture signs detected
Lūžio požymių neaptikta|No fracture signs detected
DI rezultatų nepakanka|Insufficient AI results
Neatlikta|Not performed
Data|Date
Gydytojas|Physician
Rezultatas|Result
Metodas|Method
Modelis|Model
Modeliai|Models
Klasifikavimas|Classification
Lokalizacija|Localization
Segmentavimas|Segmentation
Paaiškinamumas|Explainability
Testavimas|Testing
Architektūra|Architecture
Išvados|Conclusions
"""

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


translations = {}

for line in DICTIONARY.strip().splitlines():
    lt, en = line.split("|", 1)
    translations[normalize(lt)] = en

translations.update({'Tyrimai': 'Studies', 'Tyrimas': 'Study', 'Atvejis': 'Case', 'Atvejai': 'Cases', 'Pavadinimas': 'Title', 'Aprašymas': 'Description', 'Informacija': 'Information', 'Papildoma informacija': 'Additional information', 'Bendra informacija': 'General information', 'Naujas atvejis': 'New case', 'Naujas tyrimas': 'New study', 'Sukurti atvejį': 'Create case', 'Sukurti tyrimą': 'Create study', 'Redaguoti atvejį': 'Edit case', 'Redaguoti tyrimą': 'Edit study', 'Išsaugoti pakeitimus': 'Save changes', 'Atgal į sąrašą': 'Back to list', 'Grįžti į sąrašą': 'Back to list', 'Grįžti į atvejį': 'Back to case', 'Pradėti DI analizę': 'Start AI analysis', 'Atlikti DI analizę': 'Perform AI analysis', 'Pakartoti DI analizę': 'Repeat AI analysis', 'Analizės rezultatai': 'Analysis results', 'DI analizės rezultatai': 'AI analysis results', 'DI analizės būsena': 'AI analysis status', 'DI analizė': 'AI analysis', 'Originalus vaizdas': 'Original image', 'Originali rentgenograma': 'Original radiograph', 'Padidinti': 'Zoom in', 'Sumažinti': 'Zoom out', 'Pasukti': 'Rotate', 'Atkurti': 'Reset', 'Kontrastas': 'Contrast', 'Palyginimas': 'Comparison', 'Techninė informacija': 'Technical information', 'Diagnostika': 'Diagnostics', 'Gydytojo sprendimas': 'Physician decision', 'Galutinis sprendimas': 'Final decision', 'Patvirtinta': 'Approved', 'Nepatvirtinta': 'Not approved', 'Peržiūrėta': 'Reviewed', 'Neperžiūrėta': 'Not reviewed', 'Laukiama': 'Pending', 'Atlikta': 'Completed', 'Neatlikta': 'Not performed', 'Nežinoma': 'Unknown', 'Netaikoma': 'Not applicable', 'Nenurodyta': 'Not specified', 'Nepakanka duomenų': 'Insufficient data', 'Nėra rezultatų': 'No results', 'Nėra informacijos': 'No information available', 'Pasirinkti': 'Select', 'Pasirinkite': 'Select', 'Visi': 'All', 'Visos': 'All', 'Taikyti': 'Apply', 'Išvalyti': 'Clear', 'Uždaryti': 'Close', 'Ankstesnis': 'Previous', 'Kitas': 'Next', 'Pradžia': 'Home', 'Pabaiga': 'End', 'Eksportuoti': 'Export', 'Eksportuoti CSV': 'Export CSV', 'Atsisiųsti': 'Download', 'Spausdinti': 'Print', 'Patvirtinti': 'Confirm', 'Atmesti': 'Reject', 'Pastabos': 'Notes', 'Komentaras': 'Comment', 'Komentarai': 'Comments', 'Klausimas': 'Question', 'Atsakymas': 'Response', 'Specialistas': 'Specialist', 'Autorius': 'Author', 'Sukūrimo data': 'Creation date', 'Atnaujinta': 'Updated', 'Laikas': 'Time', 'Kiekis': 'Count', 'Vidurkis': 'Mean', 'Mediana': 'Median', 'Mažiausia reikšmė': 'Minimum value', 'Didžiausia reikšmė': 'Maximum value', 'Slenkstis': 'Threshold', 'Tikimybė': 'Probability', 'Pasitikėjimas': 'Confidence', 'Įvertis': 'Score', 'Svoris': 'Weight', 'Svoriai': 'Weights', 'Klasė': 'Class', 'Klasės': 'Classes', 'Teigiami': 'Positive', 'Neigiami': 'Negative', 'Mokymas': 'Training', 'Validavimas': 'Validation', 'Mokymo duomenys': 'Training data', 'Validavimo duomenys': 'Validation data', 'Testavimo duomenys': 'Test data', 'Mokymo istorija': 'Training history', 'Hiperparametrai': 'Hyperparameters', 'Parametrai': 'Parameters', 'Konfigūracija': 'Configuration', 'Versija': 'Version', 'Modelio versija': 'Model version', 'Mokymo rezultatai': 'Training results', 'Vertinimo rezultatai': 'Evaluation results', 'Klasifikavimo rezultatai': 'Classification results', 'Aptikimo rezultatai': 'Detection results', 'Segmentavimo rezultatai': 'Segmentation results', 'Duomenų šaltinis': 'Data source', 'DUOMENŲ ŠALTINIS': 'DATA SOURCE', 'Duomenų rinkinio dydis': 'Dataset size', 'Vaizdų skaičius': 'Number of images', 'Pacientų skaičius': 'Number of patients', 'Anotacijos': 'Annotations', 'Anotacijų skaičius': 'Number of annotations', 'Kokybės kontrolė': 'Quality control', 'Nepriklausomas testavimas': 'Independent testing', 'Apribojimai': 'Limitations', 'Tyrimo metodika': 'Research methodology', 'Tyrimo tikslas': 'Research aim', 'Tyrimo uždaviniai': 'Research objectives', 'Rezultatų analizė': 'Results analysis', 'Modelių palyginimas': 'Model comparison', 'Ansamblių palyginimas': 'Ensemble comparison', 'Klasifikatorių palyginimas': 'Classifier comparison', 'Detektorių palyginimas': 'Detector comparison', 'Anatomijos segmentavimas': 'Anatomical segmentation', 'Lūžio aptikimas': 'Fracture detection', 'Lūžio lokalizacija': 'Fracture localization', 'Lūžio klasifikavimas': 'Fracture classification', 'Klaidingai teigiami': 'False positives', 'Klaidingai neigiami': 'False negatives', 'Teisingai teigiami': 'True positives', 'Teisingai neigiami': 'True negatives', 'Subalansuotas tikslumas': 'Balanced accuracy', 'Preciziškumas': 'Precision', 'Klaidų matrica': 'Confusion matrix', 'Klaidų pasiskirstymas': 'Error distribution', 'Bendras rezultatas': 'Overall result', 'Galutiniai rezultatai': 'Final results', 'Pasiūlytas metodas': 'Proposed method', 'Integruotas metodas': 'Integrated method', 'Sistemos veikimas': 'System operation', 'Sistemos testavimas': 'System testing', 'Naudojamos technologijos': 'Technologies used'})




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

    if re.search(r"\\{\\d+\\}", source):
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


# ADDITIONAL_UI_TRANSLATIONS_V1
translations.update({'Grįžti į tyrimų atvejus': 'Back to study cases', 'Įkelkite rentgenogramą, įveskite atvejo informaciją ir pirminį vertinimą.': 'Upload a radiograph, enter case information and an initial assessment.', 'Pasirinkite vaizdą prieš kurdami tyrimo atvejį': 'Select an image before creating a study case', 'Palaikomi PNG, JPG ir JPEG failai.': 'PNG, JPG and JPEG files are supported.', 'Pasirinktas vaizdas bus parodytas čia prieš išsaugant atvejį.': 'The selected image will be displayed here before saving the case.', 'Atvejo identifikacija': 'Case identification', 'Pagrindiniai tyrimo duomenys': 'Basic study information', 'Pasirinkite pacientą pagal unikalų kodą': 'Select a patient by unique code', 'Paciento kodas nepriklauso nuo rentgenogramos failo pavadinimo.': 'The patient code is independent of the radiograph filename.', 'Sukurti naują pacientą': 'Create a new patient', '+ Sukurti naują pacientą': '+ Create a new patient', 'Pavadinimas': 'Title', 'Pvz. Dešiniojo žastikaulio rentgenograma': 'E.g. Right humerus radiograph', 'Tyrimo tipas': 'Study type', 'Rentgenograma': 'Radiograph', 'Trumpas papildomas kontekstas apie tyrimą': 'Brief additional clinical context', 'Atvejo aprašymas': 'Case description', 'Pvz. Skausmas po traumos, riboti judesiai...': 'E.g. Pain after trauma, restricted movement...', 'Sukūrus atvejį galėsite vykdyti DI analizę ir konsultuotis su kitais specialistais.': 'After creating the case, you can perform AI analysis and consult other specialists.', 'Sukurti atvejį': 'Create case', 'Sukurti atvejį →': 'Create case →', 'Visi tyrimų atvejai': 'All study cases', 'Nepriskirti tyrimai': 'Unassigned studies', 'Ieškoti pagal paciento kodą, tyrimą, DI rezultatą ar būseną...': 'Search by patient code, study, AI result or status...', 'Atvejis': 'Case', 'Zona': 'Zone', 'Tyrimų atvejų': 'Study cases', 'DI ir gydytojo palyginimų': 'AI and physician comparisons', 'DI ir gydytojo sutapimas': 'AI and physician agreement', 'Pagal pasirinktus filtrus': 'Based on selected filters', 'Atvejai su abiem išvadomis': 'Cases with both conclusions', 'Patvirtinta gydytojo': 'Approved by physician', 'Diagnostiniai rodikliai': 'Diagnostic metrics', 'Gydytojo struktūruota galutinė išvada naudojama kaip palyginimo referencija.': "The physician's structured final conclusion is used as the reference for comparison.", 'Neskaičiuojama': 'Not calculable', 'DI ir gydytojo išvadų sutapimas': 'Agreement between AI and physician conclusions', 'Bendras integruotos DI išvados ir gydytojo galutinio vertinimo palyginimas.': "Overall comparison of the integrated AI conclusion and the physician's final assessment.", 'Sutapo': 'Agreed', 'Nesutapo': 'Disagreed', 'DI lūžio klasifikacija palyginta su gydytojo galutine išvada.': "AI fracture classification compared with the physician's final conclusion.", 'Gydytojas: lūžis': 'Physician: fracture', 'Gydytojas: nėra': 'Physician: no fracture', 'DI: lūžis': 'AI: fracture', 'DI: nėra': 'AI: no fracture', 'Sistemos stebėsena': 'System monitoring', 'Audito istorija': 'Audit history', 'Sistemos veiksmų ir tyrimų įvykių registras': 'Log of system actions and study events', 'Įvykių': 'Events', 'įvykių': 'events', 'Ieškoti paciento, įvykio ar autoriaus...': 'Search for a patient, event or author...', 'Visi šaltiniai': 'All sources', '10 įrašų': '10 records', '25 įrašai': '25 records', '50 įrašų': '50 records', 'Data ir laikas': 'Date and time', 'Atliko': 'Performed by', 'Peržiūrėti': 'View', 'Gydytojas': 'Physician', 'DI': 'AI', 'Galutinis aprašas pateiktas į e. sveikatą': 'Final report submitted to e-health', 'Galutinis aprašas patvirtintas gydytojo': 'Final report approved by physician', 'Galutinis aprašas peržiūrėtas gydytojo': 'Final report reviewed by physician', 'Galutinis tyrimo aprašas išsaugotas': 'Final study report saved', 'DI analizė atlikta – lūžio požymiai aptikti.': 'AI analysis completed – fracture signs detected.', 'DI analizė atlikta – integruoto rezultato nustatyti nepavyko.': 'AI analysis completed – integrated result could not be determined.', 'Integruotos dirbtinio intelekto sistemos analizių, komponentų ir našumo stebėsena.': 'Monitoring analyses, components and performance of the integrated artificial intelligence system.', 'CSV eksportas': 'Export CSV', 'Naujausia analizė kiekvienam atvejui': 'Latest analysis per case', 'Tik užbaigtos Full Fusion V6 analizės': 'Completed Full Fusion V6 analyses only', 'Pasirinktoje imtyje': 'In the selected sample', 'Lūžio požymiai neaptikti': 'Fracture signs not detected', 'Lokalizacija prieinama': 'Localization available', 'Mediana': 'Median', 'Galutiniai klasifikatorių ansamblio sprendimai': 'Final classifier ensemble decisions', 'Vidutinis lūžio tikimybės įvertis': 'Mean fracture probability score', 'Sprendimo slenkstis': 'Decision threshold', 'Modelių suderinamumas': 'Model agreement', 'Klasifikatorių sprendimų stabilumo rodikliai': 'Classifier decision stability metrics', 'Vieningi klasifikatorių sprendimai': 'Unanimous classifier decisions', 'Analizės su nesutarimais': 'Analyses with disagreements', 'Vidutinis nesutarimo įvertis': 'Mean disagreement score', 'Sprendimai arti slenksčio (±0,05)': 'Decisions near the threshold (±0.05)', 'Individualių modelių vidutiniai lūžio tikimybės įverčiai': 'Mean fracture probability scores of individual models', 'Detektorių, Grad-CAM ir anatomijos komponentai': 'Detector, Grad-CAM and anatomy components', 'Vidutinis detektorių palaikymas': 'Mean detector support', 'Vidutinis detektorių IoU suderinamumas': 'Mean detector IoU agreement', 'Grad-CAM energija detektoriaus srityje': 'Grad-CAM energy within the detector region', 'Grad-CAM prieinamumas': 'Grad-CAM availability', 'Anatomijos segmentavimo prieinamumas': 'Anatomical segmentation availability', 'Anatominės lūžių zonos': 'Anatomical fracture zones', 'Tik analizės, kuriose DI aptiko lūžio požymius': 'Only analyses in which AI detected fracture signs', 'Užfiksuota Full Fusion V6 konfigūracija': 'Frozen Full Fusion V6 configuration', 'Proksimalinė dalis': 'Proximal humerus', 'Distalinė dalis': 'Distal humerus', 'Diafizė': 'Humeral shaft', 'Nenustatyta': 'Undetermined', 'Nėra duomenų': 'No data', 'Žastikaulio lūžių klasifikavimas rentgenogramose taikant neuroninių tinklų metodus': 'Classification of humeral fractures in radiographs using neural network methods', 'Nuo rentgenogramos analizės iki integruoto dirbtinio intelekto sprendimo, padedančio gydytojui įvertinti galimą žastikaulio lūžį ir jo anatominę vietą.': 'From radiograph analysis to an integrated AI solution supporting physicians in assessing potential humeral fractures and their anatomical location.', 'Susipažinti su metodika': 'Explore the methodology', 'DI architektūrų': 'AI architectures', 'Metodų variantai': 'Method variants', 'Projekto turinys': 'Project contents', 'DI metodika': 'AI methodology', 'Tyrimo pagrindas': 'Research background', 'Apie magistrinį darbą': "About the master's thesis", 'Vien nustatyti, ar rentgenogramoje yra lūžis, nepakanka. Svarbu įvertinti ir tai, kurioje žastikaulio dalyje jis yra bei kokiais vaizdo požymiais grindžiamas DI sprendimas.': 'Detecting a fracture in a radiograph alone is insufficient. It is also important to determine its anatomical location and the image features supporting the AI decision.', 'Problema': 'Problem', 'Tikslas': 'Objective', 'Sprendimas': 'Solution', 'Patikimas lūžių vertinimas': 'Reliable fracture assessment', 'Integruotas DI metodas': 'Integrated AI method', 'Lūžių išvaizda, rentgenogramos projekcija, vaizdo kokybė ir anatominiai skirtumai apsunkina automatinę analizę.': 'Fracture appearance, radiographic projection, image quality and anatomical differences complicate automated analysis.', 'Sukurti ir eksperimentiškai įvertinti žastikaulio lūžių klasifikavimo, lokalizavimo ir anatominės zonos nustatymo metodą.': 'Develop and experimentally evaluate a method for humeral fracture classification, localization and anatomical zone identification.', 'Sujungti skirtingų DI komponentų informaciją ir pateikti gydytojui suprantamą analizės rezultatą.': 'Combine information from different AI components and present an interpretable analysis result to the physician.', 'Išanalizuoti mokslinėje literatūroje taikomus metodus.': 'Analyze methods described in the scientific literature.', 'Paruošti duomenų rinkinius ir anotacijas.': 'Prepare datasets and annotations.', 'Ištirti individualius neuroninių tinklų modelius.': 'Investigate individual neural network models.', 'Ištirti modelių ir jų prognozių derinimo metodus.': 'Investigate methods for combining models and their predictions.', 'Sukurti integruotą lūžių vertinimo algoritmą.': 'Develop an integrated fracture assessment algorithm.', 'Eksperimentiškai įvertinti jo rezultatus ir apribojimus.': 'Experimentally evaluate its results and limitations.', 'Integruoti metodą į programinės sistemos prototipą.': 'Integrate the method into a software system prototype.', 'Surinkimas': 'Collection', 'Originalūs šaltiniai': 'Original sources', 'Atranka': 'Selection', 'Vaizdų tinkamumas': 'Image eligibility', 'Anotavimas': 'Annotation', 'Etiketės ir regionai': 'Labels and regions', 'Auditas': 'Audit', 'Dubliai ir pacientai': 'Duplicates and patients', 'Naudojami anotacijų tipai': 'Annotation types', 'Ar rentgenogramoje yra lūžis?': 'Is a fracture present in the radiograph?', 'Kurioje vaizdo srityje yra lūžis?': 'In which image region is the fracture located?', 'Kuriems pikseliams priklauso anatominė zona?': 'Which pixels belong to the anatomical zone?', 'Naudojama klasifikavimui.': 'Used for classification.', 'Naudojamas objektų detekcijai.': 'Used for object detection.', 'Naudojama segmentavimui.': 'Used for segmentation.', 'Originalių šaltinių apimtis nėra lygi faktiškai mokymui panaudotų unikalių vaizdų skaičiui. Duomenų rinkinių versijos gali persidengti.': 'The size of the original sources does not equal the number of unique images actually used for training. Dataset versions may overlap.', 'Išsamūs duomenų rinkinių ir auditų rezultatai →': 'Detailed dataset and audit results →', 'Tyrimo evoliucija': 'Research evolution', 'Kaip buvo kuriamas galutinis metodas?': 'How was the final method developed?', 'Full Fusion V6 yra nuoseklių eksperimentų rezultatas. Kiekviename etape buvo nagrinėjami ankstesnių metodų apribojimai ir galimi jų sprendimo būdai.': 'Full Fusion V6 is the result of successive experiments. Each stage investigated limitations of previous methods and possible solutions.', 'Pradinis tyrimas': 'Initial study', 'Individualių modelių analizė': 'Analysis of individual models', 'Etapo paskirtis': 'Purpose of the stage'})

lt_tree = ET.parse(LT_FILE)
en_tree = ET.parse(EN_FILE)


def resources(tree):
    return {
        item.attrib["name"]: item.findtext("value", "")
        for item in tree.getroot().findall("data")
    }


lt_before = resources(lt_tree)
en_before = resources(en_tree)

if set(lt_before) != set(en_before):
    raise RuntimeError("Existing LT/EN resource mismatch")


def add_resource(tree, key, value):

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


used_keys = {}
new_keys = {}


def get_key(source):

    if source in used_keys:
        return used_keys[source]

    target = translations[source]

    for key, value in lt_before.items():

        if (
            normalize(value) == source
            and en_before.get(key) == target
        ):
            used_keys[source] = key
            return key

    key = "Global." + hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()[:12]

    if key in lt_before:

        if (
            lt_before[key] != source
            or en_before[key] != target
        ):
            raise RuntimeError(
                f"Resource collision: {key}"
            )

    elif key not in new_keys:

        new_keys[key] = (source, target)

    used_keys[source] = key

    return key


PROTECTED = re.compile(
    r"@\*.*?\*@"
    r"|<!--.*?-->"
    r"|<style\b[^>]*>.*?</style\s*>"
    r"|<script\b[^>]*>.*?</script\s*>"
    r"|<select\b[^>]*>.*?</select\s*>"
    r"|<textarea\b[^>]*>.*?</textarea\s*>",
    re.IGNORECASE | re.DOTALL
)

TEXT = re.compile(
    r"(?<=>)[^<>]+(?=<)"
)

ATTRIBUTE = re.compile(
    r'\b(title|alt|placeholder|aria-label)'
    r'\s*=\s*"([^"]*)"'
)

MODULES = {
    "Patients",
    "Cases",
    "Consultations",
    "FinalReports",
    "Audit",
    "ModelStatistics",
    "Project"
}

EXCLUDED = {
    "index_backup.cshtml",
    "index_v1.cshtml",
    "_researchvisuals.cshtml"
}

changes = {}
module_counts = Counter()
total = 0


def transform(content):

    count = 0

    def replace_text(match):

        nonlocal count

        raw = match.group()
        source = normalize(raw)

        if source not in translations:
            return raw

        if "@" in raw:
            return raw

        leading = raw[:len(raw) - len(raw.lstrip())]
        trailing = raw[len(raw.rstrip()):]

        key = get_key(source)

        count += 1

        return (
            leading +
            f'@L["{key}"]' +
            trailing
        )

    def replace_attribute(match):

        nonlocal count

        name = match.group(1)
        source = normalize(match.group(2))

        if source not in translations:
            return match.group()

        key = get_key(source)

        count += 1

        return f'{name}="@(L["{key}"])"'

    def process(fragment):

        fragment = TEXT.sub(
            replace_text, fragment
        )

        fragment = ATTRIBUTE.sub(
            replace_attribute, fragment
        )

        return fragment

    parts = []
    position = 0

    for match in PROTECTED.finditer(content):

        parts.append(
            process(content[position:match.start()])
        )

        parts.append(match.group())

        position = match.end()

    parts.append(process(content[position:]))

    return "".join(parts), count


print("\n=== GLOBAL LOCALIZATION ===")

for path in sorted(VIEWS.rglob("*.cshtml")):

    relative = path.relative_to(VIEWS)

    if relative.parts[0] not in MODULES:
        continue

    if path.name.lower() in EXCLUDED:
        continue

    content = path.read_bytes().decode("utf-8-sig")

    updated, count = transform(content)

    if count:

        changes[path] = updated

        module_counts[relative.parts[0]] += count

        total += count


if not changes:
    print("No matching untranslated texts found.")
    print("STATUS: NO CHANGES")
    raise SystemExit(0)


for key, (lt, en) in new_keys.items():

    add_resource(lt_tree, key, lt)
    add_resource(en_tree, key, en)


lt_after = resources(lt_tree)
en_after = resources(en_tree)

if set(lt_after) != set(en_after):
    raise RuntimeError("LT/EN resource mismatch")


for path in list(changes) + [LT_FILE, EN_FILE]:

    destination = BACKUP / path.relative_to(APP)

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    shutil.copy2(path, destination)


try:

    for path, content in changes.items():

        path.write_bytes(content.encode("utf-8"))

    ET.indent(lt_tree, space="  ")
    ET.indent(en_tree, space="  ")

    lt_tree.write(
        LT_FILE,
        encoding="utf-8",
        xml_declaration=True
    )

    en_tree.write(
        EN_FILE,
        encoding="utf-8",
        xml_declaration=True
    )

    if set(resources(ET.parse(LT_FILE))) != set(
        resources(ET.parse(EN_FILE))
    ):
        raise RuntimeError(
            "Post-write resource verification failed"
        )

except Exception:

    for path in list(changes) + [LT_FILE, EN_FILE]:

        shutil.copy2(
            BACKUP / path.relative_to(APP),
            path
        )

    print("STATUS: ROLLED BACK")

    raise


print("\n=== MODULE RESULTS ===")

for module, count in sorted(module_counts.items()):

    print(f"{module}: {count} replacements")


print("\n=== SUMMARY ===")

print("Dictionary entries:", len(translations))
print("Modified Razor files:", len(changes))
print("Total replacements:", total)
print("New resource keys:", len(new_keys))
print("LT keys:", len(lt_after))
print("EN keys:", len(en_after))
print("Resource parity: PASS")
print("Existing translations: PRESERVED")
print("JavaScript: UNCHANGED")
print("C# logic: UNCHANGED")
print("Database: UNCHANGED")
print("Backups:", BACKUP)
print("STATUS: APPLIED")
