# Modeliu mokymas ir atkuriamumas

## 1. Tyrimo apimtis

Projektas apima originalu tyrima, nepriklausoma tyrima
ir galutine Full Fusion V6 realizacija.

Naudojamos DenseNet161, ConvNeXt, EfficientNet, ResNet50,
Swin Transformer, YOLOv8, YOLO11, YOLO26 ir Faster R-CNN
modeliu architekturos.

Galutinis metodas yra Full Fusion V6.
Ankstesnes modeliu versijos issaugotos palyginimams.

## 2. Mokymo aplinka

Patikrintoje vietineje aplinkoje naudojama:

- Python 3.12
- PyTorch 2.11.0+cu128
- Torchvision 0.26.0+cu128
- CUDA 12.8
- Ultralytics 8.4.172
- NVIDIA RTX 4060 Laptop GPU, 8 GiB VRAM

Istoriniuose eksperimentuose galejo buti naudojamos
kitokios biblioteku versijos.

## 3. Mokymo artefaktu inventorius

| Artefaktas | Kiekis |
|---|---:|
| Mokymo programu kandidatai | 144 |
| Mokymo konfiguraciju kandidatai | 287 |
| Mokymo rezultatu kandidatai | 487 |
| Programos su parametru informacija | 127 |
| Programos su duomenu nuorodomis | 112 |

| Architekturos pozymis | Programu kandidatai |
|---|---:|
| ConvNeXt | 4 |
| DenseNet161 | 44 |
| EfficientNet | 4 |
| Faster R-CNN | 12 |
| ResNet50 | 10 |
| Swin Transformer | 4 |
| UNRESOLVED | 12 |
| YOLO11 | 6 |
| YOLO26 | 6 |
| YOLOv8 | 42 |

Skaiciai apima archyvines kopijas ir kandidatus.
Tai nera unikaliu mokymo eksperimentu skaicius.

## 4. Mokymo registrai


- `reproduce/models/model_artifact_inventory.csv`
- `reproduce/models/training_program_candidates.csv`
- `reproduce/models/training_configuration_candidates.csv`
- `reproduce/models/training_result_candidates.csv`
- `reproduce/models/training_program_metadata.json`
- `reproduce/models/model_training_links.csv`
- `reproduce/models/model_training_links_report.json`


Programu metaduomenyse pateikiami statiskai nustatyti
parametrai, komandu argumentai ir duomenu nuorodos.

Modeliu registruose pateikiamos galimos sasajos tarp
svoriu, programu, konfiguraciju ir mokymo rezultatu.

## 5. Mokymo atkuriamumo eiga

1. Atsisiusti originalius duomenis pagal DATASETS.md.
2. Atkurti reikalinga istorine duomenu rinkinio versija.
3. Pagal registrus pasirinkti mokymo programa.
4. Patikrinti originalius parametrus ir konfiguracija.
5. Pritaikyti vietinius kelius ir duomenu struktura.
6. Paleisti pasirinkta mokymo programa.
7. Naujus svorius ir rezultatus issaugoti atskirai.
8. Palyginti su istorinio eksperimento rezultatais.

Negalima perrasyti istoriniu svoriu ar uzrakintu TEST rinkiniu.

Norint naudoti jau ismokytus modelius, ziureti
PRETRAINED_WEIGHTS.md.

## 6. Apribojimai

Mokymo sasajos nustatytos pagal architekturos pozymius,
katalogu struktura ir statine programinio kodo analize.

Tikslus kiekvieno modelio susiejimas su istorine mokymo
programa dar nepatvirtintas.

Duomenu ikelimo programu suderinamumas ir visas
pakartotinis mokymas praktiskai nepatikrinti.

Del nedeterministinio mokymo identiski rezultatai
ir svoriu SHA256 sumos negarantuojami.

Sis dokumentas yra mokymo artefaktu vadovas,
o ne visiskai patikrinta pakartotinio mokymo instrukcija.
