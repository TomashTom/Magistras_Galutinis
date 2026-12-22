# Žastikaulio lūžių analizė – Full Fusion V6

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25482633.svg)](https://doi.org/10.5281/zenodo.25482633)

[English](README.md) | [Lietuvių](README_LT.md)

## Projekto aprašymas

Magistrinio darbo projekte tiriami giliojo mokymosi metodai,
skirti žastikaulio lūžių analizei rentgenogramose.

Dvejetainis lūžių klasifikavimas, objektų detektavimas,
anatomijos segmentavimas ir paaiškinamas lokalizavimas
sujungiami į pasiūlytą Full Fusion V6 metodą.

Galutinis tyrimo prototipas integruotas į internetinę
radiologinių konsultacijų sistemą RadiologyConsultAI.

## Tyrimo tikslai

- Nustatyti žastikaulio lūžio buvimą.
- Lokalizuoti įtariamo lūžio sritį.
- Nustatyti anatominę lūžio zoną.
- Sujungti vienas kitą papildančius modelius.
- Pateikti paaiškinamas vizualizacijas.
- Įvertinti metodą skirtinguose duomenų rinkiniuose.

## Pasiūlytas metodas


| Component | Method |
|---|---|
| Classification | MIX_B |
| Detection | MIX_FULL_HYBRID |
| Anatomy segmentation | MIX_E |
| Explainable localization | CAM_A |
| Anatomical zone fusion | Z08_FULL_EQUAL |
| Classification threshold | 0.56 |


Dvejetainį lūžio sprendimą nustato klasifikatorių ansamblis.
Lokalizavimo informacija savarankiškai šio sprendimo nekeičia.

Žr. [Full Fusion V6](docs/lt/FULL_FUSION_V6.md).

## Galutiniai diagnostiniai rezultatai

| Rinkinys | Vaizdai | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| TEST212 | 212 | 81.60% | 68.87% | 94.34% | 78.92% | 0.8916 |
| TEST289 | 289 | 57.79% | 79.37% | 51.77% | 45.05% | 0.7330 |
| TEST501 | 501 | 67.86% | 72.78% | 65.36% | 60.44% | 0.7725 |
| TEST515 | 515 | 95.73% | 92.16% | 99.23% | 95.53% | 0.9862 |
| TEST514 | 514 | 95.72% | 92.13% | 99.23% | 95.51% | 0.9861 |
| TEST1016 | 1016 | 81.99% | 84.43% | 80.24% | 79.64% | 0.9137 |
| TEST1015 | 1015 | 81.97% | 84.40% | 80.24% | 79.60% | 0.9135 |

Visų septynių diagnostinių rinkinių metrikos perskaičiuotos
iš išsaugotų prognozių ir patikrintos pagal istorinius rezultatus.

Patikros būsena: **PASS**.

TEST212 – pagrindinis vertinimas.
TEST289 – papildomas tiriamasis vertinimas.
TEST515 – retrospektyvus vertinimas.

TEST514 ir TEST1015 yra jautrumo analizės poaibiai.
TEST501 ir TEST1016 yra jungtiniai vertinimo rinkiniai,
o ne papildomi nepriklausomi eksperimentai.

TEST50 skirtas anatomijos segmentavimui vertinti.

Žr. [Išsamūs rezultatai](docs/lt/RESULTS.md).

## Greita pradžia

Gavus reikalingus prognozių failus:

    python -m pip install scikit-learn==1.9.1

    python reproduce/recalculate_final_metrics.py --output results/recalculated_metrics

Komanda perskaičiuoja diagnostines metrikas iš išsaugotų
prognozių. Modelių inferencija nevykdoma.

Žr. [Greita pradžia](docs/lt/QUICK_START.md).

## Dokumentacija

| Dokumentas | Lietuvių | Anglų |
|---|---|---|
| Greita pradžia | [LT](docs/lt/QUICK_START.md) | [EN](docs/en/QUICK_START.md) |
| Projekto struktūra | [LT](docs/lt/PROJECT_STRUCTURE.md) | [EN](docs/en/PROJECT_STRUCTURE.md) |
| Duomenų rinkiniai | [LT](docs/lt/DATASETS.md) | [EN](docs/en/DATASETS.md) |
| Modelių mokymas | [LT](docs/lt/MODEL_TRAINING.md) | [EN](docs/en/MODEL_TRAINING.md) |
| Išmokytų modelių svoriai | [LT](docs/lt/PRETRAINED_WEIGHTS.md) | [EN](docs/en/PRETRAINED_WEIGHTS.md) |
| Eksperimentų atkūrimas | [LT](docs/lt/EXPERIMENT_REPRODUCTION.md) | [EN](docs/en/EXPERIMENT_REPRODUCTION.md) |
| Full Fusion V6 | [LT](docs/lt/FULL_FUSION_V6.md) | [EN](docs/en/FULL_FUSION_V6.md) |
| Rezultatai | [LT](docs/lt/RESULTS.md) | [EN](docs/en/RESULTS.md) |
| Sistemos diegimas | [LT](docs/lt/SYSTEM_INSTALLATION.md) | [EN](docs/en/SYSTEM_INSTALLATION.md) |
| Apribojimai | [LT](docs/lt/LIMITATIONS.md) | [EN](docs/en/LIMITATIONS.md) |

## RadiologyConsultAI

Galutinė tyrimo sistema saugoma:

`08_Sistema/RadiologyConsultAI`

Sistema sujungia ASP.NET Core, SQL Server ir Python
FastAPI inferencijos paslaugą.

Žr. [Sistemos diegimas](docs/lt/SYSTEM_INSTALLATION.md).

## Atkuriamumas

Projekte išskiriami trys atkuriamumo lygiai:

- A: galutinės sistemos paleidimas su išmokytais modeliais.
- B: vertinimo rinkinių ir eksperimentų atkūrimas.
- C: mokymo rinkinių atkūrimas ir eksperimentų kartojimas.

Vietinėje aplinkoje patikrintas duomenų rinkinių atkūrimas,
sistemos svorių atkūrimas ir diagnostinių metrikų perskaičiavimas.

Visas vykdymas iš švarios projekto kopijos ir istorinių
modelių mokymo pakartojimas dar nepatikrinti.

## Duomenų ir modelių prieinamumas

Originaliems duomenų rinkiniams taikomos jų licencijos
ir prieigos sąlygos.

Išorinis modelių svorių bei papildomų duomenų paketų
prieinamumas dar neužtikrintas.

Ne visos platinimo teisės patvirtintos.

Vien GitHub projekto kopijos šiuo metu nepakanka
visai inferencijai ir istoriniam modelių mokymui.

## Tyrimo apribojimai

Galutinio Anatomy MIX validavimo rinkinio sudėtis sutampa
su penkiais TEST212 ir šešiais TEST515 vaizdais.

Tiksli sutapimo įtaka metodo atrankai nenustatyta.
Tai nėra neuroninių tinklų mokymo duomenų sutapimo įrodymas.

Žr. [Apribojimai](docs/lt/LIMITATIONS.md).

## Naudojimo paskirtis

Projektas yra mokslinio tyrimo prototipas.

Klinikinis validavimas neatliktas. Sistema negali būti
naudojama kaip savarankiška klinikinės diagnostikos priemonė.

## Automatinis diegimas ir tyrimų atkūrimas

Projekte pateikiamos pagrindinės PowerShell komandos:

| Komanda | Paskirtis |
|---|---|
| `./Setup.ps1 -Group SYSTEM` | Sistemos aplinkos ir modelių paruošimas |
| `./Setup.ps1 -Group ALL` | Sistemos ir papildomų tyrimų modelių atkūrimas |
| `./Start.ps1` | Sistemos paleidimas |
| `./Stop.ps1` | Tvarkingas sistemos sustabdymas |
| `./Reproduce.ps1 -Mode METRICS` | Diagnostinių rodiklių perskaičiavimas |

Papildomi atkūrimo režimai: TEST, TRAINING,
CLASSIFICATION ir OPTIMIZATION.

Sistemai reikalinga Windows aplinka, Python 3.12,
.NET SDK, SQL Server ir suderinama NVIDIA CUDA vaizdo plokštė.

Modelių paketai: SYSTEM.zip, RUNTIME_EXTRA.zip
ir RESEARCH_EXTRA.zip. Šiuo metu jie prieinami
vietinėje aplinkoje. Išorinis publikavimas atidėtas.

Savarankiškos sistemos paleidimas patikrintas.
Visas diegimas iš švarios Git kopijos,
duomenų bazės paruošimas ir pakartotinis visų
modelių mokymas dar nepatikrinti.

Diagnostiniai rodikliai perskaičiuojami naudojant
išsaugotas prognozes, neatliekant naujos inferencijos.
Sistema yra mokslinių tyrimų prototipas,
kurio klinikinis tinkamumas nepatvirtintas.

### Papildomas vietinis priklausomybių paketas

Be modelių paketų, Setup.ps1 reikalingi
REPRODUCTION_SUPPORT.zip ir
reproduction_support_manifest.json failai,
esantys vietiniame paketų kataloge.

Pakete saugomos istorinės konfigūracijos,
anotacijos ir tyrimų atkūrimo metaduomenys.
Išorinis platinimas atidėtas iki privatumo
ir platinimo teisių patikros.

### SQL duomenų bazės inicializavimas

Setup.ps1 inicializuoja vietinę SQL Server duomenų bazę
RadiologyConsultAI_FusionV6, naudodamas Entity Framework
Core migracijas.

Reikalavimai:
- Vietinis SQL Server egzempliorius, pasiekiamas kaip `.`.
- Windows integruota autentifikacija.
- SQLCMD.
- Entity Framework CLI 8.0.22.

Jeigu reikia, įdiekite CLI įrankį:

    dotnet tool install --global dotnet-ef --version 8.0.22

Jeigu duomenų bazė jau egzistuoja, pagal numatytąją
konfigūraciją tikrinama migracijų istorija, neatliekant
duomenų bazės pakeitimų.

Atskiroje testavimo duomenų bazėje sėkmingai pritaikytos
visos 12 migracijų, neimportuojant pacientų duomenų
ar medicininių atvejų.

## Paskelbta Zenodo publikacija

DOI: [10.5281/zenodo.25482633](https://doi.org/10.5281/zenodo.25482633)

Versija: 1.0.0. Prieiga: viesoji.

Automatinis diegimas: `Setup.ps1`.

Visu tyrimo archyvu atsisiuntimas:

`python reproduce/download_zenodo_packages.py --group COMPLETE`
