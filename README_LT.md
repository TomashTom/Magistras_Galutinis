# Žastikaulio lūžių analizė – Full Fusion V6

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25482633-blue)](https://doi.org/10.5281/zenodo.25482633)

[English](README.md) | [Lietuvių](README_LT.md)

**Tyrimo archyvai:** [Zenodo](https://doi.org/10.5281/zenodo.25482633) | **Programinė įranga:** [Versija v1.0.0](https://github.com/TomashTom/Magistras_Galutinis/releases/tag/v1.0.0)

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


| Komponentas | Metodas |
|---|---|
| Klasifikavimas | MIX_B |
| Detektavimas | MIX_FULL_HYBRID |
| Anatomijos segmentavimas | MIX_E |
| Paaiškinamas lokalizavimas | CAM_A |
| Anatominės zonos nustatymas | Z08_FULL_EQUAL |
| Klasifikavimo slenkstis | 0.56 |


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

### 1. Sistemos reikalavimai

- Windows operacinė sistema, Git ir PowerShell.
- Python 3.12.
- .NET 8 SDK.
- SQL Server su integruota Windows autentifikacija.
- SQLCMD ir Entity Framework CLI 8.0.22.
- Suderinama NVIDIA vaizdo plokštė, CUDA tvarkyklė
  ir pakankamai laisvos vietos diske.

Žr. [Sistemos diegimas](docs/lt/SYSTEM_INSTALLATION.md).

### 2. Projekto klonavimas ir diegimas

PowerShell terminale vykdykite:

    git clone https://github.com/TomashTom/Magistras_Galutinis.git
    cd Magistras_Galutinis
    .\Setup.ps1 -Group SYSTEM

Diegimo skriptas skirtas automatiškai atsisiųsti
reikalingus sistemos archyvus iš Zenodo, patikrinti
jų vientisumą, atkurti modelių svorius ir papildomus
artefaktus, paruošti Python aplinką, inicializuoti
duomenų bazę ir sukompiliuoti programą.

SYSTEM paketų grupės atsisiuntimo dydis yra apie 4,95 GB,
neįskaitant programinės įrangos priklausomybių.

Jau turimi patikrinti vietiniai archyvai gali būti
naudojami pakartotinai.

### 3. Sistemos paleidimas

    .\Start.ps1

### 4. Sistemos sustabdymas

    .\Stop.ps1

### 5. Diagnostinių rodiklių perskaičiavimas

Diegimo metu atkūrus reikalingus prognozių failus:

    .\Reproduce.ps1 -Mode METRICS

Rodikliai perskaičiuojami iš išsaugotų prognozių,
neatliekant naujos modelių inferencijos.

Visas diegimas naujame kompiuteryje, naudojant tik
iš interneto atsisiųstus failus, dar nepatikrintas.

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

Vietinėje aplinkoje patikrintas visų 102 unikalių
modelių svorių ir 34 duomenų rinkinių versijų atkūrimas,
diagnostinių rodiklių perskaičiavimas bei sistemos veikimas.

Atskira švari projekto kopija patikrinta naudojant
vietinius archyvus, įskaitant duomenų bazės inicializavimą
ir skaitinių rezultatų regresijos patikras.

Visas diegimas vien iš interneto, tikslus kiekvienos
istorinės mokymo aplinkos atkūrimas ir visų modelių
pakartotinis mokymas dar nepatikrinti.

## Duomenų ir modelių prieinamumas

Mokslinio tyrimo archyvai paskelbti Zenodo:

**DOI:** [10.5281/zenodo.25482633](https://doi.org/10.5281/zenodo.25482633)

Publikaciją sudaro 8 archyvai ir 3 manifestų failai,
kurių bendras dydis yra apie 14,68 GB.

| Archyvas | Turinys |
|---|---|
| SYSTEM.zip | 27 sistemos modelių svoriai |
| RESEARCH_EXTRA.zip | 75 papildomi modelių svoriai |
| RUNTIME_EXTRA.zip | Papildomi vykdymo artefaktai |
| REPRODUCTION_SUPPORT.zip | Tyrimo atkūrimo failai |
| DATASETS_TRAINING.zip | Mokymo ir validavimo vaizdai |
| DATASETS_TEST.zip | Vertinimo vaizdai |
| ANNOTATIONS.zip | Tyrimo anotacijos |
| SCIENTIFIC_RESULTS.zip | Mokslinės lentelės ir figūros |

Originaliems duomenų rinkiniams taikomos jų licencijos
ir prieigos sąlygos.

Viešas prieinamumas savaime nepatvirtina platinimo teisių.
Visos platinimo teisės ir turinio privatumas nėra
nepriklausomai patikrinti.

Žr. [Duomenų rinkinių licencijos](DATASET_LICENSES.md),
[Modelių svorių licencijos](MODEL_WEIGHT_LICENSES.md)
ir [Trečiųjų šalių licencijos](THIRD_PARTY_LICENSES.md).

GitHub projekto kopijoje pateikiamas programinis kodas
ir atsisiuntimo įrankiai. Modelių inferencijai bei
išplėstiniam tyrimo atkūrimui reikalingi Zenodo artefaktai.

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

| Komanda | Paskirtis |
|---|---|
| `./Setup.ps1 -Group SYSTEM` | Sistemos ir 27 modelių svorių paruošimas |
| `./Setup.ps1 -Group ALL` | Visų 102 modelių svorių atkūrimas ir sistemos paruošimas |
| `./Start.ps1` | Sistemos paleidimas |
| `./Stop.ps1` | Tvarkingas sistemos sustabdymas |
| `./Reproduce.ps1 -Mode METRICS` | Diagnostinių rodiklių perskaičiavimas |

ALL grupė papildomai atkuria mokslinio tyrimo modelių
svorius. Į aktyvią sistemos vykdymo aplinką įdiegiami
tik sistemai reikalingi modeliai.

Galimi tyrimo atkūrimo režimai:

| Režimas | Paskirtis |
|---|---|
| METRICS | Išsaugotų diagnostinių rodiklių perskaičiavimas |
| TEST | Vertinimo rinkinių paruošimas |
| TRAINING | Mokymo rinkinių artefaktų paruošimas |
| CLASSIFICATION | Klasifikavimo artefaktų paruošimas |
| OPTIMIZATION | Optimizavimo artefaktų pasiekimas |
| MODELS | Modelių atkuriamumo įrodymų eksportavimas |
| EXPERIMENTS | Eksperimentų programų nuorodų patikra |
| SCIENTIFIC | Mokslinių artefaktų nuorodų patikra |
| SENSITIVITY | Jautrumo analizės įrodymų eksportavimas |
| VERIFY | Išplėstinės atkuriamumo patikros |

Išplėstiniams režimams gali reikėti papildomų tyrimo artefaktų ir vietinėje aplinkoje atkurtų rezultatų katalogų.
Šie režimai automatiškai neatlieka istorinio modelių mokymo.

Atsisiuntus duomenų rinkinių archyvus, supakuotus rinkinius galima atkurti komanda:

    .\Restore_Datasets.ps1 -Group ALL

### Mokslinio tyrimo archyvų atsisiuntimas

    python reproduce/download_zenodo_packages.py --group COMPLETE

Atsisiuntimo įrankis naudoja paskelbtų Zenodo failų
katalogą ir tikrina archyvų dydžius bei SHA256
kontrolines sumas.

Patikrintos visų 11 paskelbtų failų nuorodos.
Du mažesni archyvai visiškai atsisiųsti ir patikrinti.
Visas diegimas vien iš interneto dar neišbandytas.

### Tyrimo atkūrimo paketas

Setup naudoja REPRODUCTION_SUPPORT.zip ir išsamų jo
manifestą istorinėms konfigūracijoms, anotacijoms
bei tyrimo atkūrimo metaduomenims atkurti.

Paskelbtą paketą sudaro 5 236 failai.
Jų turinys patikrintas pagal vietinius failus.
Neišspręstų turinio konfliktų neliko.

Visas istorinis modelių permokymas, išsamus funkcinis
testavimas ir klinikinė validacija dar neatlikti.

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

Versija: 1.0.0. Prieiga: viešoji.

Automatinis diegimas: `Setup.ps1`.

Visų tyrimo archyvų atsisiuntimas:

`python reproduce/download_zenodo_packages.py --group COMPLETE`
