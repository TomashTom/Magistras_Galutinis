# RadiologyConsultAI — Full Fusion V7


## CPU ir NVIDIA CUDA palaikymas (v1.2.0)

Full Fusion V7 sistemai NVIDIA vaizdo plokštė neprivaloma.

Automatinis įrenginio pasirinkimas:
    .\Setup.ps1 -Group SYSTEM -Device AUTO

Diegimas naudojant procesorių:
    .\Setup.ps1 -Group SYSTEM -Device CPU

Diegimas naudojant NVIDIA CUDA:
    .\Setup.ps1 -Group SYSTEM -Device CUDA

Sistemos paleidimas ir sustabdymas:
    .\Start.ps1
    .\Stop.ps1

CPU režimas patikrintas naudojant šešis testavimo vaizdus.
Visi šeši diagnostiniai sprendimai sutapo su CUDA rezultatais.
Penki balai sutapo tiksliai, didžiausias skirtumas: 0,014081244.
Viso TEST1016 rinkinio lygiavertiškumas CPU režimu nepatikrintas.
Publikuoti mokslinio atkuriamumo rezultatai pagrįsti CUDA režimu.
Full Fusion V6 reikalinga CUDA.

Archyvuota mokslinio tyrimo versija išlieka v1.1.0:
https://doi.org/10.5281/zenodo.25829602


[![DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25482633-blue)](https://doi.org/10.5281/zenodo.25482633)

[English](README.md) | [Lietuvių](README_LT.md)

Tomaš Smolskij — VILNIUS TECH

## Projekto aprašymas

Magistrinis žastikaulio lūžių aptikimo, lokalizavimo ir
anatominės zonos nustatymo rentgenogramose tyrimas,
naudojant gilųjį mokymąsi ir modelių derinimą.

Pagrindinis sistemos metodas – Full Fusion V7.
Full Fusion V6 paliktas istoriniam palyginimui.

## Pasiūlytas metodas

| Component / Komponentas | Method / Metodas |
|---|---|
| Classification | MIX_G |
| Detection | MIX_FULL_HYBRID |
| Anatomy | MIX_E |
| Grad-CAM | CAM_A |
| Zone fusion | Z08_FULL_EQUAL |
| Diagnostic method | V7_K5_ABCD_HGB |
| Features | 84 |
| Decision threshold | 0.30 |

K5 pasirinktas retrospektyviai. K2 išlieka iš anksto numatytu
eksperimentiniu kandidatu. Įverčiai nėra kalibruotos
klinikinės tikimybės.

## Atkurti diagnostiniai rezultatai

| Rinkinys | Vaizdai | V6 tikslumas | V7 tikslumas | V7 jautrumas | V7 specifiškumas | V7 F1 | V7 ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| TEST212 | 212 | 81,60% | 79,25% | 69,81% | 88,68% | 77,08% | 0,8561 |
| TEST289 | 289 | 57,79% | 79,24% | 74,60% | 80,53% | 61,04% | 0,8040 |
| TEST501 | 501 | 67,86% | 79,24% | 71,60% | 83,13% | 69,94% | 0,8128 |
| TEST515 | 515 | 95,73% | 95,92% | 94,12% | 97,69% | 95,81% | 0,9838 |
| TEST514 | 514 | 95,72% | 95,91% | 94,09% | 97,69% | 95,79% | 0,9837 |
| TEST1016 | 1016 | 81,99% | 87,70% | 85,14% | 89,53% | 85,24% | 0,9270 |
| TEST1015 | 1015 | 81,97% | 87,68% | 85,11% | 89,53% | 85,21% | 0,9268 |

Sujungti testavimo rinkiniai persidengia ir nėra nepriklausomi.
TEST212 rinkinyje V7 tikslumas sumažėjo, palyginti su V6.

## Tyrimo atkuriamumas

- Savarankiškas diegimas iš patikrintų vietinių Zenodo paketų.
- Atkurti 27 sistemos neuroninių tinklų svoriai.
- Atkurti 1 088 eksperimentinio katalogo failai.
- Perskaičiuoti istoriniai V6 rodikliai.
- Atlikta gyva V7 inferencija su 1 016 vaizdų.
- Individualių įverčių ir sprendimų neatitikimų nėra.
- Maksimalus absoliutus įverčių skirtumas: 0,0.
- Atkurti septynių diagnostinių rinkinių rodikliai.

## Greita pradžia

Reikalavimai: Windows, PowerShell, Git, Python 3.12,
.NET 8 SDK, vietinis SQL Server, SQLCMD, EF CLI 8.0.22
ir suderinama NVIDIA CUDA aplinka.

    git clone https://github.com/TomashTom/Magistras_Galutinis.git
    cd Magistras_Galutinis
    .\Setup.ps1 -Group SYSTEM
    .\Start.ps1

Svetainė: http://localhost:5027

    .\Stop.ps1

Istorinis V6 algoritmas:

    .\Start.ps1 -Version V6

## Eksperimentų atkūrimas

    .\Reproduce.ps1 -Mode METRICS
    .\Reproduce.ps1 -Mode V7_WORKSPACE

Gyvos V7 inferencijos kartojimas aprašytas
[V7 atkūrimo instrukcijoje](docs/lt/V7_REPRODUCTION.md).

## Archyvai ir citavimas

[Zenodo tyrimo archyvai](https://doi.org/10.5281/zenodo.25482633).

Esamas DOI identifikuoja ankstesnį publikuotą leidimą,
kurio duomenys ir modelių svoriai naudojami patikrintam V7 vertinimui.

[Programinės įrangos leidimai](https://github.com/TomashTom/Magistras_Galutinis/releases)
| [Autoriai](AUTHORS.md)
| [Citavimas](CITATION.md)
| [Licencija](LICENSE)

## Dokumentacija

- [V7 diegimas ir atkūrimas](docs/lt/V7_REPRODUCTION.md)
- [V7 metodika](docs/lt/FULL_FUSION_V7.md)
- [Istorinė V6 metodika](docs/lt/FULL_FUSION_V6.md)
- [Projekto struktūra](docs/lt/PROJECT_STRUCTURE.md)
- [Duomenų rinkiniai](docs/lt/DATASETS.md)
- [Modelių mokymas](docs/lt/MODEL_TRAINING.md)
- [Išmokyti modeliai](docs/lt/PRETRAINED_WEIGHTS.md)
- [Ribotumai](docs/lt/LIMITATIONS.md)
- [Moksliniai rezultatai](07_Galutiniai_rezultatai/06_Publication_V2_V7/)
- [Savarankiško veikimo patikros ataskaita](10_Sistemos_testavimas/Testavimo_ataskaitos/Full_Fusion_V7/standalone_v7_reproduction_report.json)

## Apribojimai

Mokslinio tyrimo prototipas. Klinikinė validacija neatlikta.

Visiškas istorinis neuroninių tinklų permokymas,
optimizavimo eksperimentų pakartojimas ir diegimas naujame
kompiuteryje naudojant vien interneto atsisiuntimus nepatvirtinti.

Retrospektyvūs rezultatai neįrodo nepriklausomo klinikinio
pranašumo. Anatomy MIX validavimo imtis persidengia su
TEST212 penkiais vaizdais ir TEST515 šešiais vaizdais.

Galioja originalios [duomenų licencijos](DATASET_LICENSES.md),
[modelių svorių licencijos](MODEL_WEIGHT_LICENSES.md) ir
[trečiųjų šalių licencijos](THIRD_PARTY_LICENSES.md).

## Full Fusion V7 citavimas

- Full Fusion V7: https://doi.org/10.5281/zenodo.25829602
- Previous V6 release: https://doi.org/10.5281/zenodo.25482633
