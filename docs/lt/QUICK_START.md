> **Dabartinis V7 procesas:** žr. [V7 atkūrimą](V7_REPRODUCTION.md). Toliau išsaugota istorinė V6 informacija.

# Greita pradžia

## 1. Projekto atsisiuntimas

    git clone https://github.com/TomashTom/Magistras_Galutinis.git
    cd Magistras_Galutinis

Gali reikėti prieigos prie GitHub saugyklos teisių.

## 2. Diagnostinių metrikų perskaičiavimas

Anksčiau naudota Python 3.12 aplinka.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install scikit-learn==1.9.1

Reikalingi artefaktai:

- `reproduce/experiments/diagnostic_predictions/`
- `reproduce/experiments/diagnostic_prediction_manifest.json`

Vykdyti:

    .\.venv\Scripts\python.exe reproduce/recalculate_final_metrics.py --output results/recalculated_metrics

Rezultatų katalogas neturi egzistuoti.

Sukuriami failai:

- diagnostic_metrics.csv
- diagnostic_metrics.json

Metrikoms perskaičiuoti nereikia GPU ar rentgenogramų.

## 3. Duomenų rinkinių atkūrimas

Žr. [Duomenų rinkiniai](DATASETS.md).

Originalūs šaltiniai ir papildomi paketai turi būti gauti
laikantis jų prieigos ir platinimo sąlygų.

## 4. Išmokytų modelių svorių atkūrimas

Žr. [Išmokytų modelių svoriai](PRETRAINED_WEIGHTS.md).

SYSTEM paketą sudaro 27 unikalūs svorių failai.

Visą atrinktą tyrimo paketą sudaro 102 unikalūs svorių
failai, įskaitant SYSTEM paketą.

Išorinis paketų prieinamumas dar neužtikrintas.

## 5. RadiologyConsultAI paleidimas

Žr. [Sistemos diegimas](SYSTEM_INSTALLATION.md).

Įdiegus priklausomybes, sukonfigūravus SQL Server ir
patalpinus patikrintus svorius registruotose vietose:

    Set-Location "08_Sistema/RadiologyConsultAI"
    .\Start_System.ps1

Sustabdymas:

    .\Stop_System.ps1

Komandoms reikalinga paruošta vietinė aplinka.

## 6. Eksperimentų kartojimas

Žr. [Eksperimentų atkūrimas](EXPERIMENT_REPRODUCTION.md).

Visa inferencija iš švarios projekto kopijos ir istorinis
modelių mokymo pakartojimas dar nepatikrinti.
