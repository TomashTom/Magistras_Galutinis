# Duomenu rinkiniai ir tyrimo atkuriamumas

## 1. Originalus duomenu saltiniai

| Rinkinys | Atsisiuntimo saltinis | Licencijos busena |
|---|---|---|
| MURA v1.1 | https://aimi.stanford.edu/datasets/mura-msk-xrays | Tikslintinos naudojimo salygos |
| PediaSHF-DX | https://doi.org/10.6084/m9.figshare.29322869 | Tikslintina licencija ir versija |
| Mendeley | https://data.mendeley.com/datasets/7m4whn2fcz/1 | Nurodoma CC BY 4.0; tikslintinos pirminiu duomenu teises |
| FracAtlas | https://doi.org/10.6084/m9.figshare.22363012 | Nurodoma CC BY 4.0 |
| BoneFract | https://data.mendeley.com/datasets/gv5wrv5fyz | Nurodoma CC BY 4.0; tikslintina versija |

Nuorodos identifikuoja galimus originalius leidimus.
Naujai atsisiustu archyvu tapatumas ir platinimo teises
dar nepatvirtinti.

MURA normaliu ir patologiniu tyrimu klases nera
tapačios luzio ir luzio nebuvimo klasems.

Naudojamas originalus Mendeley archyvas, o ne augmentuoti duomenys.
Is 957 vaizdu 934 tiksliai sutampa su MURA vaizdais (97,60 %).

BoneFract naudojamas istorinis isorinis archyvas
ir BoneFract_inner.zip.

## 2. Duomenu konfiguravimas

| Rinkinys | Istorinis vietinis kelias |
|---|---|
| MURA | `data/raw/MURA-v1.1` |
| PediaSHF | `data/raw/PediaSHF-DX` |
| Mendeley | `data/raw/Mendeley/original_data` |
| FracAtlas | `Magistras_Naujas_Nepriklausomas_Tyrimas/data/external/FracAtlas/extracted/FracAtlas` |
| BoneFract | `Magistras_Naujas_Nepriklausomas_Tyrimas/data/external/BoneFract` |

Nukopijuokite reproduce/sources.example.json i
reproduce/sources.local.json ir nurodykite penkiu saltiniu vietas.

Santykiniai keliai interpretuojami konfiguracijos failo atzvilgiu.
Islaikykite istorine duomenu saltiniu struktura.

## 3. Vertinimo rinkiniai

| Rinkinys | Vaizdai | Su luziu | Be luzio |
|---|---:|---:|---:|
| TEST212 | 212 | 106 | 106 |
| TEST289 | 289 | 63 | 226 |
| TEST501 | 501 | 169 | 332 |
| TEST515 | 515 | 255 | 260 |
| TEST514 | 514 | 254 | 260 |
| TEST1016 | 1016 | 424 | 592 |
| TEST1015 | 1015 | 423 | 592 |

TEST501 sujungia TEST212 ir TEST289.
TEST1016 sujungia TEST501 ir TEST515.
TEST514 neitraukiamas vienas istoriskai naudotas teigiamas vaizdas.
TEST1015 sujungia TEST501 ir TEST514.

Sujungti rinkiniai nera papildomi nepriklausomi eksperimentai.

TEST50 sudaro 41 zastikaulio ir 9 peties rentgenogramos,
skirtos anatomijos segmentavimui vertinti.

## 4. Atkurimo komandos

Vykdykite pagrindiniame projekto kataloge naudodami Python 3.12.
Rezultatu katalogai neturi egzistuoti.

Reikalingi originalus duomenys ir papildomi paketai.
PATH_TO_ARTIFACT_SOURCE pakeiskite faktiniu katalogo keliu.

### Diagnostiniai rinkiniai

    python reproduce/prepare_datasets.py --dataset TEST1016 --sources reproduce/sources.local.json --output results/reconstructed/TEST1016

### Klasifikavimo rinkiniai

    python reproduce/prepare_classification_datasets.py --dataset ALL --sources reproduce/sources.local.json --supplemental results/reproduction_artifacts/training_supplemental_images --output results/reconstructed/classification

### Detektavimo ir anatomijos rinkiniai

    python reproduce/prepare_training_datasets.py --dataset ALL --sources reproduce/sources.local.json --supplemental results/reproduction_artifacts/training_supplemental_images --output results/reconstructed/training

### TEST50

    python reproduce/prepare_test50.py --prepared-images results/reproduction_artifacts/test50_prepared_images --output results/reconstructed/TEST50

### Optimizavimo artefaktai

    python reproduce/prepare_optimization_artifacts.py --component ALL --source-root PATH_TO_ARTIFACT_SOURCE --output results/reconstructed/optimization

Parametras --include-caches itraukia registruotas talpyklas.

## 5. Papildomi paketai

- training_supplemental_images: 339 istoriniai vaizdai.
- test50_prepared_images: 50 istoriskai paruostu vaizdu.

Viesas paketu platinimas dar nepatvirtintas.
Optimizavimo atkurimui reikalingi istoriniai artefaktai.

## 6. Patvirtintas vietinis atkurimas

| Apimtis | Rezultatas |
|---|---|
| TEST1016 | 1016 vaizdu ir 804 anotacijos |
| Klasifikavimas | 7 versijos ir 22655 narystes irasai |
| Detektavimas, anatomija ir tarpiniai rinkiniai | 19 versiju ir 27400 vaizdu narystes irasu |
| Mokymo anotacijos | 22363 narystes irasai |
| TEST50 | 50 vaizdu ir 50 anotaciju |
| Optimizavimo artefaktai be talpyklu | 487 artefaktai |

Vietines SHA256 atkurimo patikros atliktos sekmingai.

## 7. Tyrimo apribojimai

- SHA256 nesutapimas neirodo pacientu nepriklausomumo.
- MIX_B optimizavimo imtis: 187 vaizdai, 0 tiksliu TEST sutapimu.
- Bendra Fusion V6 VALID imtis: 154 vaizdai, 0 tiksliu TEST sutapimu.
- Anatomy MIX_E konfiguracijoje nurodyta 85 V5 VALID vaizdu imtis,
  apimanti penkis TEST212 ir sesis TEST515 vaizdus.
- TEST289 etalonines klases sutampa su istoriniu vertinimu,
  bet ekspertinis klinikinis patvirtinimas nenustatytas.
- TEST515 teigiamu vaizdu anatominiu zonu etalonai neisamus.
- TEST50 nera visiskai nepriklausomas diagnostinis testas.
- Originalus TEST50 vaizdu apdorojimas neatkurtas.
- Keturios apsaugotu klasifikavimo manifestu nuorodos nesusietos.
- Neatkurtos visos optimizavimo talpyklos ir priklausomybes.
- Reikia patikrinti istoriniu programu suderinamuma.
- Atkurimas is naujai atsisiustu saltiniu nepatvirtintas.
- Duomenu ir anotaciju platinimo teises tikslintinos.

Istoriniai Full Fusion V6 rezultatai nekeičiami.
Klinikinis validavimas ir leidimas naudoti sistema
klinikineje praktikoje nepatvirtinti.
