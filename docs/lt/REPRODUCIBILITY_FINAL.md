> **Dabartinis V7 procesas:** žr. [V7 atkūrimą](V7_REPRODUCTION.md). Toliau išsaugota istorinė V6 informacija.

# Full Fusion V6 – tyrimo atkuriamumas

## 1. Paskirtis

Ši dokumentacija aprašo žastikaulio lūžių aptikimo,
klasifikavimo ir anatominės lokalizacijos tyrimo atkuriamumą.

Atkuriamumas skirstomas į artefaktų atkūrimą, rezultatų
perskaičiavimą ir istorinių eksperimentų pakartojimą.

## 2. Atkuriamumo aprėptis

| Rodiklis | Rezultatas |
|---|---:|
| Unikalūs modelių svorių failai | 102 |
| Sistemos modelių svoriai | 27 |
| Papildomi tyrimo modelių svoriai | 75 |
| Skirtingos mokymo programos | 36 |
| Atkurtos duomenų rinkinių versijos | 26 |
| Modeliai su parametrų įrodymais | 70 |
| Modeliai su pasirinktu duomenų rinkinio kandidatu | 72 |
| Patikrintos eksperimentų programų nuorodos | 152 |
| Mokslinių rezultatų generatoriai | 11 |
| Patikrinti mokslinių artefaktų keliai | 749 |
| Jautrumo analizės artefaktai | 3 |

## 3. Vykdymo aplinka

Rekomenduojama naudoti Windows, PowerShell ir Python 3.12.
Python aplinka paruošiama naudojant Setup.ps1 arba nurodoma
naudojant Reproduce.ps1 parametrą -Python.

Visos toliau pateiktos komandos vykdomos projekto šakniniame
aplanke.

## 4. Atkuriamumo režimai

| Režimas | Paskirtis |
|---|---|
| `METRICS` | Diagnostinių metrikų perskaičiavimas iš išsaugotų prognozių. |
| `TEST` | TEST duomenų rinkinių atkūrimas iš šaltinių. |
| `TRAINING` | Detekcijos ir segmentavimo mokymo rinkinių atkūrimas. |
| `CLASSIFICATION` | Klasifikavimo duomenų rinkinių atkūrimas. |
| `OPTIMIZATION` | MIX optimizavimo artefaktų atkūrimas. |
| `MODELS` | Modelių mokymo atkuriamumo įrodymų eksportavimas. |
| `EXPERIMENTS` | Eksperimentų programų SHA256 ir sintaksės patikra. |
| `SCIENTIFIC` | Mokslinių generatorių ir rezultatų artefaktų patikra. |
| `SENSITIVITY` | Jautrumo analizės artefaktų patikra ir eksportavimas. |
| `VERIFY` | Bendra MODELS, EXPERIMENTS, SCIENTIFIC ir SENSITIVITY patikra. |

## 5. Vykdymo komandos

### METRICS

```powershell
.\Reproduce.ps1 -Mode METRICS
```

### TEST

```powershell
.\Reproduce.ps1 -Mode TEST -Dataset TEST1016 -Sources "<sources.json>"
```

### TRAINING

```powershell
.\Reproduce.ps1 -Mode TRAINING -Dataset ALL -Sources "<sources.json>" -Supplemental "<supplemental>"
```

### CLASSIFICATION

```powershell
.\Reproduce.ps1 -Mode CLASSIFICATION -Dataset ALL -Sources "<sources.json>" -Supplemental "<supplemental>"
```

### OPTIMIZATION

```powershell
.\Reproduce.ps1 -Mode OPTIMIZATION -Dataset ALL -SourceRoot "<historical-source-root>"
```

### MODELS

```powershell
.\Reproduce.ps1 -Mode MODELS
```

### EXPERIMENTS

```powershell
.\Reproduce.ps1 -Mode EXPERIMENTS
```

### SCIENTIFIC

```powershell
.\Reproduce.ps1 -Mode SCIENTIFIC
```

### SENSITIVITY

```powershell
.\Reproduce.ps1 -Mode SENSITIVITY
```

### VERIFY

```powershell
.\Reproduce.ps1 -Mode VERIFY
```

## 6. Rezultatų išvestis

Pagal numatytuosius nustatymus kiekvienam vykdymui sukuriamas
naujas aplankas results/reproduction.

Parametras -Output leidžia nurodyti kitą neegzistuojantį
išvesties aplanką.

Komandose pateiktus šaltinių kelių vietaženklius reikia
pakeisti tikrais vietiniais keliais.

## 7. Mokymo atkuriamumo apribojimai

Išsaugoti 102 unikalūs modelių svorių failai ir visų jų
mokymo programų kandidatai.

Programų kandidatų, konfigūracijų ir duomenų rinkinių
nuorodų buvimas savaime nepatvirtina istorinio mokymo
vykdymo.

Tikslus istorinis mokymas nėra visiškai patvirtintas
nė vienam iš 102 svorių failų.

Statinės kodo išraiškos nebūtinai atitinka faktiškai
naudotus vykdymo parametrus.

Ne visų pradinių pretrained svorių versijos ir
augmentacijos yra vienareikšmiškai susietos su modeliais.

## 8. Eksperimentų atkuriamumo apribojimai

EXPERIMENTS tikrina programų prieinamumą, SHA256 ir
Python sintaksę, tačiau nevykdo istorinių eksperimentų.

SCIENTIFIC tikrina generatorius ir esamus mokslinius
artefaktus, tačiau iš naujo negeneruoja visų rezultatų.

SENSITIVITY tikrina ir eksportuoja esamus jautrumo
analizės artefaktus, tačiau analizės neperskaičiuoja.

VERIFY nėra viso istorinio tyrimo pakartojimas.

Du mokslinių rezultatų generatoriai turi absoliučių
istorinio projekto kelių priklausomybių.

Naujiesiems režimams reikalingi vietiniai registrai
results/reproducibility_finalization ir moksliniai
artefaktai results/final_scientific_results.

Visiškas šių režimų veikimas švarioje projekto kopijoje
dar nepatvirtintas.

## 9. Metodologiniai apribojimai

Galutinės Anatomy MIX konfigūracijos validavimo rinkinyje
nustatyta 11 vaizdų, sutampančių su TEST1016 rinkiniu.

Atlikta papildoma jautrumo analizė, pašalinant šiuos
vaizdus. Tai nėra visiško duomenų nepriklausomumo įrodymas.

TEST1016 yra jungtinis vertinimo rinkinys, o ne papildomas
nepriklausomas eksperimentas.

Sistema nėra kliniškai validuota.

## 10. Platinimas

Duomenų rinkinių, modelių svorių, anotacijų ir kitų
artefaktų platinimo teisės bei privatumas vertinami
atskirame projekto etape.

Vietinio atkuriamumo patikra nesuteikia leidimo
viešai platinti tyrimo artefaktų.
