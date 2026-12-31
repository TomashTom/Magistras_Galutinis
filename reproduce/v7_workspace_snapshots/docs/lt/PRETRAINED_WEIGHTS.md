# Ismokytu modeliu svoriai

## 1. Svoriu paketai

| Paketas | Unikalus failai | Dydis |
|---|---:|---:|
| SYSTEM | 27 | 4.588 GiB |
| RESEARCH_EXTRA | 75 | 8.109 GiB |
| Is viso | 102 | 12.698 GiB |

Paketai apima 132 istorines svoriu nuorodas.
Isvengta 30 identisku failu kopiju.

## 2. Architekturu aprėptis

| Architekturos pozymis | Unikalus svoriai |
|---|---:|
| ConvNeXt | 3 |
| DenseNet161 | 29 |
| EfficientNet | 4 |
| Faster R-CNN | 7 |
| ResNet50 | 8 |
| Swin Transformer | 3 |
| YOLO11 | 13 |
| YOLO26 | 11 |
| YOLOv8 | 24 |

## 3. Paketu struktura

Vietinis paketu katalogas:

`results/reproduction_artifacts/model_weights`

Jame yra SYSTEM ir RESEARCH_EXTRA katalogai.

Failai pavadinti pagal SHA256 kontroline suma
su .weight pletiniu.

Atkurimo programa atkuria originalius failu pavadinimus
ir santykine projekto katalogu struktura.

## 4. Registrai


- `reproduce/models/weight_registry.csv`
- `reproduce/models/unique_weight_registry.csv`
- `reproduce/models/weight_package_manifest.csv`
- `reproduce/models/weight_registry_report.json`
- `reproduce/models/weight_package_report.json`
- `reproduce/prepare_model_weights.py`


## 5. Atkurimo komandos

Vykdyti pagrindiniame projekto kataloge.

Komandos atitinkamai patikrina visus paketu failus,
atkuria sistemos svorius ir visus atrinktus svorius.


    python reproduce/prepare_model_weights.py --group ALL --package results/reproduction_artifacts/model_weights --output results/reconstructed/unused --verify-only

    python reproduce/prepare_model_weights.py --group SYSTEM --package results/reproduction_artifacts/model_weights --output results/reconstructed/system_weights

    python reproduce/prepare_model_weights.py --group ALL --package results/reproduction_artifacts/model_weights --output results/reconstructed/all_weights


Rezultatu katalogas neturi egzistuoti.

SYSTEM grupei pakanka SYSTEM paketo.
ALL grupei reikalingi abu paketai.
RESEARCH grupei taip pat gali reiketi abieju paketu.

Atkurimas sukuria atskira katalogu struktura.
Svoriai automatiskai neidiegiami i veikiancia sistema.

## 6. Patvirtinti rezultatai

- Patikrinti visi 102 unikalus paketu failai.
- Atkurti visi 27 sistemos svoriu failai.
- Trukstami failai: 0.
- Nenumatyti failai: 0.
- SHA256 arba dydzio neatitikimai: 0.

Patikros busena: PASS.

## 7. Prieinamumas ir apribojimai

Paketai siuo metu saugomi vietiniame kompiuteryje.

Viesa atsisiuntimo nuoroda dar nesukurta.
Vien GitHub projekto kopijoje svoriu nera.

Pries paskelbiant reikia patikrinti platinimo teises.

Tyrimo svoriai patikrinti pakete, taciau ne visi
fiziskai atkurti patikros metu.

Sioje patikroje modeliu inferencija nevykdyta.

Atrinktas registras gali neapimti visu istoriniams
eksperimentams reikalingu kontroliniu tasku.

Naudoti tik patikimus modeliu svoriu failus.
