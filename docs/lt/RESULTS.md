> **Dabartinis V7 procesas:** žr. [V7 atkūrimą](V7_REPRODUCTION.md). Toliau išsaugota istorinė V6 informacija.

# Galutiniai diagnostiniai rezultatai

## 1. Patikrintos klasifikavimo metrikos

| Rinkinys | Vaizdai | Accuracy | Sensitivity | Specificity | Precision | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| TEST212 | 212 | 81.60% | 68.87% | 94.34% | 92.41% | 78.92% | 0.8916 |
| TEST289 | 289 | 57.79% | 79.37% | 51.77% | 31.45% | 45.05% | 0.7330 |
| TEST501 | 501 | 67.86% | 72.78% | 65.36% | 51.68% | 60.44% | 0.7725 |
| TEST515 | 515 | 95.73% | 92.16% | 99.23% | 99.16% | 95.53% | 0.9862 |
| TEST514 | 514 | 95.72% | 92.13% | 99.23% | 99.15% | 95.51% | 0.9861 |
| TEST1016 | 1016 | 81.99% | 84.43% | 80.24% | 75.37% | 79.64% | 0.9137 |
| TEST1015 | 1015 | 81.97% | 84.40% | 80.24% | 75.32% | 79.60% | 0.9135 |

## 2. Klaidu matricos

| Rinkinys | Teigiami | Neigiami | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| TEST212 | 106 | 106 | 73 | 100 | 6 | 33 |
| TEST289 | 63 | 226 | 50 | 117 | 109 | 13 |
| TEST501 | 169 | 332 | 123 | 217 | 115 | 46 |
| TEST515 | 255 | 260 | 235 | 258 | 2 | 20 |
| TEST514 | 254 | 260 | 234 | 258 | 2 | 20 |
| TEST1016 | 424 | 592 | 358 | 475 | 117 | 66 |
| TEST1015 | 423 | 592 | 357 | 475 | 117 | 66 |

## 3. Papildomos metrikos

| Rinkinys | Balanced accuracy | Average precision | Brier score |
|---|---:|---:|---:|
| TEST212 | 0.8160 | 0.9202 | 0.1442 |
| TEST289 | 0.6557 | 0.5373 | 0.2996 |
| TEST501 | 0.6907 | 0.7532 | 0.2339 |
| TEST515 | 0.9569 | 0.9890 | 0.0371 |
| TEST514 | 0.9568 | 0.9889 | 0.0372 |
| TEST1016 | 0.8234 | 0.9182 | 0.1341 |
| TEST1015 | 0.8232 | 0.9179 | 0.1342 |

## 4. Rinkiniu interpretavimas

- TEST212: pagrindinis vertinimas.
- TEST289: papildomas tiriamasis vertinimas.
- TEST515: retrospektyvus vertinimas.
- TEST514: TEST515 jautrumo analizes poaibis.
- TEST501: sujungti TEST212 ir TEST289.
- TEST1016: sujungti TEST212, TEST289 ir TEST515.
- TEST1015: jungtinis vertinimas naudojant TEST514 vietoje TEST515.
- TEST50: atskiras anatomijos segmentavimo vertinimo poaibis.

Jungtiniai rinkiniai nera papildomi nepriklausomi eksperimentai.

TEST50 neitrauktas i diagnostines klasifikavimo lenteles.

## 5. Rezultatu patikra

Visu septyniu diagnostiniu rinkiniu metrikos perskaiciuotos
is issaugotu prognoziu.

Patikrinta rinkiniu sudetis, referencines klases ir
dvejetainio sprendimo slenkstis.

Istorines klaidu matricos ir ROC-AUC reiksmes patikrintos
pagal nustatyta skaitine tolerancija.

Originalus TEST212 tiesioginio vertinimo failas pasirinktas
kaip pagrindinis prognoziu saltinis.

Du alternatyvus failai patvirtinti kaip skaitiskai lygiaverciai.

Patikros busena: PASS.

Patikros klaidos: 0.

## 6. Interpretavimo apribojimai

TEST289 anotacijos nera nepriklausomai patvirtintos ekspertu.

TEST515 teigiamu atveju anatominiu zonu referencines
anotacijos yra ribotos.

Galutinio Anatomy MIX validavimo rinkinio sudetis sutampa
su penkiais TEST212 ir sesiais TEST515 vaizdais.

Tiksli sutapimo itaka metodo atrankai nenustatyta.

Rezultatai apibudina vertintus mokslinio tyrimo rinkinius.
Jie nepatvirtina klinikinio diagnostinio veiksmingumo.

## 7. Metriku perskaiciavimas

    python reproduce/recalculate_final_metrics.py --output results/recalculated_metrics

Diagnostines metrikos atkuriamos is issaugotu prognoziu,
o ne naujai vykdomos modeliu inferencijos.

Lokalizavimo, anatomijos segmentavimo ir Grad-CAM
metrikoms reikalingos atitinkamos vertinimo programos.
