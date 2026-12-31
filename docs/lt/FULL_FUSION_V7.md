# Full Fusion V7

## Galutinis metodas

- V7_K5_ABCD_HGB (HistGradientBoostingClassifier)
- 84 požymiai, diagnostinio sprendimo slenkstis 0,30.
- Klasifikavimas: MIX_G (ConvNeXt-Tiny ir EfficientNetV2-S).
- Detektavimas: MIX_FULL_HYBRID.
- Anatomijos segmentavimas: MIX_E.
- Paaiškinamumas: CAM_A.
- Anatominių zonų nustatymas: Z08_FULL_EQUAL.

K5 pasirinktas retrospektyviai. K2 išlieka iš anksto numatytu
pirminiu eksperimentiniu kandidatu.

## TEST1016 rezultatai

| Rodiklis | Rezultatas |
|---|---:|
| Tikslumas | 87,70 % |
| Jautrumas | 85,14 % |
| Specifiškumas | 89,53 % |
| F1 | 85,24 % |
| ROC-AUC | 0,9270 |
| TP / TN / FP / FN | 361 / 530 / 62 / 63 |

## Sistemos patikra

- Gyvos inferencijos regresija: 1016 vaizdų, PASS.
- Patikrinta 86 360 požymių reikšmių.
- Požymių neatitikimų pagal toleranciją: 0.
- Diagnostinių sprendimų neatitikimų: 0.
- API: 6 vaizdai, 24 vizualizacijos, PASS.

## Paleidimas

Paruošus .NET, SQL Server, Python aplinką ir originalius
neuroninių tinklų svorius, sistemos kataloge vykdyti:

    ./Start_System_V7.ps1

Sustabdymui:

    ./Stop_System_V7.ps1

V6 sistema išsaugota.

## Atkūrimas

- reproduce/publication_v7: lentelės ir grafikai LT/EN.
- reproduce/v7_method_artifacts: užfiksuoti metodai.
- python reproduce/restore_v7_method_artifacts.py
- Eksperimentų skriptai: Full_Fusion_V7_Experimental/scripts.

Reikia autorizuotų pirminių duomenų ir originalių modelių svorių.

## Ribotumai

K5 pasirinkimas informuotas TEST rezultatais.
Nepriklausomas patvirtinamasis vertinimas neatliktas.
Visiška pacientų lygmens nepriklausomybė neįrodyta.
Statistinis pranašumas prieš MIX_G nenustatytas.
Sistema yra mokslinio tyrimo prototipas.
Klinikinė validacija neatlikta.
