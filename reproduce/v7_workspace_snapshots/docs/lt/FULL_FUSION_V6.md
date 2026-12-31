# Full Fusion V6

## 1. Paskirtis

Full Fusion V6 sujungia luzio klasifikavima, objektu
detektavima, anatomijos segmentavima ir paaiskinama
lokalizavima zastikaulio rentgenogramu analizei.

## 2. Pasirinkti komponentai


| Component | Selected method |
|---|---|
| Classifier | MIX_B |
| Classifier aggregation | F1_WEIGHTED |
| Classification threshold | 0.56 |
| Classifier count | 8 |
| Detector | MIX_FULL_HYBRID |
| Detector count | 4 |
| Anatomy | MIX_E |
| Primary anatomy model | A7_V5_Refined_V2 |
| Grad-CAM | CAM_A |
| Grad-CAM classifier | V5_DenseNet_D |
| Zone fusion | Z08_FULL_EQUAL |


## 3. Veikimo logika

1. Klasifikatoriu ansamblis apskaiciuoja luzio tikimybe.
2. Dvejetainiam sprendimui naudojamas 0,56 slenkstis.
3. Detektoriu ansamblis pateikia luzio lokalizavimo informacija.
4. Anatomy MIX nustato anatomines sritis.
5. CAM_A pateikia aktyvaciju lokalizavimo informacija.
6. Zone Fusion sujungia turimus anatomines zonos pozymius.
7. Sistema pateikia rezultata ir paaiskinamas vizualizacijas.

Dvejetaini luzio sprendima nustato klasifikatoriu ansamblis.
Lokalizavimo informacija savarankiskai jo nepakeicia.

## 4. Anatomines zonos nustatymas

Z08_FULL_EQUAL naudoja tris informacijos saltinius:

- Detektuotos srities persidengimo su anatomija dali.
- Atstumu pagrysta anatomine informacija.
- CAM_A Top-1 tasko anatomines srities informacija.

Visiems trims saltiniams priskirti vienodi 1/3 svoriai.

Normalizavima, trukstamu pozymiu apdorojima ir lygiuju
sprendima apibrezia originali vykdomoji konfiguracija.

## 5. Konfiguracija

Metodo santrauka saugoma:

`reproduce/experiments/full_fusion_v6_method_summary.json`

Santrauka nepakeicia originaliu vykdomuju konfiguraciju
ir programinio kodo.

## 6. Metodologiniai apribojimai

Galutine Anatomy MIX konfiguracija nurodo validavimo
rinkini, kuriame yra penki TEST212 ir sesi TEST515 vaizdai.

Tai patvirtintas rinkiniu sudeties sutapimas.
Tiksli jo itaka metodo atrankai ar optimizavimui nenustatyta.

Tai nera neuroniniu tinklu mokymo duomenu sutapimo irodymas.

Apribojimas aktualus lokalizavimo ir anatomines zonos vertinimui.

Dvejetainis luzio sprendimas grindziamas klasifikatoriais,
o ne tiesiogiai Anatomy MIX rezultatais.

Visu vertinimo rinkiniu nepriklausomumas pacientu lygmeniu
nera visiskai patvirtintas.

Metodas yra mokslinio tyrimo prototipas.
Klinikinis validavimas neatliktas.
