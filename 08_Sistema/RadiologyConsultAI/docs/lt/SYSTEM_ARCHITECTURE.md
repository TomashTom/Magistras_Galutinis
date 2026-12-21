# RadiologyConsultAI sistemos architektūra

[Pagrindinė dokumentacija](../../README_LT.md) | [English](../en/SYSTEM_ARCHITECTURE.md)

## 1. Architektūros principas

Sistema sudaryta iš ASP.NET Core žiniatinklio programos, FastAPI dirbtinio intelekto paslaugos, SQL Server duomenų bazės ir Full Fusion V6 metodo.

Pagrindiniai komponentai atskirti pagal atsakomybę.

## 2. ASP.NET Core komponentai

| Projektas | Paskirtis |
|---|---|
| RadiologyConsultAI.Web | Naudotojo sąsaja ir HTTP užklausos |
| RadiologyConsultAI.Application | Taikomosios logikos sluoksnis |
| RadiologyConsultAI.Domain | Dalykinės srities modeliai |
| RadiologyConsultAI.Infrastructure | Duomenų saugojimas ir infrastruktūra |

Visi keturi projektai naudoja net8.0 platformą.

## 3. FastAPI paslauga

Pagrindiniai failai ir katalogai:

- main.py – FastAPI programos įėjimo taškas.
- fusion_v6_adapter.py – Full Fusion V6 integracija.
- fusion_v6_visualization.py – rezultatų vizualizavimas.
- fusion_v6/ – DI metodas, modeliai ir konfigūracijos.

| HTTP metodas | Adresas | Paskirtis |
|---|---|---|
| GET | /health | DI paslaugos būsenos patikra |
| POST | /api/analyze | Rentgenogramos analizė |
| GET | /outputs/... | Sugeneruotų DI vizualizacijų pateikimas |

ASP.NET perduoda rentgenogramą FastAPI paslaugai naudodama HTTP multipart užklausą.

FastAPI grąžina struktūruotus JSON analizės rezultatus ir vizualizacijų adresus.

## 4. Full Fusion V6 metodas

Full Fusion V6 sujungia skirtingas giliojo mokymosi modelių grupes.

### 4.1. Classifier MIX

Naudojamas aštuonių klasifikavimo modelių heterogeninis ansamblis.

Architektūrų šeimos:

- ConvNeXt-Tiny.
- EfficientNetV2-S.
- ResNet50.
- Swin-Tiny.

Modelių tikimybės derinamos naudojant F1 rodikliu pagrįstus svorius.

Pasirinktas klasifikavimo slenkstis: 0,56.

### 4.2. Detector MIX

Naudojami keturi objektų aptikimo modeliai:

- YOLOv8s V5-C.
- YOLO11s V5-C.
- YOLO26s V5-C.
- Faster R-CNN V5-A.

Detektorių rezultatai derinami naudojant pasirinktą EXPECTED_IOU metodą.

### 4.3. Anatomy MIX

Naudojami trys anatomijos segmentavimo modeliai:

- A5_V5_Original.
- A6_V5_Refined.
- A7_V5_Refined_V2.

Anatominė informacija naudojama galimos lūžio lokalizacijos vertinimui ir anatominės srities nustatymui.

### 4.4. Grad-CAM

Pasirinktas CAM_A metodas, pagrįstas V5 DenseNet161 D klasifikatoriumi.

Naudojamas kelių sluoksnių aktyvacijos žemėlapių derinimas ir anatominės informacijos integravimas.

Grad-CAM pateikia modelio aktyvacijos vizualizaciją, tačiau savaime nepatvirtina lūžio.

### 4.5. Anatominės srities nustatymas

Pasirinktas Z08_FULL_EQUAL metodas.

Derinami trys įrodymų šaltiniai:

- Aptikimo stačiakampio ir anatomijos persidengimas.
- Atstumu pagrįstas anatominės srities įvertinimas.
- Grad-CAM aktyvacijos informacija.

Naudojami vienodi pradiniai svoriai.

Vertinamos proksimalinė, diafizės ir distalinė žastikaulio sritys.

## 5. Rentgenogramos analizės eiga

1. Gydytojas įkelia rentgenogramą.
2. ASP.NET perduoda vaizdą FastAPI paslaugai.
3. Full Fusion V6 atlieka DI analizę.
4. Sugeneruojami struktūruoti rezultatai ir vizualizacijos.
5. ASP.NET gauna analizės rezultatus.
6. Rezultatai ir artefaktų adresai išsaugomi duomenų bazėje.
7. Gydytojas peržiūri analizę ir rengia galutinę išvadą.

## 6. Duomenų saugojimas

Naudojama atskira SQL Server duomenų bazė: RadiologyConsultAI_FusionV6.

Pagrindinės duomenų esybės:

- Patients.
- MedicalCases.
- MedicalImages.
- AIAnalyses.
- AIAnalysisArtifacts.

DI vizualizacijos saugomos failų sistemoje, o duomenų bazėje saugomi analizės rezultatai ir susijusių artefaktų adresai.

## 7. Sistemos savarankiškumas

Full Fusion V6 vykdymui naudojami vietiniai modeliai, konfigūracijos ir algoritmai.

Python DI paslaugai sukurta atskira virtualioji aplinka.

Modelių ir konfigūracijų vientisumui tikrinti naudojamos SHA-256 kontrolinės sumos.

Papildomas Python vykdymo aplinkos prieigos kontrolės mechanizmas riboja prieigą prie ankstesnio tyrimo katalogų.

Šis mechanizmas nėra operacinės sistemos lygmens izoliacija.

## 8. Sistemos gyvavimo ciklo valdymas

Start_System.ps1:

- Patikrina paleidimo sąlygas ir SQL duomenų bazę.
- Sukompiliuoja ASP.NET programą.
- Paleidžia FastAPI paslaugą.
- Patikrina DI paslaugos būseną.
- Paleidžia ASP.NET programą.
- Užregistruoja veikiančius procesus.

Stop_System.ps1:

- Patikrina registruotų procesų tapatybę.
- Kontroliuojamai sustabdo ASP.NET ir FastAPI.
- Patikrina prievadų prieinamumą.
- Patikrina išjungimo žurnalus.
- Patikrina galutinį Python prieigos auditą.
- Išsaugo išjungimo ataskaitą.

## 9. Architektūros apribojimai

Sistema sukurta kaip lokaliai veikiantis akademinis prototipas.

Gamybinės aplinkos diegimas, klinikinė validacija, išsamus kibernetinio saugumo vertinimas ir perkeliamumas į kitą kompiuterį nėra patvirtinti.
