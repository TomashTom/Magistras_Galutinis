# RadiologyConsultAI techninis patikrinimas

[Pagrindinė dokumentacija](../../README_LT.md) | [English](../en/SYSTEM_VERIFICATION.md)

## 1. Patikrinimo tikslas

Patikrinti, ar Full Fusion V6 metodas sėkmingai integruotas į RadiologyConsultAI sistemą ir veikia naudodamas vietinius sistemos išteklius.

Patikrinimas apima DI vykdymo aplinką, FastAPI, ASP.NET, SQL integraciją ir sistemos paleidimo bei išjungimo procesus.

## 2. Pagrindinės ataskaitos

Ataskaitos saugomos deployment_tools kataloge.

| Ataskaita | Būsena |
|---|---|
| independent_python_final_verification.json | PASS |
| ai_runtime_independence_final_verification.json | PASS |
| integrated_system_runtime_verification.json | PASS |
| integrated_fastapi_regression_verification.json | PASS |
| end_to_end_functional_verification.json | PASS |
| system_shutdown_verification.json | PASS |

## 3. Funkcinio testavimo rezultatai

| Patikrinimas | Rezultatas |
|---|---|
| DI paslaugos būsenos patikros | 11/11 |
| Regresijos testavimo atvejai | 5/5 |
| Regresijos patikros | 35/35 |
| Regresijos vizualizacijos | 20/20 |
| SQL ir DI rezultatų atitikties patikros | 13/13 |
| Svetainės analizės vizualizacijos | 4/4 |

Regresijos testai vertina rezultatų atkuriamumą ir integracijos korektiškumą.

Jie nėra nepriklausomas diagnostinio tikslumo ar klinikinio tinkamumo vertinimas.

## 4. Visos sistemos funkcinis patikrinimas

Patikrintas vienas svetainėje sukurtas medicininis atvejis, apimantis:

- Paciento ir medicininio atvejo sąsają.
- Rentgenogramos įkėlimą.
- FastAPI analizės atlikimą.
- DI rezultatų saugojimą SQL duomenų bazėje.
- Tikrintų DI rezultatų laukų atitiktį.
- Keturių vizualizacijų pateikimą.

Patikrinimas neapėmė visų galimų sistemos naudojimo scenarijų.

## 5. Sistemos paleidimas ir išjungimas

Paskutinio sėkmingo paleidimo metu patvirtinta:

- ASP.NET kompiliavimas.
- FastAPI veikimas.
- Full Fusion V6 būsenos patikros.
- SQL duomenų bazės prieinamumas.
- Svetainės HTTP atsakas.
- Procesų registravimas.

Paskutinio sėkmingo išjungimo metu patvirtinta:

- Registruotų procesų tapatybė.
- ASP.NET ir FastAPI procesų sustabdymas.
- 5027 ir 8000 prievadų atlaisvinimas.
- SQL Server veikimo išsaugojimas.
- Kontroliuojamas sistemos išjungimas.
- Sėkmingas galutinis Python prieigos auditas.
- Audito metu užregistruota nulis užblokuotų išorinės prieigos bandymų.
- Priverstinis procesų nutraukimas nenaudotas.

Paleidimo ir išjungimo rezultatai: PASS.

## 6. Patikrinimo apimtis ir apribojimai

- Patikrinta konkreti Windows vykdymo aplinka.
- Python prieigos auditas neapima visų operacinės sistemos ir vietinio kodo operacijų.
- Sistemos perkeliamumas dar nepatvirtintas.
- Regresijos testų rezultatai nėra diagnostinio tikslumo rodikliai.
- Vizualizacijų techninis vientisumas nėra jų medicininio tikslumo patvirtinimas.
- Klinikinė validacija neatlikta.

## 7. Išvada

Atlikti techniniai patikrinimai pagrindžia Full Fusion V6 integracijos ir sistemos veikimo korektiškumą testuotoje aplinkoje bei apimtyje.

Atskiri sėkmingų testų rezultatai išsaugoti JSON ataskaitose.

Bendras automatinis paleidimo ir išjungimo testo apvalkalas užstrigo terminale, todėl galutinė būsenos išvada pagrįsta atskiromis sėkmingomis paleidimo ir išjungimo patikromis.

Funkcinis ir sistemos gyvavimo ciklo patikrinimai atlikti atskirose testavimo sesijose.

Sistema vertinama kaip akademinis prototipas.
