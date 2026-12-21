# Full Fusion V6

## Galutinis metodas

1. MIX_B - astuoni heterogeniniai klasifikatoriai.
2. MIX_FULL_HYBRID - keturi luziu detektoriai.
3. CAM_A - Grad-CAM sluoksniu derinimas ir anatomine korekcija.
4. MIX_E - trys anatomijos segmentavimo modeliai.
5. Z08_FULL_EQUAL - anatomines zonos nustatymas.

## Diagnostinis sprendimas

Fiksuotas klasifikavimo slenkstis: 0.56.

Galutinis diagnostinis sprendimas priklauso
nuo klasifikavimo komponento.

Detektoriaus ir Grad-CAM rezultatai automatiskai
nepakeicia neigiamo diagnostinio sprendimo.

## Anatomines zonos nustatymas

Derinami trys informacijos saltiniai:

- BBox ir anatomines kaukes persidengimas.
- Atstumu pagrindu apskaiciuota informacija.
- CAM_A Top-1 tasko anatomine informacija.

Naudojami vienodi prieinamu nenuliniu saltiniu
svoriai, normalizuojant ju indeli.

Atstumo palaikymo mastelis: 0.05.

## Atsekamumas

Issaugoma uzfiksuota konfiguracija, vykdymo
kodas ir modeliu svoriu kontroliniu sumu registras.

Aprasymas yra dokumentacijos santrauka.
Originalus vykdymo kodas ir konfiguracija
yra pagrindiniai techniniai saltiniai.

## Apribojimai

Klinikinis validavimas neatliktas.
Ne visi mokymo rinkiniu susiejimai patvirtinti.
Modeliu svoriai siame etape nekopijuojami.
