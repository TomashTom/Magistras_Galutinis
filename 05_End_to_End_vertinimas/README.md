# End-to-end vertinimas

## Pagrindinis testas

TEST212 yra pagrindine fiksuota vertinimo imtis.

## Papildomas vertinimas

TEST289 - tiriamasis papildomu saltiniu testas.
TEST515 - retrospektyvus papildomas vertinimas.
TEST514 - TEST515 jautrumo analizes poimtis.

## Jungtines imtys

TEST501 = TEST212 + TEST289.
TEST1016 = TEST501 + TEST515.
TEST1015 = TEST501 + TEST514.

Jungtines imtys nera papildomi nepriklausomi
testavimo eksperimentai.

## Metodika

Naudojama ta pati uzfiksuota Fusion V6 versija.
Diagnostinis slenkstis nekeiciamas.

Testavimo rezultatai nenaudojami naujam
modeliu pasirinkimui ar optimizavimui.

## Apribojimai

Ne visoms imtims prieinamos BBox anotacijos.
Ne visoms imtims patvirtintos anatomines zonos.

TEST515 zonu metrikos nepateikiamos kaip
patvirtintas anatomines klasifikacijos vertinimas.

Visiskas pacientu ir transformuotu dublikatu
nepriklausomumas nepatvirtintas.

Atskaitos metrikos turi buti sutikrintos su
originaliais vertinimo failais.
