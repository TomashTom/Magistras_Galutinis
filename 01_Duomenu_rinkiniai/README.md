# Duomenu rinkiniu dokumentacija

## Paskirtis

Saugoma pirminiu ir isvestiniu duomenu rinkiniu
dokumentacija, anotaciju kilme, duomenu versijos,
kokybes auditai ir testavimo imciu sudetis.

## Pagrindiniai duomenu saltiniai

- MURA
- PediaSHF
- Mendeley
- BoneFract
- FracAtlas

## Duomenu nepriklausomumas

Tikslus vaizdu sutapimai vertinti SHA256 metodu.
Papildomai naudoti ankstesni pHash ir dHash auditai,
rankine vizualine perziura ir pacientu identifikatoriai.

Patikrintu nauju TRAIN ir VALID rinkiniu tikslus
persidengimas su NEW212 nenustatytas.

SHARED117 imtyje nustatyti du nauju klasifikavimo
rinkiniu pacientu persidengimo atvejai.

Visiskas pacientu nepriklausomumas ir transformuotu
dublikatu nebuvimas nepatvirtinti.

## Testavimo imtys

- TEST212: pagrindinis fiksuotas testas.
- TEST289: papildomas tiriamasis testas.
- TEST501: TEST212 ir TEST289 junginys.
- TEST515: papildomas retrospektyvus testas.
- TEST514: TEST515 jautrumo analizes poimtis.
- TEST1016: TEST501 ir TEST515 junginys.
- TEST1015: jungtine jautrumo analizes imtis.

Jungtines imtys nelaikomos papildomais nepriklausomais
testavimo eksperimentais.

## Failu saugojimas

Originalus failai neperkeliami ir neistrinami.
Kopijos tikrinamos SHA256 kontrolinemis sumomis.
Islaikoma originali saltiniu katalogu struktura.

Rentgenogramos, modeliu svoriai ir kaukiu vaizdai
siame etape nedubliuojami.

Automatinis dokumentu surinkimas negarantuoja,
kad visi metodiniai saltiniai jau surasti.
