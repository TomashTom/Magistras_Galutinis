# Modeliu mokymo dokumentacija

## Paskirtis

Saugomi senojo ir naujojo tyrimo modeliu mokymo
parametrai, konfiguruotes, mokymo istorija,
grafikai ir programinio kodo saltiniai.

## Klasifikatoriai

DenseNet161 ir velesni V2, V3, V4 bei V5 eksperimentai.
Heterogenines architekturos: ConvNeXt-Tiny,
EfficientNetV2-S, ResNet50 ir Swin-Tiny.

## Detektoriai

YOLOv8s, YOLO11s, YOLO26s ir Faster R-CNN.

## Anatomijos segmentavimas

YOLOv8s-seg modeliu evoliucija, duomenu rinkiniu
pletra ir anotaciju tikslinimas.

## Galutinis metodas

Full Fusion V6 naudoja:

- Classifier MIX_B: 8 klasifikatoriai.
- Detector MIX_FULL_HYBRID: 4 detektoriai.
- Anatomy MIX_E: 3 segmentavimo modeliai.
- CAM_A: atskiras DenseNet pagrindu veikiantis
  Grad-CAM komponentas.
- Z08_FULL_EQUAL: anatomines zonos derinimas.

## Modeliu kilme

Senojo DenseNet161 mokymo rinkinio kilme
patvirtinta SHA256 kontrolinemis sumomis.

Galutiniu modeliu svoriu registre surastos
visos 37 nuorodos ir 27 unikalus fiziniai failai.

Ne visos nuorodos priklauso galutinei sistemai.
Ne visu modeliu susiejimas su konkreciais
mokymo rinkiniais galutinai patvirtintas.

## Atkurimo principai

Issaugomi originalus mokymo konfiguraciju failai,
hiperparametru irodymai ir kandidatiniu mokymo
skriptu kopijos.

Skripto egzistavimas savaime neirodo, kad butent
jis buvo panaudotas konkretiems svoriams ismokyti.

Modeliu svoriai siame etape nekopijuojami.
Originalus rezultatai ir modeliai nekeiciami.
