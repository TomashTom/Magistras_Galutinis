> **Dabartinis V7 procesas:** žr. [V7 atkūrimą](V7_REPRODUCTION.md). Toliau išsaugota istorinė V6 informacija.

# Eksperimentu atkuriamumas

## 1. Atkuriamumo lygiai

Numatyti trys projekto atkuriamumo lygiai:

- A: galutines sistemos paleidimas su ismokytais modeliais.
- B: vertinimo rinkiniu ir eksperimentu atkurimas.
- C: mokymo rinkiniu atkurimas ir istoriniu eksperimentu kartojimas.

Siu lygiu praktines patikros apimtis skiriasi.

Vietineje aplinkoje patikrintas duomenu rinkiniu atkurimas,
sistemos svoriu atkurimas ir diagnostiniu metriku perskaiciavimas.

Visu istoriniu eksperimentu vykdymas is svarios GitHub
projekto kopijos dar nepatikrintas.

## 2. Tyrimo eiga

| Etapas | Eksperimentas |
|---|---|
| 1 | DATASET_PREPARATION |
| 2 | MODEL_TRAINING |
| 3 | PRETRAINED_WEIGHTS |
| 4 | INDIVIDUAL_MODEL_EXPERIMENTS |
| 5 | COMPONENT_OPTIMIZATION |
| 6 | FULL_FUSION_V6 |
| 7 | PRIMARY_AND_ADDITIONAL_EVALUATION |
| 8 | POOLED_EVALUATION |
| 9 | ANATOMY_EVALUATION |
| 10 | ERROR_ANALYSIS_AND_METHOD_COMPARISON |

## 3. Duomenu ir modeliu paruosimas

Pirmiausia susipazinti su dokumentais:

- [Duomenu rinkiniai](DATASETS.md)
- [Modeliu mokymas](MODEL_TRAINING.md)
- [Ismokytu modeliu svoriai](PRETRAINED_WEIGHTS.md)

Paruosimo programos saugomos reproduce kataloge.

Istorinese mokymo ir vertinimo programose gali reiketi
pritaikyti vietinius kelius bei duomenu ikelimo logika.

## 4. Vertinimo programos

| Rinkinys | Programa arba kilme |
|---|---|
| TEST212 | evaluate_fusion_v6_test212_live.py |
| TEST289 | evaluate_fusion_v6_test_extension289_amended_live.py |
| TEST515 | evaluate_fusion_v6_test515_live.py |
| TEST501 | evaluate_fusion_v6_test501.py |
| TEST1016 | evaluate_fusion_v6_test1016.py |
| TEST50 | evaluate_fusion_v6_test50.py |
| TEST514 | Subset of TEST515 |
| TEST1015 | Subset of TEST1016 |

Tikslus programu keliai ir SHA256 sumos pateikti:

`reproduce/experiments/final_evaluation_programs.json`

TEST289 naudojama pataisyta vertinimo programa.

TEST514 ir TEST1015 yra jautrumo analizes poaibiai.
TEST501 ir TEST1016 yra jungtiniai vertinimo rinkiniai.

## 5. Diagnostiniu metriku perskaiciavimas

Vykdyti pagrindiniame projekto kataloge:

    python -m pip install scikit-learn==1.9.1

    python reproduce/recalculate_final_metrics.py --output results/recalculated_metrics

Rezultatu katalogas neturi egzistuoti.

Naudojamos issaugotos referencines klases, prognozes
ir luzio tikimybes. Tikrinamos prognoziu failu SHA256 sumos.

GPU, rentgenogramos ir modeliu svoriai nereikalingi.

Komanda perskaiciuoja metrikas is issaugotu prognoziu.
Modeliu inferencija nevykdoma.

## 6. Optimizavimo artefaktai

Naudojama programa:

`reproduce/prepare_optimization_artifacts.py`

Ji atkuria registruotus Classifier MIX, Detector MIX,
Anatomy MIX, Grad-CAM MIX ir Zone Fusion artefaktus.

Artefaktu atkurimas nera viso optimizavimo pakartojimas.

## 7. Eksperimentu registrai

- `reproduce/experiments/experiment_program_registry.csv`
- `reproduce/experiments/experiment_workflow.json`
- `reproduce/experiments/final_evaluation_programs.json`
- `reproduce/experiments/full_fusion_v6_method_summary.json`
- `reproduce/experiments/diagnostic_prediction_manifest.json`

## 8. Apribojimai

- Ne visos istorinio mokymo sasajos patvirtintos.
- Ne visos duomenu ikelimo programos praktiskai patikrintos.
- Visas optimizavimas pakartotinai nevykdytas.
- Diagnostiniu metriku programa neperskaiciuoja lokalizavimo ir segmentavimo metriku.
- Isorinis modeliu paketu prieinamumas dar neuztikrintas.
- Platinimo teises turi buti patikrintos.
- Klinikinis validavimas neatliktas.

Metodologiniai apribojimai pateikti FULL_FUSION_V6.md ir RESULTS.md.
