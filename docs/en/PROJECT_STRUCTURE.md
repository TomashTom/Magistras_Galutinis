> **Current V7 workflow:** see [V7 reproduction](V7_REPRODUCTION.md). Historical V6 information is preserved below.

# Project structure

## Main directories

| Directory | Purpose |
|---|---|
| `docs/en/` | English documentation |
| `docs/lt/` | Lithuanian documentation |
| `reproduce/` | Reproduction programs and registries |
| Project root | Organized final research archive |
| Historical research workspace | Not included as a separate workspace |

## Final research archive

Directories in the standalone project root:

| Directory | Purpose |
|---|---|
| `00_Darbo_eiga` | Research progress |
| `01_Duomenu_rinkiniai` | Datasets |
| `02_Modeliu_mokymas` | Model training |
| `03_Eksperimentiniai_tyrimai` | Experiments |
| `04_Pasiulytas_metodas` | Proposed method |
| `05_End_to_End_vertinimas` | End-to-end evaluation |
| `06_Klaidu_analize` | Error analysis |
| `07_Galutiniai_rezultatai` | Final results |
| `08_Sistema` | Final application |
| `09_Sistemos_projektavimas` | System design |
| `10_Sistemos_testavimas` | System testing |
| `11_Magistrinis_darbas` | Master's thesis |
| `12_Gynimas` | Thesis defense |
| `13_Seno_ir_naujo_tyrimo_palyginimas` | Method comparison |

## Reproduction directory

| Directory | Purpose |
|---|---|
| `reproduce/datasets/` | Dataset membership and reconstruction registries |
| `reproduce/models/` | Model and weight registries |
| `reproduce/experiments/` | Experiment workflow and diagnostic results |
| `reproduce/system/` | System installation references |

## Local artifacts

Large datasets, checkpoints, runtime caches and generated
outputs may exist only in the local research environment.

The local directory structure does not guarantee that all
files are available in the GitHub repository.

See [Quick start](QUICK_START.md) and [Datasets](DATASETS.md).
