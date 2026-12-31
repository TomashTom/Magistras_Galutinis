# RadiologyConsultAI — Full Fusion V7


## CPU and NVIDIA CUDA support (v1.2.0)

NVIDIA GPU hardware is optional for Full Fusion V7.

Automatic device selection:
    .\Setup.ps1 -Group SYSTEM -Device AUTO

CPU-only installation:
    .\Setup.ps1 -Group SYSTEM -Device CPU

NVIDIA CUDA installation:
    .\Setup.ps1 -Group SYSTEM -Device CUDA

Start and stop:
    .\Start.ps1
    .\Stop.ps1

CPU operation was verified using six test images.
All six diagnostic decisions matched the CUDA reference.
Five scores matched exactly; maximum difference: 0.014081244.
Full TEST1016 equivalence on CPU has not been verified.
Published scientific reproduction results remain CUDA-based.
Full Fusion V6 requires CUDA.

The archived scientific release remains v1.1.0:
https://doi.org/10.5281/zenodo.25829602


[![DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25482633-blue)](https://doi.org/10.5281/zenodo.25482633)

[English](README.md) | [Lietuvių](README_LT.md)

Tomaš Smolskij — VILNIUS TECH

## Overview

Master's research on humerus fracture detection, localization
and anatomical zone identification in radiographs using deep
learning and model fusion.

The current system uses Full Fusion V7 by default.
Full Fusion V6 remains available for historical comparison.

## Proposed method

| Component / Komponentas | Method / Metodas |
|---|---|
| Classification | MIX_G |
| Detection | MIX_FULL_HYBRID |
| Anatomy | MIX_E |
| Grad-CAM | CAM_A |
| Zone fusion | Z08_FULL_EQUAL |
| Diagnostic method | V7_K5_ABCD_HGB |
| Features | 84 |
| Decision threshold | 0.30 |

K5 was selected retrospectively. K2 remains the prespecified
experimental comparator. Scores are not calibrated clinical
probabilities.

## Reproduced diagnostic results

| Dataset | Images | V6 accuracy | V7 accuracy | V7 sensitivity | V7 specificity | V7 F1 | V7 ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| TEST212 | 212 | 81.60% | 79.25% | 69.81% | 88.68% | 77.08% | 0.8561 |
| TEST289 | 289 | 57.79% | 79.24% | 74.60% | 80.53% | 61.04% | 0.8040 |
| TEST501 | 501 | 67.86% | 79.24% | 71.60% | 83.13% | 69.94% | 0.8128 |
| TEST515 | 515 | 95.73% | 95.92% | 94.12% | 97.69% | 95.81% | 0.9838 |
| TEST514 | 514 | 95.72% | 95.91% | 94.09% | 97.69% | 95.79% | 0.9837 |
| TEST1016 | 1016 | 81.99% | 87.70% | 85.14% | 89.53% | 85.24% | 0.9270 |
| TEST1015 | 1015 | 81.97% | 87.68% | 85.11% | 89.53% | 85.21% | 0.9268 |

The pooled datasets overlap and are not independent replications.
TEST212 accuracy decreased compared with V6.

## Reproducibility

- Standalone installation from verified local Zenodo packages.
- 27 system neural-network checkpoints restored.
- 1,088 research workspace files restored.
- V6 historical metrics recalculated.
- 1,016/1,016 V7 live inference images verified.
- Zero individual score or decision mismatches.
- Maximum absolute score difference: 0.0.
- Seven diagnostic dataset metrics reproduced.

## Quick start

Requirements: Windows, PowerShell, Git, Python 3.12,
.NET 8 SDK, local SQL Server, SQLCMD, EF CLI 8.0.22
and compatible NVIDIA CUDA hardware.

    git clone https://github.com/TomashTom/Magistras_Galutinis.git
    cd Magistras_Galutinis
    .\Setup.ps1 -Group SYSTEM
    .\Start.ps1

Website: http://localhost:5027

    .\Stop.ps1

Historical V6:

    .\Start.ps1 -Version V6

## Research reproduction

    .\Reproduce.ps1 -Mode METRICS
    .\Reproduce.ps1 -Mode V7_WORKSPACE

See the [V7 reproduction guide](docs/en/V7_REPRODUCTION.md)
for full live diagnostic reproduction.

## Archives and citation

[Zenodo research archives](https://doi.org/10.5281/zenodo.25482633).

The existing DOI identifies the previous published release,
whose datasets and pretrained weights support the verified V7 evaluation.

[Software releases](https://github.com/TomashTom/Magistras_Galutinis/releases)
| [Authors](AUTHORS.md)
| [Citation](CITATION.md)
| [License](LICENSE)

## Documentation

- [V7 installation and reproduction](docs/en/V7_REPRODUCTION.md)
- [V7 methodology](docs/en/FULL_FUSION_V7.md)
- [Historical V6 methodology](docs/en/FULL_FUSION_V6.md)
- [Project structure](docs/en/PROJECT_STRUCTURE.md)
- [Datasets](docs/en/DATASETS.md)
- [Model training](docs/en/MODEL_TRAINING.md)
- [Pretrained weights](docs/en/PRETRAINED_WEIGHTS.md)
- [Limitations](docs/en/LIMITATIONS.md)
- [Scientific results](07_Galutiniai_rezultatai/06_Publication_V2_V7/)
- [Standalone verification report](10_Sistemos_testavimas/Testavimo_ataskaitos/Full_Fusion_V7/standalone_v7_reproduction_report.json)

## Limitations

Research prototype only. Clinical validation is not completed.
Full historical retraining, complete optimization replay and
internet-only installation on a fresh machine are not verified.

Retrospective results do not establish independent clinical superiority.
Anatomy MIX validation overlaps TEST212 and TEST515 by five
and six images respectively.

Original data licenses and redistribution restrictions apply.
See [dataset licenses](DATASET_LICENSES.md),
[model weight licenses](MODEL_WEIGHT_LICENSES.md)
and [third-party licenses](THIRD_PARTY_LICENSES.md).

## Full Fusion V7 citation

- Full Fusion V7: https://doi.org/10.5281/zenodo.25829602
- Previous V6 release: https://doi.org/10.5281/zenodo.25482633
