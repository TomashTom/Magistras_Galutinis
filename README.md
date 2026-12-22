# Humerus Fracture Analysis - Full Fusion V6

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25482633.svg)](https://doi.org/10.5281/zenodo.25482633)

[English](README.md) | [Lietuvių](README_LT.md)

## Overview

This master's research project investigates deep learning
methods for humerus fracture analysis in radiographs.

The research combines binary fracture classification,
object detection, anatomical segmentation and explainable
localization into the proposed Full Fusion V6 method.

The final research prototype is integrated into
RadiologyConsultAI, a web-based radiology consultation system.

## Research objectives

- Detect the presence of a humerus fracture.
- Localize suspected fracture regions.
- Identify the anatomical fracture zone.
- Combine complementary deep learning models.
- Provide interpretable visual evidence.
- Evaluate the proposed method on multiple datasets.

## Proposed method


| Component | Method |
|---|---|
| Classification | MIX_B |
| Detection | MIX_FULL_HYBRID |
| Anatomy segmentation | MIX_E |
| Explainable localization | CAM_A |
| Anatomical zone fusion | Z08_FULL_EQUAL |
| Classification threshold | 0.56 |


The binary fracture decision is determined by the classifier
ensemble. Localization evidence does not independently
override the binary classification result.

See [Full Fusion V6](docs/en/FULL_FUSION_V6.md).

## Final diagnostic results

| Dataset | Images | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| TEST212 | 212 | 81.60% | 68.87% | 94.34% | 78.92% | 0.8916 |
| TEST289 | 289 | 57.79% | 79.37% | 51.77% | 45.05% | 0.7330 |
| TEST501 | 501 | 67.86% | 72.78% | 65.36% | 60.44% | 0.7725 |
| TEST515 | 515 | 95.73% | 92.16% | 99.23% | 95.53% | 0.9862 |
| TEST514 | 514 | 95.72% | 92.13% | 99.23% | 95.51% | 0.9861 |
| TEST1016 | 1016 | 81.99% | 84.43% | 80.24% | 79.64% | 0.9137 |
| TEST1015 | 1015 | 81.97% | 84.40% | 80.24% | 79.60% | 0.9135 |

All seven diagnostic datasets were recalculated from
saved predictions and checked against historical results.

Verification status: **PASS**.

TEST212 is the primary evaluation.
TEST289 is an additional exploratory evaluation.
TEST515 is a retrospective evaluation.

TEST514 and TEST1015 are sensitivity-analysis subsets.
TEST501 and TEST1016 are pooled evaluations, not additional
independent experiments.

TEST50 is a separate anatomy segmentation evaluation subset.

See [Detailed results](docs/en/RESULTS.md).

## Quick start

After obtaining the required prediction files:

    python -m pip install scikit-learn==1.9.1

    python reproduce/recalculate_final_metrics.py --output results/recalculated_metrics

This command recalculates diagnostic metrics from saved
predictions. It does not execute model inference.

See [Quick start](docs/en/QUICK_START.md).

## Documentation

| Document | English | Lithuanian |
|---|---|---|
| Quick start | [EN](docs/en/QUICK_START.md) | [LT](docs/lt/QUICK_START.md) |
| Project structure | [EN](docs/en/PROJECT_STRUCTURE.md) | [LT](docs/lt/PROJECT_STRUCTURE.md) |
| Datasets | [EN](docs/en/DATASETS.md) | [LT](docs/lt/DATASETS.md) |
| Model training | [EN](docs/en/MODEL_TRAINING.md) | [LT](docs/lt/MODEL_TRAINING.md) |
| Pretrained weights | [EN](docs/en/PRETRAINED_WEIGHTS.md) | [LT](docs/lt/PRETRAINED_WEIGHTS.md) |
| Experiment reproduction | [EN](docs/en/EXPERIMENT_REPRODUCTION.md) | [LT](docs/lt/EXPERIMENT_REPRODUCTION.md) |
| Full Fusion V6 | [EN](docs/en/FULL_FUSION_V6.md) | [LT](docs/lt/FULL_FUSION_V6.md) |
| Results | [EN](docs/en/RESULTS.md) | [LT](docs/lt/RESULTS.md) |
| System installation | [EN](docs/en/SYSTEM_INSTALLATION.md) | [LT](docs/lt/SYSTEM_INSTALLATION.md) |
| Limitations | [EN](docs/en/LIMITATIONS.md) | [LT](docs/lt/LIMITATIONS.md) |

## RadiologyConsultAI

The final research system is located in:

`08_Sistema/RadiologyConsultAI`

The system combines ASP.NET Core, SQL Server and a Python
FastAPI inference service.

See [System installation](docs/en/SYSTEM_INSTALLATION.md).

## Reproducibility

The project distinguishes three reproduction levels:

- A: running the final pretrained system.
- B: reconstructing evaluation datasets and reproducing evaluation.
- C: reconstructing training datasets and repeating experiments.

Local verification has covered dataset reconstruction,
system weight restoration and diagnostic metric recalculation.

Complete clean-clone execution and historical retraining
have not yet been verified.

## Data and model availability

Original datasets remain subject to their respective
licenses and access conditions.

External availability of pretrained weights and supplemental
data packages has not yet been established.

Redistribution permissions are not fully verified.

A repository clone alone is currently insufficient for
complete model inference and historical retraining.

## Research limitations

The final Anatomy MIX validation membership overlaps
TEST212 by five images and TEST515 by six images.

The precise effect on method selection is not established.
This is not evidence of neural-network training overlap.

See [Limitations](docs/en/LIMITATIONS.md).

## Intended use

This project is a research prototype.

It has not completed clinical validation and must not
be used as an autonomous clinical diagnostic system.

## Automated setup and reproduction

The repository provides four main PowerShell entry points:

| Command | Purpose |
|---|---|
| `./Setup.ps1 -Group SYSTEM` | Prepare the application environment and system models |
| `./Setup.ps1 -Group ALL` | Prepare system and additional research weights |
| `./Start.ps1` | Start the application |
| `./Stop.ps1` | Gracefully stop the application |
| `./Reproduce.ps1 -Mode METRICS` | Recalculate diagnostic metrics from saved predictions |

Additional reproduction modes: TEST, TRAINING,
CLASSIFICATION and OPTIMIZATION.

The system requires Windows, Python 3.12,
.NET SDK, SQL Server and a compatible NVIDIA CUDA GPU.

The model packages are SYSTEM.zip, RUNTIME_EXTRA.zip
and RESEARCH_EXTRA.zip. They are currently available
locally only. External publication remains pending.

A running standalone application has been verified.
Complete installation from a fresh Git clone,
database provisioning and full research retraining
have not yet been verified.

Metric reproduction uses saved predictions and does
not constitute a new inference experiment.
The application is a research prototype and has
not been clinically validated.

### Required local support package

In addition to model packages, Setup.ps1 requires
REPRODUCTION_SUPPORT.zip and
reproduction_support_manifest.json in the local
package directory.

The support archive contains historical configuration,
annotation and reproduction metadata. Its external
distribution is pending privacy and licensing review.

### SQL database initialization

Setup.ps1 initializes the local SQL Server database
RadiologyConsultAI_FusionV6 using Entity Framework Core migrations.

Prerequisites:
- Local SQL Server instance accessible as `.`.
- Windows integrated authentication.
- SQLCMD.
- Entity Framework CLI 8.0.22.

Install the required CLI if necessary:

    dotnet tool install --global dotnet-ef --version 8.0.22

For an existing database, the default initializer verifies
migration history without applying changes.

A separate clean verification database was successfully
created using all 12 migrations, without importing patient
records or medical cases.

## Published Zenodo release

DOI: [10.5281/zenodo.25482633](https://doi.org/10.5281/zenodo.25482633)

Version: 1.0.0. Access: open.

Automated installation: `Setup.ps1`.

Download all research archives:

`python reproduce/download_zenodo_packages.py --group COMPLETE`
