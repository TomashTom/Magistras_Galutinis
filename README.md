# Humerus Fracture Analysis - Full Fusion V6

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25482633-blue)](https://doi.org/10.5281/zenodo.25482633)

[English](README.md) | [Lietuvių](README_LT.md)

**Research archives:** [Zenodo](https://doi.org/10.5281/zenodo.25482633) | **Software:** [Release v1.0.0](https://github.com/TomashTom/Magistras_Galutinis/releases/tag/v1.0.0)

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

### 1. Prerequisites

- Windows with Git and PowerShell.
- Python 3.12.
- .NET 8 SDK.
- SQL Server with Windows integrated authentication.
- SQLCMD and Entity Framework CLI 8.0.22.
- Compatible NVIDIA GPU, CUDA driver and sufficient disk space.

See [System installation](docs/en/SYSTEM_INSTALLATION.md).

### 2. Clone and install

Run in PowerShell:

    git clone https://github.com/TomashTom/Magistras_Galutinis.git
    cd Magistras_Galutinis
    .\Setup.ps1 -Group SYSTEM

The setup script is designed to download the required
system archives from Zenodo, verify their integrity,
restore model weights and supporting artifacts, prepare
the Python environment, initialize the database and build
the application.

The SYSTEM download group requires approximately 4.95 GB
of downloads, excluding software dependencies.

Existing verified local archives can be reused.

### 3. Start the application

    .\Start.ps1

### 4. Stop the application

    .\Stop.ps1

### 5. Recalculate diagnostic metrics

After setup has restored the required prediction files:

    .\Reproduce.ps1 -Mode METRICS

Metric recalculation uses saved predictions and does not
execute new model inference.

A complete installation using only internet downloads
on a fresh machine has not yet been verified.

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

Local verification covered restoration of all 102 unique
model weights, reconstruction of 34 dataset versions,
diagnostic metric recalculation and system execution.

A separate clean repository copy was tested using local
archives, including database initialization and numerical
regression checks.

Complete internet-only installation, exact reconstruction
of every historical training environment and full historical
retraining have not been verified.

## Data and model availability

Research archives are published on Zenodo:

**DOI:** [10.5281/zenodo.25482633](https://doi.org/10.5281/zenodo.25482633)

The publication contains 8 archives and 3 manifest files,
approximately 14.68 GB in total.

| Archive | Contents |
|---|---|
| SYSTEM.zip | 27 system model weights |
| RESEARCH_EXTRA.zip | 75 additional model weights |
| RUNTIME_EXTRA.zip | Additional runtime artifacts |
| REPRODUCTION_SUPPORT.zip | Reproduction support files |
| DATASETS_TRAINING.zip | Training and validation images |
| DATASETS_TEST.zip | Evaluation images |
| ANNOTATIONS.zip | Research annotations |
| SCIENTIFIC_RESULTS.zip | Scientific tables and figures |

Original datasets remain subject to their respective
licenses and access conditions.

Public availability does not establish redistribution rights.
Redistribution permissions and content privacy have not been
independently verified in full.

See [Dataset licenses](DATASET_LICENSES.md),
[Model weight licenses](MODEL_WEIGHT_LICENSES.md)
and [Third-party licenses](THIRD_PARTY_LICENSES.md).

A repository clone contains the source code and download
tools. Additional Zenodo artifacts are required for
model inference and extended research reproduction.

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

| Command | Purpose |
|---|---|
| `./Setup.ps1 -Group SYSTEM` | Prepare the application and 27 system model weights |
| `./Setup.ps1 -Group ALL` | Restore all 102 model weights and prepare the application |
| `./Start.ps1` | Start the application |
| `./Stop.ps1` | Gracefully stop the application |
| `./Reproduce.ps1 -Mode METRICS` | Recalculate diagnostic metrics |

The ALL group restores the research weights in addition
to the system weights. Only the required system models
are installed into the active application runtime.

Available reproduction modes:

| Mode | Purpose |
|---|---|
| METRICS | Recalculate saved diagnostic metrics |
| TEST | Prepare evaluation datasets |
| TRAINING | Prepare training dataset artifacts |
| CLASSIFICATION | Prepare classification artifacts |
| OPTIMIZATION | Access optimization artifacts |
| MODELS | Export model reproducibility evidence |
| EXPERIMENTS | Verify experiment program references |
| SCIENTIFIC | Verify scientific artifact references |
| SENSITIVITY | Export sensitivity-analysis evidence |
| VERIFY | Run extended evidence checks |

Extended modes may require additional research artifacts and locally restored result directories.
They do not automatically repeat historical training.

After downloading the dataset archives, restore packaged datasets with:

    .\Restore_Datasets.ps1 -Group ALL

### Download research archives

    python reproduce/download_zenodo_packages.py --group COMPLETE

The downloader uses the published Zenodo download catalog
and checks archive sizes and SHA256 hashes.

All 11 published file links were checked. Two smaller
archives were downloaded in full and verified.
A complete internet-only setup has not yet been tested.

### Reproduction support package

Setup uses REPRODUCTION_SUPPORT.zip and its detailed
manifest to restore historical configurations, annotations
and reproduction metadata.

The published support archive contains 5,236 files.
Its members were checked against existing local files,
with no remaining content conflicts.

Full historical retraining and comprehensive functional
and clinical validation have not been completed.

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
