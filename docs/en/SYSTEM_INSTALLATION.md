> **Current V7 workflow:** see [V7 reproduction](V7_REPRODUCTION.md). Historical V6 information is preserved below.

# RadiologyConsultAI installation

## 1. System overview

RadiologyConsultAI is a research prototype for humerus
fracture analysis using Full Fusion V6.

The application combines:

- ASP.NET Core web application.
- SQL Server database.
- Python FastAPI inference service.
- Pretrained deep-learning models.
- Fracture localization and anatomical visualizations.

System directory:

`08_Sistema/RadiologyConsultAI`

## 2. Previously verified environment

| Component | Previously tested version |
|---|---|
| Operating system | Windows 11 |
| Python | 3.12.10 |
| .NET SDK | 9.0.321 |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| CUDA runtime | 12.8 |
| GPU | NVIDIA RTX 4060 Laptop GPU |
| GPU memory | 8 GB |
| Database | Microsoft SQL Server |

These versions describe the historical local environment.
They do not establish minimum hardware requirements.

## 3. Python dependencies

The system includes three dependency lists:

- `deployment_tools/requirements_all_locked.txt`
- `deployment_tools/requirements_gpu_locked.txt`
- `deployment_tools/requirements_runtime_locked.txt`

Use the original system instructions below to configure
the expected virtual environment and package installation.

GPU-specific packages may require the corresponding
PyTorch package index and compatible NVIDIA drivers.

## 4. Restore pretrained model weights

Read [Pretrained weights](PRETRAINED_WEIGHTS.md).

The SYSTEM package contains 27 unique weight files.

From the repository root, an example restoration command is:

    python reproduce/prepare_model_weights.py --group SYSTEM --package results/reproduction_artifacts/model_weights --output results/reconstructed/system_weights

The output directory must not already exist.

The preparation program verifies the registered weight
hashes and reconstructs their repository-relative paths
inside a separate output directory.

This does not automatically install the weights into the
live application directory.

The reconstructed system files must be placed at the
registered application-relative locations without
overwriting conflicting files.

The runtime mapping is recorded in:

`ai-service/fusion_v6/deployment/runtime_path_mapping.json`

External access to the weight package has not yet been
established. A repository clone alone is therefore
insufficient for complete inference execution.

## 5. Database configuration

The historical isolated database was named:

`RadiologyConsultAI_FusionV6`

Configure a local SQL Server instance according to the
original system instructions.

Review the application configuration before startup.
Do not publish database credentials, private connection
strings or patient records.

## 6. Start and stop the system

From the repository root:

    Set-Location "08_Sistema/RadiologyConsultAI"

Start the application:

    .\Start_System.ps1

Stop the application:

    .\Stop_System.ps1

These scripts were previously exercised in the local
development environment.

The historical service endpoints were:

| Service | Address |
|---|---|
| FastAPI | http://127.0.0.1:8000 |
| Web application | http://localhost:5027 |

Actual addresses depend on the local configuration.

## 7. Verification scope

Previous local verification included system startup,
shutdown, database connectivity and five inference
regression cases.

Complete installation from a clean repository clone
has not yet been verified.

Full functional testing and clinical validation
are not completed.

## 8. Original system instructions

The following section preserves the existing system README
as a historical installation reference.

Relative paths in this section refer to the system directory.

---

# RadiologyConsultAI

**Language:** English | [Lietuvių](../../08_Sistema/RadiologyConsultAI/README_LT.md)

## System purpose

RadiologyConsultAI is a radiographic image analysis and physician decision-support system developed as part of a master's thesis.

The system is designed to detect signs of humeral fractures, localize potential fracture regions and identify their anatomical locations.

Artificial intelligence provides supplementary information. The final clinical decision remains the responsibility of the physician.

## Main features

- Patient and medical case management.
- Radiographic image upload.
- Automated Full Fusion V6 analysis.
- Fracture probability estimation.
- Potential fracture localization.
- Anatomical region identification.
- Grad-CAM visualizations.
- Anatomical region visualizations.
- Storage of AI analysis results.
- Preparation of physician reports.
- Review of research results.
- Lithuanian and English user interface.

## Project structure

| Directory or file | Purpose |
|---|---|
| RadiologyConsultAI.Web | Web application |
| RadiologyConsultAI.Application | Application logic |
| RadiologyConsultAI.Domain | Domain models |
| RadiologyConsultAI.Infrastructure | Data persistence and infrastructure |
| ai-service | Python AI service |
| ai-service/fusion_v6 | Full Fusion V6 method and models |
| deployment_tools | Deployment and verification tools |
| localization_tools | Localization tools |
| research_documentation | Research documentation |
| system_runtime | Runtime logs and process registries |
| docs/en | English system documentation |
| docs/lt | Lithuanian system documentation |
| RadiologyConsultAI.sln | .NET solution |
| Start_System.ps1 | System startup |
| Stop_System.ps1 | System shutdown |

Temporary directories and backup files are omitted from this overview.

## Verified technological environment

| Component | Version |
|---|---|
| ASP.NET Core target framework | .NET 8.0 |
| .NET SDK | 9.0.321 |
| Python | 3.12.10 |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| FastAPI | 0.143.0 |
| Uvicorn | 0.54.0 |
| Ultralytics | 8.4.172 |
| PyTorch CUDA version | 12.8 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| Database | Microsoft SQL Server |

These are the versions used in the verified environment, not minimum system requirements.

## System startup

In the prepared Windows environment, execute the following command from the application root directory:

    .\Start_System.ps1

To start the system without opening the browser:

    .\Start_System.ps1 -NoBrowser

Website address: http://localhost:5027

FastAPI address: http://127.0.0.1:8000

AI service health endpoint: http://127.0.0.1:8000/health

SQL database: RadiologyConsultAI_FusionV6

## System shutdown

Execute:

    .\Stop_System.ps1

The script verifies process identities, stops ASP.NET and FastAPI, checks port availability and saves a shutdown report.

The SQL Server service remains running.

## Logs and results

- system_runtime/ - runtime logs and process registries.
- deployment_tools/ - technical verification reports.
- ai-service/outputs_v6/ - generated AI visualizations.

## Additional documentation

- [System architecture](../../08_Sistema/RadiologyConsultAI/docs/en/SYSTEM_ARCHITECTURE.md)
- [System verification](../../08_Sistema/RadiologyConsultAI/docs/en/SYSTEM_VERIFICATION.md)
- [Lithuanian documentation](../../08_Sistema/RadiologyConsultAI/README_LT.md)

## Project status

System operation, AI integration, automated startup and shutdown have been verified in the existing environment.

Installation from a Git repository and portability to another computer have not yet been verified.

Complete installation instructions will be added after the project portability evaluation.

The system is an academic prototype, not a clinically validated medical device.

