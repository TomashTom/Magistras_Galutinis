# RadiologyConsultAI

**Language:** English | [Lietuvių](README_LT.md)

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

- [System architecture](docs/en/SYSTEM_ARCHITECTURE.md)
- [System verification](docs/en/SYSTEM_VERIFICATION.md)
- [Lithuanian documentation](README_LT.md)

## Project status

System operation, AI integration, automated startup and shutdown have been verified in the existing environment.

Installation from a Git repository and portability to another computer have not yet been verified.

Complete installation instructions will be added after the project portability evaluation.

The system is an academic prototype, not a clinically validated medical device.
