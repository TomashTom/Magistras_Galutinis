# RadiologyConsultAI System Architecture

[Main documentation](../../README.md) | [Lietuvių](../lt/SYSTEM_ARCHITECTURE.md)

## 1. Architectural principle

The system consists of an ASP.NET Core web application, a FastAPI artificial intelligence service, a SQL Server database and the Full Fusion V6 method.

The main components are separated according to their responsibilities.

## 2. ASP.NET Core components

| Project | Responsibility |
|---|---|
| RadiologyConsultAI.Web | User interface and HTTP requests |
| RadiologyConsultAI.Application | Application logic layer |
| RadiologyConsultAI.Domain | Domain models |
| RadiologyConsultAI.Infrastructure | Data persistence and infrastructure |

All four projects target net8.0.

## 3. FastAPI service

Main files and directories:

- main.py - FastAPI application entry point.
- fusion_v6_adapter.py - Full Fusion V6 integration.
- fusion_v6_visualization.py - result visualization.
- fusion_v6/ - AI method, models and configurations.

| HTTP method | Endpoint | Purpose |
|---|---|---|
| GET | /health | AI service health verification |
| POST | /api/analyze | Radiographic image analysis |
| GET | /outputs/... | Delivery of generated AI visualizations |

ASP.NET transfers the radiographic image to FastAPI using an HTTP multipart request.

FastAPI returns structured JSON analysis results and visualization addresses.

## 4. Full Fusion V6 method

Full Fusion V6 combines different groups of deep learning models.

### 4.1. Classifier MIX

A heterogeneous ensemble of eight classification models is used.

Architecture families:

- ConvNeXt-Tiny.
- EfficientNetV2-S.
- ResNet50.
- Swin-Tiny.

Model probabilities are combined using F1-based weights.

The selected classification threshold is 0.56.

### 4.2. Detector MIX

Four object detection models are used:

- YOLOv8s V5-C.
- YOLO11s V5-C.
- YOLO26s V5-C.
- Faster R-CNN V5-A.

Detector outputs are combined using the selected EXPECTED_IOU method.

### 4.3. Anatomy MIX

Three anatomical segmentation models are used:

- A5_V5_Original.
- A6_V5_Refined.
- A7_V5_Refined_V2.

Anatomical information supports potential fracture localization assessment and anatomical region identification.

### 4.4. Grad-CAM

The selected CAM_A method is based on the V5 DenseNet161 D classifier.

It combines activation maps from multiple layers and incorporates anatomical information.

Grad-CAM visualizes model activation but does not independently confirm the presence of a fracture.

### 4.5. Anatomical region identification

The selected method is Z08_FULL_EQUAL.

Three sources of evidence are combined:

- Overlap between the detection bounding box and anatomy.
- Distance-based anatomical region assessment.
- Grad-CAM activation information.

Equal initial weights are used.

The proximal, shaft and distal regions of the humerus are evaluated.

## 5. Radiographic image analysis workflow

1. The physician uploads a radiographic image.
2. ASP.NET transfers the image to FastAPI.
3. Full Fusion V6 performs AI analysis.
4. Structured results and visualizations are generated.
5. ASP.NET receives the analysis results.
6. Results and artifact addresses are stored in the database.
7. The physician reviews the analysis and prepares a final report.

## 6. Data persistence

A separate SQL Server database is used: RadiologyConsultAI_FusionV6.

Main data entities:

- Patients.
- MedicalCases.
- MedicalImages.
- AIAnalyses.
- AIAnalysisArtifacts.

AI visualizations are stored in the file system, while analysis results and associated artifact addresses are stored in the database.

## 7. Runtime independence

Full Fusion V6 uses local models, configurations and algorithms.

A separate Python virtual environment is provided for the AI service.

SHA-256 checksums are used to verify model and configuration integrity.

An additional Python runtime access control mechanism restricts access to previous research directories.

This mechanism does not constitute operating-system-level isolation.

## 8. System lifecycle management

Start_System.ps1:

- Verifies startup prerequisites and the SQL database.
- Builds the ASP.NET application.
- Starts the FastAPI service.
- Verifies AI service health.
- Starts the ASP.NET application.
- Registers running processes.

Stop_System.ps1:

- Verifies registered process identities.
- Gracefully stops ASP.NET and FastAPI.
- Verifies port availability.
- Checks shutdown logs.
- Verifies the final Python access audit.
- Saves the shutdown report.

## 9. Architectural limitations

The system is designed as a locally operated academic prototype.

Production deployment, clinical validation, comprehensive cybersecurity assessment and portability to another computer have not been verified.
