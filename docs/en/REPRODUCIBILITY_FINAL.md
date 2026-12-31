> **Current V7 workflow:** see [V7 reproduction](V7_REPRODUCTION.md). Historical V6 information is preserved below.

# Full Fusion V6 – Research Reproducibility

## 1. Purpose

This document describes the reproducibility of the humeral
fracture detection, classification and anatomical localization study.

Reproducibility is divided into artifact reconstruction,
result recalculation and historical experiment re-execution.

## 2. Reproducibility coverage

| Indicator | Result |
|---|---:|
| Unique model weight files | 102 |
| System model weights | 27 |
| Additional research model weights | 75 |
| Distinct training programs | 36 |
| Reconstructed dataset versions | 26 |
| Models with parameter evidence | 70 |
| Models with a selected dataset candidate | 72 |
| Verified experiment program references | 152 |
| Scientific result generators | 11 |
| Verified scientific artifact paths | 749 |
| Sensitivity analysis artifacts | 3 |

## 3. Execution environment

Windows, PowerShell and Python 3.12 are recommended.
The Python environment is prepared using Setup.ps1 or
specified using the -Python parameter of Reproduce.ps1.

All commands below are executed from the project root.

## 4. Reproduction modes

| Mode | Purpose |
|---|---|
| `METRICS` | Recalculation of diagnostic metrics from saved predictions. |
| `TEST` | Reconstruction of TEST datasets from source data. |
| `TRAINING` | Reconstruction of detection and segmentation training datasets. |
| `CLASSIFICATION` | Reconstruction of classification datasets. |
| `OPTIMIZATION` | Reconstruction of MIX optimization artifacts. |
| `MODELS` | Export of model training reproducibility evidence. |
| `EXPERIMENTS` | SHA256 and syntax verification of experiment programs. |
| `SCIENTIFIC` | Verification of scientific generators and result artifacts. |
| `SENSITIVITY` | Verification and export of sensitivity analysis artifacts. |
| `VERIFY` | Combined MODELS, EXPERIMENTS, SCIENTIFIC and SENSITIVITY verification. |

## 5. Execution commands

### METRICS

```powershell
.\Reproduce.ps1 -Mode METRICS
```

### TEST

```powershell
.\Reproduce.ps1 -Mode TEST -Dataset TEST1016 -Sources "<sources.json>"
```

### TRAINING

```powershell
.\Reproduce.ps1 -Mode TRAINING -Dataset ALL -Sources "<sources.json>" -Supplemental "<supplemental>"
```

### CLASSIFICATION

```powershell
.\Reproduce.ps1 -Mode CLASSIFICATION -Dataset ALL -Sources "<sources.json>" -Supplemental "<supplemental>"
```

### OPTIMIZATION

```powershell
.\Reproduce.ps1 -Mode OPTIMIZATION -Dataset ALL -SourceRoot "<historical-source-root>"
```

### MODELS

```powershell
.\Reproduce.ps1 -Mode MODELS
```

### EXPERIMENTS

```powershell
.\Reproduce.ps1 -Mode EXPERIMENTS
```

### SCIENTIFIC

```powershell
.\Reproduce.ps1 -Mode SCIENTIFIC
```

### SENSITIVITY

```powershell
.\Reproduce.ps1 -Mode SENSITIVITY
```

### VERIFY

```powershell
.\Reproduce.ps1 -Mode VERIFY
```

## 6. Output

By default, each execution creates a new directory
under results/reproduction.

The -Output parameter allows another non-existing
output directory to be specified.

Source path placeholders in the commands must be
replaced with actual local paths.

## 7. Training reproducibility limitations

A total of 102 unique model weight files and training
program candidates for all weights are preserved.

The presence of candidate programs, configurations
and dataset references does not establish historical
training execution.

Exact historical training has not been fully verified
for any of the 102 weight files.

Static code expressions may differ from actual
execution parameters.

Not all pretrained weight versions and augmentation
settings are unambiguously linked to individual models.

## 8. Experiment reproducibility limitations

EXPERIMENTS verifies program availability, SHA256
and Python syntax but does not execute historical experiments.

SCIENTIFIC verifies generators and existing scientific
artifacts but does not regenerate all results.

SENSITIVITY verifies and exports existing sensitivity
analysis artifacts but does not recalculate the analysis.

VERIFY is not a complete re-execution of the historical study.

Two scientific result generators contain absolute
historical project path dependencies.

The extended modes require local registries under
results/reproducibility_finalization and scientific
artifacts under results/final_scientific_results.

Complete operation of these modes in a clean project
copy has not yet been verified.

## 9. Methodological limitations

The validation dataset associated with the final
Anatomy MIX configuration contains 11 images overlapping
with TEST1016.

An additional sensitivity analysis excluding these
images was performed. This does not establish complete
dataset independence.

TEST1016 is a pooled evaluation dataset rather than
an additional independent experiment.

The system has not been clinically validated.

## 10. Distribution

Redistribution rights and privacy of datasets, model
weights, annotations and other artifacts are assessed
in a separate project stage.

Local reproducibility verification does not establish
permission to distribute research artifacts publicly.
