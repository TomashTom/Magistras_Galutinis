# Pretrained model weights

## 1. Weight packages

| Package | Unique files | Size |
|---|---:|---:|
| SYSTEM | 27 | 4.588 GiB |
| RESEARCH_EXTRA | 75 | 8.109 GiB |
| Total | 102 | 12.698 GiB |

The packages cover 132 historical weight references.
Thirty byte-identical copies are avoided.

## 2. Architecture coverage

| Architecture hint | Unique weights |
|---|---:|
| ConvNeXt | 3 |
| DenseNet161 | 29 |
| EfficientNet | 4 |
| Faster R-CNN | 7 |
| ResNet50 | 8 |
| Swin Transformer | 3 |
| YOLO11 | 13 |
| YOLO26 | 11 |
| YOLOv8 | 24 |

## 3. Package layout

The local package root is:

`results/reproduction_artifacts/model_weights`

It contains SYSTEM and RESEARCH_EXTRA directories.

Each file is named using its SHA256 digest followed by
the .weight extension.

The restoration program restores the original filename
and repository-relative directory structure.

## 4. Registries


- `reproduce/models/weight_registry.csv`
- `reproduce/models/unique_weight_registry.csv`
- `reproduce/models/weight_package_manifest.csv`
- `reproduce/models/weight_registry_report.json`
- `reproduce/models/weight_package_report.json`
- `reproduce/prepare_model_weights.py`


## 5. Restoration commands

Run from the repository root.

The following commands verify all package files,
restore system weights, and restore all selected weights,
respectively.


    python reproduce/prepare_model_weights.py --group ALL --package results/reproduction_artifacts/model_weights --output results/reconstructed/unused --verify-only

    python reproduce/prepare_model_weights.py --group SYSTEM --package results/reproduction_artifacts/model_weights --output results/reconstructed/system_weights

    python reproduce/prepare_model_weights.py --group ALL --package results/reproduction_artifacts/model_weights --output results/reconstructed/all_weights


The output directory must not already exist.

The SYSTEM group requires only the SYSTEM package.
The ALL group requires both packages.
The RESEARCH group may also require files from both packages.

Restoration creates a separate directory tree.
It does not automatically install weights into the live system.

## 6. Verified results

- All 102 unique package files verified.
- All 27 system weight references restored.
- Missing files: 0.
- Unexpected files: 0.
- SHA256 or size errors: 0.

Verification status: PASS.

## 7. Availability and limitations

The packages currently exist locally.

No public download endpoint has been established.
A GitHub clone alone does not include these weights.

Redistribution permissions must be reviewed before publication.

Research weights were verified in the package but were not
all physically restored during the restoration test.

Model inference was not executed in this restoration test.

The selected registry may not contain every checkpoint
required by every historical experiment.

Only load trusted model checkpoints.
