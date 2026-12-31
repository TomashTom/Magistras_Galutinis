# Model training and reproducibility

## 1. Research scope

The project contains the original research, independent research,
and the final Full Fusion V6 implementation.

Model families include DenseNet161, ConvNeXt, EfficientNet,
ResNet50, Swin Transformer, YOLOv8, YOLO11, YOLO26,
and Faster R-CNN.

The final method is Full Fusion V6. Historical model versions
are preserved for comparative research.

## 2. Training environment

The verified local environment includes:

- Python 3.12
- PyTorch 2.11.0+cu128
- Torchvision 0.26.0+cu128
- CUDA 12.8
- Ultralytics 8.4.172
- NVIDIA RTX 4060 Laptop GPU, 8 GiB VRAM

Historical experiments may have used different package versions.
The final system environment is not proof of the exact
environment used for every historical training run.

## 3. Training artifact inventory

| Artifact | Count |
|---|---:|
| Training program candidates | 144 |
| Training configuration candidates | 287 |
| Training result candidates | 487 |
| Programs with parameter evidence | 127 |
| Programs with dataset references | 112 |

| Architecture hint | Program candidates |
|---|---:|
| ConvNeXt | 4 |
| DenseNet161 | 44 |
| EfficientNet | 4 |
| Faster R-CNN | 12 |
| ResNet50 | 10 |
| Swin Transformer | 4 |
| UNRESOLVED | 12 |
| YOLO11 | 6 |
| YOLO26 | 6 |
| YOLOv8 | 42 |

Counts include archived copies and candidate programs.
They do not represent unique training experiments.

## 4. Training registries


- `reproduce/models/model_artifact_inventory.csv`
- `reproduce/models/training_program_candidates.csv`
- `reproduce/models/training_configuration_candidates.csv`
- `reproduce/models/training_result_candidates.csv`
- `reproduce/models/training_program_metadata.json`
- `reproduce/models/model_training_links.csv`
- `reproduce/models/model_training_links_report.json`


The program metadata contains statically extracted parameter
expressions, command-line arguments and dataset references.

The training links contain candidate associations between
checkpoints, programs, configurations and training results.

## 5. Reproduction workflow

1. Obtain the original datasets as described in DATASETS.md.
2. Reconstruct the required historical dataset version.
3. Identify the intended training program using the registries.
4. Review its original parameters and dataset configuration.
5. Adapt local paths and the reconstructed dataset layout.
6. Execute the selected training program.
7. Save the new checkpoints and evaluation results separately.
8. Compare results with the historical experiment.

Do not overwrite historical checkpoints or locked test datasets.

For evaluation without retraining, see PRETRAINED_WEIGHTS.md.

## 6. Limitations

The training associations are based on architecture hints,
directory proximity and static source-code inspection.

Exact historical program-to-checkpoint binding is not
established for every model.

Dataset loader compatibility and complete training
reexecution have not been verified.

Identical training metrics or checkpoint hashes are not
guaranteed because training can be nondeterministic.

This document is a training artifact guide, not a fully
verified end-to-end retraining recipe.
