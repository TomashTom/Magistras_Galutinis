> **Current V7 workflow:** see [V7 reproduction](V7_REPRODUCTION.md). Historical V6 information is preserved below.

# Experiment reproduction

## 1. Reproduction levels

The project supports three intended reproduction levels:

- Level A: run the final system using pretrained weights.
- Level B: reconstruct evaluation datasets and reproduce evaluation.
- Level C: reconstruct training datasets and repeat historical experiments.

These levels have different verification coverage.

Dataset reconstruction, system weight restoration and diagnostic
metric recalculation have been tested locally.

A complete clean-clone execution of all historical experiments
has not yet been verified.

## 2. Research workflow

| Stage | Experiment |
|---|---|
| 1 | DATASET_PREPARATION |
| 2 | MODEL_TRAINING |
| 3 | PRETRAINED_WEIGHTS |
| 4 | INDIVIDUAL_MODEL_EXPERIMENTS |
| 5 | COMPONENT_OPTIMIZATION |
| 6 | FULL_FUSION_V6 |
| 7 | PRIMARY_AND_ADDITIONAL_EVALUATION |
| 8 | POOLED_EVALUATION |
| 9 | ANATOMY_EVALUATION |
| 10 | ERROR_ANALYSIS_AND_METHOD_COMPARISON |

## 3. Data and model preparation

Read the following documents first:

- [Datasets](DATASETS.md)
- [Model training](MODEL_TRAINING.md)
- [Pretrained weights](PRETRAINED_WEIGHTS.md)

The preparation programs are located in the reproduce directory.

Historical training and evaluation programs may require local
path adaptation and dataset loader adjustments.

## 4. Evaluation programs

| Dataset | Program or derivation |
|---|---|
| TEST212 | evaluate_fusion_v6_test212_live.py |
| TEST289 | evaluate_fusion_v6_test_extension289_amended_live.py |
| TEST515 | evaluate_fusion_v6_test515_live.py |
| TEST501 | evaluate_fusion_v6_test501.py |
| TEST1016 | evaluate_fusion_v6_test1016.py |
| TEST50 | evaluate_fusion_v6_test50.py |
| TEST514 | Subset of TEST515 |
| TEST1015 | Subset of TEST1016 |

The exact candidate paths and program hashes are recorded in:

`reproduce/experiments/final_evaluation_programs.json`

TEST289 uses the amended evaluation program.

TEST514 and TEST1015 are sensitivity-analysis subsets.
TEST501 and TEST1016 are pooled evaluations.

## 5. Recalculate diagnostic metrics

Run from the repository root:

    python -m pip install scikit-learn==1.9.1

    python reproduce/recalculate_final_metrics.py --output results/recalculated_metrics

The output directory must not already exist.

The calculation uses saved binary labels, predictions and
fracture probabilities. Prediction file hashes are checked
against the diagnostic prediction manifest.

No GPU, radiographs or model checkpoints are needed.

This command reproduces metrics from saved predictions.
It does not execute model inference.

## 6. Optimization artifacts

The optimization artifact preparation program is:

`reproduce/prepare_optimization_artifacts.py`

It reconstructs registered artifacts for Classifier MIX,
Detector MIX, Anatomy MIX, Grad-CAM MIX and Zone Fusion.

Artifact reconstruction is not equivalent to rerunning
the complete optimization procedure.

## 7. Reproduction registries

- `reproduce/experiments/experiment_program_registry.csv`
- `reproduce/experiments/experiment_workflow.json`
- `reproduce/experiments/final_evaluation_programs.json`
- `reproduce/experiments/full_fusion_v6_method_summary.json`
- `reproduce/experiments/diagnostic_prediction_manifest.json`

## 8. Limitations

- Historical training bindings are not fully established.
- Reconstructed dataset loader compatibility is not fully verified.
- Complete optimization reexecution has not been verified.
- Localization and segmentation metrics are not recalculated by the diagnostic metric program.
- External model package availability remains unresolved.
- Redistribution permissions must be reviewed.
- Clinical validation has not been completed.

See FULL_FUSION_V6.md and RESULTS.md for methodological limitations.
