# Full Fusion V6

## 1. Purpose

Full Fusion V6 combines fracture classification, object
detection, anatomical segmentation and explainable localization
for humerus radiograph analysis.

## 2. Selected components


| Component | Selected method |
|---|---|
| Classifier | MIX_B |
| Classifier aggregation | F1_WEIGHTED |
| Classification threshold | 0.56 |
| Classifier count | 8 |
| Detector | MIX_FULL_HYBRID |
| Detector count | 4 |
| Anatomy | MIX_E |
| Primary anatomy model | A7_V5_Refined_V2 |
| Grad-CAM | CAM_A |
| Grad-CAM classifier | V5_DenseNet_D |
| Zone fusion | Z08_FULL_EQUAL |


## 3. Processing logic

1. The classifier ensemble calculates the fracture probability.
2. The binary decision uses the fixed threshold of 0.56.
3. The detector ensemble provides fracture localization evidence.
4. Anatomy MIX estimates anatomical regions.
5. CAM_A provides activation-based localization evidence.
6. Zone Fusion combines available evidence to determine the region.
7. The system presents the result and supporting visualizations.

The classifier determines the binary fracture decision.
Localization evidence does not independently override it.

## 4. Anatomical zone fusion

Z08_FULL_EQUAL uses three evidence sources:

- Bounding-box fraction within anatomical regions.
- Distance-based anatomical support.
- CAM_A Top-1 anatomical region evidence.

The selected nominal weights are equal: 1/3 for each source.

The original executable configuration determines normalization,
missing-evidence handling and tie resolution.

## 5. Configuration

The descriptive method summary is stored in:

`reproduce/experiments/full_fusion_v6_method_summary.json`

This summary does not replace the original runtime
configurations and executable implementation.

## 6. Methodological limitations

The final Anatomy MIX configuration references a validation
membership containing five TEST212 and six TEST515 images.

This is a confirmed membership overlap. Its precise influence
on method selection or optimization is not established.

It is not evidence of neural-network training overlap.

This limitation is particularly relevant to localization
and anatomical zone evaluation.

The binary fracture decision is classifier-based and is not
directly determined by Anatomy MIX.

Full patient-level independence has not been established
for all evaluation datasets.

The method is a research prototype and has not completed
clinical validation.
