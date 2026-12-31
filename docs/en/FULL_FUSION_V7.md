# Full Fusion V7

## Final method

- V7_K5_ABCD_HGB (HistGradientBoostingClassifier).
- 84 features, diagnostic threshold 0.30.
- Classification: MIX_G (ConvNeXt-Tiny and EfficientNetV2-S).
- Detection: MIX_FULL_HYBRID.
- Anatomical segmentation: MIX_E.
- Explainability: CAM_A.
- Anatomical zone estimation: Z08_FULL_EQUAL.

K5 was selected retrospectively. K2 remains the prespecified
primary experimental candidate.

## TEST1016 results

| Metric | Result |
|---|---:|
| Accuracy | 87.70% |
| Sensitivity | 85.14% |
| Specificity | 89.53% |
| F1 | 85.24% |
| ROC-AUC | 0.9270 |
| TP / TN / FP / FN | 361 / 530 / 62 / 63 |

## Verification

- Full live inference regression: 1016 images, PASS.
- 86,360 feature values checked.
- Feature mismatches within tolerance: 0.
- Diagnostic decision mismatches: 0.
- API: 6 images, 24 visualizations, PASS.

## Startup

After restoring .NET, SQL Server, the Python environment
and original model checkpoints, execute in the application folder:

    ./Start_System_V7.ps1

Shutdown:

    ./Stop_System_V7.ps1

The original V6 system is preserved.

## Reproduction

- reproduce/publication_v7: LT/EN tables and figures.
- reproduce/v7_method_artifacts: frozen methods.
- python reproduce/restore_v7_method_artifacts.py
- Experiment scripts: Full_Fusion_V7_Experimental/scripts.

Authorized source datasets and original checkpoints are required.

## Limitations

K5 selection was TEST-informed and retrospective.
Independent confirmatory evaluation has not been completed.
Complete patient-level independence is not established.
Statistical superiority over MIX_G is not established.
This is a research prototype without completed clinical validation.
