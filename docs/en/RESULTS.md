> **Current V7 workflow:** see [V7 reproduction](V7_REPRODUCTION.md). Historical V6 information is preserved below.

# Final diagnostic results

## 1. Verified classification metrics

| Dataset | Images | Accuracy | Sensitivity | Specificity | Precision | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| TEST212 | 212 | 81.60% | 68.87% | 94.34% | 92.41% | 78.92% | 0.8916 |
| TEST289 | 289 | 57.79% | 79.37% | 51.77% | 31.45% | 45.05% | 0.7330 |
| TEST501 | 501 | 67.86% | 72.78% | 65.36% | 51.68% | 60.44% | 0.7725 |
| TEST515 | 515 | 95.73% | 92.16% | 99.23% | 99.16% | 95.53% | 0.9862 |
| TEST514 | 514 | 95.72% | 92.13% | 99.23% | 99.15% | 95.51% | 0.9861 |
| TEST1016 | 1016 | 81.99% | 84.43% | 80.24% | 75.37% | 79.64% | 0.9137 |
| TEST1015 | 1015 | 81.97% | 84.40% | 80.24% | 75.32% | 79.60% | 0.9135 |

## 2. Confusion matrices

| Dataset | Positive | Negative | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| TEST212 | 106 | 106 | 73 | 100 | 6 | 33 |
| TEST289 | 63 | 226 | 50 | 117 | 109 | 13 |
| TEST501 | 169 | 332 | 123 | 217 | 115 | 46 |
| TEST515 | 255 | 260 | 235 | 258 | 2 | 20 |
| TEST514 | 254 | 260 | 234 | 258 | 2 | 20 |
| TEST1016 | 424 | 592 | 358 | 475 | 117 | 66 |
| TEST1015 | 423 | 592 | 357 | 475 | 117 | 66 |

## 3. Additional metrics

| Dataset | Balanced accuracy | Average precision | Brier score |
|---|---:|---:|---:|
| TEST212 | 0.8160 | 0.9202 | 0.1442 |
| TEST289 | 0.6557 | 0.5373 | 0.2996 |
| TEST501 | 0.6907 | 0.7532 | 0.2339 |
| TEST515 | 0.9569 | 0.9890 | 0.0371 |
| TEST514 | 0.9568 | 0.9889 | 0.0372 |
| TEST1016 | 0.8234 | 0.9182 | 0.1341 |
| TEST1015 | 0.8232 | 0.9179 | 0.1342 |

## 4. Dataset interpretation

- TEST212: primary evaluation.
- TEST289: additional exploratory evaluation.
- TEST515: retrospective evaluation.
- TEST514: TEST515 sensitivity-analysis subset.
- TEST501: pooled TEST212 and TEST289.
- TEST1016: pooled TEST212, TEST289 and TEST515.
- TEST1015: pooled evaluation using TEST514 instead of TEST515.
- TEST50: separate anatomy segmentation evaluation subset.

Pooled datasets are not additional independent experiments.

TEST50 is not included in the diagnostic classification tables.

## 5. Verification

All seven diagnostic datasets were recalculated from saved
predictions. Dataset membership, reference labels and binary
decision threshold were checked.

Historical confusion matrices and ROC-AUC values were verified
within the specified numerical tolerance.

The original TEST212 live evaluation file was selected as
the canonical prediction source. Two alternative files
were confirmed numerically equivalent.

Verification status: PASS.

Verification errors: 0.

## 6. Interpretation limitations

TEST289 reference annotations are not independently expert verified.

Positive anatomical zone references in TEST515 are limited.

The final Anatomy MIX validation membership overlaps TEST212
by five images and TEST515 by six images.

The precise effect on method selection is not established.

These results describe the evaluated research datasets.
They do not establish clinical diagnostic performance.

## 7. Recalculation

    python reproduce/recalculate_final_metrics.py --output results/recalculated_metrics

The diagnostic results are reproduced from saved predictions,
not from new model inference.

Localization, anatomical segmentation and Grad-CAM metrics
require their corresponding evaluation procedures.
