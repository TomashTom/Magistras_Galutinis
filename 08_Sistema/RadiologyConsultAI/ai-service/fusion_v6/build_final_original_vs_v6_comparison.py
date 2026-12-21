from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

ROOT = Path.cwd()
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
BASE = P / "results/original_vs_fusion_v6"

OUT = BASE / "final_comparison"
TABLES = OUT / "tables"
FIG = OUT / "figures"

for folder in [OUT, TABLES, FIG]:
    folder.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("FINAL ORIGINAL VS FUSION V6 COMPARISON")
print("=" * 70)

# ============================================================
# 1. INPUT DATA
# ============================================================

paired = pd.read_csv(
    BASE / "paired_test117/paired_test117_cases.csv",
    low_memory=False
)

metrics = pd.read_csv(
    BASE / "final_sensitivity_analysis/sensitivity_metrics.csv"
)

stats = pd.read_csv(
    BASE / "final_sensitivity_analysis/paired_sensitivity_statistics.csv"
)

datasets = pd.read_csv(
    BASE / "research_evolution/dataset_evolution.csv"
)

assert len(paired) == 117
assert paired["sha256"].nunique() == 117

y = (
    paired["reference"].astype(str)
    .str.strip().str.lower()
    .str.replace("_", " ", regex=False)
    != "no fracture"
).astype(int).to_numpy()

assert y.sum() == 106

probabilities = {
    "Fusion V2": paired["probability_old"].to_numpy(float),
    "Fusion V6": paired["probability_new"].to_numpy(float)
}

for name, prob in probabilities.items():
    assert np.isfinite(prob).all()
    assert ((prob >= 0) & (prob <= 1)).all()

print("[1/8] Reference data verified")

# ============================================================
# 2. ARCHITECTURE COMPARISON
# ============================================================

architecture = pd.DataFrame([
    [
        "Classification",
        "DenseNet161",
        "MIX_B: 8 heterogeneous classifiers"
    ],
    [
        "Classifier architectures",
        "DenseNet161",
        "ConvNeXt-Tiny, EfficientNetV2-S, ResNet50, Swin-Tiny"
    ],
    [
        "Diagnostic threshold",
        "0.316162",
        "0.56"
    ],
    [
        "Fracture localization",
        "Faster R-CNN",
        "MIX_FULL_HYBRID"
    ],
    [
        "Detector architectures",
        "Faster R-CNN",
        "YOLOv8s, YOLO11s, YOLO26s, Faster R-CNN"
    ],
    [
        "Explainability",
        "Standard Grad-CAM",
        "CAM_A: layer fusion and anatomical correction"
    ],
    [
        "Anatomical segmentation",
        "YOLOv8s-seg V2",
        "MIX_E: three YOLOv8s-seg models"
    ],
    [
        "Anatomical zone fusion",
        "Fusion V2",
        "Z08_FULL_EQUAL"
    ],
    [
        "Zone evidence",
        "Anatomical overlap and shaft margin",
        "BBox overlap, distance support, CAM evidence"
    ]
], columns=[
    "component",
    "original_method",
    "proposed_method"
])

architecture.to_csv(
    TABLES / "architecture_comparison.csv",
    index=False
)

datasets.to_csv(
    TABLES / "dataset_evolution.csv",
    index=False
)

print("[2/8] Architecture and dataset tables saved")

# ============================================================
# 3. PAIRED METRIC COMPARISON
# ============================================================

metric_names = [
    "binary_accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "final_accuracy",
    "positive_e2e",
    "zone_accuracy_given_tp",
    "zone_coverage_positive",
    "zone_accuracy_when_returned"
]

main = metrics[
    metrics["cohort"] == "SHARED117"
].set_index("method")

rows = []

for metric in metric_names:

    a = float(main.loc["Fusion_V2", metric])
    b = float(main.loc["Fusion_V6", metric])

    rows.append({
        "metric": metric,
        "Fusion_V2": a,
        "Fusion_V6": b,
        "difference_pp": (b - a) * 100
    })

comparison = pd.DataFrame(rows)

comparison.to_csv(
    TABLES / "paired_main_comparison.csv",
    index=False
)

metrics.to_csv(
    TABLES / "sensitivity_analysis_all_cohorts.csv",
    index=False
)

stats.to_csv(
    TABLES / "paired_statistical_comparison.csv",
    index=False
)

print("[3/8] Main paired comparison saved")

# ============================================================
# 4. FIGURE SETTINGS
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def save(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIG / f"{name}.png",
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        FIG / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

# ============================================================
# 5. PAIRED ROC AND PR CURVES
# ============================================================

curve_rows = []
score_rows = []

fig, ax = plt.subplots(figsize=(6.5, 5))

for name, prob in probabilities.items():

    fpr, tpr, thresholds = roc_curve(y, prob)
    auc = roc_auc_score(y, prob)

    ax.plot(
        fpr, tpr,
        linewidth=2,
        label=f"{name}: AUC = {auc:.4f}"
    )

    score_rows.append({
        "method": name,
        "roc_auc": float(auc),
        "average_precision": float(
            average_precision_score(y, prob)
        )
    })

    for x, z, t in zip(fpr, tpr, thresholds):

        curve_rows.append({
            "method": name,
            "curve": "ROC",
            "x": x,
            "y": z,
            "threshold": t
        })

ax.plot([0, 1], [0, 1], linestyle="--")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Paired ROC comparison: SHARED117")
ax.legend(loc="lower right")
ax.grid(alpha=0.2)

save(fig, "01_paired_roc")

fig, ax = plt.subplots(figsize=(6.5, 5))

for name, prob in probabilities.items():

    precision, recall, thresholds = (
        precision_recall_curve(y, prob)
    )

    ap = average_precision_score(y, prob)

    ax.step(
        recall, precision,
        where="post",
        linewidth=2,
        label=f"{name}: AP = {ap:.4f}"
    )

    for i, (x, z) in enumerate(zip(recall, precision)):

        curve_rows.append({
            "method": name,
            "curve": "PR",
            "x": x,
            "y": z,
            "threshold": (
                thresholds[i]
                if i < len(thresholds)
                else np.nan
            )
        })

ax.axhline(
    y.mean(),
    linestyle="--",
    label=f"Prevalence = {y.mean():.3f}"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Paired precision-recall comparison: SHARED117")
ax.legend(loc="lower left")
ax.grid(alpha=0.2)

save(fig, "02_paired_pr")

pd.DataFrame(curve_rows).to_csv(
    TABLES / "paired_roc_pr_curve_points.csv",
    index=False
)

scores = pd.DataFrame(score_rows)

scores.to_csv(
    TABLES / "paired_roc_pr_metrics.csv",
    index=False
)

print("[4/8] Paired ROC and PR figures generated")

# ============================================================
# 6. MAIN COMPARISON FIGURES
# ============================================================

selected = [
    "binary_accuracy",
    "sensitivity",
    "final_accuracy",
    "positive_e2e",
    "zone_accuracy_given_tp",
    "zone_coverage_positive"
]

labels = [
    "Binary accuracy",
    "Sensitivity",
    "Final accuracy",
    "Positive E2E",
    "Zone accuracy | TP",
    "Zone coverage"
]

part = comparison.set_index("metric").loc[selected]

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(selected))
width = 0.35

for offset, method in [
    (-width / 2, "Fusion_V2"),
    (width / 2, "Fusion_V6")
]:

    bars = ax.bar(
        x + offset,
        part[method].to_numpy() * 100,
        width,
        label=method.replace("_", " ")
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=9
    )

ax.set_xticks(x, labels, rotation=20, ha="right")
ax.set_ylabel("Performance (%)")
ax.set_ylim(0, 110)
ax.set_title("Original and proposed method: SHARED117")
ax.legend()
ax.grid(axis="y", alpha=0.2)

save(fig, "03_main_performance_comparison")

# Positive-case error decomposition.

decomposition = []

for method in ["Fusion_V2", "Fusion_V6"]:

    row = main.loc[method]

    positive = int(row["positive"])
    tp = int(row["tp"])
    fn = int(row["fn"])

    correct = round(
        row["positive_e2e"] * positive
    )

    returned = round(
        row["zone_coverage_positive"] * positive
    )

    no_zone = tp - returned
    wrong_zone = returned - correct

    assert fn + no_zone + wrong_zone + correct == positive

    decomposition.append({
        "method": method,
        "missed_fracture": fn,
        "zone_undetermined": no_zone,
        "incorrect_zone": wrong_zone,
        "correct_zone": correct
    })

decomp = pd.DataFrame(decomposition)

decomp.to_csv(
    TABLES / "positive_error_decomposition.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(8, 3.5))

left = np.zeros(2)

for col, label in [
    ("missed_fracture", "Missed fracture"),
    ("zone_undetermined", "Zone undetermined"),
    ("incorrect_zone", "Incorrect zone"),
    ("correct_zone", "Correct zone")
]:

    values = decomp[col].to_numpy()

    bars = ax.barh(
        ["Fusion V2", "Fusion V6"],
        values,
        left=left,
        label=label
    )

    for bar, value in zip(bars, values):

        if value > 0:

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_y() + bar.get_height() / 2,
                str(value),
                ha="center",
                va="center"
            )

    left += values

ax.set_xlim(0, 106)
ax.set_xlabel("Number of positive radiographs")
ax.set_title("End-to-end error decomposition")
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.22),
    ncol=2
)

save(fig, "04_positive_error_decomposition")

print("[5/8] Main performance figures generated")

# ============================================================
# 7. GRADCAM ACCURACY AND TIMING
# ============================================================

# Previously recorded TEST515 component comparison.
# Timing includes estimated base CAM computation.

cam = pd.DataFrame({
    "method": [
        "CAM_A", "CAM_B", "CAM_C", "CAM_D",
        "CAM_E", "CAM_F", "CAM_G"
    ],
    "top1_percent": [
        89.80, 83.53, 78.82, 74.12,
        78.04, 84.31, 86.27
    ],
    "estimated_total_ms": [
        162.281, 169.893, 376.763,
        346.778, 730.858, 114.473, 112.962
    ],
    "selected_before_test": [
        True, False, False, False,
        False, False, False
    ]
})

cam["evaluation_population"] = "TEST515"
cam["timing_type"] = "Recorded fusion plus estimated base CAM"

cam.to_csv(
    TABLES / "gradcam_accuracy_timing_reference.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(7, 5))

for _, row in cam.iterrows():

    ax.scatter(
        row["estimated_total_ms"],
        row["top1_percent"],
        s=100 if row["selected_before_test"] else 55,
        marker="*" if row["selected_before_test"] else "o"
    )

    ax.annotate(
        row["method"],
        (
            row["estimated_total_ms"],
            row["top1_percent"]
        ),
        xytext=(7, 5),
        textcoords="offset points"
    )

ax.set_xlabel("Estimated computation time (ms)")
ax.set_ylabel("Top-1 localization accuracy (%)")
ax.set_title("Grad-CAM accuracy-time trade-off: TEST515")
ax.grid(alpha=0.2)

save(fig, "05_gradcam_accuracy_time_tradeoff")

print("[6/8] Grad-CAM trade-off figure generated")

# ============================================================
# 8. DATASET EVOLUTION FIGURE
# ============================================================

dataset_order = [
    "densenet161_mura_baseline_clean",
    "densenet161_v2a_consensus_455_val108_v1",
    "densenet161_v2_final",
    "classification_v4_mixed_80_10_10",
    "classification_v5_mixed_v2"
]

dataset_labels = {
    "densenet161_mura_baseline_clean": "Original",
    "densenet161_v2a_consensus_455_val108_v1": "V2A",
    "densenet161_v2_final": "V2 Final",
    "classification_v4_mixed_80_10_10": "V4",
    "classification_v5_mixed_v2": "V5 V2"
}

part = datasets[
    datasets["dataset"].isin(dataset_order)
].copy()

part["order"] = part["dataset"].map(
    {name: i for i, name in enumerate(dataset_order)}
)

part = part.sort_values("order")

fig, ax = plt.subplots(figsize=(8, 4.5))

x = np.arange(len(part))

train = part["TRAIN"].to_numpy()
valid = part["VALID"].to_numpy()

ax.bar(x, train, label="TRAIN")
ax.bar(x, valid, bottom=train, label="VALID")

for i, total in enumerate(train + valid):

    ax.text(
        i, total + 60,
        str(int(total)),
        ha="center"
    )

ax.set_xticks(
    x,
    part["dataset"].map(dataset_labels)
)

ax.set_ylabel("Unique image hashes")
ax.set_title("Classification dataset evolution")
ax.set_ylim(0, max(train + valid) * 1.15)
ax.legend()
ax.grid(axis="y", alpha=0.2)

save(fig, "06_classification_dataset_evolution")

print("[7/8] Dataset evolution figure generated")

# ============================================================
# 9. LIMITATIONS AND FINAL REPORT
# ============================================================

limitations = [
    "OLD212 and NEW212 contain only 117 identical image hashes.",
    "SHARED117 contains 106 positive and 11 negative images.",
    "ROC and PR results are descriptive for this imbalanced cohort.",
    "COMMON_TP60 is a retrospectively selected subset.",
    "Two shared positive images have known patient-level exposure.",
    "Ten shared negative images have historical exact exposure.",
    "Historical exposure does not necessarily imply final-model exposure.",
    "Full patient-level independence was not established.",
    "Full transformed-duplicate independence was not established.",
    "Not all model-to-training-dataset mappings were verified.",
    "Bootstrap intervals are not multiplicity adjusted.",
    "McNemar tests are image-level comparisons.",
    "Component metrics from different datasets are not directly comparable.",
    "Grad-CAM timing includes estimated base computation.",
    "Grad-CAM reference values require source verification before publication.",
    "No directly comparable original-system timing was established.",
    "Clinical validation was not performed."
]

pd.DataFrame({
    "limitation": limitations
}).to_csv(
    TABLES / "methodological_limitations.csv",
    index=False
)

report = {
    "status": "FINAL_COMPARISON_COMPLETE",
    "paired_images": len(paired),
    "positive_images": int(y.sum()),
    "negative_images": int((1 - y).sum()),
    "architecture_comparison_rows": len(architecture),
    "dataset_evolution_rows": len(datasets),
    "png_figures": len(list(FIG.glob("*.png"))),
    "pdf_figures": len(list(FIG.glob("*.pdf"))),
    "csv_tables": len(list(TABLES.glob("*.csv"))),
    "full_independence_verified": False,
    "new_training": False,
    "new_inference": False,
    "thresholds_changed": False,
    "original_results_modified": False,
    "limitations": limitations
}

(OUT / "final_comparison_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n[PAIRED ROC / PR]")
print(scores.round(4).to_string(index=False))

print("\n[POSITIVE ERROR DECOMPOSITION]")
print(decomp.to_string(index=False))

print("\n[FINAL STATUS]")

for key, value in report.items():

    if key != "limitations":
        print(f"{key}: {value}")

print("\n[8/8] Final comparison saved")
print("Output:", OUT)
print("FINAL COMPARISON COMPLETE")

