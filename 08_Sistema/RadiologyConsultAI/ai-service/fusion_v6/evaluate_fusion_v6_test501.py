from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)

# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "Magistras_Naujas_Nepriklausomas_Tyrimas/"
    "results/fusion_v6/final_test_evaluation"
)

PATH_212 = (
    ROOT / "TEST212/live_evaluation/"
    "fusion_v6_test212_per_image.csv"
)

PATH_289 = (
    ROOT / "TEST_EXTENSION/TEST_EXTENSION289/"
    "live_evaluation/case_predictions.csv"
)

OUT = ROOT / "TEST501"
FIG = OUT / "figures"

# ============================================================
# INTEGRITY
# ============================================================

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


original_hashes = {
    str(PATH_212): file_hash(PATH_212),
    str(PATH_289): file_hash(PATH_289),
}

a = pd.read_csv(PATH_212)
b = pd.read_csv(PATH_289)

a["evaluation_subset"] = "TEST212"
b["evaluation_subset"] = "TEST_EXTENSION289"

assert len(a) == 212
assert len(b) == 289

for df in [a, b]:
    df["sha256"] = (
        df["sha256"].astype("string").str.strip().str.lower()
    )

    assert df.sha256.notna().all()
    assert df.sha256.str.fullmatch(r"[0-9a-f]{64}").all()
    assert df.sha256.is_unique
    assert df.gt_fracture.isin([0, 1]).all()
    assert df.pred_fracture.isin([0, 1]).all()
    assert df.fracture_probability.between(0, 1).all()
    assert np.allclose(df.classification_threshold, 0.56)

    assert (
        (df.fracture_probability >= 0.56).astype(int)
        == df.pred_fracture
    ).all()

    assert (
        df.inference_source
        == "LIVE_FULL_FUSION_V6_PREDICT"
    ).all()

    assert (
        df.classifier_hard_gate_applied
        .astype(str).str.lower() == "false"
    ).all()

    assert (
        df.automatic_diagnostic_override
        .astype(str).str.lower() == "false"
    ).all()

assert not set(a.sha256) & set(b.sha256)

# ============================================================
# COMBINE PREDICTIONS
# ============================================================

data = pd.concat([a, b], ignore_index=True, sort=False)

assert len(data) == 501
assert data.sha256.nunique() == 501
assert (data.gt_fracture == 1).sum() == 169
assert (data.gt_fracture == 0).sum() == 332

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

data["combined_test_id"] = [
    f"TEST501_{i:04d}"
    for i in range(1, len(data) + 1)
]

data["binary_correct"] = (
    data.gt_fracture == data.pred_fracture
)

data["final_class_correct"] = (
    data.gt_zone == data.pred_final_class
)

data.to_csv(
    OUT / "fusion_v6_test501_per_image.csv",
    index=False
)

# ============================================================
# BINARY METRICS
# ============================================================

def binary_metrics(df, name):

    y = df.gt_fracture.astype(int)
    p = df.pred_fracture.astype(int)
    s = df.fracture_probability.astype(float)

    tn, fp, fn, tp = confusion_matrix(
        y, p, labels=[0, 1]
    ).ravel()

    both_classes = y.nunique() == 2

    return {
        "dataset": name,
        "n": len(df),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "accuracy": accuracy_score(y, p),
        "sensitivity": (
            tp / (tp + fn) if tp + fn else np.nan
        ),
        "specificity": (
            tn / (tn + fp) if tn + fp else np.nan
        ),
        "precision": precision_score(
            y, p, zero_division=0
        ),
        "f1": f1_score(
            y, p, zero_division=0
        ),
        "macro_f1": f1_score(
            y, p, labels=[0, 1],
            average="macro", zero_division=0
        ) if both_classes else np.nan,
        "balanced_accuracy": (
            balanced_accuracy_score(y, p)
            if both_classes else np.nan
        ),
        "mcc": (
            matthews_corrcoef(y, p)
            if both_classes else np.nan
        ),
        "roc_auc": (
            roc_auc_score(y, s)
            if both_classes else np.nan
        ),
        "average_precision": (
            average_precision_score(y, s)
            if both_classes else np.nan
        ),
        "brier_score": brier_score_loss(y, s),
    }


datasets = {
    "TEST212": a,
    "TEST289": b,
    "TEST501": data,
}

summary = pd.DataFrame([
    binary_metrics(df, name)
    for name, df in datasets.items()
])

summary.to_csv(
    OUT / "binary_metrics_comparison.csv",
    index=False
)

source_summary = pd.DataFrame([
    binary_metrics(df, source)
    for source, df in data.groupby("source")
])

source_summary.to_csv(
    OUT / "source_specific_metrics.csv",
    index=False
)

# ============================================================
# ANATOMICAL CLASSIFICATION
# ============================================================

GT_CLASSES = [
    "No fracture",
    "Proximal",
    "Shaft",
    "Distal",
]

PRED_CLASSES = GT_CLASSES + ["Undetermined"]

zone_summary = []
zone_details = []

for name, df in datasets.items():

    gt = df.gt_zone.astype(str)
    pred = df.pred_final_class.astype(str)

    assert gt.isin(GT_CLASSES).all(), name
    assert pred.isin(PRED_CLASSES).all(), name

    pos = df[df.gt_fracture == 1]

    zone_summary.append({
        "dataset": name,
        "n": len(df),
        "four_class_accuracy": accuracy_score(gt, pred),
        "four_class_macro_f1": f1_score(
            gt, pred,
            labels=GT_CLASSES,
            average="macro",
            zero_division=0
        ),
        "positive_zone_end_to_end_accuracy": (
            pos.gt_zone == pos.pred_final_class
        ).mean(),
    })

    for zone in GT_CLASSES[1:]:

        sub = pos[pos.gt_zone == zone]

        if len(sub) == 0:
            continue

        detected = sub[sub.pred_fracture == 1]

        zone_details.append({
            "dataset": name,
            "zone": zone,
            "n": len(sub),
            "fracture_sensitivity": (
                sub.pred_fracture == 1
            ).mean(),
            "zone_end_to_end_accuracy": (
                sub.gt_zone == sub.pred_final_class
            ).mean(),
            "zone_accuracy_given_detection": (
                detected.gt_zone
                == detected.pred_final_class
            ).mean() if len(detected) else np.nan,
        })

zone_summary = pd.DataFrame(zone_summary)
zone_details = pd.DataFrame(zone_details)

zone_summary.to_csv(
    OUT / "anatomical_classification_summary.csv",
    index=False
)

zone_details.to_csv(
    OUT / "per_zone_metrics.csv",
    index=False
)

# ============================================================
# LOCALIZATION - ANNOTATED SUBSET ONLY
# ============================================================

loc = b[b.gt_fracture == 1].copy()

assert len(loc) == 63

def bool_values(series):
    values = series.astype(str).str.lower()
    assert values.isin(["true", "false", "1", "0"]).all()
    return values.isin(["true", "1"])


localization = pd.DataFrame([{
    "dataset": "TEST_EXTENSION289",
    "annotated_positive_cases": len(loc),
    "total_TEST501_positive_cases": 169,
    "mean_iou_available_values": loc.top1_iou.mean(),
    "iou_available_cases": loc.top1_iou.notna().sum(),
    "hit50": bool_values(loc.hit50).mean(),
    "hit75": bool_values(loc.hit75).mean(),
    "complete_positive_success": bool_values(
        loc.complete_positive_success
    ).mean(),
}])

localization.to_csv(
    OUT / "localization_annotated_subset_only.csv",
    index=False
)

# ============================================================
# ERROR ANALYSIS
# ============================================================

fp = data[
    (data.gt_fracture == 0)
    & (data.pred_fracture == 1)
]

fn = data[
    (data.gt_fracture == 1)
    & (data.pred_fracture == 0)
]

errors = data[
    data.gt_zone != data.pred_final_class
]

fp.to_csv(OUT / "false_positives.csv", index=False)
fn.to_csv(OUT / "false_negatives.csv", index=False)
errors.to_csv(OUT / "all_final_class_errors.csv", index=False)

fp_zones = pd.crosstab(
    fp.source,
    fp.pred_final_class,
    margins=True
)

fn_zones = pd.crosstab(
    fn.source,
    fn.gt_zone,
    margins=True
)

fp_zones.to_csv(OUT / "fp_source_zone_summary.csv")
fn_zones.to_csv(OUT / "fn_source_zone_summary.csv")

# ============================================================
# SYSTEM PERFORMANCE
# ============================================================

performance = []

timing_cols = [
    "classifier_ms",
    "anatomy_ms",
    "detector_ms",
    "gradcam_ms",
    "fusion_ms",
    "pipeline_total_ms",
    "wall_ms",
]

for name, df in datasets.items():

    for col in timing_cols:

        x = pd.to_numeric(
            df[col], errors="coerce"
        ).dropna()

        performance.append({
            "dataset": name,
            "component": col,
            "n": len(x),
            "mean_ms": x.mean(),
            "median_ms": x.median(),
            "std_ms": x.std(),
            "p95_ms": x.quantile(0.95),
            "min_ms": x.min(),
            "max_ms": x.max(),
        })

performance = pd.DataFrame(performance)

performance.to_csv(
    OUT / "system_performance.csv",
    index=False
)

# ============================================================
# FIGURE CONFIGURATION
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150,
})

def save_figure(name):
    plt.tight_layout()
    plt.savefig(
        FIG / f"{name}.png",
        dpi=600,
        bbox_inches="tight"
    )
    plt.savefig(
        FIG / f"{name}.pdf",
        bbox_inches="tight"
    )
    plt.close()

# ============================================================
# ROC CURVES
# ============================================================

plt.figure(figsize=(7, 6))

for name, df in datasets.items():

    y = df.gt_fracture
    s = df.fracture_probability

    fpr, tpr, _ = roc_curve(y, s)
    auc = roc_auc_score(y, s)

    plt.plot(
        fpr, tpr,
        linewidth=2,
        label=f"{name} (AUC = {auc:.4f})"
    )

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("Fusion V6 - ROC curves")
plt.legend(loc="lower right")
plt.grid(alpha=0.2)

save_figure("01_roc_comparison")

# ============================================================
# PRECISION-RECALL CURVES
# ============================================================

plt.figure(figsize=(7, 6))

for name, df in datasets.items():

    y = df.gt_fracture
    s = df.fracture_probability

    precision, recall, _ = precision_recall_curve(y, s)
    ap = average_precision_score(y, s)

    line, = plt.plot(
        recall, precision,
        linewidth=2,
        label=f"{name} (AP = {ap:.4f})"
    )

    plt.axhline(
        y.mean(),
        color=line.get_color(),
        linestyle=":",
        alpha=0.5
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Fusion V6 - Precision-recall curves")
plt.legend(loc="lower left")
plt.grid(alpha=0.2)

save_figure("02_pr_comparison")

# ============================================================
# BINARY CONFUSION MATRICES
# ============================================================

for name, df in datasets.items():

    cm = confusion_matrix(
        df.gt_fracture,
        df.pred_fracture,
        labels=[0, 1]
    )

    pd.DataFrame(
        cm,
        index=["No fracture", "Fracture"],
        columns=["No fracture", "Fracture"]
    ).to_csv(
        OUT / f"{name}_binary_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        cm,
        display_labels=["No fracture", "Fracture"]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(f"Fusion V6 - {name}")

    save_figure(f"03_binary_confusion_{name}")

# ============================================================
# FOUR-CLASS CONFUSION MATRICES
# ============================================================

for name, df in datasets.items():

    cm = pd.crosstab(
        df.gt_zone,
        df.pred_final_class
    ).reindex(
        index=GT_CLASSES,
        columns=PRED_CLASSES,
        fill_value=0
    )

    assert cm.to_numpy().sum() == len(df)

    cm.to_csv(
        OUT / f"{name}_four_class_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    matrix = cm.to_numpy()

    ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(len(PRED_CLASSES)))
    ax.set_xticklabels(
        PRED_CLASSES,
        rotation=30,
        ha="right"
    )

    ax.set_yticks(range(len(GT_CLASSES)))
    ax.set_yticklabels(GT_CLASSES)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):

            value = matrix[i, j]

            ax.text(
                j, i, str(value),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > matrix.max() / 2
                    else "black"
                )
            )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Fusion V6 - {name}")

    save_figure(f"04_four_class_confusion_{name}")

# ============================================================
# DATASET COMPARISON
# ============================================================

metrics = [
    "accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "balanced_accuracy",
    "roc_auc",
    "average_precision",
]

ax = (
    summary.set_index("dataset")[metrics].T * 100
).plot.bar(
    figsize=(12, 6),
    width=0.8
)

ax.set_ylabel("Score (%)")
ax.set_ylim(0, 105)
ax.set_title("Fusion V6 - Dataset comparison")
ax.set_xticklabels(
    [
        "Accuracy", "Sensitivity", "Specificity",
        "Precision", "F1", "Balanced accuracy",
        "ROC-AUC", "AP"
    ],
    rotation=25,
    ha="right"
)

ax.grid(axis="y", alpha=0.2)

save_figure("05_dataset_comparison")

# ============================================================
# SOURCE COMPARISON
# ============================================================

ax = (
    source_summary.set_index("dataset")[
        ["accuracy", "sensitivity", "specificity", "f1"]
    ] * 100
).plot.bar(
    figsize=(10, 6)
)

ax.set_ylabel("Score (%)")
ax.set_ylim(0, 105)
ax.set_title("Fusion V6 - Source-specific performance")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)

save_figure("06_source_comparison")

# ============================================================
# ERROR DISTRIBUTION
# ============================================================

ax = source_summary.set_index("dataset")[
    ["FP", "FN"]
].plot.bar(figsize=(9, 5))

ax.set_ylabel("Number of cases")
ax.set_title("Fusion V6 - Errors by data source")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)

save_figure("07_errors_by_source")

# ============================================================
# FINAL INTEGRITY REPORT
# ============================================================

unchanged = all(
    file_hash(Path(path)) == original_hash
    for path, original_hash in original_hashes.items()
)

assert unchanged

audit = {
    "evaluation": "TEST501",
    "evaluation_type": "EXPLORATORY_POOLED_EVALUATION",
    "primary_test": "TEST212",
    "extension_test": "TEST_EXTENSION289",
    "n": len(data),
    "positive": 169,
    "negative": 332,
    "unique_sha256": data.sha256.nunique(),
    "cross_dataset_exact_hash_overlap": 0,
    "classification_threshold": 0.56,
    "model_inference_repeated": False,
    "model_training_performed": False,
    "threshold_optimization_performed": False,
    "original_prediction_files_unchanged": unchanged,
    "full_patient_independence_confirmed": False,
    "localization_metrics_scope": "TEST_EXTENSION289_ONLY",
    "clinical_validation": False,
    "input_file_sha256": original_hashes,
}

with open(
    OUT / "evaluation_audit.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(audit, f, indent=2)

# ============================================================
# TERMINAL OUTPUT
# ============================================================

print("\n" + "=" * 80)
print("FUSION V6 - TEST501 FINAL EVALUATION")
print("=" * 80)

print("\n[1] BINARY METRICS")
print(summary.round(4).to_string(index=False))

print("\n[2] ANATOMICAL CLASSIFICATION")
print(zone_summary.round(4).to_string(index=False))

print("\n[3] PER-ZONE METRICS")
print(zone_details.round(4).to_string(index=False))

print("\n[4] SOURCE-SPECIFIC METRICS")
print(source_summary.round(4).to_string(index=False))

print("\n[5] LOCALIZATION - ANNOTATED SUBSET ONLY")
print(localization.round(4).to_string(index=False))

print("\n[6] FALSE POSITIVES BY SOURCE AND ZONE")
print(fp_zones.to_string())

print("\n[7] FALSE NEGATIVES BY SOURCE AND ZONE")
print(fn_zones.to_string())

print("\n[8] PIPELINE PERFORMANCE")
print(
    performance[
        performance.component == "pipeline_total_ms"
    ].round(3).to_string(index=False)
)

print("\n[9] INTEGRITY")
print("Unique SHA256:", data.sha256.nunique())
print("Original prediction files unchanged:", unchanged)
print("Model inference repeated: False")
print("Threshold optimization: False")

print("\n[10] OUTPUT")
print("Results:", OUT.resolve())
print("PNG figures:", len(list(FIG.glob("*.png"))))
print("PDF figures:", len(list(FIG.glob("*.pdf"))))

print("\nTEST501 EVALUATION COMPLETE")
