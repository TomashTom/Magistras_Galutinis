import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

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
    ConfusionMatrixDisplay
)

# ============================================================
# 1. PATHS
# ============================================================

P = Path(__file__).resolve().parent
F = P / "results/fusion_v6"
R = F / "final_test_evaluation"

OUT = R / "TEST1016"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

PATHS = {
    "TEST212": (
        R / "TEST212/live_evaluation"
        / "fusion_v6_test212_per_image.csv"
    ),
    "TEST289": (
        R / "TEST_EXTENSION/TEST_EXTENSION289/live_evaluation"
        / "case_predictions.csv"
    ),
    "TEST515": (
        R / "TEST515/live_evaluation"
        / "case_predictions.csv"
    )
}

EXPECTED = {
    "TEST212": 212,
    "TEST289": 289,
    "TEST515": 515
}

ZONES = ["Proximal", "Shaft", "Distal"]
CLASSES = ["No fracture"] + ZONES

EXCLUDED_SHA = (
    "8873606528ec53fa6c12032ec9a49f9bd"
    "0e8f7be3791505c9f53aa4e21341447"
)

LOCK_SHA = (
    "8f3071e3c20c5986842101ad81cd50c7d"
    "3102152d73abb6ad9c2adc6422937d1"
)

CONFIG_SHA = (
    "7dc52f5eac67b828adc1a1645bf71869c"
    "058cf982e41c3a48c4161b0d8adbdd4"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

def save_json(path, obj):
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(
            obj, f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

def as_bool(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0"])
    )

def safe_div(a, b):
    return float(a / b) if b else np.nan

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

print("=" * 80)
print("FULL FUSION V6 - TEST1016 COMBINED EVALUATION")
print("=" * 80)

# ============================================================
# 2. FROZEN SYSTEM INTEGRITY
# ============================================================

lock_path = F / "final_component/fusion_v6_FROZEN.json"
config_path = F / "final_component/fusion_v6_config.json"

assert sha(lock_path) == LOCK_SHA
assert sha(config_path) == CONFIG_SHA

lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

print("\n[1] FROZEN SYSTEM IDENTITY: PASS")

# ============================================================
# 3. LOAD AND VERIFY ORIGINAL PREDICTIONS
# ============================================================

frames = {}
input_hashes = {}
cache_audit = []

for name, path in PATHS.items():

    assert path.is_file(), path

    input_hashes[str(path)] = sha(path)

    df = pd.read_csv(path)

    assert len(df) == EXPECTED[name]
    assert df.sha256.is_unique

    assert df.gt_fracture.isin([0, 1]).all()
    assert df.pred_fracture.isin([0, 1]).all()

    assert df.fracture_probability.between(0, 1).all()
    assert df.classification_threshold.eq(0.56).all()

    assert np.array_equal(
        df.pred_fracture.to_numpy(),
        df.fracture_probability.ge(0.56)
        .astype(int).to_numpy()
    )

    assert not as_bool(
        df.classifier_hard_gate_applied
    ).any()

    assert not as_bool(
        df.automatic_diagnostic_override
    ).any()

    cache = path.parent / "case_predictions"
    arrays = path.parent / "case_arrays"

    assert len(list(cache.glob("*.json"))) == len(df)
    assert len(list(arrays.glob("*.npz"))) == len(df)

    print(f"\nVerifying {name} cache...")

    for index, row in enumerate(
        df.itertuples(index=False), 1
    ):

        jp = cache / f"{row.sha256}.json"
        ap = arrays / f"{row.sha256}.npz"

        assert jp.is_file(), jp
        assert ap.is_file(), ap

        data = read_json(jp)

        assert data["sha256"] == row.sha256
        assert str(data["test_id"]) == str(row.test_id)

        identity = data["cache_identity"]

        assert identity["fusion_lock_sha256"] == LOCK_SHA
        assert identity["configuration_sha256"] == CONFIG_SHA

        assert data["arrays_sha256"] == sha(ap)

        pred = data["prediction"]

        assert int(pred["fractureDetected"]) == int(
            row.pred_fracture
        )

        assert np.isclose(
            pred["fracture_probability"],
            row.fracture_probability,
            atol=1e-10,
            rtol=0
        )

        assert pred["classification_threshold"] == 0.56

        cache_audit.append({
            "dataset": name,
            "sha256": row.sha256,
            "json_sha256": sha(jp),
            "arrays_sha256": data["arrays_sha256"],
            "runtime_sha256": identity["runtime_sha256"],
            "configuration_sha256":
                identity["configuration_sha256"],
            "fusion_lock_sha256":
                identity["fusion_lock_sha256"],
            "protocol_sha256":
                identity.get("protocol_sha256", "")
        })

        if index % 100 == 0 or index == len(df):
            print(f"{name}: {index}/{len(df)}")

    df["evaluation_subset"] = name

    if name in ["TEST212", "TEST289"]:

        df["zone_annotation_available"] = (
            df.gt_zone.isin(CLASSES)
        )

        df["zone_annotation_provenance"] = (
            "EXISTING_TEST212_REFERENCE"
            if name == "TEST212"
            else "TEST289_MANUAL_NON_EXPERT"
        )

    else:

        df["zone_annotation_available"] = (
            as_bool(df.zone_gt_available)
        )

        df["zone_annotation_provenance"] = np.where(
            df.gt_fracture.eq(0),
            "NEGATIVE_CLASS",
            "POSITIVE_ZONE_UNVERIFIED"
        )

    frames[name] = df

cache_df = pd.DataFrame(cache_audit)

assert len(cache_df) == 1016
assert cache_df.runtime_sha256.nunique() == 1

cache_df.to_csv(
    OUT / "prediction_cache_integrity.csv",
    index=False
)

print("\n[2] ALL 1016 PREDICTION CACHES: PASS")

# ============================================================
# 4. COMBINE DATASETS
# ============================================================

combined = pd.concat(
    list(frames.values()),
    ignore_index=True,
    sort=False
)

assert len(combined) == 1016
assert combined.sha256.is_unique

assert combined.gt_fracture.eq(1).sum() == 424
assert combined.gt_fracture.eq(0).sum() == 592

combined["combined_test_id"] = [
    f"TEST1016_{i:04d}"
    for i in range(1, len(combined) + 1)
]

assert combined.sha256.eq(EXCLUDED_SHA).sum() == 1

sensitivity_subset = combined[
    ~combined.sha256.eq(EXCLUDED_SHA)
].copy()

assert len(sensitivity_subset) == 1015

test501 = combined[
    combined.evaluation_subset.isin(
        ["TEST212", "TEST289"]
    )
].copy()

test514 = frames["TEST515"][
    ~frames["TEST515"].sha256.eq(EXCLUDED_SHA)
].copy()

assert len(test501) == 501
assert len(test514) == 514

groups = {
    "TEST212": frames["TEST212"],
    "TEST289": frames["TEST289"],
    "TEST501": test501,
    "TEST515": frames["TEST515"],
    "TEST514": test514,
    "TEST1016": combined,
    "TEST1015": sensitivity_subset
}

print("\n[3] COMBINED DATASET: PASS")
print("Images:", len(combined))
print("Positive:", combined.gt_fracture.eq(1).sum())
print("Negative:", combined.gt_fracture.eq(0).sum())

# ============================================================
# 5. BINARY CLASSIFICATION METRICS
# ============================================================

def binary_metrics(df):

    y = df.gt_fracture.to_numpy(dtype=int)
    p = df.pred_fracture.to_numpy(dtype=int)
    s = df.fracture_probability.to_numpy(dtype=float)

    tn, fp, fn, tp = confusion_matrix(
        y, p, labels=[0, 1]
    ).ravel()

    both_classes = len(np.unique(y)) == 2

    return {
        "images": len(df),
        "positive": int(y.sum()),
        "negative": int(len(y) - y.sum()),

        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),

        "accuracy": float(accuracy_score(y, p)),
        "sensitivity": safe_div(tp, tp + fn),
        "specificity": safe_div(tn, tn + fp),
        "precision": safe_div(tp, tp + fp),

        "f1": float(
            f1_score(y, p, zero_division=0)
        ),

        "macro_f1": float(
            f1_score(
                y, p,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        ) if both_classes else np.nan,

        "balanced_accuracy": float(
            balanced_accuracy_score(y, p)
        ) if both_classes else np.nan,

        "mcc": float(
            matthews_corrcoef(y, p)
        ) if both_classes else np.nan,

        "roc_auc": float(
            roc_auc_score(y, s)
        ) if both_classes else np.nan,

        "pr_auc_average_precision": float(
            average_precision_score(y, s)
        ) if both_classes else np.nan,

        "brier_score": float(
            brier_score_loss(y, s)
        )
    }

binary_df = pd.DataFrame([
    {
        "dataset": name,
        **binary_metrics(df)
    }
    for name, df in groups.items()
])

source_df = pd.DataFrame([
    {
        "source": name,
        **binary_metrics(df)
    }
    for name, df in combined.groupby("source")
])

source_subset_df = pd.DataFrame([
    {
        "dataset": dataset,
        "source": source,
        **binary_metrics(df)
    }
    for (dataset, source), df in combined.groupby(
        ["evaluation_subset", "source"]
    )
])

print("\n[4] BINARY CLASSIFICATION COMPARISON")

print(
    binary_df.round(4).to_string(index=False)
)

print("\n[5] SOURCE-SPECIFIC RESULTS")

print(
    source_df.round(4).to_string(index=False)
)

# ============================================================
# 6. BBOX LOCALIZATION
# ============================================================

combined["bbox_reference_available"] = (
    combined.gt_fracture.eq(1)
    & combined.top1_iou.notna()
    & combined.gt_bbox_count.fillna(0).gt(0)
)

def localization_metrics(df):

    required_columns = {
        "top1_iou",
        "gt_bbox_count"
    }

    if not required_columns.issubset(df.columns):

        return {
            "positive_images_total":
                int(df.gt_fracture.eq(1).sum()),
            "annotated_positive_images": 0
        }

    p = df[
        df.gt_fracture.eq(1)
        & df.top1_iou.notna()
        & df.gt_bbox_count.fillna(0).gt(0)
    ].copy()

    if not len(p):
        return {
            "positive_images_total":
                int(df.gt_fracture.eq(1).sum()),
            "annotated_positive_images": 0
        }

    hit50 = p.top1_iou.ge(0.5)
    hit75 = p.top1_iou.ge(0.75)

    detected = p.pred_fracture.eq(1)

    return {
        "positive_images_total":
            int(df.gt_fracture.eq(1).sum()),

        "annotated_positive_images": len(p),

        "mean_iou": float(p.top1_iou.mean()),
        "median_iou": float(p.top1_iou.median()),

        "hit50": float(hit50.mean()),
        "hit75": float(hit75.mean()),

        "end_to_end_hit50": float(
            (detected & hit50).mean()
        ),

        "end_to_end_hit75": float(
            (detected & hit75).mean()
        ),

        "hit50_count": int(hit50.sum()),
        "hit75_count": int(hit75.sum()),

        "end_to_end_hit50_count": int(
            (detected & hit50).sum()
        ),

        "end_to_end_hit75_count": int(
            (detected & hit75).sum()
        )
    }

localization_df = pd.DataFrame([
    {
        "dataset": name,
        **localization_metrics(df)
    }
    for name, df in groups.items()
])

localization_source_df = pd.DataFrame([
    {
        "source": name,
        **localization_metrics(df)
    }
    for name, df in combined.groupby("source")
])

assert combined.bbox_reference_available.sum() == 318

print("\n[6] BBOX LOCALIZATION")
print(
    localization_df.round(4).to_string(index=False)
)

# ============================================================
# 7. ANATOMICAL ZONE EVALUATION
# ============================================================

zone_reference = combined[
    combined.evaluation_subset.isin(
        ["TEST212", "TEST289"]
    )
    & combined.zone_annotation_available
].copy()

assert len(zone_reference) == 501

zone_reference["zone_correct"] = (
    zone_reference.gt_zone.eq(
        zone_reference.pred_final_class
    )
)

zone_rows = []
per_zone_rows = []

for name, df in [
    (
        "TEST212",
        zone_reference[
            zone_reference.evaluation_subset.eq("TEST212")
        ]
    ),
    (
        "TEST289",
        zone_reference[
            zone_reference.evaluation_subset.eq("TEST289")
        ]
    ),
    ("TEST501_ZONE_REFERENCE", zone_reference)
]:

    positive = df[df.gt_fracture.eq(1)]
    detected = positive[positive.pred_fracture.eq(1)]

    zone_rows.append({
        "dataset": name,
        "reference_images": len(df),
        "positive_reference_images": len(positive),

        "four_class_accuracy": float(
            df.zone_correct.mean()
        ),

        "four_class_macro_f1": float(
            f1_score(
                df.gt_zone,
                df.pred_final_class,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        ),

        "positive_zone_end_to_end_accuracy": float(
            positive.zone_correct.mean()
        ),

        "positive_zone_conditional_accuracy": float(
            detected.zone_correct.mean()
        ) if len(detected) else np.nan,

        "positive_zone_evidence_accuracy": float(
            positive.zone_evidence.eq(
                positive.gt_zone
            ).mean()
        )
    })

    for zone in ZONES:

        z = positive[positive.gt_zone.eq(zone)]
        zd = z[z.pred_fracture.eq(1)]

        per_zone_rows.append({
            "dataset": name,
            "zone": zone,
            "images": len(z),

            "sensitivity": float(
                z.pred_fracture.mean()
            ),

            "end_to_end_zone_accuracy": float(
                z.zone_correct.mean()
            ),

            "conditional_zone_accuracy": float(
                zd.zone_correct.mean()
            ) if len(zd) else np.nan,

            "zone_evidence_accuracy": float(
                z.zone_evidence.eq(z.gt_zone).mean()
            )
        })

zone_df = pd.DataFrame(zone_rows)
per_zone_df = pd.DataFrame(per_zone_rows)

print("\n[7] ANATOMICAL ZONE RESULTS")
print(zone_df.round(4).to_string(index=False))

print("\nPER-ZONE RESULTS")
print(per_zone_df.round(4).to_string(index=False))

# ============================================================
# 8. GRAD-CAM LOCALIZATION
# ============================================================

cam_rows = []

for name, df in [
    ("TEST515", frames["TEST515"]),
    ("TEST514", test514)
]:

    p = df[df.gt_fracture.eq(1)]

    cam_rows.append({
        "dataset": name,
        "positive_images": len(p),

        "top1_hit": float(
            as_bool(p.gradcam_gt_top1_hit).mean()
        ),

        "top3_hit": float(
            as_bool(p.gradcam_gt_top3_hit).mean()
        ),

        "top5_hit": float(
            as_bool(p.gradcam_gt_top5_hit).mean()
        )
    })

cam_df = pd.DataFrame(cam_rows)

print("\n[8] GRAD-CAM RESULTS")
print(cam_df.round(4).to_string(index=False))

# ============================================================
# 9. ERROR ANALYSIS
# ============================================================

combined["outcome"] = np.select(
    [
        combined.gt_fracture.eq(1)
        & combined.pred_fracture.eq(1),

        combined.gt_fracture.eq(0)
        & combined.pred_fracture.eq(0),

        combined.gt_fracture.eq(0)
        & combined.pred_fracture.eq(1),

        combined.gt_fracture.eq(1)
        & combined.pred_fracture.eq(0)
    ],
    ["TP", "TN", "FP", "FN"],
    default="UNKNOWN"
)

assert not combined.outcome.eq("UNKNOWN").any()

fp = combined[combined.outcome.eq("FP")]
fn = combined[combined.outcome.eq("FN")]

assert len(fp) == 117
assert len(fn) == 66

errors_source = pd.crosstab(
    combined.source,
    combined.outcome
).reindex(
    columns=["TP", "TN", "FP", "FN"],
    fill_value=0
)

print("\n[9] ERRORS BY SOURCE")
print(errors_source.to_string())

# ============================================================
# 10. SYSTEM PERFORMANCE
# ============================================================

timing_cols = [
    "classifier_ms",
    "anatomy_ms",
    "detector_ms",
    "gradcam_ms",
    "fusion_ms",
    "pipeline_total_ms",
    "wall_ms"
]

timing_rows = []

for name, df in groups.items():

    for col in timing_cols:

        s = df[col].dropna()

        timing_rows.append({
            "dataset": name,
            "component": col,
            "images": len(s),
            "mean_ms": float(s.mean()),
            "median_ms": float(s.median()),
            "p95_ms": float(s.quantile(0.95)),
            "max_ms": float(s.max())
        })

timing_df = pd.DataFrame(timing_rows)

print("\n[10] TEST1016 SYSTEM PERFORMANCE")

print(
    timing_df[
        timing_df.dataset.eq("TEST1016")
    ].round(3).to_string(index=False)
)

# ============================================================
# 11. SCIENTIFIC FIGURES
# ============================================================

print("\n[11] GENERATING SCIENTIFIC FIGURES")

plot_groups = [
    "TEST212",
    "TEST289",
    "TEST515",
    "TEST1016"
]

colors = {
    "TEST212": "#4477AA",
    "TEST289": "#CC6677",
    "TEST515": "#228833",
    "TEST1016": "#332288"
}

# Figure 1: ROC comparison

plt.figure(figsize=(7, 6))

for name in plot_groups:

    df = groups[name]

    fpr, tpr, _ = roc_curve(
        df.gt_fracture,
        df.fracture_probability
    )

    auc = roc_auc_score(
        df.gt_fracture,
        df.fracture_probability
    )

    plt.plot(
        fpr, tpr,
        linewidth=2,
        color=colors[name],
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1], [0, 1],
    "--", color="gray",
    linewidth=1
)

plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC comparison of Full Fusion V6")
plt.legend(loc="lower right")
plt.grid(alpha=0.15)

save_figure("01_roc_comparison")

# Figure 2: Precision-recall comparison

plt.figure(figsize=(7, 6))

for name in plot_groups:

    df = groups[name]

    precision, recall, _ = precision_recall_curve(
        df.gt_fracture,
        df.fracture_probability
    )

    ap = average_precision_score(
        df.gt_fracture,
        df.fracture_probability
    )

    plt.plot(
        recall, precision,
        linewidth=2,
        color=colors[name],
        label=f"{name} (AP = {ap:.3f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-recall comparison")
plt.legend(loc="lower left")
plt.grid(alpha=0.15)

save_figure("02_precision_recall_comparison")

# Figure 3: Combined confusion matrix

cm = confusion_matrix(
    combined.gt_fracture,
    combined.pred_fracture,
    labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No fracture", "Fracture"]
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False,
    values_format="d"
)

ax.set_title("TEST1016 binary confusion matrix")

save_figure("03_test1016_confusion_matrix")

# Figure 4: Normalized confusion matrix

cm_norm = confusion_matrix(
    combined.gt_fracture,
    combined.pred_fracture,
    labels=[0, 1],
    normalize="true"
)

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay(
    confusion_matrix=cm_norm,
    display_labels=["No fracture", "Fracture"]
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False,
    values_format=".3f"
)

ax.set_title("TEST1016 normalized confusion matrix")

save_figure("04_test1016_normalized_confusion_matrix")

# Figure 5: Binary metrics comparison

b = binary_df.set_index("dataset").loc[plot_groups]

cols = [
    "accuracy",
    "sensitivity",
    "specificity",
    "f1"
]

x = np.arange(len(cols))
width = 0.19

plt.figure(figsize=(10, 5.5))

for i, name in enumerate(plot_groups):

    values = b.loc[name, cols].to_numpy(dtype=float)

    plt.bar(
        x + (i - 1.5) * width,
        values,
        width=width,
        color=colors[name],
        label=name
    )

plt.xticks(
    x,
    ["Accuracy", "Sensitivity", "Specificity", "F1-score"]
)

plt.ylim(0, 1.08)
plt.ylabel("Metric value")
plt.title("Binary classification performance")
plt.legend(ncol=4, loc="upper center")
plt.grid(axis="y", alpha=0.15)

save_figure("05_binary_metrics_comparison")

# Figure 6: Source-specific performance

s = source_df.set_index("source")

x = np.arange(len(s))
width = 0.25

plt.figure(figsize=(10, 5.5))

for i, col in enumerate([
    "accuracy",
    "sensitivity",
    "specificity"
]):

    plt.bar(
        x + (i - 1) * width,
        s[col],
        width=width,
        label=col.capitalize()
    )

plt.xticks(x, s.index)
plt.ylim(0, 1.08)
plt.ylabel("Metric value")
plt.title("Performance across data sources")
plt.legend(ncol=3)
plt.grid(axis="y", alpha=0.15)

save_figure("06_source_specific_performance")

# Figure 7: Error distribution by source

plt.figure(figsize=(9, 5))

x = np.arange(len(errors_source))

plt.bar(
    x - 0.18,
    errors_source.FP,
    width=0.36,
    label="False positives",
    color="#CC6677"
)

plt.bar(
    x + 0.18,
    errors_source.FN,
    width=0.36,
    label="False negatives",
    color="#4477AA"
)

plt.xticks(x, errors_source.index)
plt.ylabel("Number of images")
plt.title("TEST1016 classification errors by source")
plt.legend()
plt.grid(axis="y", alpha=0.15)

save_figure("07_errors_by_source")

# Figure 8: Localization comparison

loc_names = [
    "TEST289",
    "TEST515",
    "TEST1016"
]

l = localization_df.set_index("dataset").loc[loc_names]

cols = [
    "mean_iou",
    "hit50",
    "hit75",
    "end_to_end_hit50"
]

x = np.arange(len(cols))

plt.figure(figsize=(10, 5.5))

for i, name in enumerate(loc_names):

    plt.bar(
        x + (i - 1) * 0.25,
        l.loc[name, cols].to_numpy(dtype=float),
        width=0.25,
        color=colors[name],
        label=name
    )

plt.xticks(
    x,
    [
        "Mean IoU",
        "Hit@0.50",
        "Hit@0.75",
        "E2E Hit@0.50"
    ]
)

plt.ylim(0, 1.08)
plt.ylabel("Metric value")
plt.title("Localization on BBox-annotated positive images")
plt.legend()
plt.grid(axis="y", alpha=0.15)

save_figure("08_localization_comparison")

# Figure 9: Anatomical zone confusion matrix

zone_cm = pd.crosstab(
    zone_reference.gt_zone,
    zone_reference.pred_final_class
).reindex(
    index=CLASSES,
    columns=CLASSES + ["Undetermined"],
    fill_value=0
)

fig, ax = plt.subplots(figsize=(8, 6))

im = ax.imshow(
    zone_cm.to_numpy(),
    cmap="Blues"
)

ax.set_xticks(
    np.arange(len(zone_cm.columns)),
    zone_cm.columns,
    rotation=30,
    ha="right"
)

ax.set_yticks(
    np.arange(len(zone_cm.index)),
    zone_cm.index
)

for i in range(len(zone_cm.index)):
    for j in range(len(zone_cm.columns)):

        value = zone_cm.iloc[i, j]

        ax.text(
            j, i, str(value),
            ha="center",
            va="center",
            color=(
                "white"
                if value > zone_cm.to_numpy().max() / 2
                else "black"
            )
        )

ax.set_xlabel("Predicted class")
ax.set_ylabel("Reference class")
ax.set_title("Anatomical classification: TEST501 reference subset")

save_figure("09_anatomical_zone_confusion_matrix")

# Figure 10: Grad-CAM localization

c = cam_df.set_index("dataset").loc["TEST515"]

values = [
    c.top1_hit,
    c.top3_hit,
    c.top5_hit
]

plt.figure(figsize=(6.5, 5))

bars = plt.bar(
    ["Top-1", "Top-3", "Top-5"],
    values,
    color="#4477AA",
    width=0.55
)

for bar, value in zip(bars, values):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.015,
        f"{value * 100:.2f}%",
        ha="center"
    )

plt.ylim(0, 1.10)
plt.ylabel("Point localization hit rate")
plt.title("CAM_A localization on TEST515")
plt.grid(axis="y", alpha=0.15)

save_figure("10_gradcam_localization")

# Figure 11: Pipeline execution time

t = timing_df[
    timing_df.component.eq("pipeline_total_ms")
].set_index("dataset").loc[plot_groups]

x = np.arange(len(t))

plt.figure(figsize=(8, 5))

plt.bar(
    x - 0.18,
    t.mean_ms,
    width=0.36,
    label="Mean"
)

plt.bar(
    x + 0.18,
    t.p95_ms,
    width=0.36,
    label="P95"
)

plt.xticks(x, t.index)
plt.ylabel("Execution time (ms)")
plt.title("Full Fusion V6 inference time")
plt.legend()
plt.grid(axis="y", alpha=0.15)

save_figure("11_pipeline_execution_time")

# Figure 12: Dataset composition

composition = pd.crosstab(
    combined.source,
    combined.gt_fracture
).reindex(
    columns=[0, 1],
    fill_value=0
)

plt.figure(figsize=(9, 5))

plt.bar(
    composition.index,
    composition[0],
    label="No fracture",
    color="#4477AA"
)

plt.bar(
    composition.index,
    composition[1],
    bottom=composition[0],
    label="Fracture",
    color="#CC6677"
)

plt.ylabel("Number of images")
plt.title("TEST1016 dataset composition")
plt.legend()
plt.grid(axis="y", alpha=0.15)

save_figure("12_dataset_composition")

# ============================================================
# 12. SAVE ALL RESULTS
# ============================================================

combined.to_csv(
    OUT / "fusion_v6_test1016_per_image.csv",
    index=False
)

sensitivity_subset.to_csv(
    OUT / "fusion_v6_test1015_per_image.csv",
    index=False
)

binary_df.to_csv(
    OUT / "binary_metrics_comparison.csv",
    index=False
)

source_df.to_csv(
    OUT / "source_specific_metrics.csv",
    index=False
)

source_subset_df.to_csv(
    OUT / "source_by_dataset_metrics.csv",
    index=False
)

localization_df.to_csv(
    OUT / "localization_annotated_subset_only.csv",
    index=False
)

localization_source_df.to_csv(
    OUT / "localization_by_source.csv",
    index=False
)

zone_df.to_csv(
    OUT / "anatomical_classification_summary.csv",
    index=False
)

per_zone_df.to_csv(
    OUT / "per_zone_metrics.csv",
    index=False
)

cam_df.to_csv(
    OUT / "gradcam_metrics.csv",
    index=False
)

timing_df.to_csv(
    OUT / "system_performance.csv",
    index=False
)

fp.to_csv(
    OUT / "false_positives.csv",
    index=False
)

fn.to_csv(
    OUT / "false_negatives.csv",
    index=False
)

errors_source.to_csv(
    OUT / "errors_by_source.csv"
)

zone_cm.to_csv(
    OUT / "anatomical_zone_confusion_matrix.csv"
)

pd.DataFrame(
    cm,
    index=["No fracture", "Fracture"],
    columns=["No fracture", "Fracture"]
).to_csv(
    OUT / "binary_confusion_matrix.csv"
)

composition.to_csv(
    OUT / "dataset_composition.csv"
)

# ============================================================
# 13. POST-EVALUATION INTEGRITY
# ============================================================

for path, original_hash in input_hashes.items():

    assert sha(path) == original_hash

assert sha(lock_path) == LOCK_SHA
assert sha(config_path) == CONFIG_SHA

summary = {
    "status": "TEST1016_COMBINED_EVALUATION_COMPLETE",

    "images": 1016,
    "positive_images": 424,
    "negative_images": 592,
    "unique_sha256": 1016,

    "verified_prediction_json": len(cache_df),
    "verified_prediction_npz": len(cache_df),

    "unique_runtime_hashes": int(
        cache_df.runtime_sha256.nunique()
    ),

    "classification_threshold": 0.56,

    "binary_metrics": binary_metrics(combined),

    "test1015_sensitivity_analysis":
        binary_metrics(sensitivity_subset),

    "localization_metrics":
        localization_metrics(combined),

    "zone_reference_images": len(zone_reference),

    "positive_zone_reference_images": int(
        zone_reference.gt_fracture.eq(1).sum()
    ),

    "gradcam_reference_positive_images": 255,

    "test515_positive_zone_annotations_verified": 0,

    "png_figures": len(list(FIG.glob("*.png"))),
    "pdf_figures": len(list(FIG.glob("*.pdf"))),

    "new_model_inference": False,
    "model_training": False,
    "parameter_optimization": False,
    "test_based_model_selection": False,

    "configuration_modified": False,
    "original_results_modified": False,

    "independent_fourth_test": False,
    "complete_patient_independence_verified": False,
    "clinical_validation_completed": False,

    "limitations": [
        "TEST1016 pools three previously evaluated datasets.",
        "No exact SHA256 overlap exists between the three datasets.",
        "Patient and transformed-image independence is not fully established.",
        "TEST515 is retrospective.",
        "TEST1015 removes one predefined historical exposure case.",
        "Removing one case does not establish full independence.",
        "Localization is evaluated only on 318 annotated positive images.",
        "Anatomical zone evaluation is restricted to TEST212 and TEST289.",
        "TEST289 zone annotations are not expert verified.",
        "Grad-CAM point localization is evaluated only on TEST515.",
        "PediaSHF and Mendeley contain only positive cases in TEST1016."
    ],

    "input_artifacts": input_hashes
}

save_json(
    OUT / "evaluation_audit.json",
    summary
)

print("\n[12] POST-EVALUATION INTEGRITY: PASS")

print("\nFINAL TEST1016 SUMMARY")
print(json.dumps(summary, indent=2))

print("\nRESULTS:", OUT)
print("FIGURES:", FIG)

print("=" * 80)
print("TEST1016 COMBINED EVALUATION COMPLETE")
print("=" * 80)
