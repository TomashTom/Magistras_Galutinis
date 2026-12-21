from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score

ROOT = Path(
    "Magistras_Naujas_Nepriklausomas_Tyrimas/"
    "results/fusion_v6/final_test_evaluation/"
    "TEST501/component_analysis"
)

INPUT = ROOT / "fusion_v6_test501_components.csv"

OUT = ROOT / "detector_gradcam_analysis"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

original_hash = hashlib.sha256(INPUT.read_bytes()).hexdigest()

data = pd.read_csv(INPUT)

assert len(data) == 501
assert data.sha256.is_unique

FEATURES = [
    "fracture_probability",
    "classification_margin",
    "classifier_probability_std",
    "detection_confidence",
    "detector_candidate_count",
    "detector_consensus_support50_fraction",
    "detector_consensus_mean_best_iou",
    "cam_detector_top3_support",
    "cam_detector_top5_support",
    "cam_detector_energy_inside_bbox",
    "zone_confidence",
    "zone_margin",
    "model_disagreement",
]

DETECTORS = [
    "detector_agreement_YOLO11s_V5_C",
    "detector_agreement_YOLO26s_V5_C",
    "detector_agreement_YOLOv8s_V5_C",
    "detector_agreement_FasterRCNN_V5_A",
]

GROUPS = {
    "TP": data[data.outcome == "TP"],
    "TN": data[data.outcome == "TN"],
    "FP": data[data.outcome == "FP"],
    "FN": data[data.outcome == "FN"],

    "FRACATLAS_FP": data[
        (data.source == "FracAtlas")
        & (data.outcome == "FP")
    ],

    "FRACATLAS_TN": data[
        (data.source == "FracAtlas")
        & (data.outcome == "TN")
    ],

    "FRACATLAS_TP": data[
        (data.source == "FracAtlas")
        & (data.outcome == "TP")
    ],

    "PROXIMAL_FN": data[
        (data.gt_zone == "Proximal")
        & (data.outcome == "FN")
    ],

    "PROXIMAL_TP": data[
        (data.gt_zone == "Proximal")
        & (data.outcome == "TP")
    ],
}

# ============================================================
# GROUP STATISTICS
# ============================================================

rows = []

for name, df in GROUPS.items():

    for feature in FEATURES + DETECTORS:

        x = pd.to_numeric(
            df[feature], errors="coerce"
        ).dropna()

        rows.append({
            "group": name,
            "feature": feature,
            "n": len(x),
            "mean": x.mean(),
            "median": x.median(),
            "std": x.std(),
            "q25": x.quantile(0.25),
            "q75": x.quantile(0.75),
        })

stats = pd.DataFrame(rows)

stats.to_csv(
    OUT / "component_group_statistics.csv",
    index=False
)

# ============================================================
# DIAGNOSTIC DISCRIMINATION
# ============================================================

comparisons = {
    "ALL_POSITIVE_VS_NEGATIVE": data,

    "TP_VS_FP": data[
        data.outcome.isin(["TP", "FP"])
    ],

    "FN_VS_TN": data[
        data.outcome.isin(["FN", "TN"])
    ],

    "FRACATLAS_ALL": data[
        data.source == "FracAtlas"
    ],

    "FRACATLAS_TP_VS_FP": data[
        (data.source == "FracAtlas")
        & data.outcome.isin(["TP", "FP"])
    ],
}

rows = []

for name, df in comparisons.items():

    for feature in FEATURES + DETECTORS:

        sub = df[
            ["gt_fracture", feature]
        ].dropna()

        if sub.gt_fracture.nunique() != 2:
            continue

        auc = roc_auc_score(
            sub.gt_fracture,
            sub[feature]
        )

        rows.append({
            "comparison": name,
            "feature": feature,
            "n": len(sub),
            "roc_auc": auc,
        })

discrimination = pd.DataFrame(rows)

discrimination.to_csv(
    OUT / "component_diagnostic_auc.csv",
    index=False
)

# ============================================================
# LOCALIZATION - ANNOTATED TEST289 ONLY
# ============================================================

loc = data[
    (data.evaluation_subset == "TEST_EXTENSION289")
    & (data.gt_fracture == 1)
].copy()

assert len(loc) == 63
assert loc.top1_iou.notna().all()

loc_groups = {
    "ALL_ANNOTATED": loc,
    "TP": loc[loc.outcome == "TP"],
    "FN": loc[loc.outcome == "FN"],
}

for zone in ["Proximal", "Shaft", "Distal"]:

    for outcome in ["TP", "FN"]:

        loc_groups[f"{zone}_{outcome}"] = loc[
            (loc.gt_zone == zone)
            & (loc.outcome == outcome)
        ]

rows = []

for name, df in loc_groups.items():

    if df.empty:
        continue

    rows.append({
        "group": name,
        "n": len(df),
        "mean_iou": df.top1_iou.mean(),
        "median_iou": df.top1_iou.median(),
        "hit50_count": int(
            (df.top1_iou >= 0.50).sum()
        ),
        "hit50_rate": (
            df.top1_iou >= 0.50
        ).mean(),
        "hit75_count": int(
            (df.top1_iou >= 0.75).sum()
        ),
        "hit75_rate": (
            df.top1_iou >= 0.75
        ).mean(),
        "mean_detection_confidence":
            df.detection_confidence.mean(),
        "mean_cam_energy":
            df.cam_detector_energy_inside_bbox.mean(),
    })

localization = pd.DataFrame(rows)

localization.to_csv(
    OUT / "annotated_localization_by_outcome.csv",
    index=False
)

# ============================================================
# MISSED FRACTURES WITH CORRECT LOCALIZATION
# ============================================================

missed_localized = loc[
    (loc.outcome == "FN")
    & (loc.top1_iou >= 0.50)
].copy()

missed_localized.to_csv(
    OUT / "missed_fractures_with_hit50.csv",
    index=False
)

# ============================================================
# ZONE EVIDENCE IN FALSE NEGATIVES
# ============================================================

fn = data[data.outcome == "FN"].copy()

fn["zone_evidence_correct"] = (
    fn.gt_zone == fn.zone_evidence
)

fn_zones = fn.groupby("gt_zone").agg(
    n=("sha256", "size"),
    correct_zone_evidence=("zone_evidence_correct", "sum"),
    zone_evidence_accuracy=("zone_evidence_correct", "mean"),
    mean_detection_confidence=("detection_confidence", "mean"),
    mean_zone_confidence=("zone_confidence", "mean"),
).reset_index()

fn_zones.to_csv(
    OUT / "false_negative_zone_evidence.csv",
    index=False
)

# ============================================================
# CORRELATION WITH TRUE LOCALIZATION
# ============================================================

rows = []

for feature in FEATURES + DETECTORS:

    rows.append({
        "feature": feature,
        "pearson_iou": loc[feature].corr(
            loc.top1_iou, method="pearson"
        ),
        "spearman_iou": loc[feature].corr(
            loc.top1_iou, method="spearman"
        ),
    })

correlation = pd.DataFrame(rows)

correlation.to_csv(
    OUT / "component_true_iou_correlation.csv",
    index=False
)

# ============================================================
# FIGURES
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
})

def save(name):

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

plot_features = {
    "detection_confidence":
        "Detection confidence",

    "detector_consensus_support50_fraction":
        "Detector consensus",

    "cam_detector_energy_inside_bbox":
        "Grad-CAM energy inside bounding box",

    "cam_detector_top5_support":
        "Grad-CAM Top-5 support",

    "zone_confidence":
        "Anatomical zone confidence",
}

for feature, title in plot_features.items():

    plt.figure(figsize=(8, 5))

    labels = ["TN", "FP", "FN", "TP"]

    values = [
        GROUPS[g][feature].dropna().to_numpy()
        for g in labels
    ]

    plt.boxplot(
        values,
        tick_labels=labels,
        showmeans=True
    )

    plt.ylabel(title)
    plt.title(f"Fusion V6 - {title}")
    plt.grid(axis="y", alpha=0.2)

    save(f"distribution_{feature}")

# Individual detector agreement

sub = stats[
    stats.feature.isin(DETECTORS)
    & stats.group.isin(["TN", "FP", "FN", "TP"])
]

table = sub.pivot(
    index="feature",
    columns="group",
    values="mean"
)

table.index = [
    x.replace("detector_agreement_", "")
    for x in table.index
]

ax = table[
    ["TN", "FP", "FN", "TP"]
].plot.bar(figsize=(10, 5))

ax.set_ylabel("Mean agreement IoU")
ax.set_ylim(0, 1.05)
ax.set_title("Individual detector agreement")
ax.grid(axis="y", alpha=0.2)

plt.xticks(rotation=20, ha="right")

save("individual_detector_agreement")

# True IoU vs detection confidence

plt.figure(figsize=(8, 6))

for outcome in ["TP", "FN"]:

    sub = loc[loc.outcome == outcome]

    plt.scatter(
        sub.detection_confidence,
        sub.top1_iou,
        label=outcome,
        alpha=0.75
    )

plt.axhline(0.50, linestyle="--", color="gray")
plt.xlabel("Detection confidence")
plt.ylabel("IoU with ground truth")
plt.title("TEST289 - Localization of annotated fractures")
plt.legend()
plt.grid(alpha=0.2)

save("true_iou_vs_detection_confidence")

# ============================================================
# TERMINAL OUTPUT
# ============================================================

print("=" * 80)
print("FUSION V6 - DETECTOR AND GRAD-CAM ANALYSIS")
print("=" * 80)

print("\n[1] COMPONENT MEANS BY OUTCOME")

print(
    stats[
        stats.group.isin(["TP", "TN", "FP", "FN"])
    ].pivot(
        index="feature",
        columns="group",
        values="mean"
    ).round(4).to_string()
)

print("\n[2] FRACATLAS COMPONENT MEANS")

print(
    stats[
        stats.group.isin([
            "FRACATLAS_FP",
            "FRACATLAS_TN",
            "FRACATLAS_TP",
        ])
    ].pivot(
        index="feature",
        columns="group",
        values="mean"
    ).round(4).to_string()
)

print("\n[3] PROXIMAL FRACTURE ANALYSIS")

print(
    stats[
        stats.group.isin([
            "PROXIMAL_FN",
            "PROXIMAL_TP",
        ])
    ].pivot(
        index="feature",
        columns="group",
        values="mean"
    ).round(4).to_string()
)

print("\n[4] TP VS FP DIAGNOSTIC AUC")

print(
    discrimination[
        discrimination.comparison == "TP_VS_FP"
    ][["feature", "roc_auc"]]
    .round(4).to_string(index=False)
)

print("\n[5] ANNOTATED LOCALIZATION")

print(
    localization.round(4).to_string(index=False)
)

print("\n[6] MISSED FRACTURES WITH HIT50")

print("Total:", len(missed_localized))

print(
    missed_localized[
        [
            "test_id",
            "source",
            "gt_zone",
            "fracture_probability",
            "detection_confidence",
            "top1_iou",
            "zone_evidence",
        ]
    ].round(4).to_string(index=False)
)

print("\n[7] FALSE NEGATIVE ZONE EVIDENCE")

print(
    fn_zones.round(4).to_string(index=False)
)

print("\n[8] CORRELATION WITH TRUE IOU")

print(
    correlation.round(4).to_string(index=False)
)

assert (
    hashlib.sha256(INPUT.read_bytes()).hexdigest()
    == original_hash
)

print("\n[9] INTEGRITY")

print("Input unchanged: True")
print("Model inference repeated: False")
print("Threshold optimization performed: False")
print("Fusion configuration changed: False")

print("\n[10] OUTPUT")

print("Results:", OUT.resolve())
print("PNG figures:", len(list(FIG.glob("*.png"))))
print("PDF figures:", len(list(FIG.glob("*.pdf"))))

print("\nDETECTOR AND GRAD-CAM ANALYSIS COMPLETE")
