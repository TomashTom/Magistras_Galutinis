from pathlib import Path
from itertools import combinations
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_curve,
    precision_recall_curve,
)

# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "Magistras_Naujas_Nepriklausomas_Tyrimas/"
    "results/fusion_v6/final_test_evaluation/"
    "TEST501/component_analysis"
)

INPUT = ROOT / "fusion_v6_test501_components.csv"

OUT = ROOT / "classifier_analysis"
FIG = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

original_hash = hashlib.sha256(INPUT.read_bytes()).hexdigest()

data = pd.read_csv(INPUT)

assert len(data) == 501
assert data.sha256.is_unique

MODELS = {
    "V4_ConvNeXtTiny": "prob_V4_ConvNeXtTiny",
    "V4_EfficientNetV2S": "prob_V4_EfficientNetV2S",
    "V4_ResNet50": "prob_V4_ResNet50",
    "V4_SwinTiny": "prob_V4_SwinTiny",
    "V5_ConvNeXtTiny": "prob_V5_ConvNeXtTiny",
    "V5_EfficientNetV2S": "prob_V5_EfficientNetV2S",
    "V5_ResNet50": "prob_V5_ResNet50",
    "V5_SwinTiny": "prob_V5_SwinTiny",
    "MIX_B": "fracture_probability",
}

THRESHOLD = 0.56

# ============================================================
# METRICS
# ============================================================

def evaluate(df, model, column, group):

    y = df.gt_fracture.astype(int)
    s = df[column].astype(float)

    assert s.between(0, 1).all()

    if model == "MIX_B":
        p = df.pred_fracture.astype(int)
    else:
        p = (s >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, p, labels=[0, 1]
    ).ravel()

    both = y.nunique() == 2

    return {
        "group": group,
        "model": model,
        "n": len(df),
        "positive": int(y.sum()),
        "negative": int((y == 0).sum()),
        "threshold": THRESHOLD,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "accuracy": accuracy_score(y, p),
        "sensitivity": (
            tp / (tp + fn) if tp + fn else np.nan
        ),
        "specificity": (
            tn / (tn + fp) if tn + fp else np.nan
        ),
        "precision": (
            tp / (tp + fp) if tp + fp else np.nan
        ),
        "f1": f1_score(y, p, zero_division=0),
        "balanced_accuracy": (
            balanced_accuracy_score(y, p)
            if both else np.nan
        ),
        "mcc": (
            matthews_corrcoef(y, p)
            if both else np.nan
        ),
        "roc_auc": (
            roc_auc_score(y, s)
            if both else np.nan
        ),
        "average_precision": (
            average_precision_score(y, s)
            if both else np.nan
        ),
        "brier_score": brier_score_loss(y, s),
        "mean_probability": s.mean(),
    }

# ============================================================
# DATASETS
# ============================================================

datasets = {
    "TEST212": data[
        data.evaluation_subset == "TEST212"
    ],
    "TEST289": data[
        data.evaluation_subset == "TEST_EXTENSION289"
    ],
    "TEST501": data,
}

rows = []

for group, df in datasets.items():

    for model, column in MODELS.items():
        rows.append(
            evaluate(df, model, column, group)
        )

metrics = pd.DataFrame(rows)

metrics.to_csv(
    OUT / "classifier_dataset_metrics.csv",
    index=False
)

# ============================================================
# SOURCE ANALYSIS
# ============================================================

rows = []

for source, df in data.groupby("source"):

    for model, column in MODELS.items():
        rows.append(
            evaluate(df, model, column, source)
        )

source_metrics = pd.DataFrame(rows)

source_metrics.to_csv(
    OUT / "classifier_source_metrics.csv",
    index=False
)

# ============================================================
# ANATOMICAL ZONE ANALYSIS
# ============================================================

rows = []

for dataset, df in datasets.items():

    positive = df[df.gt_fracture == 1]

    for zone, sub in positive.groupby("gt_zone"):

        for model, column in MODELS.items():

            row = evaluate(
                sub, model, column, dataset
            )

            row["zone"] = zone
            rows.append(row)

zone_metrics = pd.DataFrame(rows)

zone_metrics.to_csv(
    OUT / "classifier_zone_metrics.csv",
    index=False
)

# ============================================================
# INDIVIDUAL PREDICTIONS
# ============================================================

predictions = pd.DataFrame(index=data.index)

for model, column in MODELS.items():

    if model == "MIX_B":
        predictions[model] = data.pred_fracture
    else:
        predictions[model] = (
            data[column] >= THRESHOLD
        ).astype(int)

correct = predictions.eq(
    data.gt_fracture, axis=0
)

# ============================================================
# MODEL COMPLEMENTARITY
# ============================================================

rows = []

for model_a, model_b in combinations(MODELS, 2):

    ca = correct[model_a]
    cb = correct[model_b]

    rows.append({
        "model_a": model_a,
        "model_b": model_b,
        "both_correct": int((ca & cb).sum()),
        "both_wrong": int((~ca & ~cb).sum()),
        "only_a_correct": int((ca & ~cb).sum()),
        "only_b_correct": int((~ca & cb).sum()),
        "prediction_disagreement": (
            predictions[model_a]
            != predictions[model_b]
        ).mean(),
        "probability_correlation": data[
            MODELS[model_a]
        ].corr(data[MODELS[model_b]]),
    })

complementarity = pd.DataFrame(rows)

complementarity.to_csv(
    OUT / "classifier_pairwise_complementarity.csv",
    index=False
)

# ============================================================
# V4 VS V5 MATCHED ARCHITECTURES
# ============================================================

architectures = [
    "ConvNeXtTiny",
    "EfficientNetV2S",
    "ResNet50",
    "SwinTiny",
]

rows = []

for architecture in architectures:

    v4 = f"V4_{architecture}"
    v5 = f"V5_{architecture}"

    for dataset, df in datasets.items():

        c4 = correct.loc[df.index, v4]
        c5 = correct.loc[df.index, v5]

        rows.append({
            "dataset": dataset,
            "architecture": architecture,
            "n": len(df),
            "both_correct": int((c4 & c5).sum()),
            "both_wrong": int((~c4 & ~c5).sum()),
            "V4_correct_V5_wrong": int((c4 & ~c5).sum()),
            "V4_wrong_V5_correct": int((~c4 & c5).sum()),
            "V4_accuracy": c4.mean(),
            "V5_accuracy": c5.mean(),
            "accuracy_difference": (
                c5.mean() - c4.mean()
            ),
        })

version_comparison = pd.DataFrame(rows)

version_comparison.to_csv(
    OUT / "v4_v5_paired_comparison.csv",
    index=False
)

# ============================================================
# MIX_B ERROR ANALYSIS
# ============================================================

groups = {
    "ALL_FP": data[data.outcome == "FP"],
    "ALL_FN": data[data.outcome == "FN"],
    "FRACATLAS_FP": data[
        (data.source == "FracAtlas")
        & (data.outcome == "FP")
    ],
    "PROXIMAL_FN": data[
        (data.gt_zone == "Proximal")
        & (data.outcome == "FN")
    ],
    "MURA_PROXIMAL_FN": data[
        (data.source == "MURA")
        & (data.gt_zone == "Proximal")
        & (data.outcome == "FN")
    ],
}

rows = []

for group, df in groups.items():

    for model, column in MODELS.items():

        c = correct.loc[df.index, model]

        rows.append({
            "group": group,
            "model": model,
            "n": len(df),
            "mean_probability": df[column].mean(),
            "median_probability": df[column].median(),
            "correct_cases": int(c.sum()),
            "correct_fraction": c.mean(),
            "wrong_cases": int((~c).sum()),
        })

error_analysis = pd.DataFrame(rows)

error_analysis.to_csv(
    OUT / "classifier_mix_error_analysis.csv",
    index=False
)

# ============================================================
# ORACLE ANALYSIS - DESCRIPTIVE ONLY
# ============================================================

individual = [
    m for m in MODELS if m != "MIX_B"
]

rows = []

for group, df in {
    **datasets,
    **groups,
}.items():

    c = correct.loc[df.index, individual]

    rows.append({
        "group": group,
        "n": len(df),
        "all_models_correct": int(c.all(axis=1).sum()),
        "all_models_wrong": int((~c.any(axis=1)).sum()),
        "at_least_one_correct": int(c.any(axis=1).sum()),
        "oracle_accuracy": c.any(axis=1).mean(),
        "mean_correct_models": c.sum(axis=1).mean(),
    })

oracle = pd.DataFrame(rows)

oracle.to_csv(
    OUT / "classifier_oracle_diagnostic.csv",
    index=False
)

# ============================================================
# CORRELATION
# ============================================================

probabilities = data[
    list(MODELS.values())
].copy()

probabilities.columns = list(MODELS)

correlation = probabilities.corr()

correlation.to_csv(
    OUT / "classifier_probability_correlation.csv"
)

# ============================================================
# FIGURES
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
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

# ROC and PR curves

for dataset, df in datasets.items():

    plt.figure(figsize=(8, 7))

    for model, column in MODELS.items():

        fpr, tpr, _ = roc_curve(
            df.gt_fracture,
            df[column]
        )

        auc = roc_auc_score(
            df.gt_fracture,
            df[column]
        )

        plt.plot(
            fpr, tpr,
            linewidth=3 if model == "MIX_B" else 1.3,
            label=f"{model} ({auc:.3f})"
        )

    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"Classifier comparison - {dataset}")
    plt.legend(fontsize=8, loc="lower right")
    plt.grid(alpha=0.2)

    save(f"roc_{dataset}")

    plt.figure(figsize=(8, 7))

    for model, column in MODELS.items():

        precision, recall, _ = precision_recall_curve(
            df.gt_fracture,
            df[column]
        )

        ap = average_precision_score(
            df.gt_fracture,
            df[column]
        )

        plt.plot(
            recall, precision,
            linewidth=3 if model == "MIX_B" else 1.3,
            label=f"{model} ({ap:.3f})"
        )

    plt.axhline(
        df.gt_fracture.mean(),
        linestyle="--",
        color="gray"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-recall - {dataset}")
    plt.legend(fontsize=8, loc="lower left")
    plt.grid(alpha=0.2)

    save(f"pr_{dataset}")

# Correlation heatmap

fig, ax = plt.subplots(figsize=(10, 8))

im = ax.imshow(
    correlation.to_numpy(),
    vmin=-1,
    vmax=1,
    cmap="coolwarm"
)

ax.set_xticks(range(len(MODELS)))
ax.set_yticks(range(len(MODELS)))

ax.set_xticklabels(
    MODELS.keys(),
    rotation=45,
    ha="right"
)

ax.set_yticklabels(MODELS.keys())

for i in range(len(MODELS)):
    for j in range(len(MODELS)):

        ax.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

fig.colorbar(im, ax=ax)

ax.set_title("Classifier probability correlation")

save("classifier_correlation")

# Overall metrics

for dataset in datasets:

    sub = metrics[
        metrics.group == dataset
    ].set_index("model")

    ax = (
        sub[
            [
                "sensitivity",
                "specificity",
                "balanced_accuracy",
                "roc_auc",
            ]
        ] * 100
    ).plot.bar(figsize=(13, 6))

    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Individual classifiers and MIX_B - {dataset}")
    ax.grid(axis="y", alpha=0.2)

    plt.xticks(rotation=35, ha="right")

    save(f"metrics_{dataset}")

# Diagnostic errors

for group in ["FRACATLAS_FP", "PROXIMAL_FN"]:

    sub = error_analysis[
        error_analysis.group == group
    ].set_index("model")

    ax = (
        sub.correct_fraction * 100
    ).plot.bar(figsize=(11, 5))

    ax.set_ylabel("Correct individual predictions (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Classifier error analysis - {group}")

    plt.xticks(rotation=35, ha="right")

    save(f"errors_{group}")

# ============================================================
# TERMINAL OUTPUT
# ============================================================

print("=" * 80)
print("FUSION V6 - CLASSIFIER COMPONENT ANALYSIS")
print("=" * 80)

display_cols = [
    "model",
    "accuracy",
    "sensitivity",
    "specificity",
    "f1",
    "balanced_accuracy",
    "roc_auc",
    "average_precision",
    "brier_score",
]

for dataset in datasets:

    print(f"\n[DATASET] {dataset}")

    print(
        metrics[metrics.group == dataset][display_cols]
        .round(4).to_string(index=False)
    )

print("\n[FRACATLAS CLASSIFIER METRICS]")

print(
    source_metrics[
        source_metrics.group == "FracAtlas"
    ][display_cols].round(4).to_string(index=False)
)

print("\n[MURA CLASSIFIER METRICS]")

print(
    source_metrics[
        source_metrics.group == "MURA"
    ][display_cols].round(4).to_string(index=False)
)

print("\n[V4 VS V5 - TEST501]")

print(
    version_comparison[
        version_comparison.dataset == "TEST501"
    ].round(4).to_string(index=False)
)

print("\n[PROXIMAL SENSITIVITY - TEST501]")

print(
    zone_metrics[
        (zone_metrics.group == "TEST501")
        & (zone_metrics.zone == "Proximal")
    ][
        ["model", "n", "TP", "FN", "sensitivity"]
    ].round(4).to_string(index=False)
)

for group in ["FRACATLAS_FP", "PROXIMAL_FN"]:

    print(f"\n[ERROR GROUP] {group}")

    print(
        error_analysis[
            error_analysis.group == group
        ][
            [
                "model",
                "n",
                "mean_probability",
                "correct_cases",
                "correct_fraction",
            ]
        ].round(4).to_string(index=False)
    )

print("\n[ORACLE DIAGNOSTIC - NOT A DEPLOYABLE MODEL]")

print(oracle.round(4).to_string(index=False))

assert (
    hashlib.sha256(INPUT.read_bytes()).hexdigest()
    == original_hash
)

print("\n[INTEGRITY]")
print("Input unchanged: True")
print("Model inference repeated: False")
print("Model selection performed: False")
print("Threshold optimization performed: False")
print("Diagnostic individual threshold:", THRESHOLD)

print("\n[OUTPUT]")
print("Results:", OUT.resolve())
print("PNG figures:", len(list(FIG.glob("*.png"))))
print("PDF figures:", len(list(FIG.glob("*.pdf"))))

print("\nCLASSIFIER ANALYSIS COMPLETE")
