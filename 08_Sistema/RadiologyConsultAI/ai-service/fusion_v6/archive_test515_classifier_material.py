import json
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve

from docx import Document
from docx.shared import Inches, Pt

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"

TEST = FUSION / "final_test_evaluation/TEST515"

EVAL = TEST / "classifier_evaluation_complete"
MODERN = TEST / "classifier_evaluation"

OUT = (
    RESULTS / "thesis_results_archive"
    / "final_test_results/TEST515/classification"
)

TABLES = OUT / "tables"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"
METHODS = OUT / "methodology"
FORMULAS = OUT / "mathematical_formulas"
VISUALS = OUT / "error_visualizations"
WORD = OUT / "word_ready"
CONFIGS = OUT / "training_configurations"
SOURCE = OUT / "original_artifacts"

for folder in [
    TABLES, FIGURES, REPORTS, METHODS,
    FORMULAS, VISUALS, WORD, CONFIGS, SOURCE
]:
    folder.mkdir(parents=True, exist_ok=True)

N_BOOT = 10000
SEED = 20261216
PRIMARY = "MIX_B"

print("=" * 75)
print("TEST515 - CLASSIFIER SCIENTIFIC MATERIAL")
print("=" * 75)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def verify(item):
    path = Path(item["path"])
    assert path.is_file(), path
    assert sha(path) == item["sha256"], path
    return path


def save_table(frame, name, folder=TABLES):
    path = folder / f"{name}.csv"

    frame.to_csv(
        path, index=False, encoding="utf-8-sig"
    )

    return path


def copy_verified(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    assert sha(src) == sha(dst)


def save_figure(fig, name, folder=FIGURES):
    for extension in ["png", "svg", "pdf"]:

        fig.savefig(
            folder / f"{name}.{extension}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.close(fig)


# ==================================================
# 1. Verify measured results.
# ==================================================

report_path = EVAL / "complete_classifier_evaluation_report.json"
report = read_json(report_path)

assert report["status"] == (
    "TEST515_ALL_CLASSIFIERS_EVALUATION_COMPLETE"
)

assert report["total_methods"] == 44
assert report["total_prediction_rows"] == 22660

assert not report["parameter_optimization"]
assert not report["test_based_model_selection"]

lock_path = verify(report["fusion_frozen_lock"])
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

assert sha(lock_path) == (
    lock_path.parent / "fusion_v6_FROZEN.sha256"
).read_text(encoding="utf-8-sig").split()[0]


def verify_frozen():
    verify(lock["configuration"])
    verify(lock["source_code"])

    for component in lock["frozen_components"].values():
        for item in component.values():
            verify(item)

    for item in lock["algorithm_dependencies"].values():
        verify(item)

    for item in lock["model_artifacts"].values():
        verify(item)


verify_frozen()

for item in report["outputs"].values():
    verify(item)

modern_report = read_json(
    verify(report["modern_evaluation_report"])
)

for item in modern_report["outputs"].values():
    verify(item)

manifest = pd.read_csv(
    verify(report["evaluation_manifest"]),
    keep_default_na=False
)

pred = pd.read_csv(
    verify(report["outputs"]["all_predictions"]),
    keep_default_na=False
)

summary = pd.read_csv(
    verify(report["outputs"]["classification_summary"])
)

source_summary = pd.read_csv(
    verify(report["outputs"]["source_summary"])
)

sensitivity = pd.read_csv(
    verify(report["outputs"]["test514_analysis"])
)

exposure = pd.read_csv(
    verify(report["outputs"]["exposure_summary"])
)

assert len(pred) == 22660
assert pred.model_id.nunique() == 44

assert not pred.duplicated([
    "model_id", "sha256"
]).any()

assert pred.groupby(
    "model_id"
).size().eq(515).all()

print("Research integrity: PASS")


# ==================================================
# 2. Preserve original artifacts.
# ==================================================

copied = 0

for root, name in [
    (EVAL, "complete_evaluation"),
    (MODERN, "modern_evaluation")
]:

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        copy_verified(
            path,
            SOURCE / name / path.relative_to(root)
        )

        copied += 1

for path in TEST.glob("*"):

    if path.is_file() and path.suffix in [".json", ".csv"]:

        copy_verified(
            path,
            SOURCE / "test_preparation" / path.name
        )

        copied += 1

for path in [
    EXP / "evaluate_fusion_v6_test515_classifiers.py",
    EXP / "evaluate_test515_historical_classifiers.py",
    EXP / "classifier_mix_models.py",
    EXP / "classifier_mix_final.py",
    Path(__file__)
]:

    copy_verified(
        path,
        SOURCE / "source_code" / path.name
    )

    copied += 1

print("Original artifacts copied:", copied)


# ==================================================
# 3. Model exposure and training configurations.
# ==================================================

full = summary[
    summary.dataset.eq("TEST515")
].copy()

full = full.merge(
    exposure.rename(columns={"model_id": "method"}),
    on="method",
    how="left",
    validate="one_to_one"
)

full = full.sort_values("f1", ascending=False)

save_table(full, "TEST515_all_44_methods_with_exposure")

save_table(
    source_summary,
    "TEST515_TEST514_source_specific_results"
)

save_table(
    sensitivity,
    "TEST515_TEST514_sensitivity_analysis"
)

inventory = pd.read_csv(
    RESULTS / "classifier_mix_v1/inventory"
    / "classifier_model_inventory.csv",
    keep_default_na=False
)

assert len(inventory) == 37

config_records = []

for row in inventory.itertuples(index=False):

    path = Path(row.config_path)

    assert path.is_file()

    destination = CONFIGS / f"{row.model_id}.json"

    copy_verified(path, destination)

    data = read_json(path)

    record = {
        "model_id": row.model_id,
        "architecture": row.architecture,
        "config_sha256": sha(path)
    }

    for key, value in data.items():

        if isinstance(value, (str, int, float, bool)):
            record[key] = value

    config_records.append(record)

save_table(
    pd.DataFrame(config_records),
    "all_37_training_configurations"
)

print("Training configurations preserved: 37")


# ==================================================
# 4. Patient grouping.
#
# Unknown patient identities are treated as separate
# image-level groups and disclosed as a limitation.
# ==================================================

groups = manifest[["sha256", "patient_group"]].copy()

unknown = (
    groups.patient_group.astype(str)
    .str.strip()
    .str.lower()
    .isin(["", "unknown", "nan", "none", "n/a"])
)

groups["bootstrap_group"] = np.where(
    unknown,
    "UNKNOWN_IMAGE:" + groups.sha256,
    groups.patient_group
)

print("Bootstrap groups:", groups.bootstrap_group.nunique())
print("Unknown patient identities:", int(unknown.sum()))


# ==================================================
# 5. Paired bootstrap and McNemar tests.
# ==================================================

bootstrap_records = []

for dataset, dataset_frame in pred.groupby(
    lambda _: "TEST515"
):

    for subset_name, subset in [
        ("TEST515", dataset_frame),
        (
            "TEST514",
            dataset_frame[
                dataset_frame.sha256.ne(
                    read_json(
                        TEST / "test515_preparation_report.json"
                    )["known_duplicate_sha256"]
                )
            ]
        )
    ]:

        truth = subset.drop_duplicates("sha256")[
            ["sha256", "label"]
        ]

        truth = truth.merge(
            groups[["sha256", "bootstrap_group"]],
            on="sha256",
            validate="one_to_one"
        ).sort_values("sha256")

        matrix = subset.pivot(
            index="sha256",
            columns="model_id",
            values="prediction"
        ).loc[truth.sha256]

        y = truth.label.to_numpy(dtype=int)

        unique_groups = sorted(
            truth.bootstrap_group.unique()
        )

        group_index = {
            group: i
            for i, group in enumerate(unique_groups)
        }

        gi = truth.bootstrap_group.map(
            group_index
        ).to_numpy()

        n_groups = len(unique_groups)

        rng = np.random.default_rng(SEED)

        samples = rng.integers(
            0, n_groups,
            size=(N_BOOT, n_groups)
        )

        # Sample multiplicities for each patient group.

        sample_counts = np.zeros(
            (N_BOOT, n_groups),
            dtype=np.float64
        )

        np.add.at(
            sample_counts,
            (
                np.repeat(np.arange(N_BOOT), n_groups),
                samples.ravel()
            ),
            1
        )

        def grouped_counts(p):

            values = np.column_stack([
                (y == 1) & (p == 1),
                (y == 0) & (p == 0),
                (y == 0) & (p == 1),
                (y == 1) & (p == 0)
            ]).astype(float)

            result = np.zeros((n_groups, 4))

            np.add.at(result, gi, values)

            return result

        def calculate(counts):

            tp, tn, fp, fn = counts.T

            def div(a, b):

                return np.divide(
                    a, b,
                    out=np.full_like(a, np.nan),
                    where=b > 0
                )

            return {
                "accuracy": div(
                    tp+tn, tp+tn+fp+fn
                ),
                "sensitivity": div(tp, tp+fn),
                "specificity": div(tn, tn+fp),
                "f1": div(2*tp, 2*tp+fp+fn)
            }

        primary_p = matrix[PRIMARY].to_numpy(dtype=int)

        primary_counts = grouped_counts(primary_p)

        primary_metrics = calculate(
            sample_counts @ primary_counts
        )

        primary_observed = calculate(
            primary_counts.sum(axis=0, keepdims=True)
        )

        for method in matrix.columns:

            if method == PRIMARY:
                continue

            alternative_p = matrix[method].to_numpy(dtype=int)

            alternative_counts = grouped_counts(
                alternative_p
            )

            alternative_metrics = calculate(
                sample_counts @ alternative_counts
            )

            alternative_observed = calculate(
                alternative_counts.sum(
                    axis=0, keepdims=True
                )
            )

            a_correct = primary_p == y
            b_correct = alternative_p == y

            only_primary = int(
                (a_correct & ~b_correct).sum()
            )

            only_alternative = int(
                (~a_correct & b_correct).sum()
            )

            discordant = only_primary + only_alternative

            mcnemar_p = (
                float(
                    binomtest(
                        only_primary,
                        discordant,
                        p=0.5
                    ).pvalue
                )
                if discordant else 1.0
            )

            for metric in primary_metrics:

                delta = (
                    primary_metrics[metric]
                    - alternative_metrics[metric]
                )

                delta = delta[np.isfinite(delta)]

                bootstrap_records.append({
                    "dataset": subset_name,
                    "primary": PRIMARY,
                    "alternative": method,
                    "metric": metric,
                    "groups": n_groups,
                    "iterations": len(delta),
                    "difference": float(
                        primary_observed[metric][0]
                        - alternative_observed[metric][0]
                    ),
                    "ci95_lower": float(
                        np.quantile(delta, 0.025)
                    ),
                    "ci95_upper": float(
                        np.quantile(delta, 0.975)
                    ),
                    "primary_only_correct": only_primary,
                    "alternative_only_correct": only_alternative,
                    "mcnemar_image_level_p_exploratory":
                        mcnemar_p if metric == "accuracy"
                        else np.nan
                })

        print(
            subset_name,
            "paired statistical comparisons: COMPLETE"
        )

bootstrap = pd.DataFrame(bootstrap_records)

assert len(bootstrap) == 2*43*4

save_table(
    bootstrap,
    "paired_patient_group_bootstrap"
)


# ==================================================
# 6. Word-ready tables.
# ==================================================

word_summary = full[[
    "method",
    "accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "roc_auc"
]].copy()

for col in [
    "accuracy", "sensitivity", "specificity",
    "precision", "f1"
]:
    word_summary[col] *= 100

word_summary = word_summary.round(3)

save_table(
    word_summary,
    "Table_TEST515_All_44_Methods",
    WORD
)

mix_table = word_summary[
    word_summary.method.isin([
        "MIX_B", "MIX_B1", "MIX_G", "MIX_I",
        "MIX_C", "MIX_D", "DENSENET_V5_B"
    ])
]

save_table(
    mix_table,
    "Table_Frozen_Classification_Methods",
    WORD
)

save_table(
    exposure,
    "Table_Historical_Data_Exposure",
    WORD
)

save_table(
    source_summary.round(5),
    "Table_Source_Specific_Results",
    WORD
)

save_table(
    sensitivity.round(6),
    "Table_TEST514_Analysis",
    WORD
)

save_table(
    bootstrap.round(6),
    "Table_Paired_Statistical_Comparisons",
    WORD
)


# ==================================================
# 7. V4 versus V5 matched architectures.
# ==================================================

indexed = full.set_index("method")

pairs = []

for name in [
    "ConvNeXtTiny", "EfficientNetV2S",
    "ResNet50", "SwinTiny",
    "DenseNet_A", "DenseNet_B",
    "DenseNet_C", "DenseNet_D",
    "DenseNet_E", "DenseNet_F"
]:

    for metric in [
        "accuracy", "sensitivity",
        "specificity", "f1", "roc_auc"
    ]:

        v4 = indexed.loc[f"V4_{name}", metric]
        v5 = indexed.loc[f"V5_{name}", metric]

        pairs.append({
            "architecture_variant": name,
            "metric": metric,
            "V4": v4,
            "V5": v5,
            "V5_minus_V4": v5-v4
        })

pairs = pd.DataFrame(pairs)

save_table(pairs, "V4_V5_matched_model_comparison")

save_table(
    pairs.round(5),
    "Table_V4_V5_Comparison",
    WORD
)

frame = pairs[pairs.metric.eq("f1")]

x = np.arange(len(frame))

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(x-0.18, frame.V4*100, 0.36, label="V4")
ax.bar(x+0.18, frame.V5*100, 0.36, label="V5")

ax.set_xticks(
    x, frame.architecture_variant,
    rotation=35, ha="right"
)

ax.set_ylim(0, 100)
ax.set_ylabel("F1 (%)")
ax.legend()
ax.set_title("Matched V4 and V5 classifiers on TEST515")

fig.tight_layout()

save_figure(fig, "V4_V5_Architecture_Comparison")


# ==================================================
# 8. Overall results and exposure figures.
# ==================================================

for metric in ["accuracy", "f1", "roc_auc"]:

    frame = full.sort_values(metric)

    colors = [
        "#176B87" if m == PRIMARY
        else "#A8B4BF" if m.startswith(("V4_", "V5_", "MIX_"))
        else "#D5A76A"
        for m in frame.method
    ]

    fig, ax = plt.subplots(figsize=(10, 14))

    ax.barh(
        frame.method,
        frame[metric]*100,
        color=colors
    )

    ax.set_xlim(0, 105)

    ax.set_xlabel(
        metric.replace("_", " ") + " (%)"
    )

    ax.set_title(
        "TEST515 retrospective comparison - all methods"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    save_figure(fig, f"All_44_{metric}")


frame = exposure.sort_values("TRAIN")

fig, ax = plt.subplots(figsize=(10, 12))

ax.barh(
    frame.model_id,
    frame.TRAIN,
    label="TRAIN exposure"
)

ax.barh(
    frame.model_id,
    frame.VALID,
    left=frame.TRAIN,
    label="VALID exposure"
)

ax.set_xlabel("Reported image overlap counts")
ax.set_title("Historical TEST515 dataset exposure")
ax.legend()

fig.tight_layout()

save_figure(fig, "Historical_Data_Exposure")


# ==================================================
# 9. ROC and PR curves.
# ==================================================

selected = [
    "MIX_B", "MIX_C", "MIX_G", "MIX_D",
    "V5_EfficientNetV2S",
    "V5_SwinTiny",
    "V4_DenseNet_C"
]

curve_records = []

for method, frame in pred.groupby("model_id"):

    y = frame.label.to_numpy(dtype=int)
    score = frame.probability.to_numpy(dtype=float)

    fpr, tpr, _ = roc_curve(y, score)

    for a, b in zip(fpr, tpr):

        curve_records.append({
            "method": method,
            "curve": "ROC",
            "x": a,
            "y": b
        })

    precision, recall, _ = precision_recall_curve(
        y, score
    )

    for a, b in zip(recall, precision):

        curve_records.append({
            "method": method,
            "curve": "PR",
            "x": a,
            "y": b
        })

curves = pd.DataFrame(curve_records)

save_table(curves, "all_44_ROC_PR_curve_coordinates")

for curve in ["ROC", "PR"]:

    fig, ax = plt.subplots(figsize=(8, 7))

    for method in selected:

        frame = curves[
            curves.method.eq(method)
            & curves.curve.eq(curve)
        ]

        ax.plot(
            frame.x, frame.y,
            label=method,
            linewidth=2.5 if method == PRIMARY else 1.3
        )

    if curve == "ROC":

        ax.plot([0,1], [0,1], "--", color="gray")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")

    else:

        ax.axhline(255/515, linestyle="--", color="gray")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")

    ax.set_xlim(0,1)
    ax.set_ylim(0,1.02)
    ax.set_title(f"TEST515 {curve} curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    fig.tight_layout()

    save_figure(fig, f"TEST515_{curve}_Comparison")


# ==================================================
# 10. Confusion matrices for all 44 methods.
# ==================================================

cm_folder = FIGURES / "confusion_matrices"
cm_folder.mkdir(exist_ok=True)

for row in full.itertuples(index=False):

    matrix = np.array([
        [row.tn, row.fp],
        [row.fn, row.tp]
    ])

    fig, ax = plt.subplots(figsize=(4.5, 4))

    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=260)

    for i in range(2):
        for j in range(2):

            ax.text(
                j, i, str(matrix[i,j]),
                ha="center",
                va="center",
                fontsize=16,
                color="white" if matrix[i,j] > 130
                else "black"
            )

    ax.set_xticks([0,1], ["No fracture", "Fracture"])
    ax.set_yticks([0,1], ["No fracture", "Fracture"])

    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground truth")
    ax.set_title(row.method)

    fig.tight_layout()

    save_figure(
        fig,
        f"CM_{row.method}",
        cm_folder
    )


# ==================================================
# 11. Calibration curves.
# ==================================================

calibration_records = []

fig, ax = plt.subplots(figsize=(8, 7))

ax.plot([0,1], [0,1], "--", color="gray")

for method, frame in pred.groupby("model_id"):

    observed, predicted = calibration_curve(
        frame.label.to_numpy(dtype=int),
        frame.probability.to_numpy(dtype=float),
        n_bins=10,
        strategy="uniform"
    )

    for a,b in zip(predicted,observed):

        calibration_records.append({
            "method": method,
            "mean_predicted_score": a,
            "observed_positive_fraction": b
        })

    if method in selected:

        ax.plot(
            predicted, observed,
            marker="o",
            label=method
        )

ax.set_xlabel("Mean predicted score")
ax.set_ylabel("Observed positive fraction")
ax.set_title("TEST515 reliability diagram")
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

fig.tight_layout()

save_figure(fig, "TEST515_Calibration")

save_table(
    pd.DataFrame(calibration_records),
    "all_44_calibration_curve_coordinates"
)


# ==================================================
# 12. Bootstrap forest plot.
# ==================================================

frame = bootstrap[
    bootstrap.dataset.eq("TEST515")
    & bootstrap.metric.eq("accuracy")
    & bootstrap.alternative.isin(selected)
].sort_values("difference")

x = frame.difference.to_numpy()*100

lower = frame.ci95_lower.to_numpy()*100
upper = frame.ci95_upper.to_numpy()*100

fig, ax = plt.subplots(figsize=(9,5))

ax.errorbar(
    x,
    np.arange(len(frame)),
    xerr=[x-lower, upper-x],
    fmt="o",
    capsize=4
)

ax.axvline(0, linestyle="--", color="black")

ax.set_yticks(
    np.arange(len(frame)),
    frame.alternative
)

ax.set_xlabel("MIX_B minus comparator (percentage points)")

ax.set_title(
    "Paired grouped bootstrap - Accuracy"
)

fig.tight_layout()

save_figure(fig, "TEST515_Bootstrap_Forest_Plot")


# ==================================================
# 13. MIX_B error visualizations.
# ==================================================

errors = pred[
    pred.model_id.eq(PRIMARY)
    & pred.label.ne(pred.prediction)
].copy()

errors = errors.merge(
    manifest[["sha256", "image_path"]],
    on="sha256",
    validate="one_to_one"
)

assert len(errors) == 22

for row in errors.itertuples(index=False):

    assert sha(row.image_path) == row.sha256

    error_type = "FN" if row.label == 1 else "FP"

    with Image.open(row.image_path) as image:

        rgb = image.convert("RGB")

    fig, ax = plt.subplots(figsize=(6,6))

    ax.imshow(rgb)
    ax.axis("off")

    ax.set_title(
        f"{error_type} | {row.source}\n"
        f"MIX_B score={float(row.probability):.4f}"
        f" | threshold=0.56"
    )

    fig.savefig(
        VISUALS / f"{error_type}_{row.sha256[:16]}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

save_table(errors, "MIX_B_error_image_registry")


# ==================================================
# 14. Mathematical documentation.
# ==================================================

formula_text = r"""
# Binary classification metrics

Accuracy = (TP + TN)/(TP + TN + FP + FN)

Sensitivity = TP/(TP + FN)

Specificity = TN/(TN + FP)

Precision = TP/(TP + FP)

F1 = 2TP/(2TP + FP + FN)

Balanced Accuracy = (Sensitivity + Specificity)/2

MCC = (TP*TN - FP*FN) /
sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))

Brier score = (1/N) * sum((p_i - y_i)^2)

ROC-AUC = area under the ROC curve.

Average Precision = sum((R_n - R_(n-1))*P_n)

Average Precision is not necessarily equal to trapezoidal
area under the precision-recall curve.

## Classifier MIX_B

p_mix = sum(w_j * p_j), j = 1,...,8

sum(w_j) = 1

Decision = 1 if p_mix >= 0.56, otherwise 0.

Weights were frozen before TEST515 evaluation.

## Model disagreement

D = 2 * min(v, 1-v)

v = fraction of individual model scores >= 0.5.

## Paired grouped bootstrap

Delta = metric(MIX_B) - metric(comparator).

Groups are sampled with replacement; all images of
each sampled group are retained.

The confidence interval uses empirical 2.5th and
97.5th percentiles over 10000 iterations.
"""

(FORMULAS / "Classification_Mathematical_Formulas.md").write_text(
    formula_text,
    encoding="utf-8"
)

frozen_config_path = verify(
    lock["frozen_components"]["CLASSIFIER"]["configuration"]
)

frozen_config = read_json(frozen_config_path)

copy_verified(
    frozen_config_path,
    FORMULAS / "frozen_classifier_mix_config.json"
)

weights = frozen_config["methods"]["MIX_B"]

save_table(
    pd.DataFrame({
        "model": weights["models"],
        "weight": weights["weights"]
    }),
    "MIX_B_frozen_weights",
    FORMULAS
)


# ==================================================
# 15. Methodology and limitations.
# ==================================================

primary = indexed.loc[PRIMARY]

methodology = f"""
TEST515 CLASSIFIER EVALUATION

Dataset:
515 images, 255 positive and 260 negative.
37 individual classifiers and 7 frozen methods.
22660 predictions.

Primary method: MIX_B, threshold 0.56.
Individual comparison threshold: 0.50.
Inference precision: FP32.

MIX_B results:
Accuracy: {primary.accuracy:.6f}
Sensitivity: {primary.sensitivity:.6f}
Specificity: {primary.specificity:.6f}
F1: {primary.f1:.6f}
ROC-AUC: {primary.roc_auc:.6f}
TP: {int(primary.tp)}
TN: {int(primary.tn)}
FP: {int(primary.fp)}
FN: {int(primary.fn)}

Historical models are retrospective comparators.
Some have substantial historical TRAIN/VALID exposure
to TEST515. Their observed results cannot be interpreted
as fully independent generalization performance.

TEST514 excludes one previously identified visual
duplicate. Other independence limitations remain.

Bootstrap groups: {groups.bootstrap_group.nunique()}.
Unknown patient identities treated as image-level groups:
{int(unknown.sum())}.

Bootstrap confidence intervals are unadjusted for
multiple comparisons. Image-level McNemar p-values
are exploratory and do not account for patient clustering.

Dataset source distributions are imbalanced.
Single-class source subsets cannot provide meaningful
two-class ROC-AUC or balanced accuracy.

Reliability diagrams reflect this benchmark's prevalence,
not necessarily clinical deployment prevalence.

No clinical validation has been completed.
No TEST-based model selection or optimization performed.
"""

(METHODS / "TEST515_Classification_Methodology.md").write_text(
    methodology, encoding="utf-8"
)


# ==================================================
# 16. Word research document.
# ==================================================

doc = Document()

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(11)

doc.add_heading(
    "TEST515 klasifikavimo tyrimas", 0
)

doc.add_paragraph(
    "37 individualūs klasifikatoriai ir "
    "7 užfiksuoti klasifikavimo metodai."
)

def add_table(frame):

    frame = frame.fillna("-")

    table = doc.add_table(
        rows=1, cols=len(frame.columns)
    )

    table.style = "Table Grid"

    for cell,value in zip(
        table.rows[0].cells, frame.columns
    ):

        cell.text = str(value)

    for row in frame.itertuples(index=False, name=None):

        for cell,value in zip(
            table.add_row().cells, row
        ):

            cell.text = str(value)


doc.add_heading("1. Visų metodų rezultatai", level=1)

add_table(word_summary)

doc.add_heading("2. MIX metodai", level=1)

add_table(mix_table)

doc.add_heading("3. Duomenų persidengimai", level=1)

add_table(exposure)

doc.add_heading("4. Statistinė analizė", level=1)

add_table(
    bootstrap[
        bootstrap.dataset.eq("TEST515")
        & bootstrap.metric.eq("accuracy")
        & bootstrap.alternative.isin(selected)
    ][[
        "alternative", "difference",
        "ci95_lower", "ci95_upper"
    ]].round(5)
)

doc.add_heading("5. Tyrimo paveikslai", level=1)

for name in [
    "V4_V5_Architecture_Comparison",
    "TEST515_ROC_Comparison",
    "TEST515_PR_Comparison",
    "TEST515_Calibration",
    "TEST515_Bootstrap_Forest_Plot"
]:

    doc.add_picture(
        str(FIGURES / f"{name}.png"),
        width=Inches(6)
    )

    doc.add_paragraph(name)

doc.add_picture(
    str(cm_folder / "CM_MIX_B.png"),
    width=Inches(4.5)
)

doc.add_heading("6. Metodika ir apribojimai", level=1)
doc.add_paragraph(methodology)

doc.add_heading("7. Matematinės formulės", level=1)
doc.add_paragraph(formula_text)

doc.save(
    WORD / "TEST515_Classifier_Research_Material.docx"
)


# ==================================================
# 17. Final archive registry.
# ==================================================

verify_frozen()

for item in report["outputs"].values():
    verify(item)

records = []

for path in sorted(OUT.rglob("*")):

    if not path.is_file():
        continue

    if path.name in [
        "archive_manifest.csv",
        "archive_summary.json"
    ]:
        continue

    records.append({
        "file": str(path.relative_to(OUT)),
        "size_bytes": path.stat().st_size,
        "sha256": sha(path)
    })

save_table(
    pd.DataFrame(records),
    "archive_manifest",
    OUT
)

archive_report = {
    "status": "TEST515_CLASSIFIER_ARCHIVE_COMPLETE",
    "individual_models": 37,
    "classification_methods": 44,
    "predictions": 22660,
    "bootstrap_comparisons": len(bootstrap),
    "bootstrap_iterations": N_BOOT,
    "bootstrap_groups": groups.bootstrap_group.nunique(),
    "unknown_patient_identities": int(unknown.sum()),
    "original_artifacts_copied": copied,
    "training_configurations": len(
        list(CONFIGS.glob("*.json"))
    ),
    "figure_files": len([
        p for p in FIGURES.rglob("*")
        if p.is_file()
    ]),
    "confusion_matrices": 44,
    "error_visualizations": len(
        list(VISUALS.glob("*.png"))
    ),
    "word_ready_tables": len(
        list(WORD.glob("*.csv"))
    ),
    "word_document_created": True,
    "archived_files": len(records),
    "archive_size_mb": round(
        sum(x["size_bytes"] for x in records)/1024**2, 2
    ),
    "new_model_inference": False,
    "parameter_optimization": False,
    "frozen_integrity_verified": True
}

(OUT / "archive_summary.json").write_text(
    json.dumps(archive_report, indent=2, allow_nan=False),
    encoding="utf-8"
)

print("\nMIX_B - PAIRED BOOTSTRAP")

print(
    bootstrap[
        bootstrap.dataset.eq("TEST515")
        & bootstrap.metric.eq("accuracy")
        & bootstrap.alternative.isin(selected)
    ][[
        "alternative",
        "difference",
        "ci95_lower",
        "ci95_upper",
        "primary_only_correct",
        "alternative_only_correct"
    ]].round(5).to_string(index=False)
)

print("\nFINAL SUMMARY")

print(json.dumps(archive_report, indent=2))

print("\nRESULTS:", OUT)

