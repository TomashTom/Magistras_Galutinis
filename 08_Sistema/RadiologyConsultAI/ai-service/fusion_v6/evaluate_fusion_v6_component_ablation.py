import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"
BASE = FUSION / "ablation"

OUT = BASE / "component_ablation"
FIGURES = OUT / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

BOOTSTRAP_ITERATIONS = 10000
SEED = 20261216

ZONES = ["Distal", "Proximal", "Shaft"]

print("=" * 75)
print("FUSION V6 - COMPONENT ABLATION STUDY")
print("=" * 75)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):

            h.update(block)

    return h.hexdigest()


def entry(path):

    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha256_file(path)
    }


def verify(item):

    path = Path(item["path"])

    assert sha256_file(path) == item["sha256"], path

    return path


def load_table(name):

    return pd.read_csv(
        verify(
            plan["available_tables"][name]["file"]
        ),
        keep_default_na=False
    )


def boolean(series):

    values = series.astype(str).str.strip().str.lower()

    assert values.isin([
        "true", "false", "1", "0", "1.0", "0.0"
    ]).all(), values.unique()

    return values.isin([
        "true", "1", "1.0"
    ])


# ==================================================
# Verify preparation and research integrity.
# ==================================================

plan_path = BASE / "ablation_plan.json"

plan = read_json(plan_path)

assert plan["status"] == (
    "FUSION_V6_ABLATION_PREPARED"
)

for item in plan["research_registry"].values():

    verify(item)

acceptance = read_json(
    verify(plan["engineering_acceptance"])
)

assert acceptance["case_level_outcome_changes"] == 0

assert acceptance["failed_comparisons"] == 5

verify(acceptance["component"])
verify(acceptance["configuration"])

prep = read_json(
    verify(
        plan["research_registry"]["VALIDATION_PREPARATION"]
    )
)

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

protected_ids = set(protected.sha256)

print("Research integrity: PASS")
print("Engineering audit integrity: PASS")


# ==================================================
# Utility functions for evaluation.
# ==================================================

def classification_metrics(y, p, s):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)
    s = np.asarray(s, dtype=float)

    tn, fp, fn, tp = confusion_matrix(
        y, p, labels=[0, 1]
    ).ravel()

    return {

        "images": len(y),

        "tp": int(tp),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "accuracy":
            accuracy_score(y,p),

        "sensitivity":
            tp / max(tp+fn,1),

        "specificity":
            tn / max(tn+fp,1),

        "precision":
            precision_score(
                y,p,zero_division=0
            ),

        "f1":
            f1_score(
                y,p,zero_division=0
            ),

        "mcc":
            matthews_corrcoef(y,p),

        "roc_auc":
            roc_auc_score(y,s),

        "average_precision":
            average_precision_score(y,s)
    }


def positive_cohorts(frame):

    return {

        "FULL348": frame,

        "BALANCED228": frame[
            boolean(frame.selected_balanced)
        ],

        "PRIMARY46": frame[
            frame.cohort.eq("PRIMARY")
        ],

        "EXTENDED186": frame[
            frame.cohort.eq("EXTENDED")
        ],

        "NEW_UNUSED116": frame[
            frame.cohort.eq("NEW_UNUSED")
        ],

        "NEW_SHAFT56": frame[
            frame.cohort.eq("NEW_UNUSED")
            & frame.gt_zone.eq("Shaft")
        ],

        "NEW_PROXIMAL59": frame[
            frame.cohort.eq("NEW_UNUSED")
            & frame.gt_zone.eq("Proximal")
        ]
    }


# ==================================================
# 16.1 - CLASSIFIER ABLATION
# ==================================================

manifest = pd.read_csv(
    verify(prep["validation_manifest"])
)

manifest["label"] = manifest.label.astype(int)

assert len(manifest) == 154
assert manifest.label.sum() == 46

assert not (
    set(manifest.sha256) & protected_ids
)

metadata = manifest[[
    "sha256",
    "label",
    "source",
    "global_patient_group"
]].copy()

individual = pd.read_csv(
    verify(prep["classifier_predictions"])
)

assert len(individual) == 154 * 8

individual = individual.merge(

    metadata,

    on=["sha256","label"],

    validate="many_to_one"
)

classifier_records = []

# Individual classifiers use the standard
# probability threshold of 0.50.

for model_id, group in individual.groupby("model_id"):

    assert len(group) == 154

    g = group[[
        "sha256",
        "label",
        "source",
        "global_patient_group",
        "probability"
    ]].copy()

    g["method"] = model_id

    g["threshold"] = 0.50

    g["prediction"] = (
        g.probability >= 0.50
    ).astype(int)

    g["method_type"] = "INDIVIDUAL"

    classifier_records.append(g)


feature_report = read_json(

    verify(
        plan["research_registry"][
            "CLASSIFIER_IMAGE_FEATURES"
        ]
    )
)

image_features = pd.read_csv(

    verify(feature_report["image_features"])
)

assert len(image_features) == 154

for method, prefix, threshold in [

    ("MIX_B", "cls_b", 0.56),

    ("MIX_G", "cls_g", 0.68)

]:

    g = image_features[[
        "sha256",
        f"{prefix}_score",
        f"{prefix}_decision"
    ]].copy()

    g = g.rename(columns={

        f"{prefix}_score":
            "probability",

        f"{prefix}_decision":
            "prediction"
    })

    g["prediction"] = boolean(
        g.prediction
    ).astype(int)

    g = g.merge(

        metadata,

        on="sha256",

        validate="one_to_one"
    )

    g["method"] = method

    g["threshold"] = threshold

    g["method_type"] = "MIX"

    classifier_records.append(g)


classifier_cases = pd.concat(
    classifier_records,
    ignore_index=True
)

assert len(classifier_cases) == 1540

assert not classifier_cases.duplicated([
    "sha256", "method"
]).any()

classifier_summary = []

for method, group in classifier_cases.groupby("method"):

    classifier_summary.append({

        "method": method,

        "method_type":
            group.method_type.iloc[0],

        "threshold":
            float(group.threshold.iloc[0]),

        **classification_metrics(

            group.label,

            group.prediction,

            group.probability
        )
    })

classifier_summary = pd.DataFrame(
    classifier_summary
).sort_values(
    "f1", ascending=False
)

b = classifier_summary[
    classifier_summary.method.eq("MIX_B")
].iloc[0]

assert b.tp == 45
assert b.tn == 107
assert b.fp == 1
assert b.fn == 1

print("\n16.1 CLASSIFIER ABLATION - PRIMARY154")

print(

    classifier_summary[[
        "method",
        "accuracy",
        "sensitivity",
        "specificity",
        "f1",
        "roc_auc"
    ]].round(5).to_string(index=False)
)

print("MIX_B reference control: PASS")


# ==================================================
# 16.2 - DETECTOR ABLATION
# ==================================================

detector = load_table(
    "detector_image_metrics"
)

assert len(detector) == 348 * 9

assert not (
    set(detector.sha256) & protected_ids
)

for col in [
    "top1_hit50", "top1_hit75"
]:

    detector[col] = boolean(
        detector[col]
    ).astype(int)

assert not detector.duplicated([
    "sha256", "method"
]).any()

detector_records = []

for cohort, subset in positive_cohorts(detector).items():

    for method, group in subset.groupby("method"):

        detector_records.append({

            "cohort": cohort,

            "method": method,

            "images": len(group),

            "mean_iou":
                group.top1_iou.mean(),

            "median_iou":
                group.top1_iou.median(),

            "hit50":
                group.top1_hit50.mean(),

            "hit75":
                group.top1_hit75.mean(),

            "top3_oracle_hit50":
                (
                    group.top3_best_iou >= 0.50
                ).mean(),

            "top5_oracle_hit50":
                (
                    group.top5_best_iou >= 0.50
                ).mean(),

            "all_oracle_hit50":
                (
                    group.all_best_iou >= 0.50
                ).mean(),

            "mean_candidates":
                group.bbox_count.mean()
        })

detector_summary = pd.DataFrame(
    detector_records
)

hybrid = detector_summary[

    detector_summary.cohort.eq("FULL348")

    & detector_summary.method.eq(
        "MIX_FULL_HYBRID"
    )

].iloc[0]

assert abs(
    hybrid.hit50 - 247/348
) < 1e-8

assert abs(
    hybrid.hit75 - 147/348
) < 1e-8

print("\n16.2 DETECTOR ABLATION - FULL348")

print(

    detector_summary[
        detector_summary.cohort.eq("FULL348")
    ][[
        "method",
        "mean_iou",
        "hit50",
        "hit75",
        "all_oracle_hit50"
    ]].sort_values(
        "mean_iou",ascending=False
    ).round(5).to_string(index=False)
)

print("Hybrid reference control: PASS")


# ==================================================
# Detector per-lesion evaluation.
# ==================================================

lesions = load_table(
    "detector_lesion_metrics"
)

assert len(lesions) == 351 * 9

for col in [
    "top1_hit50", "top1_hit75"
]:

    lesions[col] = boolean(
        lesions[col]
    ).astype(int)

lesion_summary = lesions.groupby("method").agg(

    lesions=("task_id", "size"),

    mean_iou=("top1_iou", "mean"),

    hit50=("top1_hit50", "mean"),

    hit75=("top1_hit75", "mean")

).reset_index()


# ==================================================
# 16.3A - GRAD-CAM ABLATION
# ==================================================

cam = load_table(
    "gradcam_image_metrics"
)

assert len(cam) == 348 * 7

assert not (
    set(cam.sha256) & protected_ids
)

for col in [
    "top1_hit", "top3_hit", "top5_hit"
]:

    cam[col] = boolean(
        cam[col]
    ).astype(int)

cam_records = []

for cohort, subset in positive_cohorts(cam).items():

    for method, group in subset.groupby("method"):

        cam_records.append({

            "cohort": cohort,

            "method": method,

            "images": len(group),

            "top1_hit":
                group.top1_hit.mean(),

            "top3_hit":
                group.top3_hit.mean(),

            "top5_hit":
                group.top5_hit.mean(),

            "mean_points":
                group.point_count.mean()
        })

cam_summary = pd.DataFrame(cam_records)

print("\n16.3A GRAD-CAM ABLATION - FULL348")

print(

    cam_summary[
        cam_summary.cohort.eq("FULL348")
    ][[
        "method",
        "top1_hit",
        "top3_hit",
        "top5_hit"
    ]].sort_values(
        "top1_hit",ascending=False
    ).round(5).to_string(index=False)
)


# ==================================================
# 16.3B - ANATOMICAL ZONE ABLATION
# ==================================================

zones = load_table(
    "predicted_bbox_zone_predictions"
)

assert len(zones) == 348 * 8

assert not (
    set(zones.sha256) & protected_ids
)

for col in [

    "correct",

    "uncertain",

    "joint_hit50",

    "diagnosis_b_and_zone_correct",

    "diagnosis_b_and_joint_hit50"

]:

    zones[col] = boolean(
        zones[col]
    ).astype(int)

zone_records = []

for cohort, subset in positive_cohorts(zones).items():

    for method, group in subset.groupby("method"):

        y = group.gt_zone
        p = group.predicted_zone

        present_zones = [
            z for z in ZONES
            if z in set(y)
        ]

        zone_records.append({

            "cohort": cohort,

            "method": method,

            "images": len(group),

            "accuracy":
                group.correct.mean(),

            "macro_f1":

                f1_score(
                    y,p,
                    labels=present_zones,
                    average="macro",
                    zero_division=0
                ),

            "macro_recall":

                recall_score(
                    y,p,
                    labels=present_zones,
                    average="macro",
                    zero_division=0
                ),

            "uncertain_rate":
                group.uncertain.mean(),

            "joint_hit50":
                group.joint_hit50.mean(),

            "diagnosis_and_zone_correct":
                group.diagnosis_b_and_zone_correct.mean(),

            "complete_positive_success":
                group.diagnosis_b_and_joint_hit50.mean()
        })

zone_summary = pd.DataFrame(zone_records)

z08 = zone_summary[

    zone_summary.cohort.eq("FULL348")

    & zone_summary.method.eq("Z08_FULL_EQUAL")

].iloc[0]

assert abs(
    z08.accuracy - 299/348
) < 1e-8

assert abs(
    z08.complete_positive_success - 220/348
) < 1e-8

print("\n16.3B ZONE ABLATION - FULL348")

print(

    zone_summary[
        zone_summary.cohort.eq("FULL348")
    ][[
        "method",
        "accuracy",
        "macro_f1",
        "macro_recall",
        "joint_hit50",
        "complete_positive_success"
    ]].sort_values(
        "accuracy",ascending=False
    ).round(5).to_string(index=False)
)

print("Z08 reference control: PASS")


# ==================================================
# Paired evaluation-group bootstrap.
#
# Difference = primary method - comparator.
#
# Resample groups rather than individual images.
# ==================================================

def paired_bootstrap(

    frame,
    primary_method,
    alternative_method,
    metric,
    group_col,
    seed=SEED

):

    a = frame[
        frame.method.eq(primary_method)
    ][[
        "sha256",group_col,metric
    ]].copy()

    b = frame[
        frame.method.eq(alternative_method)
    ][[
        "sha256",group_col,metric
    ]].copy()

    assert set(a.sha256) == set(b.sha256)

    matched = a.merge(

        b,

        on="sha256",

        suffixes=("_primary","_alternative"),

        validate="one_to_one"
    )

    assert matched[
        f"{group_col}_primary"
    ].eq(

        matched[
            f"{group_col}_alternative"
        ]

    ).all()

    matched["difference"] = (

        matched[f"{metric}_primary"].astype(float)

        - matched[f"{metric}_alternative"].astype(float)
    )

    grouped = matched.groupby(

        f"{group_col}_primary"

    ).difference.agg(["sum","size"])

    sums = grouped["sum"].to_numpy()
    counts = grouped["size"].to_numpy()

    rng = np.random.default_rng(seed)

    n = len(grouped)

    samples = rng.integers(

        0,n,

        size=(BOOTSTRAP_ITERATIONS,n)
    )

    distribution = (

        sums[samples].sum(axis=1)

        / counts[samples].sum(axis=1)
    )

    return {

        "primary_method": primary_method,

        "alternative_method": alternative_method,

        "metric": metric,

        "images": len(matched),

        "evaluation_groups": n,

        "difference":
            float(matched.difference.mean()),

        "ci95_lower":
            float(np.quantile(distribution,0.025)),

        "ci95_upper":
            float(np.quantile(distribution,0.975))
    }


bootstrap_records = []

# Classifier: paired correctness comparison.

classifier_cases["correct"] = (

    classifier_cases.label

    == classifier_cases.prediction

).astype(int)

for alternative in sorted(
    classifier_cases.method.unique()
):

    if alternative == "MIX_B":
        continue

    result = paired_bootstrap(

        classifier_cases,

        "MIX_B",

        alternative,

        "correct",

        "global_patient_group"
    )

    result.update({

        "component": "CLASSIFIER",

        "cohort": "PRIMARY154"
    })

    bootstrap_records.append(result)


# Detector: Mean IoU and Hit@50.

for cohort, subset in positive_cohorts(detector).items():

    if cohort not in [

        "FULL348",
        "BALANCED228",
        "NEW_UNUSED116"
    ]:

        continue

    for alternative in sorted(
        subset.method.unique()
    ):

        if alternative == "MIX_FULL_HYBRID":
            continue

        for metric in [
            "top1_iou",
            "top1_hit50"
        ]:

            result = paired_bootstrap(

                subset,

                "MIX_FULL_HYBRID",

                alternative,

                metric,

                "evaluation_group"
            )

            result.update({

                "component": "DETECTOR",

                "cohort": cohort
            })

            bootstrap_records.append(result)


# Grad-CAM: Top-1 and Top-5 support.

for cohort, subset in positive_cohorts(cam).items():

    if cohort not in [

        "FULL348",
        "BALANCED228",
        "NEW_UNUSED116"
    ]:

        continue

    for alternative in sorted(
        subset.method.unique()
    ):

        if alternative == "CAM_A":
            continue

        for metric in [
            "top1_hit",
            "top5_hit"
        ]:

            result = paired_bootstrap(

                subset,

                "CAM_A",

                alternative,

                metric,

                "evaluation_group"
            )

            result.update({

                "component": "GRADCAM",

                "cohort": cohort
            })

            bootstrap_records.append(result)


# Zone fusion: zone accuracy and complete success.

for cohort, subset in positive_cohorts(zones).items():

    if cohort not in [

        "FULL348",
        "BALANCED228",
        "NEW_UNUSED116"
    ]:

        continue

    for alternative in sorted(
        subset.method.unique()
    ):

        if alternative == "Z08_FULL_EQUAL":
            continue

        for metric in [

            "correct",

            "diagnosis_b_and_joint_hit50"
        ]:

            result = paired_bootstrap(

                subset,

                "Z08_FULL_EQUAL",

                alternative,

                metric,

                "evaluation_group"
            )

            result.update({

                "component": "ZONE",

                "cohort": cohort
            })

            bootstrap_records.append(result)


bootstrap = pd.DataFrame(
    bootstrap_records
)

print("\nPAIRED GROUPED BOOTSTRAP")

print("Iterations:", BOOTSTRAP_ITERATIONS)
print("Comparisons:", len(bootstrap))


# ==================================================
# Publication-quality comparison figures.
# ==================================================

def plot_comparison(

    frame,
    metric,
    title,
    xlabel,
    primary,
    filename

):

    frame = frame.sort_values(metric)

    labels = frame.method.tolist()

    values = frame[metric].to_numpy()

    colors = [

        "#176B87"
        if name == primary
        else "#A8B4BF"

        for name in labels
    ]

    fig,ax = plt.subplots(

        figsize=(8.5, max(4.5,len(frame)*0.46))
    )

    bars = ax.barh(

        labels,

        values,

        color=colors
    )

    ax.set_xlim(0,1.10)

    ax.set_xlabel(xlabel)

    ax.set_title(title)

    ax.grid(

        axis="x",

        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar,value in zip(bars,values):

        ax.text(

            value+0.012,

            bar.get_y()+bar.get_height()/2,

            f"{value:.3f}",

            va="center",

            fontsize=9
        )

    fig.tight_layout()

    path = FIGURES / filename

    fig.savefig(

        path,

        dpi=600,

        bbox_inches="tight"
    )

    plt.close(fig)

    return entry(path)


figures = {}

figures["classifier_f1"] = plot_comparison(

    classifier_summary,

    "f1",

    "Classifier ablation on PRIMARY154",

    "F1-score",

    "MIX_B",

    "classifier_ablation_f1.png"
)

figures["detector_mean_iou"] = plot_comparison(

    detector_summary[
        detector_summary.cohort.eq("FULL348")
    ],

    "mean_iou",

    "Detector ablation on FULL348",

    "Mean IoU",

    "MIX_FULL_HYBRID",

    "detector_ablation_mean_iou.png"
)

figures["gradcam_top1"] = plot_comparison(

    cam_summary[
        cam_summary.cohort.eq("FULL348")
    ],

    "top1_hit",

    "Grad-CAM localization on FULL348",

    "Top-1 hit rate",

    "CAM_A",

    "gradcam_ablation_top1.png"
)

figures["zone_accuracy"] = plot_comparison(

    zone_summary[
        zone_summary.cohort.eq("BALANCED228")
    ],

    "accuracy",

    "Anatomical zone ablation on BALANCED228",

    "Zone accuracy",

    "Z08_FULL_EQUAL",

    "zone_ablation_accuracy.png"
)

figures["zone_complete_success"] = plot_comparison(

    zone_summary[
        zone_summary.cohort.eq("FULL348")
    ],

    "complete_positive_success",

    "End-to-end zone-method ablation on FULL348",

    "Complete positive success rate",

    "Z08_FULL_EQUAL",

    "zone_ablation_complete_success.png"
)


# ==================================================
# Save all results.
# ==================================================

tables = {

    "classifier_case_predictions":
        classifier_cases,

    "classifier_ablation":
        classifier_summary,

    "detector_ablation":
        detector_summary,

    "detector_lesion_ablation":
        lesion_summary,

    "gradcam_ablation":
        cam_summary,

    "zone_ablation":
        zone_summary,

    "paired_bootstrap_differences":
        bootstrap
}

outputs = {}

for name, frame in tables.items():

    path = OUT / f"{name}.csv"

    frame.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

    outputs[name] = entry(path)

report = {

    "status":

        "FUSION_V6_COMPONENT_ABLATION_COMPLETE",

    "classifier_methods":
        classifier_cases.method.nunique(),

    "classifier_validation_images": 154,

    "detector_methods":
        detector.method.nunique(),

    "detector_validation_images": 348,

    "detector_lesion_annotations": 351,

    "gradcam_methods":
        cam.method.nunique(),

    "zone_methods":
        zones.method.nunique(),

    "bootstrap_iterations":
        BOOTSTRAP_ITERATIONS,

    "bootstrap_comparisons":
        len(bootstrap),

    "bootstrap_grouped": True,

    "multiple_comparison_correction_applied": False,

    "individual_classifier_threshold": 0.50,

    "mix_classifier_thresholds": {
        "MIX_B": 0.56,
        "MIX_G": 0.68
    },

    "reference_controls_passed": True,

    "new_model_training": False,

    "new_model_inference": False,

    "new_parameter_optimization": False,

    "model_weights_modified": False,

    "protected_test_images_used": False,

    "full_pipeline_ablation_completed": False,

    "fusion_component_frozen": False,

    "ablation_plan": entry(plan_path),

    "outputs": outputs,

    "figures": figures,

    "runtime_seconds":
        time.perf_counter()-START
}

(OUT / "component_ablation_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False,

        default=lambda x: x.item()
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2,default=lambda x:x.item()))

print("\nFIGURES SAVED:",len(figures))

print("RESULTS:",OUT)

