import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix
)

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

FEATURES = FUSION / "final_zone_features"

OUT = FUSION / "final_zone_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

ZONES = ["Distal", "Proximal", "Shaft"]
UNCERTAIN = "Uncertain"

METHODS = {

    "Z01_CENTER": [
        ("center_inside", 1.0)
    ],

    "Z02_OVERLAP": [
        ("bbox_fraction", 1.0)
    ],

    "Z03_DISTANCE": [
        ("distance_support", 1.0)
    ],

    "Z04_CAM_A_TOP1": [
        ("cam_a_top1_inside", 1.0)
    ],

    "Z05_CAM_F_TOP1": [
        ("cam_f_top1_inside", 1.0)
    ],

    "Z06_CAM_G_TOP1": [
        ("cam_g_top1_inside", 1.0)
    ],

    "Z07_OVERLAP_CAM_ENERGY": [
        ("bbox_fraction", 0.5),
        ("cam_a_global_energy", 0.5)
    ],

    "Z08_FULL_EQUAL": [
        ("bbox_fraction", 1/3),
        ("distance_support", 1/3),
        ("cam_a_top1_inside", 1/3)
    ]
}

print("=" * 90)
print("FUSION V6 - FINAL ANATOMICAL ZONE EVALUATION")
print("=" * 90)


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

    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):

    path = Path(item["path"])

    assert sha256_file(path) == item["sha256"], path

    return path


# ==================================================
# Verify frozen components.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name,item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Verify feature artifacts.
# ==================================================

report_path = (
    FEATURES / "final_zone_features_report.json"
)

report = read_json(report_path)

assert report["status"] == (
    "FINAL_ZONE_FUSION_FEATURES_COMPLETE"
)

files = report["files"]

predicted = pd.read_csv(
    verify(files["predicted_bbox_zone_features"])
)

oracle = pd.read_csv(
    verify(files["gt_bbox_control_features"])
)

images = pd.read_csv(
    verify(files["image_level_features"])
)

assert len(predicted) == 348
assert len(oracle) == 351
assert len(images) == 348

assert predicted.sha256.is_unique
assert oracle.task_id.is_unique
assert images.sha256.is_unique

assert predicted.gt_zone.isin(ZONES).all()
assert oracle.gt_zone.isin(ZONES).all()

assert set(predicted.sha256) == set(images.sha256)

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(predicted.sha256)
    & set(protected.sha256)
)

print("Feature integrity: PASS")
print("Protected TEST separation: PASS")


# ==================================================
# Check resolved patient groups.
# ==================================================

assert predicted.evaluation_group.notna().all()

print("Evaluation groups:", predicted.evaluation_group.nunique())


# ==================================================
# Fixed score normalization.
# ==================================================

def normalize(values):

    values = np.asarray(
        values,
        dtype=float
    )

    assert np.isfinite(values).all()
    assert (values >= 0).all()

    total = values.sum()

    if total <= 0:

        return np.zeros(
            len(ZONES),
            dtype=float
        )

    return values / total


def score_columns(feature):

    columns = []

    for zone in ZONES:

        prefix = zone.lower()

        if feature.startswith("cam_"):

            parts = feature.split("_",2)

            cam_method = "_".join(parts[:2])
            suffix = parts[2]

            name = (
                f"{cam_method}_{prefix}_{suffix}"
            )

        else:

            name = f"{prefix}_{feature}"

        columns.append(name)

    return columns


def evidence_vector(row, feature):

    columns = score_columns(feature)

    return normalize([
        float(row[col])
        for col in columns
    ])


# ==================================================
# Fixed anatomical zone decision.
#
# Only predicted evidence is used.
# GT is used later for evaluation.
# ==================================================

def predict_zone(row, method):

    if int(row["anatomy_available"]) == 0:

        return UNCERTAIN, 0.0, 0.0, np.zeros(3)

    active_vectors = []
    active_weights = []

    for feature, weight in METHODS[method]:

        evidence = evidence_vector(
            row,
            feature
        )

        if evidence.sum() <= 0:

            continue

        active_vectors.append(evidence)
        active_weights.append(weight)

    if not active_vectors:

        return UNCERTAIN, 0.0, 0.0, np.zeros(3)

    scores = np.average(

        np.stack(active_vectors),

        axis=0,

        weights=active_weights
    )

    order = np.argsort(
        -scores,
        kind="stable"
    )

    best = int(order[0])
    second = int(order[1])

    confidence = float(scores[best])

    margin = float(
        scores[best]-scores[second]
    )

    if confidence <= 0 or margin <= 1e-12:

        return UNCERTAIN, confidence, margin, scores

    return ZONES[best], confidence, margin, scores


# ==================================================
# Verify all required features.
# ==================================================

required = {

    col

    for recipe in METHODS.values()

    for feature,weight in recipe

    for col in score_columns(feature)
}

assert required <= set(predicted.columns)
assert required <= set(oracle.columns)

print("Fixed method feature contract: PASS")
print("Methods:", len(METHODS))


# ==================================================
# Generate predictions independently of GT.
# ==================================================

def evaluate_predictions(frame, mode):

    results = []

    for row in frame.to_dict("records"):

        for method in METHODS:

            prediction,confidence,margin,scores = (

                predict_zone(row,method)
            )

            output = {

                "sha256": row["sha256"],

                "source": row["source"],

                "cohort": row["cohort"],

                "evaluation_group":
                    row["evaluation_group"],

                "selected_balanced":
                    row["selected_balanced"],

                "mode":mode,

                "method":method,

                "predicted_zone":prediction,

                "zone_confidence":confidence,

                "zone_margin":margin,

                "distal_score":float(scores[0]),

                "proximal_score":float(scores[1]),

                "shaft_score":float(scores[2]),

                "gt_zone":row["gt_zone"],

                "correct":
                    int(prediction == row["gt_zone"]),

                "uncertain":
                    int(prediction == UNCERTAIN)
            }

            if mode == "PREDICTED_BBOX":

                overlap = float(
                    row["evaluation_top1_iou"]
                )

                output["localization_iou"] = overlap

                output["joint_hit50"] = int(

                    overlap >= 0.50

                    and prediction == row["gt_zone"]
                )

                output["joint_hit75"] = int(

                    overlap >= 0.75

                    and prediction == row["gt_zone"]
                )

            else:

                output["task_id"] = row["task_id"]

            results.append(output)

    return pd.DataFrame(results)


pred_results = evaluate_predictions(
    predicted,
    "PREDICTED_BBOX"
)

oracle_results = evaluate_predictions(
    oracle,
    "GT_BBOX_ORACLE"
)

assert len(pred_results) == 348*8
assert len(oracle_results) == 351*8

print("Predicted BBox results:", len(pred_results))
print("GT BBox oracle results:", len(oracle_results))


# ==================================================
# Evaluate classifier decisions without using
# classifier output as a hard execution gate.
# ==================================================

cls = images[[

    "sha256",
    "cls_b_decision",
    "cls_g_decision"

]].copy()

pred_results = pred_results.merge(

    cls,

    on="sha256",

    validate="many_to_one"
)

pred_results["diagnosis_b_and_zone_correct"] = (

    pred_results.cls_b_decision.eq(1)

    & pred_results.correct.eq(1)

).astype(int)

pred_results["diagnosis_b_and_joint_hit50"] = (

    pred_results.cls_b_decision.eq(1)

    & pred_results.joint_hit50.eq(1)

).astype(int)


# ==================================================
# Metrics.
# ==================================================

def metrics(frame):

    y = frame.gt_zone
    p = frame.predicted_zone

    labels = [
        zone for zone in ZONES
        if zone in set(y)
    ]

    known = p.ne(UNCERTAIN)

    result = {

        "images_or_lesions":len(frame),

        "groups":
            frame.evaluation_group.nunique(),

        "correct":
            int(frame.correct.sum()),

        "accuracy":
            accuracy_score(y,p),

        "macro_f1":

            f1_score(

                y,p,

                labels=labels,

                average="macro",

                zero_division=0
            ),

        "macro_recall":

            recall_score(

                y,p,

                labels=labels,

                average="macro",

                zero_division=0
            ),

        "uncertain_count":
            int(frame.uncertain.sum()),

        "coverage":
            float(known.mean()),

        "accuracy_when_zone_returned":

            float(frame.loc[known,"correct"].mean())

            if known.any()

            else np.nan
    }

    for zone in ZONES:

        subset = frame[
            frame.gt_zone.eq(zone)
        ]

        prefix = zone.lower()

        result[f"{prefix}_n"] = len(subset)

        result[f"{prefix}_recall"] = (

            float(subset.correct.mean())

            if len(subset)

            else np.nan
        )

    for col in [

        "joint_hit50",
        "joint_hit75",
        "diagnosis_b_and_zone_correct",
        "diagnosis_b_and_joint_hit50"

    ]:

        if col in frame.columns:

            result[col] = float(
                frame[col].mean()
            )

    return result


# ==================================================
# Cohort evaluation.
# ==================================================

def cohorts(frame):

    return {

        "FULL":frame,

        "BALANCED":frame[
            frame.selected_balanced.astype(str)
            .str.lower().isin(["true","1"])
        ],

        "PRIMARY":frame[
            frame.cohort.eq("PRIMARY")
        ],

        "EXTENDED":frame[
            frame.cohort.eq("EXTENDED")
        ],

        "NEW_UNUSED":frame[
            frame.cohort.eq("NEW_UNUSED")
        ]
    }


summaries = []
source_summaries = []

for mode,frame in [

    ("PREDICTED_BBOX",pred_results),

    ("GT_BBOX_ORACLE",oracle_results)

]:

    for cohort,subset in cohorts(frame).items():

        for method,group in subset.groupby("method"):

            summaries.append({

                "mode":mode,

                "evaluation_cohort":cohort,

                "method":method,

                **metrics(group)
            })

            for source,source_group in group.groupby("source"):

                source_summaries.append({

                    "mode":mode,

                    "evaluation_cohort":cohort,

                    "method":method,

                    "source":source,

                    **metrics(source_group)
                })


summary = pd.DataFrame(summaries)

source_summary = pd.DataFrame(
    source_summaries
)


# ==================================================
# Confusion matrices.
# ==================================================

confusion_records = []

for cohort,subset in cohorts(pred_results).items():

    for method,group in subset.groupby("method"):

        labels = ZONES + [UNCERTAIN]

        matrix = confusion_matrix(

            group.gt_zone,

            group.predicted_zone,

            labels=labels
        )

        for i,gt in enumerate(labels):

            for j,pred in enumerate(labels):

                confusion_records.append({

                    "cohort":cohort,

                    "method":method,

                    "gt_zone":gt,

                    "predicted_zone":pred,

                    "count":int(matrix[i,j])
                })


confusions = pd.DataFrame(
    confusion_records
)


# ==================================================
# Complementarity on classifier false negatives.
# ==================================================

fn_records = []

for cohort,subset in cohorts(pred_results).items():

    for method,group in subset.groupby("method"):

        fn = group[
            group.cls_b_decision.eq(0)
        ]

        fn_records.append({

            "cohort":cohort,

            "method":method,

            "classifier_b_false_negatives":
                len(fn),

            "correct_zone_in_fn":
                int(fn.correct.sum()),

            "joint_hit50_in_fn":
                int(fn.joint_hit50.sum()),

            "uncertain_zone_in_fn":
                int(fn.uncertain.sum())
        })

fn_summary = pd.DataFrame(fn_records)


# ==================================================
# Print compact summaries.
# ==================================================

display_cols = [

    "method",
    "correct",
    "accuracy",
    "macro_f1",
    "macro_recall",
    "uncertain_count",
    "joint_hit50"
]

for cohort in [

    "FULL",
    "BALANCED",
    "NEW_UNUSED",
    "PRIMARY",
    "EXTENDED"

]:

    print("\nPREDICTED BBOX -",cohort)

    subset = summary[

        summary["mode"].eq("PREDICTED_BBOX")

        & summary.evaluation_cohort.eq(cohort)
    ]

    print(

        subset[display_cols]

        .sort_values(
            "macro_recall",
            ascending=False
        )

        .round(5)

        .to_string(index=False)
    )


print("\nGT BBOX ORACLE CONTROL - FULL351")

subset = summary[

    summary["mode"].eq("GT_BBOX_ORACLE")

    & summary.evaluation_cohort.eq("FULL")
]

print(

    subset[[

        "method",

        "correct",

        "accuracy",

        "macro_f1",

        "macro_recall",

        "uncertain_count"

    ]].round(5).to_string(index=False)
)


print("\nCLASS-SPECIFIC RECALL - BALANCED228")

subset = summary[

    summary["mode"].eq("PREDICTED_BBOX")

    & summary.evaluation_cohort.eq("BALANCED")
]

print(

    subset[[

        "method",

        "distal_recall",

        "proximal_recall",

        "shaft_recall"

    ]].round(5).to_string(index=False)
)


print("\nCLASSIFIER B FALSE-NEGATIVE COMPLEMENTARITY")

print(

    fn_summary[
        fn_summary.cohort.eq("FULL")
    ].to_string(index=False)
)


print("\nZ07 SOURCE-SPECIFIC PERFORMANCE")

print(

    source_summary[

        source_summary["mode"].eq("PREDICTED_BBOX")

        & source_summary.evaluation_cohort.eq("FULL")

        & source_summary.method.eq(
            "Z07_OVERLAP_CAM_ENERGY"
        )

    ][[

        "source",

        "images_or_lesions",

        "accuracy",

        "macro_recall",

        "joint_hit50"

    ]].round(5).to_string(index=False)
)


# ==================================================
# Save artifacts.
# ==================================================

tables = {

    "predicted_bbox_zone_predictions":
        pred_results,

    "gt_bbox_oracle_predictions":
        oracle_results,

    "zone_method_summary":
        summary,

    "source_specific_zone_summary":
        source_summary,

    "zone_confusion_matrices":
        confusions,

    "classifier_fn_zone_complementarity":
        fn_summary
}

outputs = {}

for name,frame in tables.items():

    path = OUT / f"{name}.csv"

    frame.to_csv(

        path,
        index=False,
        encoding="utf-8-sig"
    )

    outputs[name] = entry(path)


# ==================================================
# Save fixed method definitions.
# ==================================================

registry_path = OUT / "zone_method_registry.json"

registry_path.write_text(

    json.dumps({

        "methods":METHODS,

        "zone_order":ZONES,

        "normalization":"SUM_NORMALIZATION",

        "missing_evidence_policy":
            "RENORMALIZE_AVAILABLE_NONZERO_EVIDENCE",

        "tie_policy":
            "UNCERTAIN",

        "tie_tolerance":
            1e-12,

        "primary_candidate":
            "Z07_OVERLAP_CAM_ENERGY",

        "weight_optimization":
            False

    },indent=2),

    encoding="utf-8"
)


# ==================================================
# Final report.
# ==================================================

final_report = {

    "status":

        "FINAL_ZONE_METHOD_COMPARISON_COMPLETE",

    "evaluated_methods":len(METHODS),

    "full_images":348,

    "balanced_images":228,

    "new_unused_images":116,

    "oracle_lesions":351,

    "predicted_bbox_predictions":
        len(pred_results),

    "oracle_predictions":
        len(oracle_results),

    "summary_rows":
        len(summary),

    "source_specific_rows":
        len(source_summary),

    "confusion_matrix_rows":
        len(confusions),

    "primary_candidate":

        "Z07_OVERLAP_CAM_ENERGY",

    "classifier_hard_gate_applied":False,

    "zone_weights_optimized":False,

    "thresholds_optimized":False,

    "new_model_inference":False,

    "model_weights_modified":False,

    "protected_test_images_used":False,

    "medical_expert_verification_confirmed":False,

    "complete_model_eligibility_verified":False,

    "historical_fusion_v2_included":False,

    "final_algorithm_selected":False,

    "feature_report":entry(report_path),

    "method_registry":entry(registry_path),

    "outputs":outputs
}

(OUT / "final_zone_evaluation_report.json").write_text(

    json.dumps(
        final_report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in final_report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

