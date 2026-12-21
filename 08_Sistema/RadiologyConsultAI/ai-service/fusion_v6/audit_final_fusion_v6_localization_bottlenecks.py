import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

FEATURES = FUSION / "final_zone_features"
EVALUATION = FUSION / "final_zone_evaluation"
STATISTICS = FUSION / "final_zone_statistics"

OUT = FUSION / "localization_bottleneck_audit"
OUT.mkdir(parents=True, exist_ok=True)

MAIN_DETECTOR = "MIX_FULL_HYBRID"
MAIN_ZONE = "Z08_FULL_EQUAL"

print("=" * 90)
print("FUSION V6 - LOCALIZATION BOTTLENECK AUDIT")
print("=" * 90)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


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
# Verify frozen components and previous stages.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


feature_path = (
    FEATURES / "final_zone_features_report.json"
)

feature_report = read_json(feature_path)

assert feature_report["status"] == (
    "FINAL_ZONE_FUSION_FEATURES_COMPLETE"
)

evaluation_path = (
    EVALUATION / "final_zone_evaluation_report.json"
)

evaluation_report = read_json(evaluation_path)

assert evaluation_report["status"] == (
    "FINAL_ZONE_METHOD_COMPARISON_COMPLETE"
)

statistics_path = (
    STATISTICS / "zone_statistical_stability_report.json"
)

statistics_report = read_json(statistics_path)

assert statistics_report["status"] == (
    "FINAL_ZONE_STATISTICAL_STABILITY_COMPLETE"
)

files = feature_report["files"]

images = pd.read_csv(
    verify(files["image_level_features"]),
    keep_default_na=False
)

detectors = pd.read_csv(
    verify(files["detector_image_metrics"]),
    keep_default_na=False
)

cams = pd.read_csv(
    verify(files["gradcam_image_metrics"]),
    keep_default_na=False
)

zones = pd.read_csv(
    verify(
        evaluation_report["outputs"][
            "predicted_bbox_zone_predictions"
        ]
    ),
    keep_default_na=False
)

assert len(images) == 348
assert len(detectors) == 348 * 9
assert len(cams) == 348 * 7
assert len(zones) == 348 * 8

assert images.sha256.is_unique

assert not detectors.duplicated(
    ["sha256", "method"]
).any()

protected = pd.read_csv(
    verify(prep["protected_test_registry"]),
    dtype=str
)

assert not (
    set(images.sha256)
    & set(protected.sha256)
)

print("Artifact integrity: PASS")
print("Protected TEST separation: PASS")


# ==================================================
# Detector candidate quality.
# ==================================================

detectors["top3_hit50"] = (
    detectors.top3_best_iou >= 0.50
).astype(int)

detectors["top5_hit50"] = (
    detectors.top5_best_iou >= 0.50
).astype(int)

detectors["all_hit50"] = (
    detectors.all_best_iou >= 0.50
).astype(int)

detectors["candidate_rescue_available"] = (
    detectors.top1_hit50.eq(0)
    & detectors.all_hit50.eq(1)
).astype(int)


def detector_metrics(frame):

    return {

        "images": len(frame),

        "mean_top1_iou":
            frame.top1_iou.mean(),

        "top1_hit50":
            frame.top1_hit50.mean(),

        "top3_hit50":
            frame.top3_hit50.mean(),

        "top5_hit50":
            frame.top5_hit50.mean(),

        "all_candidates_hit50":
            frame.all_hit50.mean(),

        "candidate_rescue_available":
            int(frame.candidate_rescue_available.sum()),

        "no_correct_candidate":
            int(frame.all_hit50.eq(0).sum())
    }


records = []

for (cohort, zone, method), group in detectors.groupby(
    ["cohort", "gt_zone", "method"]
):

    records.append({

        "cohort": cohort,
        "zone": zone,
        "method": method,

        **detector_metrics(group)
    })

detector_summary = pd.DataFrame(records)

print("\nNEW_UNUSED SHAFT - DETECTOR CANDIDATE AUDIT")

print(

    detector_summary[

        detector_summary.cohort.eq("NEW_UNUSED")

        & detector_summary.zone.eq("Shaft")

    ].sort_values(

        "all_candidates_hit50",
        ascending=False

    ).round(5).to_string(index=False)
)

print("\nNEW_UNUSED PROXIMAL - DETECTOR CANDIDATE AUDIT")

print(

    detector_summary[

        detector_summary.cohort.eq("NEW_UNUSED")

        & detector_summary.zone.eq("Proximal")

    ].sort_values(

        "all_candidates_hit50",
        ascending=False

    ).round(5).to_string(index=False)
)


# ==================================================
# Combined detector candidate pool.
#
# Oracle coverage is evaluated only as a control.
# No GT-based candidate is selected for deployment.
# ==================================================

pool = detectors.groupby("sha256").agg(

    all_detector_best_iou=(
        "all_best_iou", "max"
    ),

    all_detector_top1_best_iou=(
        "top1_iou", "max"
    ),

    all_detector_top3_best_iou=(
        "top3_best_iou", "max"
    ),

    all_detector_top5_best_iou=(
        "top5_best_iou", "max"
    )

).reset_index()

pool["pool_oracle_hit50"] = (
    pool.all_detector_best_iou >= 0.50
).astype(int)

pool["pool_top1_oracle_hit50"] = (
    pool.all_detector_top1_best_iou >= 0.50
).astype(int)

pool["pool_top3_oracle_hit50"] = (
    pool.all_detector_top3_best_iou >= 0.50
).astype(int)

pool["pool_top5_oracle_hit50"] = (
    pool.all_detector_top5_best_iou >= 0.50
).astype(int)


# ==================================================
# Grad-CAM candidate coverage.
# ==================================================

cam_pool = cams.groupby("sha256").agg(

    any_cam_top1_hit=("top1_hit", "max"),

    any_cam_top3_hit=("top3_hit", "max"),

    any_cam_top5_hit=("top5_hit", "max")

).reset_index()

cam_a = cams[
    cams.method.eq("CAM_A")
][[

    "sha256",
    "top3_hit",
    "top5_hit"

]].rename(columns={

    "top3_hit": "cam_a_top3_hit",
    "top5_hit": "cam_a_top5_hit"
})


# ==================================================
# Main localization and zone predictions.
# ==================================================

hybrid = detectors[
    detectors.method.eq(MAIN_DETECTOR)
][[

    "sha256",
    "top1_iou",
    "top1_score",
    "top3_best_iou",
    "top5_best_iou",
    "all_best_iou",
    "all_hit50"

]].rename(columns={

    "top1_iou": "hybrid_iou",
    "top1_score": "hybrid_score",
    "all_best_iou": "hybrid_oracle_iou",
    "all_hit50": "hybrid_oracle_hit50"
})

zone = zones[
    zones.method.eq(MAIN_ZONE)
][[

    "sha256",
    "predicted_zone",
    "zone_confidence",
    "zone_margin",
    "correct",
    "joint_hit50"

]].rename(columns={

    "correct": "zone_correct"
})

audit = images.merge(
    hybrid,
    on="sha256",
    validate="one_to_one"
).merge(
    pool,
    on="sha256",
    validate="one_to_one"
).merge(
    cam_pool,
    on="sha256",
    validate="one_to_one"
).merge(
    cam_a,
    on="sha256",
    validate="one_to_one"
).merge(
    zone,
    on="sha256",
    validate="one_to_one"
)

assert len(audit) == 348


# ==================================================
# Identify the localization bottleneck.
# ==================================================

audit["localization_error_type"] = np.select(

    [

        audit.hybrid_hit50.eq(1),

        audit.hybrid_oracle_hit50.eq(1),

        audit.pool_oracle_hit50.eq(1),

        audit.any_cam_top5_hit.eq(1)

    ],

    [

        "CORRECT_HYBRID_TOP1",

        "HYBRID_RANKING_OPPORTUNITY",

        "OTHER_DETECTOR_CANDIDATE_AVAILABLE",

        "CAM_POINT_ONLY_AVAILABLE"

    ],

    default="NO_CORRECT_CANDIDATE_OR_CAM_POINT"
)

print("\nLOCALIZATION ERROR TYPES - FULL348")

print(
    audit.localization_error_type
    .value_counts().to_string()
)

print("\nLOCALIZATION ERROR TYPES - NEW_UNUSED BY ZONE")

new = audit[
    audit.cohort.eq("NEW_UNUSED")
]

print(pd.crosstab(

    new.gt_zone,

    new.localization_error_type

).to_string())


# ==================================================
# Main component complementarity.
# ==================================================

audit["diagnosis_correct"] = (
    audit.cls_b_decision.eq(1)
).astype(int)

audit["complete_positive_success"] = (

    audit.diagnosis_correct.eq(1)

    & audit.hybrid_hit50.eq(1)

    & audit.zone_correct.eq(1)

).astype(int)

audit["classifier_fn_with_correct_localization"] = (

    audit.cls_b_decision.eq(0)

    & audit.hybrid_hit50.eq(1)

).astype(int)

audit["classifier_fn_with_correct_zone_and_location"] = (

    audit.cls_b_decision.eq(0)

    & audit.joint_hit50.eq(1)

).astype(int)


# ==================================================
# Cohort-specific pipeline summary.
# ==================================================

cohorts = {

    "FULL348": audit,

    "BALANCED228": audit[

        audit.selected_balanced.astype(str)
        .str.lower().isin(["true", "1"])
    ],

    "PRIMARY46":
        audit[audit.cohort.eq("PRIMARY")],

    "EXTENDED186":
        audit[audit.cohort.eq("EXTENDED")],

    "NEW_UNUSED116":
        audit[audit.cohort.eq("NEW_UNUSED")]
}

pipeline_records = []

for name, subset in cohorts.items():

    groups = [
        ("ALL", subset)
    ] + list(subset.groupby("gt_zone"))

    for zone_name, group in groups:

        pipeline_records.append({

            "cohort": name,

            "zone": zone_name,

            "images": len(group),

            "classifier_sensitivity":
                group.diagnosis_correct.mean(),

            "hybrid_hit50":
                group.hybrid_hit50.mean(),

            "zone_accuracy":
                group.zone_correct.mean(),

            "joint_hit50":
                group.joint_hit50.mean(),

            "complete_positive_success":
                group.complete_positive_success.mean(),

            "hybrid_oracle_hit50":
                group.hybrid_oracle_hit50.mean(),

            "all_detector_oracle_hit50":
                group.pool_oracle_hit50.mean(),

            "any_cam_top5_hit":
                group.any_cam_top5_hit.mean()
        })

pipeline = pd.DataFrame(pipeline_records)

print("\nPRELIMINARY PIPELINE RESULTS")

print(

    pipeline[

        pipeline.zone.eq("ALL")

    ].round(5).to_string(index=False)
)

print("\nNEW_UNUSED PIPELINE BY ZONE")

print(

    pipeline[

        pipeline.cohort.eq("NEW_UNUSED116")

        & pipeline.zone.ne("ALL")

    ].round(5).to_string(index=False)
)


# ==================================================
# Save cases for targeted review.
# ==================================================

shaft_errors = audit[

    audit.cohort.eq("NEW_UNUSED")

    & audit.gt_zone.eq("Shaft")

    & audit.hybrid_hit50.eq(0)

].sort_values("hybrid_iou")

tables = {

    "detector_candidate_summary":
        detector_summary,

    "image_level_bottleneck_audit":
        audit,

    "preliminary_pipeline_summary":
        pipeline,

    "new_unused_shaft_localization_errors":
        shaft_errors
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
        "FINAL_FUSION_V6_LOCALIZATION_BOTTLENECK_AUDIT_COMPLETE",

    "images": len(audit),

    "main_detector": MAIN_DETECTOR,

    "main_zone_candidate": MAIN_ZONE,

    "new_unused_shaft_images":
        int(new.gt_zone.eq("Shaft").sum()),

    "new_unused_shaft_top1_errors":
        len(shaft_errors),

    "shaft_errors_with_hybrid_candidate":

        int(
            shaft_errors.hybrid_oracle_hit50.sum()
        ),

    "shaft_errors_with_any_detector_candidate":

        int(
            shaft_errors.pool_oracle_hit50.sum()
        ),

    "shaft_errors_with_any_cam_top5_point":

        int(
            shaft_errors.any_cam_top5_hit.sum()
        ),

    "full_complete_positive_success":

        int(
            audit.complete_positive_success.sum()
        ),

    "new_unused_complete_positive_success":

        int(
            audit.loc[audit.cohort.eq("NEW_UNUSED"), "complete_positive_success"].sum()
        ),

    "oracle_results_deployable": False,

    "classifier_hard_gate_applied": False,

    "new_algorithm_optimization": False,

    "new_model_inference": False,

    "model_weights_modified": False,

    "protected_test_images_used": False,

    "feature_report": entry(feature_path),

    "evaluation_report": entry(evaluation_path),

    "statistics_report": entry(statistics_path),

    "outputs": outputs
}

(OUT / "localization_bottleneck_report.json").write_text(

    json.dumps(
        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)


